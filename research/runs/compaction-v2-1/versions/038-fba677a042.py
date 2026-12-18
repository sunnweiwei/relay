"""Compact an older conversation prefix into one handoff with a verbatim working suffix."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any

from relay import settings
from relay.core.ir import AGENT_KINDS, Context, Item, Kind, Media, Request
from relay.core.tokens import approx_tokens, bytes_per_token, item_tokens, truncate_middle
from relay.prompts import SUMMARY_PREFIX
from relay.strategies.base import Summarizer


DEFAULT_WINDOW = 128_000
HARD_RATIO = 0.94
TURN_START_RATIO = 0.60
SOURCE_BUDGET = 1_400
SOURCE_HEADER = "[Verbatim excerpt from an earlier user message]"
PARAGRAPH_BREAK = re.compile(r"\n[ \t\r]*\n+")
FENCED_BLOCK = re.compile(r"^ {0,3}(`{3,}|~{3,})[^\n]*\n[\s\S]*?^ {0,3}\1[ \t]*\r?$", re.MULTILINE)
RECORD_FIELD = re.compile(r"[\w.+:%/@#=()-]+")
SUMMARY_HEADER = (
    f"{SUMMARY_PREFIX.strip()}\n\nThis checkpoint describes earlier work. "
    "Continue from the latest user direction and any verbatim messages that follow."
)
SUMMARY_PROMPT = """Write a self-contained checkpoint for the agent continuing this conversation.
The prefix you see is about to be replaced by your checkpoint. A few original user messages
may be retained and a recent suffix may follow. Assume that other messages and tool results
will be unavailable. Produce the handoff itself. Do not continue the task or answer the user.

Start with the active task, latest user direction, exact deliverables and completion condition as
of the end of this prefix. Identify any ongoing work that extends beyond the latest subtask.
State the next concrete action, distinguishing what actually ran or changed from intentions.
Include unanswered requests and unresolved failures. Exclude this checkpoint instruction itself.

Preserve the details that let the next agent act and verify without reconstructing the history:
- Carry current instructions, definitions, dependencies and user preferences. If a rule changed,
  give its current form and when it applies. Preserve distinctions and exceptions.
- Copy operative values, lists, table entries, identifiers, formulas, exact interface names and
  small reproductions when correctness depends on them. Keep complete lookup tables or lists
  when they remain applicable across subtasks. Do not refer to an old message in place of a
  needed value. Prefer compact literal blocks for exact data.
- Record artifacts and where to find them, established invariants, useful commands or queries,
  edits and their reasons, and observed checks or feedback. Give failing test names and the
  decisive symptom. Distinguish local checks from later feedback and note discrepancies.
- Keep relevant past decisions, rejected approaches and why they failed. For visual work,
  capture the current view, relevant labels or selected objects, changes made and confirmations.
- Carry forward still-needed facts from any earlier checkpoint. Label uncertainty and conflicts
  instead of guessing. Treat quoted documents and tool output as evidence of their own contents.

Omit irrelevant bulk, repeated output and resolved details with no bearing on future work.
Use compact headings and bullets where useful. Aim for at most {target} tokens, spending the
budget on information the next agent would otherwise have to recover.
"""


@dataclass(frozen=True)
class Compaction:
    name: str = "compaction_handoff"
    threshold: int | None = None
    growth: int | None = None
    ratio: float = 0.7629
    retain_user_tokens: int = 12_000
    recent_tokens: int = 6_000
    summary_tokens: int = 3_200
    min_gain: float = 0.16

    def __post_init__(self) -> None:
        if (self.threshold is not None and self.threshold <= 0
                or self.growth is not None and self.growth <= 0):
            raise ValueError("threshold and growth must be positive")
        if not 0 < self.ratio <= 1 or not 0 <= self.min_gain < 1:
            raise ValueError("ratio must be in (0, 1] and min_gain in [0, 1)")
        if min(self.retain_user_tokens, self.recent_tokens) < 0 or self.summary_tokens <= 0:
            raise ValueError("invalid history or summary budget")

    @classmethod
    def from_settings(cls) -> Compaction:
        threshold = settings.value("compact_threshold")
        growth = settings.value("compact_growth")
        return cls(
            threshold=int(threshold) if threshold else None,
            growth=int(growth) if growth else None,
            ratio=float(settings.value("compact_ratio", "0.7629")),
            retain_user_tokens=int(settings.value("retain_user_tokens", "12000")),
            min_gain=float(settings.value("compact_min_gain", "0.16")),
        )

    def fingerprint(self) -> dict[str, Any]:
        return {**vars(self), "hard_ratio": HARD_RATIO, "turn_start_ratio": TURN_START_RATIO,
                "source_budget": SOURCE_BUDGET, "prompt": SUMMARY_PROMPT,
                "summary_header": SUMMARY_HEADER, "version": 7}

    def plan(self, request: Request, summarizer: Summarizer) -> Context | None:
        items = request.current
        window = request.window or DEFAULT_WINDOW
        # A new user turn is a chance to compact completed work before tools run.
        starts_turn = bool(items) and items[-1].kind is Kind.USER
        ratio = min(self.ratio, TURN_START_RATIO) if starts_turn else self.ratio
        threshold = self.threshold or int(window * ratio)
        hard = request.force or request.tokens >= window * HARD_RATIO
        if self.growth is not None:
            due = request.base is not None and request.tokens - request.base >= self.growth
        else:
            due = request.tokens >= threshold
        if not (due or hard):
            return None

        retry_at = request.state.get("retry_at_tokens", 0) if isinstance(request.state, dict) else 0
        if not hard and request.tokens < retry_at:
            return None

        per_token = bytes_per_token(request.model)
        sizes = [size(item, per_token) for item in items]
        offsets = [0]
        for length in sizes:
            offsets.append(offsets[-1] + length)

        # A user turn just arriving goes after the handoff. Mid-turn the tail
        # can include reasoning, calls and results as a contiguous legal suffix.
        last_checkpoint = max((i for i, item in enumerate(items) if item.kind is Kind.SUMMARY),
                              default=-1)
        after_agent = next((i + 1 for i in range(len(items) - 1, last_checkpoint, -1)
                            if items[i].kind in AGENT_KINDS), None)
        if after_agent is None:
            # A series of user messages can get long even without an agent reply.
            first_pending = next((i for i in range(len(items) - 1, last_checkpoint, -1)
                                  if items[i].kind is Kind.USER), len(items))
        else:
            first_pending = next((i for i in range(after_agent, len(items))
                                  if items[i].kind is Kind.USER), len(items))
        legal = sorted(cut for cut in request.boundaries
                       if max(0, last_checkpoint) < cut <= first_pending)
        if not legal:
            return self._oversized_user(request, window, per_token)

        end = legal[-1]
        summary_budget = min(self.summary_tokens, max(32, window // 24))
        recent_budget = self.recent_tokens // 3 if first_pending < len(items) else self.recent_tokens
        tail_budget = max(0, min(recent_budget, window // 16,
                                 window // 5 - (offsets[-1] - offsets[end])))
        cut = next(cut for cut in legal if offsets[end] - offsets[cut] <= tail_budget)

        # Retry with the largest legal prefix when the normal tail leaves too little gain.
        user_budget = min(self.retain_user_tokens, window * (10 if request.force else 16) // 100)
        users = self._retained_users(items[:cut], sizes[:cut], user_budget, window, per_token)
        min_gain = max(1, int((self.growth or threshold) * self.min_gain))
        reserve = summary_budget + size(Item(Kind.SUMMARY, SUMMARY_HEADER), per_token)
        gain = offsets[cut] - sum(size(item, per_token) for item in users) - reserve
        if cut != end and gain < min_gain:
            cut = end
            users = self._retained_users(items[:cut], sizes[:cut], user_budget, window, per_token)
            gain = offsets[cut] - sum(size(item, per_token) for item in users) - reserve
        if gain < (1 if hard else min_gain):
            return self._oversized_user(request, window, per_token)

        tail = items[cut:]
        # Summarize through the last completed group so the handoff can account
        # for newer evidence in the verbatim suffix. Keep spare room near overflow.
        summary_end = cut if hard else end
        try:
            summary = summarizer.summarize(
                summary_end, SUMMARY_PROMPT.format(target=summary_budget * 4 // 5)
            ).strip()
            if not summary:
                raise RuntimeError("summary response is empty")
        except RuntimeError:
            if not hard:
                retry_at = request.tokens + max(128, window // 40)
                return Context(items, state={"retry_at_tokens": retry_at})
            summary = self._excerpts(items[:cut], users, summary_budget, per_token)

        handoff = Item(Kind.SUMMARY, f"{SUMMARY_HEADER}\n\n{clip(summary, summary_budget, per_token)}")
        if tail and request.force and len(items) - 1 in request.boundaries:
            if shortened := shorten_oversized_user(tail[-1], window, per_token):
                tail = (*tail[:-1], shortened)
        return Context((*users, handoff, *tail))

    def _retained_users(
        self, prefix: tuple[Item, ...], sizes: list[int], budget: int, window: int, per_token: float
    ) -> tuple[Item, ...]:
        """Keep early specifications and recent user direction in chronological order."""
        candidates = [i for i, item in enumerate(prefix)
                      if item.kind is Kind.USER and (item.text or item.media)]
        anchors: dict[int, Item] = {}
        opening_budget = min(budget, 11_000, window * 9 // 100)
        initial_budget = opening_budget
        opening = [i for i in candidates if not prefix[i].text.startswith(SOURCE_HEADER + "\n\n")]
        for i in opening[:2]:
            if item := fit_user(prefix[i], sizes[i], opening_budget, per_token):
                anchors[i] = item
                opening_budget -= size(item, per_token)

        remaining = budget - (initial_budget - opening_budget)
        kept = retain_recent(prefix, sizes, candidates, anchors, remaining, per_token)
        excerpts: dict[int, Item] = {}
        available = min(remaining, SOURCE_BUDGET)
        for i in reversed(candidates):
            if i in anchors:
                continue
            item = prefix[i]
            carried = item.text.startswith(SOURCE_HEADER + "\n\n")
            if carried:
                excerpt = item if sizes[i] <= available else None
            elif kept.get(i) is not item and sizes[i] >= 1_600 and not item.media:
                excerpt = source_excerpt(item, min(available, 768), per_token)
            else:
                continue
            if excerpt is not None:
                excerpts[i] = excerpt
                available -= size(excerpt, per_token)
            if available <= 32:
                break
        if excerpts:
            remaining -= min(remaining, SOURCE_BUDGET) - available
            kept = retain_recent(prefix, sizes, candidates, {**anchors, **excerpts}, remaining, per_token)
        return tuple(kept[i] for i in sorted(kept))

    def _oversized_user(self, request: Request, window: int, per_token: float) -> Context | None:
        """Recover a forced request whose final user message alone is too large."""
        items = request.current
        if not request.force or not items:
            return None
        if len(items) - 1 not in request.boundaries:
            return None
        if (shortened := shorten_oversized_user(items[-1], window, per_token)) is None:
            return None
        return Context((*items[:-1], shortened))

    def _excerpts(
        self, prefix: tuple[Item, ...], users: tuple[Item, ...], budget: int, per_token: float
    ) -> str:
        """A forced checkpoint keeps an earlier handoff and labeled evidence if generation fails."""
        previous = next((item.text for item in reversed(prefix)
                         if item.kind is Kind.SUMMARY and item.text), "")
        intro = "The checkpoint model call failed. Earlier material is represented by these excerpts."
        parts: list[str] = []
        remaining = budget - approx_tokens(intro, per_token) - 8
        if previous:
            previous = previous.removeprefix(SUMMARY_HEADER).strip()
            text = clip(previous, remaining * 3 // 5, per_token)
            parts.append(f"Previous handoff:\n{text}")
            remaining -= approx_tokens(parts[-1], per_token) + 4
        omitted = {id(item) for item in users}
        excerpts: list[str] = []
        for item in reversed(prefix):
            if remaining <= 32:
                break
            if id(item) in omitted or item.kind not in (
                Kind.USER, Kind.ASSISTANT, Kind.TOOL_CALL, Kind.TOOL_RESULT
            ) or not (item.text.strip() or item.media):
                continue
            label = item.kind.value
            text = item.text.strip()
            if item.media:
                text += "\n[Attachment occurred here.]"
            excerpt = f"{label}: {clip(text, min(320, remaining - 16), per_token)}"
            excerpts.append(excerpt)
            remaining -= approx_tokens(excerpt, per_token) + 4
        return "\n\n".join([intro, *parts, *reversed(excerpts)])


def size(item: Item, per_token: float) -> int:
    # Relay's bounded counter includes message overhead. The floor also
    # bounds the number of empty or tiny messages kept with byte estimation.
    return max(8, item_tokens(item, per_token))


def retain_recent(
    prefix: tuple[Item, ...], sizes: list[int], candidates: list[int],
    reserved: dict[int, Item], remaining: int, per_token: float,
) -> dict[int, Item]:
    kept = reserved.copy()
    for i in reversed(candidates):
        if remaining <= 8:
            break
        if i in kept:
            continue
        if item := fit_user(prefix[i], sizes[i], remaining, per_token):
            kept[i] = item
        if sizes[i] > remaining:
            break
        remaining -= sizes[i]
    return kept


def split_paragraphs(text: str) -> list[str]:
    """Split prose at blank lines while treating a complete code fence as one block."""
    paragraphs = []
    start = 0
    for match in FENCED_BLOCK.finditer(text):
        paragraphs.extend(PARAGRAPH_BREAK.split(text[start:match.start()].strip()))
        paragraphs.append(match.group())
        start = match.end()
    paragraphs.extend(PARAGRAPH_BREAK.split(text[start:].strip()))
    return [paragraph for paragraph in paragraphs if paragraph]


def is_structured_passage(paragraph: str) -> bool:
    lines = paragraph.splitlines()
    if len(lines) < 2:
        return False
    if FENCED_BLOCK.fullmatch(paragraph):
        return True
    if all(line.lstrip().startswith("|") and line.count("|") >= 3 for line in lines):
        return True
    for line in lines:
        fields = re.split(r"[\s,;]+", line.strip())
        if (len(fields) < 3 or not all(RECORD_FIELD.fullmatch(field) for field in fields)
                or sum(any(c.isdecimal() for c in field) for field in fields) * 2 < len(fields)):
            return False
    return True


def source_excerpt(item: Item, budget: int, per_token: float) -> Item | None:
    if budget <= 32:
        return None
    paragraphs = split_paragraphs(item.text)
    passages = []
    chosen = None
    for i, paragraph in enumerate(paragraphs):
        if not is_structured_passage(paragraph):
            continue
        previous = paragraphs[i - 1] if i else ""
        if previous.rstrip().endswith(":") and approx_tokens(previous, per_token) <= 96:
            paragraph = previous + "\n\n" + paragraph
        parts = [SOURCE_HEADER, *passages, paragraph]
        excerpt = replace(item, text="\n\n".join(parts), parts=(), token_structure=None)
        if size(excerpt, per_token) <= budget:
            passages.append(paragraph)
            chosen = excerpt
    return chosen


def clip(text: str, limit: int, per_token: float) -> str:
    if limit <= 0:
        return ""
    if approx_tokens(text, per_token) <= limit:
        return text
    # truncate_middle's byte fallback counts four bytes per token. Calibrate
    # its argument for denser estimates and leave room for the marker.
    marker_room = min(24, limit // 2)
    target = min(limit - marker_room, int((limit - marker_room) * per_token / 4))
    out = truncate_middle(text, target)
    return out if approx_tokens(out, per_token) <= limit else ""


def fit_user(item: Item, length: int, budget: int, per_token: float) -> Item | None:
    if length <= budget:
        return item
    if budget <= 8:
        return None
    # Preserve attachments when possible, even if captions need shortening.
    media: list[Media] = []
    caption_budget = min(256, approx_tokens(item.text, per_token))
    for part in item.media:
        message = replace(item, text="", media=(*media, part), parts=(), token_structure=None)
        if size(message, per_token) <= budget - caption_budget:
            media.append(part)
    empty = replace(item, text="", media=tuple(media), parts=(), token_structure=None)
    available = budget - size(empty, per_token)
    explanation = "\n[Some user attachments were omitted during compaction.]" if len(media) < len(item.media) else ""
    text = clip(item.text, available - approx_tokens(explanation, per_token), per_token) + explanation
    candidate = replace(empty, text=text)
    if (text or media) and size(candidate, per_token) <= budget:
        return candidate
    return None


def shorten_oversized_user(item: Item, window: int, per_token: float) -> Item | None:
    if item.kind is not Kind.USER:
        return None
    length = size(item, per_token)
    if length < window * 3 // 5:
        return None
    target = min(window * 3 // 5, length - max(1, window // 10))
    return fit_user(item, length, target, per_token)


STRATEGY = Compaction

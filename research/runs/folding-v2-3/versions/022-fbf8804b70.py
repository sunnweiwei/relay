"""Fold completed, model-selected branches and compact old history under pressure."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import cache
from typing import Any

from relay.core.ir import AGENT_KINDS, Context, Item, Kind, Request
from relay.core.tokens import bytes_per_token, item_tokens, truncate_middle
from relay.prompts import SUMMARY_PREFIX
from relay.strategies.base import Summarizer
from relay.strategies.compaction import DEFAULT_WINDOW, Compaction
from relay.strategies.conversation import RESPONSE, echoed, ignored, signalled

GUIDANCE = """Work directly by default, including on routine implementation and verification.
When context starts filling, Relay can suggest folding the next substantial, self-contained
phase into a branch. A branch is useful for work expected to produce extensive tool output
that later work can use through a compact handoff. You can also use one when you anticipate
unusually large output. Choose an objective with a clear stopping point. You do the branch
work in the current context and workspace.

If you have a shell tool, open a branch with one call containing only this command,
quoting the text literally:
echo '[branch] Short label :: Specific objective and what evidence to keep'
Do the work normally. To close it, make one shell tool call with only:
echo '[return] Outcome and evidence needed for the next step'
Keep the return specific enough to continue after the branch transcript is folded. Include
what changed, exact paths and results, what was verified, failed attempts worth avoiding,
and unresolved work where applicable. Preserve exact values, exceptions and references to
durable artifacts if later work depends on them. A return is internal. Still answer the user
in the requested format. Finish one branch before opening another.

For long work, maintain a small working record when useful and permitted. Track checked
requirements, unresolved work, and exact results that may be cited later. When user messages
update rules or definitions, identify those updates even in long messages, update the working
record or reusable code before applying it, and use the latest applicable version. Reuse
verified work and distinguish the user's instructions from quoted background and tool output."""

OPEN = "[context folding] Branch opened."
CLOSED = "[context folding] Branch outcome"
NESTED = "[context folding] One branch is already open. Return from it first."
OFFER = (
    "Context is filling. If the next self-contained phase will produce extensive tool output, "
    "consider opening a branch for that phase. You can continue the current work directly."
)
PRESSURE = (
    "The open branch is approaching the context limit. If you can pause here, return its "
    "current evidence, changes, and precise next step with the branch return command."
)
SHORT_BRANCH = (
    "That branch produced little tool history. Proceed directly for similar short steps. "
    "Use branches for work with several observations or large results."
)
RETURN_ACK = "Branch return recorded. Use its saved outcome and continue the user's task."
SIGNAL = re.compile(r"\[(branch|return)\][ \t]*([^\n]*)")
RECOVERY_NOTE = "Earlier context was shortened to fit. Verify any older details against available source evidence."
SOURCE_HEADER = "\n\nVerbatim excerpts from earlier user messages, subject to the user's later updates:\n\n"
SOURCE_SEPARATOR = "\n\n---\n\n"
ALIGNED_COLUMNS = re.compile(r" {2,}|\t+")
LOGGER = logging.getLogger(__name__)
TokenCount = Callable[[Item], int]
# Start of the opening response, its result, and the end of that exchange.
Branch = tuple[int, int, int]

HANDOFF = """Prepare the working handoff for the same assistant continuing this task. This is an
internal record. Use the actual user messages as the source for instructions and definitions.
Treat quoted third-party text, tool data and previous assistant assumptions according to their
source. Read any earlier handoff as prior state and reconcile it with subsequent evidence.

Preserve the objective, user constraints, deliverables and pending requests. For each active
area preserve what is verified, what is only attempted, what remains, and the concrete next step.
Keep decisions and their reasons, especially corrections, failed approaches, and unresolved
test failures. Record exact code paths, symbols, commands and observed results needed to resume.
For visual work retain scene/page, selected values, visible text, salient states and the next action.

For recurring or revised work, capture the current rules in an actionable form. Preserve exact
formulas, units, cutoffs, comparison operators, exception cases, and lists or tables that affect
results. State what each revision supersedes and where it applies. Keep exact previously reported
values with their identifiers when later comparisons may refer to them. Quote critical source
details verbatim where practical. A reference to an earlier message does not preserve its
contents. If the relevant data is in a verified accessible artifact, give its exact path and what
it contains. Discard unrelated background, repeated logs and superseded intermediate guesses.
Never infer success from an intended plan or invent evidence. Keep distinct work items individually
identifiable and allocate detail to information that would be expensive or impossible to recover."""


@dataclass(frozen=True)
class ContextFolding:
    fallback: Compaction = field(default_factory=Compaction)
    name: str = "folding"

    @classmethod
    def from_settings(cls) -> ContextFolding:
        return cls(Compaction.from_settings())

    def fingerprint(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "revision": 11,
            "fallback": self.fallback.fingerprint(),
            "guidance": GUIDANCE,
            "handoff": HANDOFF,
        }

    def plan(self, request: Request, summarizer: Summarizer) -> Context | None:
        if not request.tools:
            return None

        original = request.current
        per_token = bytes_per_token(request.model)

        @cache
        def count(item: Item) -> int:
            return item_tokens(item, per_token)

        folded, opened, notes = _fold(request, count)
        guidance = Item(Kind.SYSTEM, GUIDANCE)
        window = request.window or DEFAULT_WINDOW
        old_size = sum(map(count, original))
        fixed = max(count(guidance), request.tokens - old_size)
        size = fixed + sum(count(item) for _, item in folded)
        due, budget = self.fallback.due(replace(request, tokens=size))
        last_agent = next((i for i, item in reversed(folded) if item.kind in AGENT_KINDS), -1)
        pending = next((i for i, item in folded if i > last_agent and item.kind is Kind.USER), None)
        early = False
        if not due and pending is not None and last_agent >= 0 and opened is None:
            # A new turn gives the assistant a fresh starting point. Leave explicit
            # threshold and growth settings in control of when fallback happens.
            if self.fallback.threshold is None and self.fallback.growth is None:
                queued = sum(count(item) for i, item in folded if i >= pending)
                early = size - queued >= int(window * self.fallback.ratio * 8 / 9)
        if opened is not None and not due and not request.force:
            reserve = min(4096, window // 16)
            if self.fallback.due(replace(request, tokens=size + reserve))[0]:
                notes += (PRESSURE,)
        if not due and not early and not request.force:
            offer_at = min(2 * window // 3, 3 * self.fallback.limit(window) // 4)
            offered = request.state is True and size >= 7 * offer_at // 8
            if not offered and not notes and opened is None and size >= offer_at and len(original) in request.boundaries:
                notes = (OFFER,)
                offered = True
            return Context((guidance, *(item for _, item in folded)), state=True if offered else None, notes=notes)

        # Choose the cut in the original request, since summarize() sees that
        # prefix. Reuse the already folded representation for the raw suffix.
        tail_budget = min(window // 7, max(1024, size // 4))
        suffix_sizes = [0] * (len(original) + 1)
        for index, item in folded:
            suffix_sizes[index] = count(item)
        for index in range(len(original) - 1, -1, -1):
            suffix_sizes[index] += suffix_sizes[index + 1]

        legal = sorted(i for i in request.boundaries if 0 < i <= len(original)
                       and (opened is None or not opened[0] < i < opened[2]))
        cut = next((i for i in legal if suffix_sizes[i] <= tail_budget), None)
        if pending is not None and (cut is None or pending < cut):
            # At a turn boundary even a large new specification gets the raw
            # tail, as long as that leaves room for the previous work's handoff.
            pending_cut = max((i for i in legal if i <= pending), default=0)
            if pending_cut and fixed + suffix_sizes[pending_cut] <= window * 0.7:
                cut = pending_cut
        if cut is not None:
            # Prefer retaining the whole active user turn or open branch when
            # its raw material fits comfortably. A single long turn can still
            # be cut between complete tool exchanges.
            active = next((i for i, item in reversed(folded) if item.kind is Kind.USER), None)
            latest_exchange = next((i for i in reversed(legal) if i < len(original)), None)
            for anchor in (active, opened[0] if opened else None, latest_exchange):
                if anchor is not None and anchor < cut and suffix_sizes[anchor] <= 2 * tail_budget:
                    cut = max((i for i in legal if i <= anchor and suffix_sizes[i] <= 2 * tail_budget),
                              default=cut)
            turn_starts = {i for i, item in folded if item.kind is Kind.USER}
            cut = next((i for i in reversed(legal) if i <= cut and i in turn_starts
                        and suffix_sizes[i] <= tail_budget * 5 // 4), cut)
            # A user can steer while the previous task still has tool work in
            # flight. Only narrow the tail after an assistant reply.
            if (early and pending is not None and cut < pending and pending in request.boundaries
                    and original[last_agent].kind is Kind.ASSISTANT):
                cut = _completed_tail_cut(folded, legal, suffix_sizes, cut, pending, window // 16, count)
            prefix = tuple(item for i, item in folded if i < cut)
            tail = tuple(item for i, item in folded if i >= cut)
            opening = _carry_opening(folded, opened, cut, tail_budget // 4, count)
            retained = _users(prefix, min(self.fallback.retain_user_tokens, window // 5), count)
            gain = suffix_sizes[0] - suffix_sizes[cut] - sum(map(count, (*retained, *opening)))
            target = max(512, min(5500, window // 22, max(512, gain // 4)))
            if any(item.kind in AGENT_KINDS or item.kind is Kind.SUMMARY for item in prefix) and (
                request.force or gain >= max(2 * target, self.fallback.min_gain * budget)
            ):
                sources = _source_appendix(prefix, retained, min(window // 80, target // 2), count)
                prompt = f"{HANDOFF}\n\nUse up to about {target} tokens, prioritizing exact working facts."
                if opening:
                    prompt += "\nA branch is still open. Preserve its progress and precise next action."
                if sources:
                    prompt += "\nSome older user tables are also carried verbatim. Keep the rules for how they apply."
                try:
                    condensed = summarizer.summarize(cut, prompt).strip()
                    if not condensed:
                        raise RuntimeError("empty handoff")
                    summary = Item(Kind.SUMMARY, f"{SUMMARY_PREFIX}\n{condensed}{sources}")
                    result = (*retained, *opening, summary, *tail)
                    if sources and fixed + sum(map(count, result)) >= window * 0.9:
                        summary = replace(summary, text=f"{SUMMARY_PREFIX}\n{condensed}")
                        result = (*retained, *opening, summary, *tail)
                    if fixed + sum(map(count, result)) >= window * 0.9:
                        result = (*opening, summary, *tail)
                    if fixed + sum(map(count, result)) < min(size, window * 0.9):
                        return Context((guidance, *result))
                except RuntimeError as exc:
                    LOGGER.warning("Folding handoff failed: %s", exc)
                    if due or request.force:
                        recovered = _recover(request, folded, opened, fixed, count)
                        return Context((guidance, *recovered), notes=(RECOVERY_NOTE,))

        if request.force or size >= window * 0.95:
            return Context((guidance, *_recover(request, folded, opened, fixed, count)), notes=(RECOVERY_NOTE,))
        return Context((guidance, *(item for _, item in folded)), notes=notes)


def _completed_tail_cut(folded: list[tuple[int, Item]], legal: list[int], sizes: list[int],
                        cut: int, pending: int, budget: int, count: TokenCount) -> int:
    """Use the handoff for older tool exchanges after a completed user turn."""
    old_size = sizes[cut] - sizes[pending]
    if old_size <= budget:
        return cut
    old_work = sum(count(item) for index, item in folded if cut <= index < pending and item.kind in AGENT_KINDS)
    if old_work * 3 < old_size * 2:
        return cut
    later = next((index for index in legal if cut < index <= pending and sizes[index] - sizes[pending] <= budget), cut)
    last_result = next((index for index, item in reversed(folded)
                        if cut <= index < pending and item.kind is Kind.TOOL_RESULT), None)
    if last_result is not None and last_result < later:
        exchange = max((index for index in legal if cut <= index <= last_result), default=cut)
        if sizes[exchange] - sizes[pending] <= budget * 3 // 2:
            later = exchange
    if any(item.media for index, item in folded if cut <= index < later):
        return cut
    return later


def _fold(request: Request, count: TokenCount) -> tuple[list[tuple[int, Item]], Branch | None, tuple[str, ...]]:
    """Retain original indices so each deletion and summary respects the cut points."""
    items = list(request.current)
    keep = [True] * len(items)
    opened = last_exchange = None
    notes = ()
    n = 0
    while n < len(items):
        if items[n].kind not in RESPONSE:
            n += 1
            continue
        start = n
        while n < len(items) and items[n].kind in RESPONSE:
            n += 1
        first = n
        while n < len(items) and items[n].kind is Kind.TOOL_RESULT:
            n += 1
        end = n
        if end not in request.boundaries:
            continue
        response = items[start:first]
        results = items[first:end]
        tool_calls = [item for item in response if item.kind is Kind.TOOL_CALL]
        if not tool_calls:
            if opened and any(item.kind is Kind.ASSISTANT and item.text.strip() for item in response):
                _finish(items, keep, opened, start, last_exchange, "", count)
                opened = last_exchange = None
                notes = ()
            continue
        if not results:
            continue
        if not any("[branch]" in call.text or "[return]" in call.text for call in tool_calls):
            if opened:
                last_exchange = start, end
            continue

        if len(results) == 1 and (results[0].text.startswith(CLOSED + "\n") or results[0].text == NESTED):
            continue
        if len(results) == 1 and results[0].text == OPEN:
            command = echoed(response, SIGNAL)
            if command and command.startswith("[branch]"):
                opened = start, first, end
                last_exchange = None
            continue
        signal = signalled(response, results, SIGNAL, whole=True)
        if signal is None:
            if opened:
                last_exchange = start, end
            continue
        action, message, result, alone = signal
        if not alone or len(results) != 1:
            notes += ignored(items, None if result is None else first + result, end, action)
        elif action == "branch":
            if opened:
                items[first] = replace(items[first], text=NESTED)
            elif start in request.boundaries:
                items[first] = replace(items[first], text=OPEN)
                opened = start, first, end
                last_exchange = None
        elif opened:
            evidence = last_exchange if count(Item(Kind.USER, message)) < 80 else None
            observations = [item for item in items[opened[2]:start] if item.kind is Kind.TOOL_RESULT]
            brief = len(observations) <= 2 and sum(map(count, observations)) < 1500
            notes = (f"{RETURN_ACK} {SHORT_BRANCH}" if brief else RETURN_ACK,)
            _finish(items, keep, opened, end, evidence, message, count)
            opened = last_exchange = None

    return [(i, item) for i, item in enumerate(items) if keep[i]], opened, notes


def _finish(
    items: list[Item],
    keep: list[bool],
    opened: Branch,
    end: int,
    evidence: tuple[int, int] | None,
    message: str,
    count: TokenCount,
) -> None:
    _, result, start = opened
    if evidence and sum(map(count, items[evidence[0]:evidence[1]])) > 2200:
        evidence = None
    outcome = message or "The branch ended with the assistant reply below."
    items[result] = replace(items[result], text=f"{CLOSED}\n{outcome}")
    for i in range(start, end):
        if items[i].kind in AGENT_KINDS and (evidence is None or not evidence[0] <= i < evidence[1]):
            keep[i] = False


def _users(items: tuple[Item, ...], budget: int, count: TokenCount) -> tuple[Item, ...]:
    """Pin the opening request when it fits, plus a few complete recent user turns."""
    users = [item for item in items if item.kind is Kind.USER]
    if not users or budget <= 0:
        return ()
    first, *others = users
    pinned = ()
    size = count(first)
    if size <= budget:
        pinned = (first,)
        budget -= size
    recent = []
    for item in reversed(others):
        size = count(item)
        if size <= budget:
            recent.append(item)
            budget -= size
            if len(recent) == 6:
                break
    return (*pinned, *reversed(recent))


def _table_row(line: str) -> bool:
    if len(line) > 512:
        return False
    row = line.strip()
    if row.count("|") >= 2:
        return len(row.strip("|").split("|")) >= 2
    cells = ALIGNED_COLUMNS.split(row)
    return len(cells) >= 3 and sum(any(char.isdigit() for char in cell) for cell in cells) >= 2


def _tables(text: str) -> list[str]:
    """Find complete runs of table rows with a short adjacent caption when present."""
    lines = text.splitlines()
    tables = []
    start = 0
    while start < len(lines):
        if not _table_row(lines[start]):
            start += 1
            continue
        stop = start + 1
        while stop < len(lines) and _table_row(lines[stop]):
            stop += 1
        if stop - start >= 3:
            caption = start - 1
            if caption >= 0 and not lines[caption].strip():
                caption -= 1
            first = caption if caption >= 0 and 0 < len(lines[caption].strip()) <= 360 else start
            tables.append("\n".join(lines[first:stop]))
        start = stop
    return tables


def _source_appendix(prefix: tuple[Item, ...], retained: tuple[Item, ...], budget: int, count: TokenCount) -> str:
    """Carry exact source blocks through successive handoffs within a fixed allowance."""
    inherited = []
    fresh = []
    for item in prefix:
        if item.kind is Kind.SUMMARY:
            _, marker, sources = item.text.rpartition(SOURCE_HEADER)
            if marker:
                inherited.extend(sources.split(SOURCE_SEPARATOR))
        elif item.kind is Kind.USER and item not in retained:
            fresh.extend(_tables(item.text))

    kept = []
    remaining = budget - count(Item(Kind.USER, SOURCE_HEADER))
    for table in reversed(dict.fromkeys((*inherited, *fresh))):
        if not table or any(table in turn.text for turn in retained):
            continue
        size = count(Item(Kind.USER, table + SOURCE_SEPARATOR))
        if size <= remaining:
            kept.append(table)
            remaining -= size
    return SOURCE_HEADER + SOURCE_SEPARATOR.join(reversed(kept)) if kept else ""


def _carry_opening(folded: list[tuple[int, Item]], opened: Branch | None, cut: int,
                   budget: int, count: TokenCount) -> tuple[Item, ...]:
    """Replay an open branch's complete opening exchange after the handoff."""
    if opened is None or opened[2] > cut:
        return ()
    start, _, end = opened
    exchange = tuple(item for i, item in folded if start <= i < end)
    return exchange if sum(map(count, exchange)) <= budget else ()


def _recover(request: Request, folded: list[tuple[int, Item]], opened: Branch | None,
             fixed: int, count: TokenCount) -> tuple[Item, ...]:
    """Fit a legal suffix when the model cannot summarize the original prefix."""
    window = request.window or DEFAULT_WINDOW
    target = max(128, int(min(request.tokens, window) * 0.82) - fixed)
    items = tuple(item for _, item in folded)
    cap = max(128, target // 6)

    # First shrink individually oversized tool outputs. Keep screenshots and
    # other attachments on every result whose total size fits the allowance.
    reduced = tuple(_shorten(item, cap, count) if item.kind is Kind.TOOL_RESULT and count(item) > cap
                    else item for item in items)
    if sum(map(count, reduced)) <= target:
        return reduced

    legal = request.boundaries
    if opened:
        legal = frozenset(i for i in legal if not opened[0] < i < opened[2])
    cut = len(folded)
    remaining = target * 3 // 4
    for n in range(len(folded) - 1, -1, -1):
        remaining -= count(reduced[n])
        if remaining < 0:
            break
        if folded[n][0] in legal:
            cut = n
    tail = reduced[cut:]
    prefix = reduced[:cut]
    if not tail and reduced:
        # One oversized final item or exchange. Keep its final legal group
        # and divide its budget among the large items in that group.
        start = next((i for i in range(len(folded) - 1, -1, -1) if folded[i][0] in legal), 0)
        prefix = reduced[:start]
        group = reduced[start:]
        allowance = max(32, target * 3 // (4 * len(group)))
        tail = tuple(_shorten(item, allowance, count) if count(item) > allowance else item for item in group)

    remaining = max(0, target - sum(map(count, tail)))
    cut_index = folded[len(prefix)][0] if len(prefix) < len(folded) else len(request.current)
    opening = _carry_opening(folded, opened, cut_index, remaining // 4, count)
    remaining -= sum(map(count, opening))
    summaries = [item for item in prefix if item.kind is Kind.SUMMARY and count(item) <= remaining // 2]
    retained = tuple(summaries[-1:])
    users = _users(prefix, remaining - sum(map(count, retained)), count)
    return (*users, *opening, *retained, *tail)


def _shorten(item: Item, allowance: int, count: TokenCount) -> Item:
    base = replace(item, token_structure=None)
    media = []
    for part in item.media:
        probe = replace(base, text="", media=tuple((*media, part)))
        if count(probe) <= allowance * 3 // 4:
            media.append(part)
    base = replace(base, media=tuple(media))
    marker = "" if base.media == item.media else "\n[Context folding omitted oversized attachments.]"
    if count(replace(base, text=item.text + marker)) <= allowance:
        return replace(base, text=item.text + marker)
    overhead = count(replace(base, text=marker))
    limit = max(0, allowance - overhead - 12)
    shortened = replace(base, text=truncate_middle(item.text, limit) + marker)
    if count(shortened) <= allowance:
        return shortened

    # Without a strict counter, truncate_middle uses Relay's default byte
    # estimate. Fit the result with the selected model's item counter.
    low, high = 0, limit - 1
    best = replace(base, text=marker)
    while low <= high:
        middle = (low + high) // 2
        shortened = replace(base, text=truncate_middle(item.text, middle) + marker)
        if count(shortened) <= allowance:
            best = shortened
            low = middle + 1
        else:
            high = middle - 1
    return best


STRATEGY = ContextFolding

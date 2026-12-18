"""Editable conversation context with recoverable edits and overflow handling."""

from __future__ import annotations

import base64
import binascii
import hashlib
import logging
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Any

from relay import settings
from relay.core.ir import LABELS, Context, Item, Kind, Media, Request, note
from relay.core.media import kept, lines
from relay.core.tokens import approx_tokens, item_tokens, media_tokens, truncate_middle
from relay.strategies.base import Summarizer

log = logging.getLogger("relay")

GUIDANCE = """## Managing your context

Your editable context is at `{path}`. File edits take effect on the next model request.
Your system instructions and original task text are protected.

While there is room, focus on the task. The conversation already records recent work.
If an important update should survive a later cut, append a short progress note at a
natural breakpoint. Append a blank line, `[[CTX_TURN id=new-progress role=notes]]`
on its own line, then the note. Record only the new decision, verified fact, or next
step, with its path, identifier, or effective version when relevant. Say what it
supersedes if a fact changed. Appending keeps the existing prompt prefix reusable.

When space is needed, make one substantial edit. Consolidate older notes, completed
work and bulky output together. Keep the active request, exact requirements and
corrections, recent evidence, verified results, unresolved failures and next steps.
For a list, table, quotation or log that will be needed later, keep its source block
or copy the complete relevant span into a note. In the note, put
`[[CTX_COPY id=BLOCK-ID lines=4-9]]` on its own line to copy lines 4 through 9
of that block. Count from the first line below its header and include the last line
you need. Keep screenshots needed for later verification.

Use the numbered headers to locate blocks. Inspect headers or chosen spans to avoid
loading the whole mirror. Keep the first line and each retained block's header on its
own line. Rewrite a block body to condense it, or delete the whole block to drop it.
Keep an attachment marker to retain the attachment.

Relay archives replaced text and available attachments under `{archive}`. Search
there for exact wording or evidence before repeating work. Resume the task after the edit."""
NUDGES = {
    25: "There is room to continue the task.",
    50: "There is room to continue the task.",
    75: "Use the next breakpoint to consolidate older material. Aim for about 60% or less and keep active evidence.",
}
URGENT = 0.9
WITHHELD = "[context manager: archived tool result]"
META = "[[LIVE_CONTEXT version=1 revision={revision} document={document}]]"
META_LINE = re.compile(r"\[\[LIVE_CONTEXT version=1 revision=\d+ document=([a-f0-9]{16})\]\]")
COMMENT = "# Keep the first line and each retained block's header. Headers show approximate token sizes."
HEADER = "[[CTX_TURN document={document} index={index} role={role} id={id} tokens={tokens}]]"
HEADER_LINE = re.compile(r"^\[\[CTX_TURN ([^\]\n]*)\]\][ \t]*$", re.M)
HEADER_START = re.compile(r"^[ \t]*\[\[CTX_TURN\b", re.M)
COPY_LINE = re.compile(r"^[ \t]*\[\[CTX_COPY id=([\w-]+) lines=(\d+)-(\d+)\]\][ \t]*$", re.M)
COPY_START = re.compile(r"^[ \t]*\[\[CTX_COPY\b", re.M)
GLUED_HEADER = re.compile(r"(?<=[^\n\\])\[\[CTX_TURN ([^\]\n]*)\]\](?=[ \t]*(?:\n|$))")
ATTRIBUTE = re.compile(r"(document|index|role|id|tokens)=([\w-]+)")
LABEL = re.compile(r"\[context role=([A-Za-z][\w-]*)\]\n")
STRUCTURAL = re.compile(r"(\\*)(\[\[(?:CTX_TURN|CTX_COPY|LIVE_CONTEXT)\b)")
NO_TEXT = "[no text: encrypted or media content]"
ATTACHED = "# Keep an attachment marker to retain the attachment. Block id=task shows only task attachments."
TASK = "task"

RECOVERY_PROMPT = """Write a compact handoff for the agent continuing this conversation.
Preserve exact user constraints and corrections, decisions with reasons, verified results
and their source, affected files and symbols, commands and errors that should inform the
next attempt, unresolved work, and the next step. Distinguish observed results from
guesses. When facts changed, preserve the effective version or date and what it replaced.
Retain useful facts from earlier handoffs. The agent will also see the original task and
any recent messages after this prefix. Summarize progress without answering the task anew."""

MEDIA_EXTENSIONS = {
    "image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif", "image/webp": ".webp",
    "application/pdf": ".pdf", "text/plain": ".txt", "audio/wav": ".wav",
    "audio/mpeg": ".mp3",
}


@dataclass(frozen=True)
class ContextLanguageModel:
    budget: int | None = None
    reserve: int | None = None
    directory: str = "/tmp/.live_ctx"
    steering: str = ""
    nudges: bool = True
    guard: bool = True
    urgent: float | None = URGENT
    name: str = "clm"

    @classmethod
    def from_settings(cls) -> ContextLanguageModel:
        budget, steering = settings.value("clm_budget"), settings.value("clm_steering")
        reserve = settings.value("clm_reserve")
        return cls(
            budget=int(budget) if budget else None,
            reserve=int(reserve) if reserve else None,
            directory=settings.value("clm_dir") or settings.value("shared_dir") or "/tmp/.live_ctx",
            steering=Path(steering).read_text(encoding="utf-8").strip() if steering else "",
            nudges=settings.value("clm_nudges", "on").lower() not in ("0", "off", "false"),
            guard=settings.value("clm_guard", "on").lower() not in ("0", "off", "false"),
            urgent=_ratio(settings.value("clm_urgent", str(URGENT))),
        )

    def fingerprint(self) -> dict[str, Any]:
        return {**vars(self), "version": 9, "guidance": GUIDANCE, "recovery_prompt": RECOVERY_PROMPT}

    def plan(self, request: Request, summarizer: Summarizer) -> Context | None:
        if not request.tools:
            return None
        state = request.state or {}
        path = Path(self.directory) / state.get("file", f"{request.conversation or 'context'}.md")
        named = state.get("named", request.conversation)
        # A replay or concurrent branch can have an earlier state for the same mirror.
        # Leave the other branch's working file available when there is a known conflict.
        owner = _owner(path)
        if owner is not None and owner != state.get("digest"):
            path = _fresh(path)
            state = {key: value for key, value in state.items() if key not in ("digest", "guard_base")}
        revision = state.get("revision", 0)
        archive = Path(self.directory) / "archive" / state.get("archive", path.stem)
        budget = min(self.budget, request.window) if self.budget and request.window else self.budget or request.window
        limit = 0
        if budget:
            configured = self.reserve if self.reserve is not None else 2048
            reserve = max(configured, budget // 16)
            limit = max(1, budget - min(reserve, budget // 4))
        task = next((n + 1 for n, item in enumerate(request.current) if item.kind is Kind.USER), 0)
        items = request.current
        tokens = request.tokens
        anchor = min(state.get("anchor", task), len(items))
        guard_base = state.get("guard_base")
        notes = []
        read_digest = None
        if "digest" in state:
            try:
                edited = _read(path)
            except (OSError, UnicodeError) as error:
                log.warning("clm: cannot read %s: %s", path, error)
                notes.append(f"[context file: could not read {path}. A fresh mirror is available below.]")
                path = _fresh(path)
            else:
                read_digest = _digest(edited) if edited is not None else None
                if read_digest is not None and read_digest != state["digest"]:
                    result, receipt = _apply(edited, request, task, state, limit)
                    if result is not None:
                        items, tokens, anchor = result.items, result.tokens, result.anchor
                        if items != request.current:
                            guard_base = None
                        if result.discarded and not _archive_edit(archive, revision + 1, result.discarded):
                            receipt += " Some previous content could not be archived."
                    else:
                        draft = archive / "rejected" / f"{revision:04}-{read_digest[:12]}.md"
                        try:
                            _write(draft, edited)
                            receipt += f" [Your draft is saved at {draft}. Apply your changes to the refreshed mirror.]"
                        except OSError:
                            log.warning("clm: could not save rejected edit at %s", draft, exc_info=True)
                    notes.append(receipt)

        edited_enough = tokens <= limit * 0.85 and request.tokens - tokens >= limit * 0.08
        if request.force and not (limit and edited_enough):
            # The summary API reads request.current by index. If an edit was applied, keep
            # its notes and user choices by summarizing the edited representation instead.
            recovered = _recover(request, items, tokens, task, limit, summarizer, archive, revision + 1)
            if recovered is not None:
                items, tokens, anchor = recovered
                guard_base = None
                notes.append(f"[context: recovered from overflow. Earlier context is available under {archive}.]")
        if self.guard and limit and tokens > limit:
            before_guard, tokens_before_guard = items, tokens
            items, tokens, notice = _guard(items, tokens, limit, anchor, archive)
            if tokens > limit and not request.force:
                recovered = _recover(request, before_guard, tokens_before_guard, task, limit,
                                     summarizer, archive, revision + 1)
                if recovered is not None and recovered[1] < tokens:
                    items, tokens, anchor = recovered
                    guard_base, notice = None, None
                    notes.append(f"[context: made room before overflow. Earlier context is available under {archive}.]")
            if notice:
                if before_guard == request.current and "digest" in state:
                    old_end = task + len(state["ids"])
                    if _ids(before_guard[task:old_end]) == state["ids"]:
                        guard_base = {"document": _document(named, revision), "end": old_end}
                    else:
                        guard_base = None
                notes.append(notice)

        changed = items != request.current
        revision += int(changed)
        ids = _ids(items[task:])
        mirror = _render(items[task:], ids, _document(named, revision), revision, items[task - 1] if task else None)
        mirror_digest = _digest(mirror)
        available = True
        try:
            if mirror_digest != read_digest:
                _write(path, mirror)
        except OSError:
            path = _fresh(path)
            try:
                _write(path, mirror)
            except OSError:
                available = False
                log.warning("clm: cannot write the context mirror at %s", path, exc_info=True)
                notes.append("[context file: mirror unavailable on this request.]")
        if available:
            _own(path, mirror_digest)
            guidance = GUIDANCE.format(path=path, archive=archive)
            if self.steering:
                guidance += f"\n\n## Context-management policy\n\n{self.steering}"
            items = (Item(Kind.SYSTEM, guidance), *items)

        nudged = state.get("nudged", [])
        if limit:
            if available and self.nudges:
                nudged, nudge = self._nudge(tokens, limit, nudged, path)
                if nudge:
                    notes.append(nudge)
            notes.append(f"[context: ~{tokens:,}/{limit:,} tokens{' (over the working limit)' if tokens > limit else ''}]")
        else:
            notes.append(f"[context: ~{tokens:,} tokens]")

        return Context(items, {
            "revision": revision, "ids": ids, "file": path.name, "named": named,
            "anchor": anchor, "archive": archive.name, "nudged": nudged,
            **({"digest": mirror_digest} if available else {}),
            **({"guard_base": guard_base} if available and guard_base else {}),
        }, tuple(notes))

    def _nudge(self, tokens: int, limit: int, nudged: list[int], path: Path) -> tuple[list[int], str | None]:
        # A small edit near a threshold should not cause the same prompt to fire again.
        nudged = [level for level in nudged if tokens * 100 >= (level - 12) * limit]
        crossed = [level for level in NUDGES if tokens * 100 >= level * limit]
        levels = sorted(set(nudged).union(crossed))
        if self.urgent is not None and tokens >= self.urgent * limit:
            return levels, (f"[context budget urgent: edit {path} now to make room, then continue "
                            "the task. Keep the active request and its evidence.]")
        new = [level for level in crossed if level not in nudged]
        return levels, f"[context budget {new[-1]}%: {NUDGES[new[-1]]}]" if new else None


@dataclass(frozen=True)
class Edit:
    items: tuple[Item, ...]
    tokens: int
    anchor: int
    discarded: tuple[Item, ...]

def _apply(edited: str, request: Request, task: int, state: dict[str, Any],
           limit: int) -> tuple[Edit | None, str]:
    """Replace the mirrored span, leaving the protected task and newly appended items."""
    current, before = request.current, request.tokens
    end = task + len(state["ids"])
    if _ids(current[task:end]) != state["ids"] or end not in request.boundaries:
        return None, "[context file: edit not applied because the conversation changed since it was mirrored.]"
    document = _document(state["named"], state["revision"])
    meta = META.format(revision=state["revision"], document=document)
    edited = edited.replace("\r\n", "\n")
    first, _, rest = edited.lstrip().partition("\n")
    earlier_mirror = False
    if first.startswith("[[LIVE_CONTEXT"):
        match = META_LINE.fullmatch(first.rstrip())
        if match is None or match[1] != document:
            base = state.get("guard_base", {})
            if match is None or match[1] != base.get("document"):
                return None, f"[context file: edit not applied. Keep the first line unchanged: {meta}]"
            old_end = base["end"]
            if not (task <= old_end <= end and old_end in request.boundaries):
                return None, "[context file: edit not applied because the earlier mirror ends inside a tool exchange.]"
            earlier_mirror, document, end = True, match[1], old_end
        edited = rest

    by_id = dict(zip(state["ids"], current[task:end]))

    edited, repairs = _repair_headers(edited, document, by_id)
    try:
        edited, copied = _copy_spans(edited, by_id)
    except ValueError as error:
        return None, f"[context file: edit not applied. {error}]"
    blocks = []
    for header in HEADER_LINE.finditer(edited):
        attributes = dict(ATTRIBUTE.findall(header[1]))
        id_ = attributes.get("id", "")
        wrong_document = attributes.get("document", document) != document
        authored = _new_note(attributes)
        if not id_ or (wrong_document and not authored):
            return None, f"[context file: edit not applied. Invalid block header: {header[0][:160]}]"
        if earlier_mirror and (not authored or id_ in by_id or id_ == TASK):
            return None, "[context file: edit not applied. Use the refreshed mirror to edit existing blocks.]"
        blocks.append((header, attributes))
    if sum(1 for _ in HEADER_START.finditer(edited)) != len(blocks):
        return None, "[context file: edit not applied. Fix the damaged block header.]"

    protected = current[:task]
    preamble = edited[:blocks[0][0].start()] if blocks else edited
    preamble = _unescape("\n".join(line for line in preamble.splitlines() if line not in (COMMENT, ATTACHED))).strip()
    head = [note("notes", preamble)] if preamble else []
    if not (blocks or head):
        return None, "[context file: edit not applied because the file is empty.]"

    seen: set[str] = set()
    unchanged: set[str] = set()
    discarded_task = ()
    task_media = ""
    for n, (header, attributes) in enumerate(blocks):
        id_ = attributes["id"]
        if id_ in seen or not (id_ in by_id or id_ == TASK or _new_note(attributes)):
            problem = "repeated" if id_ in seen else "unknown"
            return None, f"[context file: edit not applied. Block id {id_} is {problem}.]"
        seen.add(id_)
        stop = blocks[n + 1][0].start() if n + 1 < len(blocks) else len(edited)
        body = _unescape(edited[header.end():stop]).strip()
        if id_ == TASK:
            task_media = body
            continue
        if not body:
            continue
        item = by_id.get(id_)
        if item is None:
            head.append(note(attributes.get("role") or "notes", body))
            continue
        old_role, old_body = _shown(item)
        role = attributes.get("role") or old_role
        if role == old_role and body == old_body.replace("\r\n", "\n"):
            head.append(item)
            unchanged.add(id_)
        elif role == old_role and item.kind not in (Kind.TOOL_CALL, Kind.REASONING):
            if item.kind is Kind.USER and item.ref is None and LABEL.match(item.text):
                head.append(note(role, body))
            else:
                replacement = kept(item, body) if item.media else replace(item, text=body)
                if item.media and replacement.text == ("" if not item.text.strip() else item.text.strip()):
                    replacement = replace(replacement, text=item.text)
                head.append(replacement)
        else:
            head.append(note(role, body))

    if blocks and not earlier_mirror and task and protected[-1].media:
        original = protected[-1]
        updated = replace(original, media=kept(original, task_media).media)
        if updated != original:
            protected = (*protected[:-1], updated)
            discarded_task = (replace(original, text="Original task attachments", media=tuple(
                media for media in original.media if media not in updated.media)),)
    tail = current[end:]
    new = _sendable(request, (*protected, *head, *tail))
    after = before - _size(current) + _size(new)
    if limit and after > max(before, limit):
        return None, f"[context file: edit rejected. It grew the context from ~{before:,} to ~{after:,} tokens above the limit.]"
    discarded = (*discarded_task, *(item for id_, item in by_id.items()
                                    if id_ not in unchanged and (item.text.strip() or item.media)))
    receipt = f"[context file: edit applied. Context ~{before:,} → ~{after:,} tokens."
    if repairs:
        receipt += f" Restored {repairs} block header{'s' if repairs != 1 else ''} to their own lines."
    if earlier_mirror:
        receipt += " Applied the handoff while keeping the newer conversation."
    if copied:
        receipt += f" Copied {copied} source span{'s' if copied != 1 else ''}."
    if limit and after > limit:
        receipt += " More space is still needed."
    append_only = len(new) > len(current) and new[:end] == current[:end] and new[len(new) - len(tail):] == tail
    if append_only:
        # A progress update leaves the same older material eligible for overflow archival.
        anchor = state.get("anchor", task)
        receipt += " Added a note after the unchanged mirror."
    else:
        anchor = max(task, len(new) - len(tail))
    return Edit(new, after, anchor, discarded), receipt + "]"


def _new_note(attributes: dict[str, str]) -> bool:
    id_ = attributes.get("id", "")
    if id_.startswith("new-"):
        return True
    # A descriptive name is unambiguous when the header declares a note with no source fields.
    return bool(id_ and attributes.get("role") == "notes" and attributes.keys() <= {"id", "role"}
                and not re.fullmatch(r"\d+-[a-f0-9]{16}", id_))


def _copy_spans(edited: str, by_id: dict[str, Item]) -> tuple[str, int]:
    """Expand line ranges against the bound source text before parsing edited blocks."""
    expected = sum(1 for _ in COPY_START.finditer(edited))
    if not expected:
        return edited, 0

    def copy(match: re.Match[str]) -> str:
        id_, start, stop = match.groups()
        source = by_id.get(id_)
        if source is None or not source.text.strip():
            raise ValueError(f"Block {id_} has no available source text to copy.")
        _, body = _shown(replace(source, media=()))
        source_lines = body.replace("\r\n", "\n").split("\n")
        first, last = int(start), int(stop)
        if not 1 <= first <= last <= len(source_lines):
            raise ValueError(f"The copy of block {id_} must use lines 1 through {len(source_lines)}.")
        return _escape("\n".join(source_lines[first - 1:last]))

    expanded, copied = COPY_LINE.subn(copy, edited)
    if copied != expected:
        raise ValueError("Use a CTX_COPY line with a source block ID and an inclusive line range.")
    return expanded, copied


def _repair_headers(text: str, document: str, by_id: dict[str, Item]) -> tuple[str, int]:
    """A copied header can accidentally be joined to the last replacement line."""
    repairs = 0

    def repair(match: re.Match[str]) -> str:
        nonlocal repairs
        attributes = dict(ATTRIBUTE.findall(match[1]))
        id_ = attributes.get("id")
        if attributes.get("document") == document and (id_ in by_id or id_ == TASK):
            repairs += 1
            return "\n" + match[0]
        return match[0]

    return GLUED_HEADER.sub(repair, text), repairs


def _sendable(request: Request, items: tuple[Item, ...]) -> tuple[Item, ...]:
    # The codec may reattach harness text while validating tool exchanges. Keep the same
    # user view in our mirror that Request.current uses on the following request.
    user_view = {item.ref: item for item in items if item.kind is Kind.USER and item.ref is not None}
    return tuple(user_view.get(item.ref, item) if item.kind is Kind.USER else item for item in request.sendable(items))


def _archive_edit(archive: Path, revision: int, items: tuple[Item, ...]) -> bool:
    blocks = []
    complete = True
    for item in items:
        role, _ = _shown(item)
        attachments = []
        for media in item.media:
            try:
                if path := _save_media(archive, media):
                    attachments.append(f"{media.type}: {path}")
                elif media.url:
                    attachments.append(f"{media.type} reference: {media.url}")
                else:
                    attachments.append(f"{media.type} attachment unavailable as a file")
                    complete = False
            except (OSError, ValueError):
                complete = False
        reference = f" (source item {item.ref})" if item.ref is not None else ""
        blocks.append("\n".join((f"## {role}{reference}", "", item.text, *attachments)))
    if blocks:
        text = "\n\n".join(blocks) + "\n"
        try:
            _write(archive / f"{revision:04}-{_digest(text)[:12]}.md", text)
        except OSError:
            log.warning("clm: cannot write archived context to %s", archive, exc_info=True)
            return False
    return complete


def _save_media(archive: Path, media: Media) -> Path | None:
    if not media.data:
        return None
    extension = MEDIA_EXTENSIONS.get(media.mime, ".bin")
    path = archive / "attachments" / f"{_digest(media.data)[:24]}{extension}"
    if not path.is_file():
        try:
            data = base64.b64decode(media.data, validate=True)
        except binascii.Error:
            return None
        _write(path, data)
    return path


def _guard(items: tuple[Item, ...], tokens: int, limit: int, anchor: int,
           archive: Path) -> tuple[tuple[Item, ...], int, str | None]:
    """Archive older bulky outputs in one batch, leaving recent tool exchanges when possible."""
    edited, count = list(items), 0
    recent = max(0, len(items) - 12)
    start = min(anchor, recent)
    floor = min(1024, max(128, limit // 100))
    for indices, target, minimum in (
        (range(start, recent), int(limit * 0.81), floor),
        (range(start), limit, floor),
        (range(recent), limit, 64),
        (range(recent, len(items)), limit, 64),
    ):
        for index in indices:
            if tokens <= target:
                break
            item = edited[index]
            if item.kind is not Kind.TOOL_RESULT or item.text.startswith(WITHHELD):
                continue
            size = item_tokens(item)
            if size < minimum + 64:
                continue
            replacement = _spill(item, archive, size, minimum)
            if replacement is not None:
                tokens -= size - item_tokens(replacement)
                edited[index] = replacement
                count += 1
    if not count:
        return items, tokens, None
    notice = (f"[context: archived {count} tool result{'s' if count != 1 else ''} to make room. "
              "Read just the needed portion from the paths in the results.]")
    return tuple(edited), tokens, notice


def _spill(item: Item, archive: Path, size: int, minimum: int) -> Item | None:
    full_text = archive / "outputs" / f"{_digest(item.text)[:24]}.txt" if item.text.strip() else None
    assets, retained = [], []
    for media in item.media:
        try:
            path = _save_media(archive, media)
        except OSError:
            path = None
        if path is None:
            retained.append(media)
        else:
            assets.append(path)
    preview = truncate_middle(item.text.strip(), 220)
    text = [f"{WITHHELD} (~{size:,} tokens)."]
    if full_text:
        text.append(f"Full text: {full_text}")
    if assets:
        text.append("Attachments: " + ", ".join(str(path) for path in assets))
    if preview:
        text.append(f"Excerpt:\n{preview}")
    replacement = replace(item, text="\n".join(text), media=tuple(retained))
    if size - item_tokens(replacement) < minimum:
        return None
    if full_text and not full_text.is_file():
        try:
            _write(full_text, item.text)
        except OSError:
            log.warning("clm: cannot write archived tool result to %s", full_text, exc_info=True)
            return None
    return replacement


def _recover(request: Request, items: tuple[Item, ...], tokens: int, task: int, limit: int,
             summarizer: Summarizer, archive: Path, revision: int) -> tuple[tuple[Item, ...], int, int] | None:
    """Summarize a legal prefix on an overflow retry, retaining the task and recent work."""
    candidates = request.boundaries if items is request.current else frozenset(
        index for index in range(len(items) + 1)
        if index == len(items) or (items[index].kind is Kind.USER and items[index].ref is not None)
    )
    if not candidates:
        return None
    allowance = max(512, (limit or tokens) * 17 // 100)
    pending_user = next((n for n in range(len(items) - 1, task - 1, -1)
                         if items[n].kind is Kind.USER and items[n].ref is not None), None)
    recent_cost = 0
    cut = len(items)
    for index in range(len(items) - 1, task - 1, -1):
        recent_cost += item_tokens(items[index])
        if recent_cost > allowance:
            break
        if index in candidates:
            cut = index
    if cut == len(items):
        # A large latest tool exchange can still fit comfortably after an earlier legal cut.
        last_group = max((index for index in candidates if task < index < cut), default=cut)
        if _size(items[last_group:]) <= max(allowance, (limit or tokens) * 38 // 100):
            cut = last_group
    if (cut == len(items) and pending_user is not None and pending_user in candidates
            and _size(items[pending_user:]) <= allowance * 2):
        cut = pending_user
    if cut not in candidates:
        cut = max(candidates)
    if cut <= task or not items[task:cut]:
        return None

    earlier = items[task:cut]
    keep_user = items[pending_user] if pending_user is not None and pending_user < cut else None
    archived = _archive_edit(archive, revision, earlier)
    try:
        if items is request.current:
            handoff = summarizer.summarize(cut, RECOVERY_PROMPT).strip()
        else:
            # A pending edit can have changed the prefix or supplied a new handoff note.
            # Summarize that edited content rather than silently undoing the edit.
            source = _recovery_source(earlier, min(limit or 32768, 48000) // 2)
            handoff = summarizer.complete((Item(Kind.SYSTEM, RECOVERY_PROMPT), Item(Kind.USER, source))).strip()
    except Exception:
        log.warning("clm: overflow summary failed", exc_info=True)
        handoff = ""
    if not handoff:
        if not archived:
            return None
        handoff = _recovery_source(earlier, min(6000, allowance // 2))
    handoff = truncate_middle(handoff, min(6000, allowance))
    heading = f"Earlier conversation handoff\n\n{handoff}"
    if archived:
        heading += f"\n\nEarlier evidence and exact wording are in {archive}."
    new = _sendable(request, (*items[:task], Item(Kind.SUMMARY, heading),
                             *((keep_user,) if keep_user is not None else ()), *items[cut:]))
    remaining = tokens - _size(items) + _size(new)
    if remaining >= tokens:
        return None
    return new, remaining, task + 1


def _recovery_source(items: tuple[Item, ...], limit: int) -> str:
    """Keep the recent high-value text when only a bounded text transcript is available."""
    selected = []
    for item in reversed(items):
        if not item.text.strip() or item.kind in (Kind.REASONING, Kind.OTHER):
            continue
        role, _ = _shown(item)
        cap = 180 if item.kind is Kind.TOOL_RESULT else 1200
        entry = f"{role}: {truncate_middle(item.text, min(cap, limit))}"
        limit -= approx_tokens(entry) + 2
        if limit <= 0:
            break
        selected.append(entry)
    return "\n\n".join(reversed(selected))


def _render(items: tuple[Item, ...], ids: list[str], document: str, revision: int, task: Item | None) -> str:
    blocks = [META.format(revision=revision, document=document), COMMENT]
    if any(item.media for item in items) or (task is not None and task.media):
        blocks.append(ATTACHED)
    if task is not None and task.media:
        size = sum(map(media_tokens, task.media))
        header = HEADER.format(document=document, index=0, role="user", id=TASK, tokens=size)
        blocks.append(f"{header}\n{lines(task)}")
    for n, (item, id_) in enumerate(zip(items, ids), start=1):
        role, body = _shown(item)
        # These sizes help locate expensive blocks. Budget decisions use Relay's counter.
        size = item_tokens(item) if item.opaque else (len(item.text.encode()) + 3) // 4 + sum(map(media_tokens, item.media))
        header = HEADER.format(document=document, index=n, role=role, id=id_, tokens=size)
        blocks.append(f"{header}\n{_escape(body)}")
    return "\n\n".join(blocks) + "\n"


def _shown(item: Item) -> tuple[str, str]:
    role, body = LABELS.get(item.kind, item.kind.value), item.text
    if item.ref is None and item.kind is Kind.USER and (label := LABEL.match(body)):
        role, body = label.group(1), body[label.end():]
    content = "\n".join(filter(None, (body.strip(), lines(item))))
    return role, content or NO_TEXT


def _ids(items: tuple[Item, ...]) -> list[str]:
    """Bind each mirror block to a position and its item's content."""
    ids = []
    for n, item in enumerate(items, start=1):
        media = ",".join(map(_media_digest, item.media))
        identity = f"{item.kind.value}:{item.ref}:{item.opaque_key}:{media}:{item.text}"
        ids.append(f"{n}-{_digest(identity)[:16]}")
    return ids


@lru_cache(maxsize=64)
def _media_digest(media: Media) -> str:
    return _digest(repr(media))


def _document(conversation: str, revision: int) -> str:
    return _digest(f"{conversation}:{revision}")[:16]


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _size(items: tuple[Item, ...]) -> int:
    return sum(map(item_tokens, items))


def _escape(body: str) -> str:
    return STRUCTURAL.sub(lambda match: f"\\{match[1]}{match[2]}", body)


def _unescape(body: str) -> str:
    return STRUCTURAL.sub(lambda match: f"{match[1][1:]}{match[2]}", body)


_OWNERS: OrderedDict[str, str] = OrderedDict()
_LOCK = Lock()


def _owner(path: Path) -> str | None:
    with _LOCK:
        return _OWNERS.get(str(path))


def _own(path: Path, digest: str) -> None:
    with _LOCK:
        _OWNERS[str(path)] = digest
        _OWNERS.move_to_end(str(path))
        if len(_OWNERS) > 4096:
            _OWNERS.popitem(last=False)


def _write(path: Path, content: str | bytes) -> None:
    """Publish a complete file atomically, inheriting access from the shared directory."""
    parent = next(p for p in (path.parent, *path.parent.parents) if p.is_dir())
    shared = bool(parent.stat().st_mode & 0o002)
    path.parent.mkdir(mode=0o777 if shared else 0o700, parents=True, exist_ok=True)
    data = content.encode("utf-8") if isinstance(content, str) else content
    with NamedTemporaryFile(dir=path.parent, prefix=".clm-", delete=False) as temporary:
        source = Path(temporary.name)
        try:
            temporary.write(data)
            temporary.close()
            source.chmod(0o666 if shared else 0o600)
            source.replace(path)
        finally:
            source.unlink(missing_ok=True)


def _read(path: Path) -> str | None:
    try:
        with path.open(encoding="utf-8", newline="") as file:
            return file.read()
    except FileNotFoundError:
        return None


def _fresh(path: Path) -> Path:
    return path.with_name(f"{path.stem.split('~')[0]}~{_digest(f'{path}{time.time_ns()}')[:8]}.md")


def _ratio(value: str) -> float | None:
    return None if value.strip().lower() in ("none", "off", "0", "false", "") else float(value)


STRATEGY = ContextLanguageModel

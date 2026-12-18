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

Edit your live context at `{path}` with an ordinary file-editing tool. Relay applies the
edit on the next model request. Your system instructions and the original task text
are protected. Finish the user's work after an edit.

Work on the task while there is room. Reserve substantial context edits for the 75%
budget notice or before an unusually large tool read. Keep the active work and recent
tool evidence. Condense older completed work and bulky outputs. Keep exact user requirements,
corrections, and feedback when the wording matters. In a running note, record the current
decisions and their reasons, verified results with paths or identifiers, unresolved
failures and what was tried, and the next step. Keep effective dates or versions when
definitions change. Keep the exact lines or screenshots still needed to verify a result.

Use the numbered headers to locate blocks programmatically. Inspect headers or chosen
spans to avoid pulling the whole file back into context. Keep the first line and the
header of each retained block. Replace a block's body to condense it, delete the whole
block to drop it, or add a note under a header like `[[CTX_TURN role=notes id=new-NAME]]`.
Keep each header on its own line. Removal of an attachment marker removes that attachment.

For a quick bulk edit, add `[[CTX_PRUNE before=auto]]` on a line below the first line,
before the blocks. This removes older tool calls, results, and reasoning and keeps user
messages, assistant replies, and notes. It leaves a recent working tail. Use
`before=NUMBER` to choose the first block to retain, and add a short progress note when
the work being removed includes decisions or evidence the next steps depend on.
If tool history is already compact, combine older settled discussion into a running
note. Keep exact outstanding requirements and previously reported results.

Relay keeps pre-edit text and available attachments under `{archive}`. Search there for
exact earlier wording or evidence before repeating work. The progress note should still
contain facts you expect to need repeatedly."""
NUDGES = {
    25: "No edit needed. Keep working on the task.",
    50: "Keep working. Save a context edit for when you need space.",
    75: "Make room soon. Keep current evidence and exact constraints. Combine settled spans into one useful note.",
}
URGENT = 0.9
EDIT_TARGET = 0.62
WITHHELD = "[context manager: archived tool result]"
META = "[[LIVE_CONTEXT version=1 revision={revision} document={document}]]"
META_LINE = re.compile(r"\[{2,3}LIVE_CONTEXT version=1 revision=\d+ document=([a-f0-9]+)\]\]")
COMMENT = "# Keep the first line and each retained block's header. Headers show approximate token sizes."
HEADER = "[[CTX_TURN document={document} index={index} role={role} id={id} tokens={tokens}]]"
HEADER_LINE = re.compile(r"^\[\[CTX_TURN ([^\]\n]*)\]\][ \t]*$", re.M)
GLUED_HEADER = re.compile(r"(?<=[^\n\\])\[\[CTX_TURN ([^\]\n]*)\]\](?=[ \t]*(?:\n|$))")
ATTRIBUTE = re.compile(r"(document|index|role|id|tokens)=([\w-]+)")
LABEL = re.compile(r"\[context role=([A-Za-z][\w-]*)\]\n")
PRUNE_LINE = re.compile(r"\[\[CTX_PRUNE before=(auto|[0-9]+)\]\]")
TOOL_HISTORY = frozenset((Kind.TOOL_CALL, Kind.TOOL_RESULT, Kind.REASONING))
STRUCTURAL = re.compile(r"(\\*)(\[\[(?:CTX_TURN|CTX_PRUNE|LIVE_CONTEXT) )")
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
    reserve: int = 2048
    directory: str = "/tmp/.live_ctx"
    steering: str = ""
    nudges: bool = True
    guard: bool = True
    urgent: float | None = URGENT
    name: str = "clm"

    @classmethod
    def from_settings(cls) -> ContextLanguageModel:
        budget, steering = settings.value("clm_budget"), settings.value("clm_steering")
        return cls(
            budget=int(budget) if budget else None,
            reserve=int(settings.value("clm_reserve", "2048")),
            directory=settings.value("clm_dir") or settings.value("shared_dir") or "/tmp/.live_ctx",
            steering=Path(steering).read_text(encoding="utf-8").strip() if steering else "",
            nudges=settings.value("clm_nudges", "on").lower() not in ("0", "off", "false"),
            guard=settings.value("clm_guard", "on").lower() not in ("0", "off", "false"),
            urgent=_ratio(settings.value("clm_urgent", str(URGENT))),
        )

    def fingerprint(self) -> dict[str, Any]:
        return {**vars(self), "version": 7, "guidance": GUIDANCE, "recovery_prompt": RECOVERY_PROMPT}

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
            state = {key: value for key, value in state.items() if key != "digest"}
        revision = state.get("revision", 0)
        archive = Path(self.directory) / "archive" / state.get("archive", path.stem)
        budget = min(self.budget, request.window) if self.budget and request.window else self.budget or request.window
        # Leave room for accounting differences and for the next tool result to arrive.
        reserve = max(self.reserve, budget // 16) if budget else 0
        limit = max(1, budget - min(reserve, budget // 4)) if budget else 0
        task = next((n + 1 for n, item in enumerate(request.current) if item.kind is Kind.USER), 0)
        items = request.current
        tokens = request.tokens
        anchor = min(state.get("anchor", task), len(items))
        notes = []
        read_digest = None
        if "digest" in state:
            try:
                edited = _read(path)
            except (OSError, UnicodeError) as error:
                log.warning("clm: cannot read %s: %s", path, error)
                notes.append(f"[context file: could not read {path}.]")
                path = _fresh(path)
            else:
                read_digest = _digest(edited) if edited is not None else None
                if read_digest is not None and read_digest != state["digest"]:
                    result, receipt = _apply(edited, request, task, state, limit)
                    if result is not None:
                        items, tokens, anchor = result.items, result.tokens, result.anchor
                        if result.discarded and not _archive_edit(archive, revision + 1, result.discarded):
                            receipt += " Some previous content could not be archived."
                    else:
                        draft = archive / "rejected" / f"{revision:04}-{read_digest[:12]}.md"
                        try:
                            _write(draft, edited)
                            receipt += f" Your draft is saved at {draft}. Apply your changes to the refreshed mirror."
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
                notes.append("[context: recovered from overflow. Recent work and a handoff remain in context.]")
        if self.guard and limit and tokens > limit:
            items, tokens, notice = _guard(items, tokens, limit, anchor, archive)
            if notice:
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
        }, tuple(notes))

    def _nudge(self, tokens: int, limit: int, nudged: list[int], path: Path) -> tuple[list[int], str | None]:
        # A small edit near a threshold should not cause the same prompt to fire again.
        nudged = [level for level in nudged if tokens * 100 >= (level - 12) * limit]
        crossed = [level for level in NUDGES if tokens * 100 >= level * limit]
        levels = sorted(set(nudged).union(crossed))
        if self.urgent is not None and tokens >= self.urgent * limit:
            return levels, (f"[context budget urgent: make one substantial edit to {path}. Aim for about "
                            f"{int(limit * EDIT_TARGET):,} tokens. Keep the active request and its evidence, "
                            "then continue the task.]")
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
    snapshot = current[task:end]
    if _ids(snapshot) != state["ids"] or end not in request.boundaries:
        return None, "[context file: edit not applied because the conversation changed since it was mirrored.]"
    document = _document(state["named"], state["revision"])
    meta = META.format(revision=state["revision"], document=document)
    edited = edited.replace("\r\n", "\n")
    first, _, rest = edited.lstrip().partition("\n")
    if first.startswith("[[") and first.lstrip("[").startswith("LIVE_CONTEXT "):
        header = META_LINE.fullmatch(first.rstrip())
        if header is None or header[1] != document:
            return None, f"[context file: edit not applied. Keep the first line unchanged: {meta}]"
        edited = rest

    by_id = dict(zip(state["ids"], snapshot))

    edited, repairs = _repair_headers(edited, document, by_id)
    blocks = []
    for header in HEADER_LINE.finditer(edited):
        attributes = dict(ATTRIBUTE.findall(header[1]))
        id_ = attributes.get("id", "")
        wrong_document = attributes.get("document", document) != document
        if not id_ or (wrong_document and not id_.startswith("new-")):
            return None, f"[context file: edit not applied. Invalid block header: {header[0][:160]}]"
        blocks.append((header, attributes))

    protected = current[:task]
    preamble = edited[:blocks[0][0].start()] if blocks else edited
    preamble_lines = []
    prune = None
    for line in preamble.splitlines():
        if line in (COMMENT, ATTACHED):
            continue
        if directive := PRUNE_LINE.fullmatch(line.strip()):
            if prune is not None:
                return None, "[context file: edit not applied. Use one CTX_PRUNE directive.]"
            prune = directive[1]
        else:
            preamble_lines.append(line)
    if any(line.startswith("[[CTX_TURN ") for line in preamble_lines):
        return None, "[context file: edit not applied. Fix the damaged block header.]"
    # A prose handoff already replaces the whole mirrored span. A lingering bulk
    # directive has no blocks to trim, and should not make that handoff fail.
    if not blocks:
        prune = None
    prune_ids = _prune_ids(prune, request, snapshot, state["ids"], task, limit) if prune is not None else set()
    pruned = 0
    preamble = _unescape("\n".join(preamble_lines)).strip()
    head = [note("notes", preamble)] if preamble else []
    if not (blocks or head):
        return None, "[context file: edit not applied because the file is empty.]"

    seen: set[str] = set()
    unchanged: set[str] = set()
    discarded_task = ()
    task_media = ""
    for n, (header, attributes) in enumerate(blocks):
        id_ = attributes["id"]
        if id_ in seen or not (id_ in by_id or id_ == TASK or id_.startswith("new-")):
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
        if (role, body) == (old_role, old_body):
            if id_ in prune_ids and item.kind in TOOL_HISTORY:
                pruned += 1
                continue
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

    if blocks and task and protected[-1].media:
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
    if prune is not None:
        receipt += f" Bulk edit removed {pruned} older tool or reasoning blocks."
        if limit and after <= limit * 0.75:
            receipt += " There is room to continue the task."
        elif limit and after > limit * 0.8 and before - after < limit * 0.12:
            receipt += (" To free more space, consolidate older settled discussion in one note with the exact "
                        f"rules and results you still need. Aim for about {int(limit * EDIT_TARGET):,} tokens.")
    if limit and after > limit:
        receipt += " More space is still needed."
    anchor = max(task, len(new) - len(tail))
    return Edit(new, after, anchor, discarded), receipt + "]"


def _prune_ids(prune: str, request: Request, snapshot: tuple[Item, ...], ids: list[str],
               task: int, limit: int) -> set[str]:
    """Use a legal cut of the mirrored span so bulk edits never split tool groups."""
    if prune == "auto":
        cut = max(0, len(snapshot) - 16)
        remaining = max(8000, int((limit or 100000) * 0.16))
        for index in range(len(snapshot) - 1, -1, -1):
            cut = min(cut, index)
            remaining -= item_tokens(snapshot[index])
            if remaining <= 0:
                break
    else:
        cut = max(0, min(len(snapshot), int(prune[:12]) - 1))
    boundary = max((n - task for n in request.boundaries if task <= n <= task + cut), default=0)
    return set(ids[:boundary])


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
        last_group = max((n for n in candidates if task < n < cut), default=cut)
        # A long reasoning sequence can make one legal exchange larger than the
        # usual tail. Keep its live result when that exchange still leaves room.
        if _size(items[last_group:]) <= max(allowance, int((limit or tokens) * 0.38)):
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
    content = "\n".join(filter(None, (body.replace("\r\n", "\n").strip(), lines(item))))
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

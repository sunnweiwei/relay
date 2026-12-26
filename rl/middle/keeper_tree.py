"""Position B, tree version (prototype 2026-12-24): put back the per-request notices Relay drops, deciding what a new
request continues the way MILES' session server does -- by comparing messages, never by guessing what one is.

The linear keeper remembered only the LAST request of a session, so a request of Relay's own (a summary, a
should-I-compress probe) sent in between became "the last one" and its prompt was later taken for a dropped notice.
Here every request of the session is remembered with the model's reply to it. A new request (as Relay sent it)
continues an earlier request r when

    r as Relay sent it, minus what Relay drops from it next time (nothing / its trailing user message /
    the trailing content block of its last user message)  +  r's reply

is a prefix of the new request, message by message under MILES' strict matcher. The deepest such r wins (ties: the
latest, as in MILES' find_attach_point). The new request is forwarded as  r-as-forwarded + the new request's rest,
so it extends what MILES holds for r and r's notices stay where the model saw them. A request that continues none
(a rewritten context, a request of Relay's own built from scratch) is forwarded unchanged and starts a new path.
A side request (Relay's probe) is one more child of the request it continues; nothing later continues it, because
nothing later contains its prompt and its reply.

Messages are compared by `strict_key`: MILES' strict matcher is equality after projecting a message onto the fields a
chat template reads (role, content, reasoning_content, tool_calls without `index`, falsy values as None); comparing
hashes of those projections is the same test at O(1) per message (offline_test checks the parity).
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

Message = dict[str, Any]
_KEYS = ("role", "content", "reasoning_content", "tool_calls")


def _norm(value: Any) -> Any:
    return None if value is None or value == "" or value == [] else value


def strict_key(message: Message) -> str:
    """Hash of what MILES' strict_message_matches compares (utils._normalize_value / _normalize_tool_calls)."""
    out = []
    for k in _KEYS:
        v = _norm(message.get(k))
        if k == "tool_calls" and isinstance(v, list):
            v = [{a: b for a, b in c.items() if a != "index"} if isinstance(c, dict) else c for c in v]
        out.append(v)
    return hashlib.sha1(json.dumps(out, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def _without_last_block(message: Message) -> Message | None:
    """Anthropic: Relay adds its notice as an extra content block of the last user message; the harness's own
    message may be a string (one text block)."""
    content = message.get("content")
    if message.get("role") != "user" or not isinstance(content, list) or len(content) < 2:
        return None
    rest = content[:-1]
    single = len(rest) == 1 and isinstance(rest[0], dict) and set(rest[0]) == {"type", "text"} and rest[0]["type"] == "text"
    return {**message, "content": rest[0]["text"] if single else rest}


@dataclass
class Record:
    keys: list[str]                 # strict keys of the request as Relay sent it
    tail: Message | None            # its last message (what Relay may drop next time)
    sent: list[Message]             # as forwarded (shares message objects with the record it continues)
    put_back: int = 0               # notices it carries that Relay had dropped
    reply_key: str | None = None    # set by commit; None: no reply (yet, or the call failed)
    rid: str | None = None          # the model's response id (set by commit)
    notes_from: list["Record"] = field(default_factory=list)   # the requests whose dropped notices it carries


@dataclass
class Session:
    records: list[Record] = field(default_factory=list)
    seen: float = 0.0
    last_raw: list[Message] = field(default_factory=list)   # the latest request as Relay sent it (diagnostics only)


def _snip(m: Message | None) -> str:
    if m is None:
        return "<none>"
    c = m.get("content")
    text = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False) if c else ""
    if m.get("tool_calls"):
        text += " | tool_calls " + json.dumps([t.get("function", {}).get("arguments", "") for t in m["tool_calls"]],
                                               ensure_ascii=False)
    return f"{m.get('role')}: {text[:160]}"


class TreeKeeper:
    """Pure logic: rewrite(sid, messages) -> (forwarded, info, record); commit(record, reply) once the model answered."""

    def __init__(self, ttl_s: float = 7200.0, max_sids: int = 8192, clock=time.monotonic):
        self.ttl_s, self.max_sids, self.clock = ttl_s, max_sids, clock
        self.sessions: OrderedDict[str, Session] = OrderedDict()

    def _expire(self) -> None:
        now = self.clock()
        while self.sessions:
            _, s = next(iter(self.sessions.items()))
            if now - s.seen <= self.ttl_s and len(self.sessions) <= self.max_sids:
                break
            self.sessions.popitem(last=False)

    @staticmethod
    def _variants(r: Record) -> list[tuple[list[str], int]]:
        """(the keys of r Relay may resend, notices dropped), the variant dropping nothing first."""
        out = [(r.keys, 0)]
        if r.tail is not None and r.tail.get("role") == "user":
            out.append((r.keys[:-1], 1))
            if (stripped := _without_last_block(r.tail)) is not None:
                out.append((r.keys[:-1] + [strict_key(stripped)], 1))
        return out

    def rewrite(self, sid: str, messages: list[Message]) -> tuple[list[Message], dict[str, Any], Record]:
        self._expire()
        session = self.sessions.setdefault(sid, Session())
        self.sessions.move_to_end(sid)
        session.seen = self.clock()
        keys = [strict_key(m) for m in messages]
        best: tuple[int, int, Record, int, int] | None = None   # (depth, order, record, messages used, dropped)
        for order, r in enumerate(session.records):
            if r.reply_key is None:
                continue
            for base, dropped in self._variants(r):
                n = len(base)
                if n < len(keys) and keys[n] == r.reply_key and keys[:n] == base:
                    if best is None or (n + 1, order) > best[:2]:
                        best = (n + 1, order, r, n, dropped)
                    break
        if best is None:
            sent, kind, back, parent, sources = list(messages), "new", 0, None, []
        else:
            _, order, r, used, dropped = best
            sent = [*r.sent, *messages[used:]]   # r as the model saw it, then the reply and what follows
            back, parent = r.put_back + dropped, order
            sources = [*r.notes_from, *([r] if dropped else [])]
            kind = "reinserted" if back else "kept"
        rec = Record(keys=keys, tail=messages[-1] if messages else None, sent=sent, put_back=back, notes_from=sources)
        info = {"sid": sid, "kind": kind, "notes": back, "parent": parent, "in": len(messages), "out": len(sent)}
        last = len(session.records) - 1
        if last >= 0 and parent != last and session.records[last].reply_key is not None:
            info["diverge"] = self._diverge(session, keys, messages)   # where Relay's request left the previous one
        session.records.append(rec)
        session.last_raw = list(messages)
        return sent, info, rec

    @staticmethod
    def _diverge(session: Session, keys: list[str], messages: list[Message]) -> dict[str, Any]:
        """Diagnostics (smoke tests): the first message where this request stops continuing the previous one
        (the previous request as Relay sent it, then the model's reply), and what stood there before and now."""
        prev = session.records[-1]
        old_keys = [*prev.keys, prev.reply_key]
        i = 0
        while i < len(old_keys) and i < len(keys) and old_keys[i] == keys[i]:
            i += 1
        old = session.last_raw[i] if i < len(session.last_raw) else ({"role": "assistant", "content": "<the model's reply>"}
                                                                     if i == len(session.last_raw) else None)
        return {"at": i, "prev_len": len(prev.keys), "new_len": len(keys), "prev_rid": prev.rid,
                "old": _snip(old), "new": _snip(messages[i] if i < len(messages) else None)}

    @staticmethod
    def commit(rec: Record, reply: Message | None, rid: str | None = None) -> None:
        rec.reply_key = strict_key(reply) if reply is not None else None
        rec.rid = rid

"""The tree notes keeper (keeper_tree.py) as the HTTP proxy the training job runs (prototype 2026-12-24):

    harness -> Relay -> keeper -> MILES /sessions/<id>

POST /sessions/<id>/v1/chat/completions and /sessions/<id>/v1/messages: the request is rewritten (keeper_tree) and
forwarded; the model's reply is read from the upstream's answer (JSON, or the SSE stream as it passes through) and
remembered with the request. Every request on the session goes through the same tree -- the harness's and Relay's
own alike; nothing is told apart. Everything else passes through unchanged.
Env: KEEPER_UPSTREAM (e.g. http://127.0.0.1:30000), KEEPER_PORT, KEEPER_HOST, KEEPER_MODE on|off, KEEPER_TRACE (JSONL),
     KEEPER_TTL_S, KEEPER_MAX_SIDS.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from keeper_tree import TreeKeeper  # noqa: E402

try:
    import httpx
    from fastapi import FastAPI, Request
    from fastapi.responses import Response, StreamingResponse
except ImportError:  # pragma: no cover  (the pure functions below need none of these)
    httpx = FastAPI = Request = Response = StreamingResponse = None


def _sse_events(data: bytes) -> list[dict]:
    out = []
    for line in data.decode("utf-8", "replace").splitlines():
        if line.startswith("data:"):
            text = line[5:].strip()
            if text and text != "[DONE]":
                try:
                    out.append(json.loads(text))
                except ValueError:
                    pass
    return out


def _chat_from_events(events: list[dict]) -> dict | None:
    content, reasoning, calls, seen = [], [], {}, False
    for ev in events:
        for choice in ev.get("choices") or []:
            if choice.get("index", 0) != 0:
                continue
            seen = True
            d = choice.get("delta") or {}
            content.append(d.get("content") or "")
            reasoning.append(d.get("reasoning_content") or "")
            for tc in d.get("tool_calls") or []:
                slot = calls.setdefault(tc.get("index", 0), {"id": None, "type": "function",
                                                             "function": {"name": "", "arguments": ""}})
                slot["id"] = tc.get("id") or slot["id"]
                slot["type"] = tc.get("type") or slot["type"]
                f = tc.get("function") or {}
                slot["function"]["name"] += f.get("name") or ""
                slot["function"]["arguments"] += f.get("arguments") or ""
    if not seen:
        return None
    msg = {"role": "assistant", "content": "".join(content) or None}
    if "".join(reasoning):
        msg["reasoning_content"] = "".join(reasoning)
    if calls:
        msg["tool_calls"] = [calls[i] for i in sorted(calls)]
    return msg


def _anthropic_from_events(events: list[dict]) -> dict | None:
    blocks: dict[int, dict] = {}
    partial: dict[int, str] = {}
    for ev in events:
        kind, i = ev.get("type"), ev.get("index", 0)
        if kind == "content_block_start":
            blocks[i] = dict(ev.get("content_block") or {})
        elif kind == "content_block_delta" and i in blocks:
            d = ev.get("delta") or {}
            if d.get("type") == "text_delta":
                blocks[i]["text"] = blocks[i].get("text", "") + d.get("text", "")
            elif d.get("type") == "thinking_delta":
                blocks[i]["thinking"] = blocks[i].get("thinking", "") + d.get("thinking", "")
            elif d.get("type") == "signature_delta":
                blocks[i]["signature"] = blocks[i].get("signature", "") + d.get("signature", "")
            elif d.get("type") == "input_json_delta":
                partial[i] = partial.get(i, "") + d.get("partial_json", "")
    for i, text in partial.items():
        try:
            blocks[i]["input"] = json.loads(text or "{}")
        except ValueError:
            return None
    return {"role": "assistant", "content": [blocks[i] for i in sorted(blocks)]} if blocks else None


def reply_of(rest: str, data: bytes, content_type: str) -> tuple[dict | None, str | None]:
    """The model's reply message and response id from the upstream's answer; (None, ...) when it cannot be read."""
    try:
        if "text/event-stream" in content_type:
            events = _sse_events(data)
            rid = next((e.get("id") or (e.get("message") or {}).get("id") for e in events
                        if e.get("id") or (e.get("message") or {}).get("id")), None)
            return (_chat_from_events(events) if rest == "chat/completions" else _anthropic_from_events(events)), rid
        payload = json.loads(data)
        if rest == "chat/completions":
            return payload["choices"][0]["message"], payload.get("id")
        return {"role": "assistant", "content": payload["content"]}, payload.get("id")
    except Exception:  # noqa: BLE001  (an unreadable reply: nothing will continue this request)
        return None, None


def build_app(transport=None):
    app = FastAPI()
    keeper = TreeKeeper(ttl_s=float(os.environ.get("KEEPER_TTL_S", "7200")),
                        max_sids=int(os.environ.get("KEEPER_MAX_SIDS", "8192")))
    app.state.keeper = keeper
    client = httpx.AsyncClient(timeout=httpx.Timeout(3600.0, connect=30.0), transport=transport)
    hop = {"host", "content-length", "transfer-encoding", "connection", "keep-alive", "accept-encoding"}
    trace_path = os.environ.get("KEEPER_TRACE")
    stats = {"requests": 0, "kept": 0, "reinserted": 0, "new": 0, "errors": 0, "no_reply": 0}

    def trace(row: dict) -> None:
        if trace_path:
            with open(trace_path, "a") as f:
                f.write(json.dumps(row) + "\n")

    async def forward(request: Request, path: str, body: bytes, on_done=None) -> Response:
        headers = {k: v for k, v in request.headers.items() if k.lower() not in hop}
        url = os.environ["KEEPER_UPSTREAM"].rstrip("/") + path + (f"?{request.url.query}" if request.url.query else "")
        reply = await client.send(client.build_request(request.method, url, headers=headers, content=body), stream=True)
        out_headers = {k: v for k, v in reply.headers.items() if k.lower() not in hop | {"content-encoding"}}
        ctype = reply.headers.get("content-type", "")
        if "text/event-stream" in ctype:
            async def chunks():
                buf = bytearray()
                try:
                    async for c in reply.aiter_raw():
                        buf += c
                        yield c
                finally:
                    await reply.aclose()
                    if on_done:
                        on_done(reply.status_code, bytes(buf), ctype)
            return StreamingResponse(chunks(), status_code=reply.status_code, headers=out_headers)
        data = await reply.aread()
        await reply.aclose()
        if on_done:
            on_done(reply.status_code, data, ctype)
        return Response(content=data, status_code=reply.status_code, headers=out_headers)

    @app.get("/keeper/v1/status")
    async def status() -> dict:
        return {"ok": True, "mode": os.environ.get("KEEPER_MODE", "on"), "sids": len(keeper.sessions), **stats}

    @app.api_route("/sessions/{sid}/v1/{rest:path}", methods=["POST"])
    async def session_call(sid: str, rest: str, request: Request) -> Response:
        raw = await request.body()
        path = f"/sessions/{sid}/v1/{rest}"
        if os.environ.get("KEEPER_MODE", "on") == "off" or rest not in ("chat/completions", "messages"):
            return await forward(request, path, raw)
        try:
            body = json.loads(raw)
            messages = body.get("messages")
            if not isinstance(messages, list):
                return await forward(request, path, raw)
            forwarded, info, rec = keeper.rewrite(sid, messages)
        except Exception as exc:  # never break a call because of the keeper
            stats["errors"] += 1
            trace({"sid": sid, "kind": "error", "error": repr(exc)[:300]})
            return await forward(request, path, raw)
        stats["requests"] += 1
        stats[info["kind"]] += 1

        def done(code: int, data: bytes, ctype: str) -> None:
            reply, rid = reply_of(rest, data, ctype) if code == 200 else (None, None)
            keeper.commit(rec, reply, rid)
            stats["no_reply"] += reply is None
            # notes_from: the response ids of the requests whose notices this one carries (the smoke report checks
            # that every one is a harness call, never a request of Relay's own)
            trace({**info, "status": code, "reply": reply is not None, "rid": rid,
                   "notes_from": [r.rid for r in rec.notes_from], "t": round(time.time(), 3)})

        new_raw = raw if forwarded == messages else json.dumps({**body, "messages": forwarded}).encode()
        return await forward(request, path, new_raw, on_done=done)

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    async def passthrough(path: str, request: Request) -> Response:
        return await forward(request, "/" + path, await request.body())

    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(build_app(), host=os.environ.get("KEEPER_HOST", "127.0.0.1"), port=int(os.environ["KEEPER_PORT"]),
                log_level="warning")

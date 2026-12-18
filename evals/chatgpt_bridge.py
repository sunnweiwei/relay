r"""An OpenAI-compatible Chat Completions endpoint on a ChatGPT login, for evals whose harness speaks the
OpenAI API (OSWorld's Qwen scaffold, its grader and its user simulator) where only Codex's sign-in is at hand.

    python evals/chatgpt_bridge.py --auth ~/.codex/auth.json --port 8899

Each request becomes the Responses request the ChatGPT backend takes (streamed, not stored, its system and
developer messages as `instructions`); the streamed answer goes back as one chat completion, its function
calls as `tool_calls` (as one chunk of a stream where the request asks for a stream; such a stream opens at once, its
first chunk an empty assistant turn, so that a proxy that drops a request with no response for some seconds does not
cut the wait for the answer). Images in user and tool messages go as images. The login file is read again on every
request and never refreshed here: whatever keeps it signed in keeps doing so. Sampling settings the backend
refuses for reasoning models (temperature, top_p, max_tokens) are dropped; --effort sets the reasoning effort.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

UPSTREAM = os.environ.get("BRIDGE_UPSTREAM", "https://chatgpt.com/backend-api/codex/responses")  # (another: tests)


def parts(content: Any, kind: str) -> list[dict[str, Any]]:
    """A chat message's content as Responses parts (`kind`: input_text or output_text)."""

    if isinstance(content, str):
        return [{"type": kind, "text": content}] if content else []
    out = []
    for part in content or []:
        if part.get("type") == "text":
            out.append({"type": kind, "text": part.get("text", "")})
        elif part.get("type") == "image_url":
            url = part["image_url"]["url"] if isinstance(part.get("image_url"), dict) else part.get("image_url")
            out.append({"type": "input_image", "image_url": url})
    return out


def text(content: Any) -> str:
    return content if isinstance(content, str) else "\n".join(p.get("text", "") for p in content or [] if p.get("type") == "text")


def responses_request(body: dict[str, Any], effort: str, cache_key: bool = False) -> dict[str, Any]:
    instructions, items = [], []
    for message in body.get("messages") or []:
        role = message.get("role")
        if role in ("system", "developer"):
            instructions.append(text(message.get("content")))
        elif role == "user":
            items.append({"type": "message", "role": "user", "content": parts(message.get("content"), "input_text")})
        elif role == "assistant":
            if said := parts(message.get("content"), "output_text"):
                items.append({"type": "message", "role": "assistant", "content": said})
            for call in message.get("tool_calls") or []:
                items.append({"type": "function_call", "call_id": call["id"], "name": call["function"]["name"],
                              "arguments": call["function"].get("arguments") or "{}"})
        elif role == "tool":
            output = parts(message.get("content"), "input_text")
            items.append({"type": "function_call_output", "call_id": message.get("tool_call_id"),
                          "output": output if any(p["type"] == "input_image" for p in output) else text(message.get("content"))})
    tools = [{"type": "function", "name": t["function"]["name"], "description": t["function"].get("description", ""),
              "parameters": t["function"].get("parameters") or {"type": "object", "properties": {}}}
             for t in body.get("tools") or [] if t.get("type") == "function"]
    choice = body.get("tool_choice")
    if isinstance(choice, dict):
        choice = {"type": "function", "name": choice["function"]["name"]}
    request = {"model": body["model"], "instructions": "\n\n".join(instructions), "input": items, "store": False,
               "stream": True, "reasoning": {"effort": effort}, "parallel_tool_calls": body.get("parallel_tool_calls", True)}
    if tools:
        request |= {"tools": tools, "tool_choice": choice or "auto"}
    # --cache-key: one conversation, one cache key (as Codex sends its conversation's id), from its instructions and
    # first message (Claude Code's evals; OSWorld's ran without one, a session per request)
    if cache_key:
        request["prompt_cache_key"] = hashlib.sha256(json.dumps([request["instructions"], items[:1]]).encode()).hexdigest()[:32]
    return request


def completion(response: dict[str, Any], model: str) -> dict[str, Any]:
    said, calls = [], []
    for item in response.get("output") or []:
        if item.get("type") == "message":
            said += [p.get("text", "") for p in item.get("content") or [] if p.get("type") == "output_text"]
        elif item.get("type") == "function_call":
            calls.append({"id": item["call_id"], "type": "function",
                          "function": {"name": item["name"], "arguments": item.get("arguments") or "{}"}})
    usage = response.get("usage") or {}
    message = {"role": "assistant", "content": "".join(said) or None, **({"tool_calls": calls} if calls else {})}
    return {"id": response.get("id", f"chatcmpl-{uuid.uuid4().hex}"), "object": "chat.completion", "created": int(time.time()),
            "model": model, "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if calls else "stop"}],
            "usage": {"prompt_tokens": usage.get("input_tokens", 0), "completion_tokens": usage.get("output_tokens", 0),
                      "total_tokens": usage.get("total_tokens", 0),
                      "prompt_tokens_details": {"cached_tokens": (usage.get("input_tokens_details") or {}).get("cached_tokens", 0)}}}


def opening(model: str) -> dict[str, Any]:
    """A stream's first chunk, sent before the answer is asked for: an empty assistant turn."""

    return {"id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion.chunk", "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}


def chunks(done: dict[str, Any]):
    """The finished completion as a chat.completion.chunk stream: the message, then its finish and usage."""
    message, choice = done["choices"][0]["message"], done["choices"][0]
    delta = {"content": message.get("content") or ""}
    if message.get("tool_calls"):
        delta["tool_calls"] = [{"index": i, **call} for i, call in enumerate(message["tool_calls"])]
    base = {k: done[k] for k in ("id", "created", "model")} | {"object": "chat.completion.chunk"}
    yield f"data: {json.dumps(base | {'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]})}\n\n"
    yield f"data: {json.dumps(base | {'choices': [{'index': 0, 'delta': {}, 'finish_reason': choice['finish_reason']}], 'usage': done['usage']})}\n\n"
    yield "data: [DONE]\n\n"


def app(auth: Path, effort: str, cache_key: bool = False, retries: int = 0) -> Starlette:
    client = httpx.AsyncClient(timeout=httpx.Timeout(600 if not retries else 300, connect=30))

    async def answer(body: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None, int]:
        """The finished completion, else the error and its status."""

        tokens = json.loads(auth.read_text())["tokens"]
        upstream_request = responses_request(body, effort, cache_key)
        headers = {"Authorization": f"Bearer {tokens['access_token']}", "chatgpt-account-id": tokens.get("account_id", ""),
                   "OpenAI-Beta": "responses=experimental", "originator": "codex_cli_rs", "session_id": upstream_request.get("prompt_cache_key") or str(uuid.uuid4()),
                   "Accept": "text/event-stream", "Content-Type": "application/json"}
        # --retries: a dropped or stalled stream, a 5xx or a 429 is asked again here, after a wait (the answer is sent
        # only once complete, so nothing of it has reached the client yet), as Codex itself retries and waits out 429s;
        # without it the first failure goes back to the client (OSWorld's runs).
        for attempt in range(retries + 1):
            last = attempt == retries
            try:
                async with client.stream("POST", UPSTREAM, json=upstream_request, headers=headers) as upstream:
                    if upstream.status_code != 200:
                        detail = (await upstream.aread()).decode(errors="replace")[:2000]
                        if not last and (upstream.status_code == 429 or upstream.status_code >= 500):
                            wait = float(upstream.headers.get("retry-after") or 0) or min(120, 15 * (attempt + 1))
                            await asyncio.sleep(wait)
                            continue
                        return None, {"message": detail, "type": "upstream", "code": upstream.status_code}, upstream.status_code
                    final, event = None, None
                    async for line in upstream.aiter_lines():
                        if line.startswith("event:"):
                            event = line[6:].strip()
                        elif line.startswith("data:") and event in ("response.completed", "response.failed", "response.incomplete"):
                            final = json.loads(line[5:])["response"]
            except httpx.HTTPError as exc:
                if last:
                    return None, {"message": f"{type(exc).__name__}: {exc}", "type": "upstream"}, 502
                await asyncio.sleep(min(60, 5 * (attempt + 1)))
                continue
            if (final is None or final.get("status") == "failed") and not last:
                await asyncio.sleep(min(60, 5 * (attempt + 1)))
                continue
            break
        if final is None or final.get("status") == "failed":
            return None, {"message": json.dumps((final or {}).get("error")), "type": "upstream"}, 502
        return completion(final, body["model"]), None, 200

    async def chat(request: Request) -> JSONResponse | StreamingResponse:
        body = await request.json()
        if not body.get("stream"):
            done, error, status = await answer(body)
            return JSONResponse(done) if done else JSONResponse({"error": error}, status_code=status)

        async def stream():  # (open at once: Harbor's egress control drops a request with no response in 15 s, 11-25)
            first = opening(body["model"])
            yield f"data: {json.dumps(first)}\n\n"
            done, error, _ = await answer(body)
            if not done:
                yield f"data: {json.dumps({'error': error})}\n\n"
                return
            for chunk in chunks(done | {k: first[k] for k in ("id", "created")}):
                yield chunk

        return StreamingResponse(stream(), media_type="text/event-stream")

    async def models(request: Request) -> JSONResponse:
        return JSONResponse({"object": "list", "data": []})

    return Starlette(routes=[Route("/v1/chat/completions", chat, methods=["POST"]), Route("/v1/models", models)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--auth", type=Path, default=Path("~/.codex/auth.json"))
    parser.add_argument("--host", default="172.17.0.1")
    parser.add_argument("--port", type=int, default=8899)
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--cache-key", action="store_true", help="a prompt cache key per conversation")
    parser.add_argument("--retries", type=int, default=0, help="ask again after a dropped stream, a 5xx or a 429")
    options = parser.parse_args()
    uvicorn.run(app(options.auth.expanduser(), options.effort, options.cache_key, options.retries), host=options.host, port=options.port, log_level="warning")

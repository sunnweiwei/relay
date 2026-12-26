"""MILES agent function: run one harness on one task through Relay, and say whether Relay was in effect.

MILES (agentic_tool_call.generate) opens a session per rollout and calls

    await run(base_url=".../sessions/<sid>", prompt, request_kwargs, metadata)

once per sample, by default in a child process of its own. This function:
  1. points the harness at Relay instead of MILES: base URL <relay>/sessions/<sid>/v1, API key
     rollout-<sid> (Relay keeps every rollout in its own partition; Relay forwards the path as is,
     so MILES still records every call under <sid>);
  2. starts the harness through its launcher (launchers.py) and waits, with a wall-clock limit;
  3. reads the session's records from MILES (GET <base_url>) and checks that every call the
     harness made reached the model with the strategy's mark of having run on that request
     (clm: its context readout). Relay's own log is not needed for this, and a request Relay
     forwarded unmanaged, for any reason, has no mark;
  4. returns metadata MILES merges into every sample of the rollout: the answer for the reward,
     and `relay_check` (informational). Whether Relay ran the strategy on EVERY call is decided per sample
     in miles_hooks.py (MILES v2's session GET shows only the latest path); an unmanaged rollout is dropped
     from training, not scored 0: the failure was Relay's, not the model's.

Settings (environment of the rollout workers; one value per run):
  RELAY_URL          Relay's address, e.g. http://127.0.0.1:18980; or
  RELAY_URLS         JSON {session_server_id: relay_url} when MILES runs several session servers
                     (each Relay's upstream is one of them)
  AGENT_HARNESS      launcher name (default mini-swe-agent); a sample's metadata["harness"] wins
  AGENT_STRATEGY     the strategy Relay runs (default clm); preflight checks Relay agrees
  AGENT_MODEL_NAME   model name the harness sends (default "model"; MILES serves one policy)
  AGENT_TOOLS        JSON of task tool settings handed to the launcher, e.g. {"SEARCH_URL": "..."}
  AGENT_RUNS_DIR     where each rollout's work directory goes (default: the system temp dir)
  AGENT_TIMEOUT      wall-clock seconds per rollout (default 3600)
  AGENT_SANDBOX      sandbox wrapper (default: sandbox_ns.sh next to this file; "off" only for local tests):
                     the harness may write only its rollout folder and AGENT_SHARED_CTX, own PID namespace
  AGENT_SHARED_CTX   Relay's clm_dir (the context files the model edits); required with the sandbox on
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import signal
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

try:
    from .launchers import LAUNCHERS
except ImportError:  # loaded as a top-level module by path
    from launchers import LAUNCHERS  # type: ignore[no-redef]

# The mark each strategy leaves on a request it ran on, looked for in the request's LAST message
# only: Relay appends the strategy's notes as a final user message, for that request alone. clm's
# notes end with a fresh context readout ("[context: ~N/L tokens]"); a request it did not manage
# (strategy error, the minute of back-off after one, unmanaged forwarding) has none there. Looking
# anywhere else would be fooled by the model quoting an earlier readout into the history.
STRATEGY_MARKS = {"clm": re.compile(r"\[context: ~\d+(?:/\d+)? tokens")}
MODEL_CALL_SUFFIXES = ("/chat/completions", "/messages", "/responses")


def _settings() -> dict[str, Any]:
    return {
        "harness": os.environ.get("AGENT_HARNESS", "mini-swe-agent"),
        "strategy": os.environ.get("AGENT_STRATEGY", "clm"),
        "model": os.environ.get("AGENT_MODEL_NAME", "model"),
        "tools": json.loads(os.environ.get("AGENT_TOOLS", "{}")),
        "runs_dir": Path(os.environ.get("AGENT_RUNS_DIR", tempfile.gettempdir())),
        "timeout": float(os.environ.get("AGENT_TIMEOUT", "3600")),
        "sandbox": os.environ.get("AGENT_SANDBOX", str(Path(__file__).resolve().parent / "sandbox_ns.sh")),
        "shared_ctx": os.environ.get("AGENT_SHARED_CTX", ""),
    }


def sandboxed(argv: list[str], workdir: Path, cfg: dict[str, Any]) -> list[str]:
    """The harness command wrapped so it can write only `workdir` and the shared context folder."""
    if cfg["sandbox"] == "off":
        return argv
    if not cfg["shared_ctx"]:
        raise RuntimeError("AGENT_SHARED_CTX (Relay's clm_dir) must be set when the sandbox is on")
    return ["bash", cfg["sandbox"], str(workdir), cfg["shared_ctx"], "--", *argv]


def session_id(base_url: str) -> str:
    head, sep, tail = base_url.rstrip("/").rpartition("/sessions/")
    if not sep or not tail or "/" in tail:
        raise ValueError(f"not a MILES session URL: {base_url}")
    return tail


def relay_for(metadata: dict[str, Any]) -> str:
    if urls := os.environ.get("RELAY_URLS"):
        mapping = json.loads(urls)
        owner = metadata.get("session_server_id")
        if owner not in mapping:
            raise RuntimeError(f"no Relay for session server {owner!r} in RELAY_URLS")
        return mapping[owner].rstrip("/")
    if url := os.environ.get("RELAY_URL"):
        return url.rstrip("/")
    raise RuntimeError("set RELAY_URL (or RELAY_URLS)")


def task_text(prompt: Any) -> str:
    if isinstance(prompt, str):
        return prompt
    users = [m for m in prompt if isinstance(m, dict) and m.get("role") == "user"]
    if not users:
        raise ValueError("the prompt has no user message")
    content = users[-1].get("content")
    if isinstance(content, list):  # content parts
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content)


def relay_report(relay: str, api_key: str) -> dict[str, Any] | None:
    """Relay's own count of what its strategy did on this rollout's requests (GET /relay/v1/report/<hash of the
    harness's key>, Relay 2026-12-08): requests, how many the strategy managed, its edits and overflow actions.
    Strategy-agnostic: no strategy's mark is read from the context. None when this Relay has no such report."""
    for header in (f"Bearer {api_key}", api_key):   # the key as the harness's HTTP client sends it
        try:
            return _get_json(f"{relay}/relay/v1/report/{hashlib.sha256(header.encode()).hexdigest()[:16]}", timeout=30)
        except Exception:  # noqa: BLE001 (404: not this form of the key; an old Relay: no report at all)
            continue
    return None


def _get_json(url: str, timeout: float = 60) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310 (our own services)
        return json.loads(response.read())


def last_message_text(request: dict[str, Any]) -> str:
    """Text of the request's final message (Chat Completions or Anthropic Messages)."""
    messages = request.get("messages") or []
    if not messages:
        return ""
    content = messages[-1].get("content")
    if isinstance(content, list):
        return "\n".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return str(content or "")


def check_records(records: list[dict[str, Any]], mark: re.Pattern[str], harness_calls: int | None) -> dict[str, Any]:
    """Did every model call the harness made reach the model with the strategy's mark?

    The session also holds calls Relay makes on its own (a summary), which carry no mark; they are
    told apart by count: at least `harness_calls` marked requests must be there. Without a count
    from the harness, every recorded model call must carry the mark."""

    calls = [r for r in records if str(r.get("path", "")).endswith(MODEL_CALL_SUFFIXES)]
    marked = [i for i, r in enumerate(calls) if mark.search(last_message_text(r.get("request") or {}))]
    unmarked = [i for i in range(len(calls)) if i not in set(marked)]
    if harness_calls is None:
        ok, reason = bool(calls) and not unmarked, "" if calls and not unmarked else "unmarked calls"
    else:
        ok = harness_calls > 0 and len(marked) >= harness_calls
        reason = "" if ok else f"{len(marked)} marked call(s) for {harness_calls} harness call(s)"
    return {"recorded_calls": len(calls), "marked_calls": len(marked), "unmarked_indices": unmarked[:20],
            "harness_calls": harness_calls, "ok": ok, "reason": reason}


async def run(base_url: str, prompt: Any, request_kwargs: dict[str, Any], metadata: dict[str, Any],
              **kwargs: Any) -> dict[str, Any]:
    cfg = _settings()
    sid = session_id(base_url)
    harness = metadata.get("harness") or cfg["harness"]
    launcher = LAUNCHERS[harness]
    mark = STRATEGY_MARKS.get(cfg["strategy"])   # only clm leaves a mark; other strategies: Relay's report alone
    workdir = cfg["runs_dir"] / f"rollout-{sid}"
    workdir.mkdir(parents=True, exist_ok=True)
    argv, env = launcher.command(task=task_text(prompt), base_url=f"{relay_for(metadata)}/sessions/{sid}/v1",
                                 api_key=f"rollout-{sid}", model=cfg["model"], sampling=dict(request_kwargs),
                                 workdir=workdir, tools={k: str(v) for k, v in cfg["tools"].items()})
    argv = sandboxed(argv, workdir, cfg)
    started = time.monotonic()
    with open(workdir / "harness.log", "wb") as log:
        proc = await asyncio.create_subprocess_exec(*argv, env={**os.environ, **env}, cwd=workdir,
                                                    stdout=log, stderr=asyncio.subprocess.STDOUT,
                                                    start_new_session=True)  # its own group: killed whole
        try:
            returncode: int | None = await asyncio.wait_for(proc.wait(), cfg["timeout"])
        except (asyncio.TimeoutError, asyncio.CancelledError) as stop:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await proc.wait()
            if isinstance(stop, asyncio.CancelledError):
                raise
            returncode = None
    result = launcher.result(workdir, returncode)
    exit_status = ("TimeLimitExceeded" if returncode is None else
                   "SandboxError: the sandbox could not be set up" if returncode == 97 else result.exit_status)

    session = await asyncio.to_thread(_get_json, base_url)
    check = check_records(session.get("records", []), mark, result.n_calls) if mark is not None else None
    report = await asyncio.to_thread(relay_report, relay_for(metadata), f"rollout-{sid}")
    meta = {"harness": harness, "strategy": cfg["strategy"], "exit_status": exit_status, "answer": result.answer,
            "harness_calls": result.n_calls, "seconds": round(time.monotonic() - started, 1),
            "relay_check": check,  # informational: with MILES v2 the session GET shows the latest path only;
            "relay_report": report}  # Relay's own count (miles_hooks: whether every call was managed)
    # who made each call (middle/core.py): the responses the harness received; None -> no provenance, rollout dropped
    meta["harness_responses"] = result.calls
    if result.stats is not None:
        meta["harness_stats"] = {k: v for k, v in result.stats.items() if k != "calls"}  # penalties, efficiency channel
    # whether Relay ran clm on every call is decided per sample by miles_hooks (reward_func + rollout filter)
    (workdir / "agent_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return meta


async def preflight(args: Any) -> None:
    """Once before the first rollout: Relay answers and runs the expected strategy; the launcher
    exists; task tools answer. Raising here stops the run (better than every sample failing)."""

    cfg = _settings()
    if cfg["sandbox"] != "off" and not (Path(cfg["sandbox"]).is_file() and cfg["shared_ctx"]
                                        and Path(cfg["shared_ctx"]).is_dir()):
        raise RuntimeError("sandbox on: AGENT_SANDBOX must exist and AGENT_SHARED_CTX must be Relay's clm_dir")
    if cfg["harness"] not in LAUNCHERS:
        raise RuntimeError(f"no launcher for {cfg['harness']!r}; known: {sorted(LAUNCHERS)}")
    urls = list(json.loads(os.environ["RELAY_URLS"]).values()) if os.environ.get("RELAY_URLS") else [relay_for({})]
    for url in urls:
        status = await asyncio.to_thread(_get_json, f"{url}/relay/v1/status", 30)
        if status.get("strategy") != cfg["strategy"]:
            raise RuntimeError(f"Relay at {url} runs {status.get('strategy')!r}, not {cfg['strategy']!r}")
    if search := cfg["tools"].get("SEARCH_URL"):
        await asyncio.to_thread(_get_json, f"{search.rstrip('/')}/health", 1800)

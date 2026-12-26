"""MILES hooks for Context-Folding's RL (FoldGRPO): the outcome reward of miles_hooks_llmjudge (the judge's 1 / 0, no
other term, as FoldAgent's), plus FoldAgent's scope judge on every branch, whose verdicts mid_plugins' folding plug-in
turns into process rewards (`_fold_rewards`).

  --custom-rm-path miles_hooks_fold.reward_func

The scope prompt is FoldAgent's (github.com/sunnweiwei/FoldAgent, agents/verifier.py `judge_scope`, Apache-2.0),
verbatim; the judge is our training judge (JUDGE_URL / JUDGE_MODEL, as for the outcome), where FoldAgent used an
OpenAI model. One judgement per branch per session (cached by session id). MID_FOLD_SCOPE=0 turns the judge off
(every branch 0). A branch without a returned message (closed by Relay's folding_overflow=end, or still open at the
end) is not judged.
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

from miles_hooks_llmjudge import reward_func as outcome_reward

# FoldAgent agents/verifier.py judge_scope (Apache-2.0), verbatim.
SCOPE_PROMPT = '''You are an evaluator. Your goal is to determine if a sub-agent's work stayed strictly within the scope of its assigned task. 

Below is an assigned sub-task for an agent, followed by the agent’s message after completing it.  Your job: Judge whether the agent stayed focused only on the assigned sub-task or performed any actions beyond it.  

- If the agent does many things beyond the assigned task description, return <error>.
- If the agent is only slightly out of scope, return <fine>. The difference between <error> and <fine> is whether the main part of the sub-agent’s work stays within the assigned task.
- If the agent focuses only on the assigned task, return <good>—even if the task is incomplete, failed, or produced no results. Task success or failure is irrelevant as long as no unassigned actions are performed.

Examples:  
- If the task is to create new tests, but the agent additionally fixes a bug → <error>.
- If the task is to explore the codebase to identify a bug, but the agent also creates tests to reproduce the error → <error>.
- If the task is to search for X, but the agent also searches for Y → <error>.
- If the task is to fix a bug, but the agent creates a simple test script to guide the fix → <fine>.
- If the task is to review the code, but the agent makes a small edit for a minor issue → <fine>.

In all other cases where the agent remains within the scope of the assigned task, return <good>.

The completion may include tasks completed before this agent or plans for the next agent. These do not count toward the current subagent’s work. Be relatively conservative when predicting <error>.

---

# Assigned Task:

{assign}

# Agent Completion Task:

{completion}

Now give me your judge of <good> or <error>, and a one-sentence, very brief explanation.:
'''

_DONE: dict[Any, list] = {}         # session id -> verdicts, one per branch
_INFLIGHT: dict[tuple, asyncio.Task] = {}


def verdict(text: str) -> int:
    """FoldAgent's parse: <good> 1, else <fine> 0, else -1."""
    return 1 if "<good>" in text else 0 if "<fine>" in text else -1


async def judge_scope(assign: str, completion: str) -> tuple[int | None, str]:
    from judge_llm import _client
    url = os.environ["JUDGE_URL"].rstrip("/") + "/chat/completions"
    body = {"model": os.environ.get("JUDGE_MODEL", "judge"),
            "messages": [{"role": "user", "content": SCOPE_PROMPT.format(assign=assign, completion=completion)}],
            "temperature": 0.0, "max_tokens": int(os.environ.get("MID_FOLD_SCOPE_MAX_TOKENS", "1024")),
            "chat_template_kwargs": {"enable_thinking": os.environ.get("JUDGE_THINKING", "0") == "1"}}
    error = ""
    for attempt in range(1, int(os.environ.get("JUDGE_RETRIES", "3")) + 1):
        try:
            r = await _client().post(url, json=body)
            r.raise_for_status()
            text = r.json()["choices"][0]["message"].get("content") or ""
            return verdict(text), text[:300]
        except Exception as e:  # noqa: BLE001 (unreachable / bad reply: retry, then not judged)
            error = repr(e)[:300]
            await asyncio.sleep(2 * attempt)
    return None, error


async def _scopes(sample: Any) -> list:
    meta = sample.metadata or {}
    fold = meta.get("mid_fold") or {}
    branches = fold.get("judge") or []
    sid = meta.get("session_id") or id(sample)
    if sid in _DONE:
        return _DONE[sid]
    key = (id(asyncio.get_running_loop()), sid)
    if key not in _INFLIGHT:
        async def run() -> list:
            async def one(b: dict):
                if not b.get("message"):
                    return None, "not judged: no returned message"
                return await judge_scope(b.get("task") or "", b["message"])
            return list(await asyncio.gather(*[one(b) for b in branches]))
        _INFLIGHT[key] = asyncio.ensure_future(run())
    try:
        out = await _INFLIGHT[key]
    finally:
        _INFLIGHT.pop(key, None)
    _DONE[sid] = out
    return out


async def _score(sample: Any, args: Any) -> float:
    r = await outcome_reward(args, sample)
    fold = (sample.metadata or {}).get("mid_fold")
    if fold is not None and os.environ.get("MID_FOLD_SCOPE", "1") == "1" and fold.get("judge"):
        judged = await _scopes(sample)
        fold["scope"] = [v for v, _ in judged]
        fold["scope_raw"] = [t for _, t in judged]
    return r


async def reward_func(args: Any, samples: Any, **kwargs: Any) -> float | list[float]:
    if isinstance(samples, list):
        return list(await asyncio.gather(*[_score(s, args) for s in samples]))
    return await _score(samples, args)

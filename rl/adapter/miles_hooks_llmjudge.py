"""miles_hooks with the LLM judge (judge_llm.py) instead of the rule-based one. Everything else is miles_hooks'
(never_match, keep_all, drop_unmanaged_rollouts, post_process_rewards, the per-sample Relay check).
miles_hooks.py itself is unchanged, so jobs that load it (the H100 / A100 slot bodies) behave exactly as before.

  --custom-rm-path miles_hooks_llmjudge.reward_func
  --rollout-sample-filter-path miles_hooks_llmjudge.drop_unmanaged_rollouts      (same function, re-exported)
  --custom-reward-post-process-path miles_hooks_llmjudge.post_process_rewards     (same function, re-exported)

One judge call per ROLLOUT (all its samples carry the same answer): cached by session id. The verdict is stored on
every sample (metadata "judge"), next to the rule-based exact match ("exact_match") for comparing the two.
A rollout the judge could not grade (unreachable, or no parsable verdict after retries) is removed: invalid, not 0.
An empty answer (nothing submitted, or an empty \\boxed{}) gets 0 without a judge call.
"""

from __future__ import annotations

import asyncio
from typing import Any

from miles_hooks import (_score, drop_unmanaged_rollouts, extract_answer, keep_all, never_match,  # noqa: F401
                         post_process_rewards)
from judge_llm import judge

_DONE: dict[Any, dict] = {}        # session id -> verdict
_INFLIGHT: dict[tuple, asyncio.Task] = {}


def question_of(sample: Any) -> str:
    """The task text: the last user message of the prompt MILES gave the agent."""
    prompt = getattr(sample, "prompt", None)
    if isinstance(prompt, list):
        for m in reversed(prompt):
            if isinstance(m, dict) and m.get("role") == "user":
                c = m.get("content")
                return c if isinstance(c, str) else str(c)
    return str(prompt or "")


async def _verdict(sample: Any) -> dict:
    meta = sample.metadata or {}
    sid = meta.get("session_id") or id(sample)
    if sid in _DONE:
        return _DONE[sid]
    key = (id(asyncio.get_running_loop()), sid)
    if key not in _INFLIGHT:
        answer = str(meta.get("answer", ""))
        _INFLIGHT[key] = asyncio.ensure_future(
            judge(question_of(sample), answer, str(getattr(sample, "label", "") or "")))
    try:
        v = await _INFLIGHT[key]
    finally:
        _INFLIGHT.pop(key, None)
    _DONE[sid] = v
    return v


async def _score_llm(sample: Any, args: Any) -> float:
    exact = _score(sample, args)              # sets relay_marked / remove_sample as before; returns exact match
    meta = sample.metadata
    meta["exact_match"] = exact
    if "exit_status" not in meta:             # agent.py never returned: already removed, nothing to judge
        return 0.0
    if not extract_answer(str(meta.get("answer", ""))).strip():
        # An empty submission (or an empty \\boxed{}) cannot match a non-empty correct answer: 0 without asking the
        # judge (GLM-4.7-Flash with thinking on timed out on such inputs).
        meta["judge"] = {"correct": False, "extracted": None, "attempts": 0, "seconds": 0.0, "error": None,
                         "skipped": "empty answer"}
        return 0.0
    v = await _verdict(sample)
    meta["judge"] = {k: v.get(k) for k in ("correct", "extracted", "attempts", "seconds", "error")}
    if v.get("correct") is None:
        sample.remove_sample = True           # the judge failed: invalid rollout (drop_unmanaged_rollouts drops it whole)
        return 0.0
    return 1.0 if v["correct"] else 0.0


async def reward_func(args: Any, samples: Any, **kwargs: Any) -> float | list[float]:
    if isinstance(samples, list):
        return list(await asyncio.gather(*[_score_llm(s, args) for s in samples]))
    return await _score_llm(samples, args)

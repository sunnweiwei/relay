"""MILES hooks for training through Relay. All three are loaded by dotted path:

  --session-message-matcher   miles_hooks.never_match
  --session-sample-picker-path miles_hooks.keep_all
  --custom-rm-path            miles_hooks.reward_func
  --rollout-sample-filter-path miles_hooks.drop_unmanaged_rollouts

never_match / keep_all: every model call of a rollout becomes its own training sample. Relay rewrites the
context (clm appends a readout that belongs to that one request, its guard withholds old outputs, the
model's edits replace history), so a request is never an append-only continuation of the previous one;
these hooks make that explicit instead of relying on the strict matcher failing, and keep every leaf
(the default picker would trim re-sent prompts).

reward_func: one reward per rollout, from the answer agent.py returned (merged into every sample); and,
per sample (= per model call), whether Relay ran clm on that request: its readout in the request's last
message, read from the conversation MILES attaches when dumping, else decoded from the prompt tokens.
A call without it is removed (remove_sample), and drop_unmanaged_rollouts then removes its whole rollout:
an infrastructure failure, not the model's -- invalid, not zero, as the CLM code treats ungraded runs.
A rollout where clm ran but the model never edited its context counts normally (decision 2026-12-05).
(MILES v2's GET /sessions/<id> shows only the latest path, one call here, so agent.py cannot check this.)
The judge compares the submitted answer with the label: 1.0 or 0.0. The judge here is RULE-BASED (normalized exact match, \\boxed{} extracted when present), enough for smoke
tests; the LLM judge with BrowseComp's grading template replaces `judge` before real training.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

BOXED = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")


def never_match(stored: dict[str, Any], new: dict[str, Any]) -> bool:
    return False


def keep_all(leaf_samples: list[Any], session_metadata: dict[str, Any] | None = None) -> list[Any]:
    return list(leaf_samples)


def extract_answer(submission: str) -> str:
    found = BOXED.findall(submission or "")
    return found[-1] if found else (submission or "")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[\s]+", " ", text)
    text = re.sub(r"[^\w, ]", "", text)          # drop punctuation except commas (list answers)
    text = re.sub(r"\s*,\s*", ", ", text)
    return text.strip(" ,")


def judge(answer: str, label: str) -> float:
    return 1.0 if normalize(extract_answer(answer)) == normalize(str(label)) else 0.0


# clm's mark of having run on a request: a fresh readout in the request's LAST message (see agent.py).
MARK = re.compile(r"\[context: ~\d+(?:/\d+)? tokens")
_TOKENIZER: dict[str, Any] = {}


def _tokenizer(args: Any) -> Any:
    path = getattr(args, "hf_checkpoint", None)
    if path not in _TOKENIZER:
        from transformers import AutoTokenizer  # in the MILES image
        _TOKENIZER[path] = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    return _TOKENIZER[path]


def _text(content: Any) -> str:
    if isinstance(content, list):
        return "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
    return str(content or "")


def mark_from_messages(sample: Any) -> bool | None:
    """From the conversation MILES attaches when it dumps trajectories: request messages + the reply."""
    messages = (getattr(sample, "metadata", None) or {}).get("messages")
    if not messages or len(messages) < 2:
        return None
    return bool(MARK.search(_text(messages[-2].get("content"))))  # [-1] is the model's reply


def mark_from_tokens(sample: Any, args: Any, tail: int = 512) -> bool | None:
    """From the prompt tokens themselves (always there): decode the end of the prompt, where the request's
    last message sits just before the assistant turn."""
    tokens, n_resp = getattr(sample, "tokens", None), getattr(sample, "response_length", None)
    if not tokens or n_resp is None or args is None:
        return None
    prompt = tokens[: len(tokens) - n_resp]
    try:
        return bool(MARK.search(_tokenizer(args).decode(prompt[-tail:])))
    except Exception:  # noqa: BLE001 (no tokenizer: undecided, not "unmarked")
        return None


def managed_by_report(meta: dict[str, Any]) -> bool | None:
    """From Relay's own report on the rollout (agent.py: relay_report), for any strategy: every request Relay got
    was managed by the strategy the run expects, and Relay got at least as many requests as the harness made calls.
    None: no report (an older Relay), then the strategy's mark in the context decides (clm: its readout)."""
    report = meta.get("relay_report")
    if not isinstance(report, dict) or "requests" not in report:
        return None
    calls = meta.get("harness_calls")
    return bool(report["requests"] > 0 and report.get("managed") == report["requests"]
                and report.get("strategy") == meta.get("strategy", report.get("strategy"))
                and (calls is None or report["requests"] >= int(calls)))


def _score(sample: Any, args: Any = None) -> float:
    meta = getattr(sample, "metadata", None)
    if meta is None:
        meta = sample.metadata = {}
    by_report = managed_by_report(meta)
    by_messages, by_tokens = (None, None) if by_report is not None else (mark_from_messages(sample), mark_from_tokens(sample, args))
    marked = by_report if by_report is not None else by_messages if by_messages is not None else by_tokens
    meta["relay_mark"] = {"report": by_report, "messages": by_messages, "tokens": by_tokens}
    meta["relay_marked"] = bool(marked)
    if "exit_status" not in meta or not marked:   # agent.py never returned, or Relay did not run clm here
        sample.remove_sample = True
    # The reward is the rollout's (same on every sample: MILES requires one reward per rollout); removal is
    # carried by remove_sample alone.
    return judge(str(meta.get("answer", "")), getattr(sample, "label", "") or "")


async def reward_func(args: Any, samples: Any, **kwargs: Any) -> float | list[float]:
    if isinstance(samples, list):
        return [_score(s, args) for s in samples]
    return _score(samples, args)


def _flatten(items: Any) -> list[Any]:
    """Samples at any depth: with MILES v2 agentic rollouts a group is a list of rollouts, each a list of
    samples; elsewhere a group is a list of samples."""
    if isinstance(items, (list, tuple)):
        return [s for item in items for s in _flatten(item)]
    return [items]


def drop_unmanaged_rollouts(args: Any, data: list[Any]) -> None:
    """--rollout-sample-filter-path: a rollout with ANY call Relay did not manage is dropped whole (all its
    samples remove_sample): from the first such call on, the model saw an unmanaged context."""
    for group in data:
        sessions: dict[Any, list[Any]] = {}
        for sample in _flatten(group):
            sessions.setdefault((getattr(sample, "metadata", None) or {}).get("session_id"), []).append(sample)
        for samples in sessions.values():
            if any(getattr(s, "remove_sample", False) or not (s.metadata or {}).get("relay_marked") for s in samples):
                for s in samples:
                    s.remove_sample = True


def post_process_rewards(args: Any, samples: list[Any]) -> tuple[list[float], list[float]]:
    """--custom-reward-post-process-path: GRPO normalization per prompt group over the VALID rollouts only.

    MILES's default normalization averages over every rollout of a group, including ones removed because
    Relay did not manage them; their reward would shift the mean and std the valid rollouts are compared
    against. Here a removed rollout is left out of the statistics and gets 0 (its loss mask is zero anyway).
    Grouping as MILES does: prompt group by `group_index`, one rollout by `rollout_id` (else `index`).
    Returns (raw rewards, normalized rewards), one per sample, as MILES's own post-process does."""

    import math

    def reward_of(s: Any) -> float:
        getter = getattr(s, "get_reward_value", None)
        return float(getter(args) if callable(getter) else s.reward)

    raw = [reward_of(s) for s in samples]
    out = [0.0] * len(samples)
    groups: dict[Any, dict[Any, list[int]]] = {}
    for row, s in enumerate(samples):
        key = s.rollout_id if getattr(s, "rollout_id", None) is not None else getattr(s, "index", ("row", row))
        groups.setdefault(getattr(s, "group_index", None), {}).setdefault(key, []).append(row)
    std_norm = (getattr(args, "advantage_estimator", "grpo") in ("grpo", "gspo")
                and getattr(args, "grpo_std_normalization", True))
    for rollouts in groups.values():
        valid = [rows for rows in rollouts.values() if not any(getattr(samples[i], "remove_sample", False) for i in rows)]
        if not valid:
            continue
        rewards = [raw[rows[0]] for rows in valid]
        mean = sum(rewards) / len(rewards)
        centered = [r - mean for r in rewards]
        if std_norm and len(rewards) > 1:
            std = math.sqrt(sum(c * c for c in centered) / (len(rewards) - 1))   # torch.std's unbiased estimate
            if std > 0:
                centered = [c / (std + 1e-6) for c in centered]
        for rows, value in zip(valid, centered):
            for i in rows:
                out[i] = value
    return raw, out

"""MILES hooks for the CLM paper's RL recipe (the paper's training; model and training judge
are ours -- Qwen3.5-4B/2B, the local GLM-4.7-Flash judge). On top of miles_hooks / miles_hooks_llmjudge:

  --custom-rm-path                    miles_hooks_clm.reward_func
  --rollout-sample-filter-path        miles_hooks_clm.drop_unmanaged_rollouts        (same as miles_hooks)
  --custom-reward-post-process-path   miles_hooks_clm.post_process_rewards
  --session-message-matcher           miles_hooks_clm.never_match ; --session-sample-picker-path miles_hooks_clm.keep_all
  (MILES flags for the rest: --use-kl-loss --kl-loss-coef 0.01 --kl-loss-type low_var_kl, --use-tis,
   --over-sampling-batch-size 16, ...); --dynamic-sampling-filter-path miles_hooks_clm.dynamic_sampling_filter)

Task channel (reward_func): the judge's 1 / 0. A FAILED trajectory is penalised as the CLM RL README says: 0.3 when it
made no tool call, 0.2 for a format failure (mini-swe-agent format errors); the README does not say what happens when
both apply -- here the larger one (0.3), not the sum. Counts come from the harness (run_mini.py --turn-limit stats).

Efficiency channel (post_process_rewards), the CLM paper's dual-channel advantage A[i,t] = r_i + w_eff * a_eff_i * m_i[t]:
  r_i     the group-normalised task reward (GRPO over the VALID rollouts, as miles_hooks.post_process_rewards)
  a_eff_i clip((mean_flops - flops_i) / mean_flops, -1, 1) over the group's trajectories that solved the task and
          finished cleanly (exit Submitted); 0 for the others and for groups with fewer than two such trajectories
  m_i[t]  1 on the tokens of a turn whose only action edits the context mirror. Each model call is its own sample
          here, so m is per SAMPLE: 1 when every tool command of the call is one the harness ran in an editing turn
          (run_mini.py: the authors' free-turn rule; matched by a hash of the FULL command, edit_hashes)
  w_eff   0.25 (env CLM_W_EFF)
flops_i (2026-12-08, the paper's prefix-reuse FLOPs, its Section on cost and Appendix F; the authors'
kv_cache_flops.py): per model call, with P prompt tokens, R of them a prefix of the PREVIOUS call's tokens (exact
token match, as the paper's "exact token-level prefix matching against the previous turn"; not SGLang's own cache
report, which counts other rollouts' and loses evicted entries) and G generated tokens:
  2 * N_body * (P - R + G) + 4 * n_full_attention_layers * attention_width * (1/2 (P^2 - R^2) + G P + 1/2 G^2)
with the trained model's constants (MODEL_CONSTANTS, env CLM_FLOPS_MODEL = 4B | 2B; the paper's 9B ones reproduce
the authors' N_body 6.9196e9 and (8, 4096) with the same formula). Qwen3.5 is hybrid: only one layer in four has
the quadratic attention term.

Group filter (dynamic_sampling_filter): the paper drops groups with no reward variation; MILES's own filter also
counts the invalid (removed) rollouts and every model call as a value. Here: one value per VALID trajectory.
Efficiency log (env CLM_EFF_LOG, one JSON line per training step): editing calls found, credited calls, a_eff values;
clmtrain_check.py reads it (MILES dumps the rollout data BEFORE this post-processing, so the dump has no a_eff).
"""

from __future__ import annotations

import math
import os
import re
from typing import Any

from miles_hooks import drop_unmanaged_rollouts, keep_all, never_match  # noqa: F401  (re-exported)
from miles_hooks_llmjudge import _score_llm

# MILES gives up collecting a finished trajectory's samples after 120 s
# (miles.rollout.generate_utils.openai_endpoint_utils._SESSION_REQUEST_TIMEOUT) and then drops the whole group. When
# MILES starts a new batch of 512 trajectories mid-sampling, the single-process session server stalls for 2-4 minutes
# and every collect in that window fails (seen in training: 47-71 failed collects per stall). This module is loaded
# by MILES's rollout process (reward, filters), so raising that module constant here lets those collects wait the stall
# out; the per-trajectory agent processes never import this module. CLM_SESSION_REQUEST_TIMEOUT (seconds), default 600.
try:
    import miles.rollout.generate_utils.openai_endpoint_utils as _miles_oeu
    _miles_oeu._SESSION_REQUEST_TIMEOUT = float(os.environ.get("CLM_SESSION_REQUEST_TIMEOUT", "600"))
    print(f"[miles_hooks_clm] session request timeout = {_miles_oeu._SESSION_REQUEST_TIMEOUT:.0f} s", flush=True)
except ImportError:  # not inside MILES (local tests)
    pass

CMD = re.compile(r"<parameter=command>\n?(.*?)\n?</parameter>", re.S)
PEN_NO_TOOL, PEN_FORMAT = 0.3, 0.2


def penalty(meta: dict) -> float:
    stats = meta.get("harness_stats") or {}
    if not stats:
        return 0.0
    if int(stats.get("tool_calls") or 0) == 0:
        return PEN_NO_TOOL
    if int(stats.get("format_errors") or 0) > 0:
        return PEN_FORMAT
    return 0.0


async def _score(sample: Any, args: Any) -> float:
    r = await _score_llm(sample, args)          # judge 1/0; marks remove_sample for unmanaged / ungraded rollouts
    meta = sample.metadata
    if r < 1.0 and "exit_status" in meta:
        p = penalty(meta)
        meta["penalty"] = p
        return r - p
    meta["penalty"] = 0.0
    return r


async def reward_func(args: Any, samples: Any, **kwargs: Any) -> float | list[float]:
    import asyncio
    if isinstance(samples, list):
        return list(await asyncio.gather(*[_score(s, args) for s in samples]))
    return await _score(samples, args)


def _commands(sample: Any) -> list[str]:
    return [c.strip() for c in CMD.findall(str(getattr(sample, "response", "") or ""))]


def _hash(cmd: str) -> str:   # = run_mini.command_hash
    import hashlib
    return hashlib.sha1(cmd.strip().encode("utf-8")).hexdigest()


def is_edit_sample(sample: Any) -> bool:
    stats = (getattr(sample, "metadata", None) or {}).get("harness_stats") or {}
    cmds = _commands(sample)
    if "edit_hashes" in stats:   # full commands (2026-12-08); runs before that recorded 2000-character prefixes only
        edits = set(stats["edit_hashes"])
        return bool(cmds) and bool(edits) and all(_hash(c) in edits for c in cmds)
    edits = {c.strip() for c in stats.get("edit_commands", [])}
    return bool(cmds) and bool(edits) and all(c in edits for c in cmds)


# (non-embedding text-transformer parameters, full-attention layers, num_attention_heads * head_dim), from each
# model's config.json by the same formula; the 9B row equals the authors' kv_cache_flops.py constants.
MODEL_CONSTANTS = {"9B": (6_919_565_824, 8, 4096), "4B": (3_570_052_096, 8, 4096), "2B": (1_373_265_728, 6, 2048)}


def _model_constants() -> tuple[int, int, int]:
    name = os.environ.get("CLM_FLOPS_MODEL", "")
    if name not in MODEL_CONSTANTS:
        raise RuntimeError(f"CLM_FLOPS_MODEL must be one of {sorted(MODEL_CONSTANTS)} (got {name!r}): the efficiency "
                           "channel needs the trained model's constants")
    return MODEL_CONSTANTS[name]


def call_flops(prompt: int, reused: int, generated: int, constants: tuple[int, int, int]) -> float:
    n_body, n_full, width = constants
    p, r, g = float(prompt), float(min(reused, prompt)), float(generated)
    return 2 * n_body * (p - r + g) + 4 * n_full * width * (0.5 * (p * p - r * r) + g * p + 0.5 * g * g)


def trajectory_flops(rollout: list[Any], constants: tuple[int, int, int]) -> float:
    """Prefix-reuse FLOPs of one trajectory, call by call (samples are stored in call order): each
    call's prompt reuses its longest common prefix with the previous call's tokens (prompt + generated)."""
    total, prev = 0.0, None
    for s in rollout:
        tokens = list(getattr(s, "tokens", None) or [])
        n_resp = int(getattr(s, "response_length", 0) or 0)
        n_prompt = max(0, len(tokens) - n_resp)
        reused = 0
        if prev is not None:
            lim = min(len(prev), n_prompt)
            while reused < lim and prev[reused] == tokens[reused]:
                reused += 1
        total += call_flops(n_prompt, reused, n_resp, constants)
        prev = tokens
    return total


def _trajectory_key(s: Any, row: int) -> Any:
    return s.rollout_id if getattr(s, "rollout_id", None) is not None else getattr(s, "index", ("row", row))


def dynamic_sampling_filter(args: Any, samples: Any, **kwargs: Any):
    """--dynamic-sampling-filter-path: keep a prompt group only when the rewards of its VALID trajectories differ
    (the paper: "dynamic sampling that removes groups with no reward variation"). One value per trajectory, invalid
    (removed) trajectories left out -- they are not trained on. Rewards include the failure penalties, as trained."""
    from miles.rollout.filter_hub.base_types import FilterOutput, iter_samples
    by_traj: dict[Any, list[Any]] = {}
    for row, s in enumerate(iter_samples(samples)):
        by_traj.setdefault(_trajectory_key(s, row), []).append(s)
    def reward_of(s: Any) -> float:
        getter = getattr(s, "get_reward_value", None)
        return float(getter(args) if callable(getter) else s.reward)
    rewards = [reward_of(ss[0]) for ss in by_traj.values() if not any(getattr(s, "remove_sample", False) for s in ss)]
    if len(rewards) < 2:
        return FilterOutput(keep=False, reason="fewer_than_2_valid")
    mean = sum(rewards) / len(rewards)
    keep = math.sqrt(sum((r - mean) ** 2 for r in rewards) / (len(rewards) - 1)) > 1e-8
    return FilterOutput(keep=keep, reason=None if keep else f"zero_std_{round(rewards[0], 1)}")


def post_process_rewards(args: Any, samples: list[Any]) -> tuple[list[float], list[float]]:
    w_eff = float(os.environ.get("CLM_W_EFF", "0.25"))

    def reward_of(s: Any) -> float:
        getter = getattr(s, "get_reward_value", None)
        return float(getter(args) if callable(getter) else s.reward)

    raw = [reward_of(s) for s in samples]
    out = [0.0] * len(samples)
    constants = _model_constants()
    log = {"samples": len(samples), "trajectories": 0, "valid": 0, "groups_with_eff": 0, "editing_calls": 0,
           "trajectories_with_edits": 0, "credited_calls": 0, "a_eff_of_edited": [], "model": os.environ.get("CLM_FLOPS_MODEL")}
    groups: dict[Any, dict[Any, list[int]]] = {}
    for row, s in enumerate(samples):
        groups.setdefault(getattr(s, "group_index", None), {}).setdefault(_trajectory_key(s, row), []).append(row)
    std_norm = (getattr(args, "advantage_estimator", "grpo") in ("grpo", "gspo")
                and getattr(args, "grpo_std_normalization", True))
    for rollouts in groups.values():
        valid = [rows for rows in rollouts.values() if not any(getattr(samples[i], "remove_sample", False) for i in rows)]
        log["trajectories"] += len(rollouts)
        log["valid"] += len(valid)
        if not valid:
            continue
        rewards = [raw[rows[0]] for rows in valid]
        mean = sum(rewards) / len(rewards)
        centered = [r - mean for r in rewards]
        if std_norm and len(rewards) > 1:
            std = math.sqrt(sum(c * c for c in centered) / (len(rewards) - 1))
            if std > 0:
                centered = [c / (std + 1e-6) for c in centered]
        # efficiency channel
        ok = [rows for rows in valid
              if raw[rows[0]] >= 1.0 and (samples[rows[0]].metadata or {}).get("exit_status") == "Submitted"]
        a_eff: dict[int, float] = {}
        if len(ok) >= 2:
            log["groups_with_eff"] += 1
            flops = {id(rows): trajectory_flops([samples[i] for i in rows], constants) for rows in ok}
            m = sum(flops.values()) / len(flops)
            for rows in ok:
                a_eff[id(rows)] = max(-1.0, min(1.0, (m - flops[id(rows)]) / m)) if m > 0 else 0.0
                samples[rows[0]].metadata["flops"] = flops[id(rows)]
        for rows, value in zip(valid, centered):
            a = a_eff.get(id(rows), 0.0)
            edited = False
            for i in rows:
                edit = is_edit_sample(samples[i])
                meta = samples[i].metadata
                meta["a_eff"], meta["edit_turn"] = a, edit
                out[i] = value + (w_eff * a if edit else 0.0)
                edited |= edit
                log["editing_calls"] += edit
                log["credited_calls"] += bool(edit and a != 0.0)
            if edited:
                log["trajectories_with_edits"] += 1
                log["a_eff_of_edited"].append(round(a, 4))
    _write_log(log)
    return raw, out


def _write_log(record: dict) -> None:
    path = os.environ.get("CLM_EFF_LOG")
    if not path:
        return
    try:   # a log line must never stop training
        import json
        import time
        with open(path, "a") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}) + "\n")
    except Exception:  # noqa: BLE001
        pass

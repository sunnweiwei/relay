"""Training plug-ins of the connection layer (prototype 2026-12-24): only what a strategy's TRAINING needs beyond what
inference already gives, and only for the strategies that need it. A strategy without an entry gets none: MILES'
strict matching, the generic provenance and the shared trajectory reward (core.py) are all it needs.

  clm          A: the harness records which calls were edits (run_mini: free turns)   B: notes keeper (the paper
               keeps readouts in the history)   C: an edit call is a piece of its own   D: + efficiency channel on
               edit pieces (the paper's)
  acm          B: notes keeper -- pending: whether ACM's own design keeps old notices (MID_ACM_KEEPER=0 turns it off)
  autocompact  C: the summary Relay asks for right after the model's lone `echo "[compact]"` is trained (the paper
               trains the summary); a fallback threshold compaction's summary is not
  folding      C + D: FoldGRPO's process rewards (Context-Folding, Sun et al.; FoldAgent fold_agent.py and
               verl/trainer/ppo/core_algos.py): see `_fold_tags` and `_fold_rewards`
Picked by env RELAY_STRATEGY (falls back to AGENT_STRATEGY).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class Plugin:
    name: str
    keeper: bool = False                                   # B: put Relay's dropped notices back
    train_own: Callable[[Any], bool] | None = None         # C: which of Relay's own requests are trained
    alone: Callable[[Any], str | None] | None = None       # C: calls that are pieces of their own, with a tag
    annotate: Callable[[list, dict], None] | None = None   # C: extra per-sample metadata D needs
    rewards: Callable[[Any, list], tuple[list[float], list[float]]] | None = None   # D: replaces the generic one
    tags: Callable[[dict, dict], dict[int, str]] | None = None   # C: tags from the whole tree (instead of `alone`)
    group_tags: bool = False                              # C: consecutive calls with one tag share a piece


# ------------------------------------------------------------------------------------------------------------ clm
def _clm_alone(v) -> str | None:
    return "edit" if v.harness is not None and v.harness.get("edit") else None


def _per_call_prg(samples: list[Any], session_metadata: dict) -> list[list[int]]:
    """Per call in commit order (prompt P, reused prefix R, generated G): R = longest common prefix with the previous
    call's tokens (miles_hooks_nk's accounting, on the tree)."""
    nodes = {n["id"]: n for n in session_metadata["tree"]["nodes"]}
    where: dict[int, Any] = {}
    for s in samples:
        for nid in s.metadata["leaf"]["path_node_ids"]:
            if nodes[nid]["completion_span"][1] <= len(s.tokens) and nid not in where:
                where[nid] = s
    prg, prev = [], None
    for nid in sorted(nodes, key=lambda i: nodes[i]["seq"]):
        cs, ce = nodes[nid]["completion_span"]
        if nid in where:
            toks = where[nid].tokens[:ce]
            reused = 0
            if prev is not None:
                lim = min(len(prev), cs)
                while reused < lim and prev[reused] == toks[reused]:
                    reused += 1
            prev = toks
        else:
            parent = nodes[nid]["parent"]
            reused = min(nodes[parent]["completion_span"][1], cs) if parent is not None else 0
            prev = None
        prg.append([cs, reused, ce - cs])
    return prg


def _clm_annotate(samples: list, session_metadata: dict) -> None:
    prg = _per_call_prg(samples, session_metadata)
    for s in samples:
        s.metadata["mid_prg"] = prg


def _clm_rewards(args: Any, samples: list) -> tuple[list[float], list[float]]:
    import miles_hooks_clm as clm

    def flops(rollout: list, constants) -> float:
        for s in rollout:
            if (prg := (s.metadata or {}).get("mid_prg")) is not None:
                return sum(clm.call_flops(p, r, g, constants) for p, r, g in prg)
        raise RuntimeError("clm plug-in: no per-call accounting (mid_prg) on the samples")

    saved = clm.trajectory_flops, clm.is_edit_sample
    clm.trajectory_flops, clm.is_edit_sample = flops, lambda s: (s.metadata or {}).get("mid_tag") == "edit"
    try:
        return clm.post_process_rewards(args, samples)
    finally:
        clm.trajectory_flops, clm.is_edit_sample = saved


# ---------------------------------------------------------------------------------------------------- autocompact
def _summary_after_compact_signal(v) -> bool:
    """Relay's own request whose parent is a harness call whose only command is a lone echo of autocompact's signal
    (Relay's own grammar: conversation._echoed with autocompact.SIGNAL)."""
    if v.harness is not None or v.parent is None or v.parent.harness is None:
        return False
    from relay.strategies.autocompact import SIGNAL
    from relay.strategies.conversation import _echoed
    commands = v.parent.harness.get("commands") or []
    return len(commands) == 1 and _echoed([commands[0]], SIGNAL) is not None


# -------------------------------------------------------------------------------------------------------- folding
# FoldGRPO (FoldAgent's code, which the paper's model was trained with; `process_reward='[flat,scope]'` in its script):
# per-turn values p, used only when the run solved the task (score > 0):
#   main thread too long: the main context grew past half the limit -> p = -1 on every main turn except the turns
#     that open a branch or finish (FoldAgent: len(main) - init_len > 0.5 * response_length)
#   no branch at all -> p = -1 on every main turn, and (flat) the main sequence's reward is 0 instead of 1
#   a tool-call error in a branch -> p = -1 on the turn that caused it (here: a turn with no command, i.e. a format
#     error, or a branch inside a branch, which Relay answers "cannot branch")
#   scope: a judge's verdict on each branch (FoldAgent's judge_scope prompt, our training judge; miles_hooks_fold):
#     good +0.2 / fine 0 / otherwise -0.2 on every turn of the branch but its last, and (flat) the branch sequence's
#     reward 1 +- 0.2 (the last turn included). A branch closed without a return (Relay's folding_overflow=end) or
#     still open at the end is not judged (0): the harness's record has no message for it.
# and the token advantage (1 - |p|) * A + max(p, 0) * gmax + max(-p, 0) * gmin, A the sequence's normalized advantage,
# gmax / gmin the group's largest / smallest normalized advantage, at least +1 / at most -1 (core_algos.py).
# Which thread a call is on, from the tree: the first child path of a main call that opens a branch (a lone
# `echo "[branch] ..."`) is the branch; a later child of it is the main thread after the fold (a return, or Relay's
# folding_overflow=end closing it). Known gap: a branch rolled back on its very first step reads as main from there.
FOLD_SUBMIT = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
FOLD_PENALTY = "fold:-1"
FOLD_SCOPE_P = 0.2


def _fold_signal_text(commands: list[str]) -> str | None:
    """The echoed signal's text ("[branch] ..." / "[return] ..."), when the call's only command is a lone echo of it."""
    if len(commands) != 1:
        return None
    from relay.strategies.conversation import _echoed
    from relay.strategies.folding import SIGNAL
    return _echoed([commands[0]], SIGNAL)


def _fold_signal(commands: list[str]) -> str | None:
    """"branch" / "return" when the call's only command is a lone echo of folding's signal (Relay's own grammar)."""
    if len(commands) != 1:
        return None
    from relay.strategies.conversation import _echoed
    from relay.strategies.folding import SIGNAL
    found = _echoed([commands[0]], SIGNAL)
    return SIGNAL.match(found).group(1) if found else None


def _signal_body(text: str) -> str:
    from relay.strategies.folding import SIGNAL
    m = SIGNAL.match(text)
    return m.group(2).strip() if m else ""


def _fold_info(views: dict) -> dict:
    """Per harness call: its thread (main / branch) and its p; and the trajectory's branch count and main growth."""
    calls = sorted((v for v in views.values() if v.harness is not None), key=lambda v: v.node["seq"])
    thread: dict[int, str] = {}
    opener: dict[int, int] = {}          # branch-opening main call -> its first child (the branch)
    for v in calls:
        p = v.parent
        while p is not None and p.harness is None:   # (Relay's own requests in between: none in folding)
            p = p.parent
        nid = v.node["id"]
        if p is None:
            thread[nid] = "main"
        elif p.node["id"] in opener:
            thread[nid] = "branch" if opener[p.node["id"]] == nid else "main"
        else:
            thread[nid] = thread[p.node["id"]]
        if thread[nid] == "main" and _fold_signal(v.harness.get("commands") or []) == "branch":
            opener[nid] = None             # its first child, once it comes
        for b, first in list(opener.items()):
            if first is None and p is not None and p.node["id"] == b and b != nid:
                opener[b] = nid
                thread[nid] = "branch"
    # the branches in order: their opening call, their calls, the assigned task and the returned message
    order = sorted(b for b in opener)
    branch_of: dict[int, int] = {}
    for v in calls:
        p = v.parent
        while p is not None and p.harness is None:
            p = p.parent
        nid = v.node["id"]
        if thread[nid] == "branch":
            branch_of[nid] = order.index(p.node["id"]) if p.node["id"] in opener else branch_of[p.node["id"]]
    branches = []
    for k, b in enumerate(order):
        mine = [v for v in calls if branch_of.get(v.node["id"]) == k]
        text = _fold_signal_text(views[b].harness.get("commands") or []) or ""
        ret = next((v for v in mine if _fold_signal(v.harness.get("commands") or []) == "return"), None)
        branches.append({"open": b, "calls": [v.node["id"] for v in mine], "task": _signal_body(text),
                         "message": _signal_body(_fold_signal_text(ret.harness["commands"]) or "") if ret else None})
    main = [v for v in calls if thread[v.node["id"]] == "main"]
    grown = (main[-1].node["num_tokens"] - calls[0].node["completion_span"][0]) if main and calls else 0
    limit = float(os.environ.get("MID_FOLD_LIMIT", "32768"))
    too_long, no_branch = grown > 0.5 * limit, not opener
    p: dict[int, float] = {}
    for v in calls:
        nid, commands = v.node["id"], v.harness.get("commands") or []
        signal = _fold_signal(commands)
        if thread[nid] == "main":
            finish = any(FOLD_SUBMIT in c for c in commands)
            if no_branch or (too_long and signal != "branch" and not finish):
                p[nid] = -1.0
        elif not commands or signal == "branch":
            p[nid] = -1.0
    return {"thread": thread, "p": p, "branches": len(opener), "branch_list": branches, "branch_of": branch_of,
            "grown": grown, "too_long": too_long, "no_branch": no_branch}


def _fold_tags(views: dict, session_metadata: dict) -> dict[int, str]:
    """fold:-1 on a penalised call; fold:b<k> on the other calls of branch k, fold:b<k>:end on its last call (no scope
    value there); main calls without a penalty untagged."""
    info = _fold_info(views)
    tags = {}
    for k, b in enumerate(info["branch_list"]):
        for nid in b["calls"]:
            tags[nid] = f"fold:b{k}:end" if nid == b["calls"][-1] else f"fold:b{k}"
    tags.update({nid: FOLD_PENALTY for nid in info["p"]})
    return tags


def _fold_annotate(samples: list, session_metadata: dict) -> None:
    from mid_core import call_views
    info = _fold_info(call_views(session_metadata))
    for s in samples:
        threads = {info["thread"].get(n) for n in s.metadata.get("mid_calls", [])}
        branch = {info["branch_of"].get(n) for n in s.metadata.get("mid_calls", [])}
        s.metadata["mid_fold"] = {"p": -1.0 if s.metadata.get("mid_tag") == FOLD_PENALTY else 0.0,
                                  "thread": threads.pop() if len(threads) == 1 else "mixed",
                                  "branch": branch.pop() if len(branch) == 1 else None,
                                  "end": str(s.metadata.get("mid_tag") or "").endswith(":end"),
                                  "no_branch": info["no_branch"], "branches": info["branches"],
                                  "grown": info["grown"], "too_long": info["too_long"],
                                  "judge": [{"task": b["task"], "message": b["message"]} for b in info["branch_list"]]}


def _fold_rewards(args: Any, samples: list) -> tuple[list[float], list[float]]:
    """FoldGRPO over the valid rollouts of each prompt group (see above); flat: a solved run with no branch scores 0."""
    import math
    flat = os.environ.get("MID_FOLD_FLAT", "1") == "1"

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
    for runs in groups.values():
        valid = [rows for rows in runs.values() if not any(getattr(samples[i], "remove_sample", False) for i in rows)]
        if not valid:
            continue
        scores = [raw[rows[0]] for rows in valid]           # one score per run (FoldAgent: deduplicated by gen_uid)
        mean = sum(scores) / len(scores)
        std = math.sqrt(sum((x - mean) ** 2 for x in scores) / (len(scores) - 1)) if len(scores) > 1 else 0.0
        adv: dict[int, float] = {}
        for rows in valid:
            for i in rows:
                fold = (samples[i].metadata or {}).get("mid_fold") or {}
                own = 0.0 if (flat and raw[i] > 0 and fold.get("no_branch")) else raw[i]
                if flat and raw[i] > 0 and fold.get("branch") is not None:   # the branch sequence: 1 +- 0.2
                    own = raw[i] + FOLD_SCOPE_P * _scope(fold, fold["branch"])
                a = own - mean
                adv[i] = a / (std + 1e-6) if std_norm and std > 0 else a
        gmax, gmin = max(max(adv.values()), 1.0), min(min(adv.values()), -1.0)
        for i, a in adv.items():
            fold = (samples[i].metadata or {}).get("mid_fold") or {}
            p = fold.get("p", 0.0)
            if p == 0.0 and fold.get("branch") is not None and not fold.get("end"):
                p = FOLD_SCOPE_P * _scope(fold, fold["branch"])
            p = p if raw[i] > 0 else 0.0                    # FoldAgent: process rewards only on solved runs
            out[i] = (1 - abs(p)) * a + max(p, 0.0) * gmax + max(-p, 0.0) * gmin
    return raw, out


def _scope(fold: dict, k: int) -> int:
    """Branch k's verdict (1 good / 0 fine or not judged / -1 otherwise), as the reward function stored it."""
    scope = fold.get("scope") or []
    return int(scope[k]) if k < len(scope) and scope[k] is not None else 0


PLUGINS: dict[str, Plugin] = {
    "clm": Plugin("clm", keeper=True, alone=_clm_alone, annotate=_clm_annotate, rewards=_clm_rewards),
    "acm": Plugin("acm", keeper=os.environ.get("MID_ACM_KEEPER", "1") == "1"),
    "autocompact": Plugin("autocompact", train_own=_summary_after_compact_signal),
    "folding": Plugin("folding", tags=_fold_tags, group_tags=True, annotate=_fold_annotate, rewards=_fold_rewards),
}


def plugin_for(name: str | None = None) -> Plugin:
    name = name if name is not None else os.environ.get("RELAY_STRATEGY") or os.environ.get("AGENT_STRATEGY") or ""
    return PLUGINS.get(name, Plugin(name or "none"))

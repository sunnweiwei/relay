"""Training plug-ins of the connection layer (prototype 2026-12-24): only what a strategy's TRAINING needs beyond what
inference already gives, and only for the strategies that need it. A strategy without an entry gets none: MILES'
strict matching, the generic provenance and the shared trajectory reward (core.py) are all it needs.

  clm          A: the harness records which calls were edits (run_mini: free turns)   B: notes keeper (the paper
               keeps readouts in the history)   C: an edit call is a piece of its own   D: + efficiency channel on
               edit pieces (the paper's)
  acm          B: notes keeper -- pending: whether ACM's own design keeps old notices (MID_ACM_KEEPER=0 turns it off)
  autocompact  C: the summary Relay asks for right after the model's lone `echo "[compact]"` is trained (the paper
               trains the summary); a fallback threshold compaction's summary is not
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


PLUGINS: dict[str, Plugin] = {
    "clm": Plugin("clm", keeper=True, alone=_clm_alone, annotate=_clm_annotate, rewards=_clm_rewards),
    "acm": Plugin("acm", keeper=os.environ.get("MID_ACM_KEEPER", "1") == "1"),
    "autocompact": Plugin("autocompact", train_own=_summary_after_compact_signal),
}


def plugin_for(name: str | None = None) -> Plugin:
    name = name if name is not None else os.environ.get("RELAY_STRATEGY") or os.environ.get("AGENT_STRATEGY") or ""
    return PLUGINS.get(name, Plugin(name or "none"))

"""The connection layer's generic part at positions C and D (prototype 2026-12-24). It knows no strategy.

    --session-sample-postprocessor-path  mid_core.postprocess
    --custom-reward-post-process-path    mid_core.post_process_rewards

C, postprocess: MILES' default_postprocess first (one sample per leaf of the session tree; a call shared by several
leaves is trained in the earliest one only). Then who made each call: a call is the HARNESS's iff its response_id is
one the harness received -- agent metadata `harness_responses`, from the harness's own record of the responses it got
(MILES documents response_id as exactly this join key). Every other call is a request of Relay's own (a summary, a
probe, a recall, a reflection, a sub-call), whatever strategy sent it and however it was built: it is masked out
unless the strategy's plug-in trains it. A sample is cut after its last trained call; one with none is dropped.
A plug-in may make some calls pieces of their own (clm: its edit calls, which get a bonus of their own).
No harness record at all -> the rollout's samples are removed (an unusable rollout, not a score of 0).

D, post_process_rewards: GRPO over the valid rollouts of a prompt group, every piece of a trajectory the same value
(miles_hooks.post_process_rewards); a plug-in may replace it (clm: + the efficiency channel).

Metadata per sample: mid_calls (trained node ids), mid_masked (Relay's own calls masked out), mid_tag (the plug-in's
tag of a one-call piece, else None), mid_stats (per session).
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from typing import Any

from mid_plugins import Plugin, plugin_for


def strict(stored: dict, new: dict) -> bool:
    """MILES' strict matcher under a dotted path of ours (--session-message-matcher mid_core.strict)."""
    from miles.utils.chat_template_utils.message_matcher_hub.funcs import strict_message_matches
    return strict_message_matches(stored, new)


def _dump(record: dict) -> None:
    """MID_DUMP (smoke tests): one JSON line per session / per reward batch, for reading trajectories and training
    sequences afterwards. Never stops training."""
    path = os.environ.get("MID_DUMP")
    if not path:
        return
    try:
        import json
        with open(path, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except Exception:  # noqa: BLE001
        pass


def _session_record(samples_in: list[Any], out: list[Any], session_metadata: dict, views: dict, st: dict,
                    tokenizer: Any) -> dict:
    """The tree (who made each call, what was added before it, what it generated) and the samples cut from it."""
    agent = session_metadata.get("agent") or {}
    first: dict[int, Any] = {}
    for smp in samples_in:
        for nid in smp.metadata["leaf"]["path_node_ids"]:
            if nid not in first and views[nid].node["completion_span"][1] <= len(smp.tokens):
                first[nid] = smp
    dec = tokenizer.decode if hasattr(tokenizer, "decode") else None

    def text(nid: int, a: int, b: int) -> str | None:
        if dec is None or nid not in first:
            return None
        t = dec(first[nid].tokens[a:b])
        return t if len(t) <= 900 else t[:500] + f" ...[{len(t) - 800} chars]... " + t[-300:]

    nodes = []
    for nid, v in views.items():
        cs, ce = v.node["completion_span"]
        pe = views[v.node["parent"]].node["completion_span"][1] if v.node["parent"] is not None else max(cs - 4000, 0)
        nodes.append({"id": nid, "parent": v.node["parent"], "rid": v.node.get("response_id"),
                      "who": "harness" if v.harness is not None else "relay",
                      "commands": [c[:200] for c in (v.harness or {}).get("commands", [])],
                      "edit": bool((v.harness or {}).get("edit")), "truncated": v.node.get("truncated"),
                      "added_before": text(nid, pe, cs), "completion": text(nid, cs, ce)})
    return {"kind": "session", "session_id": session_metadata.get("session_id"),
            "agent": {k: agent.get(k) for k in ("exit_status", "harness_calls", "reward", "answer")}
                     | {"responses": len(agent.get("harness_responses") or [])},
            "nodes": nodes,
            "samples": [{"leaf": x.metadata["leaf"]["node_id"], "path": x.metadata["leaf"]["path_node_ids"],
                         "calls": x.metadata.get("mid_calls"), "masked": x.metadata.get("mid_masked"),
                         "tag": x.metadata.get("mid_tag"), "tokens": len(x.tokens),
                         "response_length": x.response_length, "mask_on": int(sum(x.loss_mask or []))} for x in out],
            "stats": st}


@dataclass(frozen=True)
class CallView:
    """One model call as a plug-in sees it."""
    node: dict                    # MILES tree node (id, parent, seq, completion_span, response_id, turn_args, ...)
    harness: dict | None          # the harness's record of it (response_id, commands, edit, ...); None: Relay's own
    parent: "CallView | None"


def call_views(session_metadata: dict) -> dict[int, CallView] | None:
    agent = session_metadata.get("agent") or {}
    record = agent.get("harness_responses")
    if record is None:
        return None
    by_rid = {c["response_id"]: c for c in record if c.get("response_id")}
    views: dict[int, CallView] = {}
    for n in sorted(session_metadata["tree"]["nodes"], key=lambda n: n["seq"]):
        parent = views.get(n["parent"]) if n["parent"] is not None else None
        views[n["id"]] = CallView(n, by_rid.get(n.get("response_id")), parent)
    return views


_TOK: dict[str, Any] = {}


def _tokenizer() -> Any:
    """MILES calls the postprocessor as fn(leaf_samples, session_metadata): cutting a sample (strip_last_output_tokens
    re-decodes its response) needs the trained model's tokenizer, from env MID_TOKENIZER (or NK_TOKENIZER)."""
    path = os.environ.get("MID_TOKENIZER") or os.environ.get("NK_TOKENIZER", "")
    if path not in _TOK:
        if not path:
            raise RuntimeError("MID_TOKENIZER is not set: cutting samples needs the trained model's tokenizer")
        from transformers import AutoTokenizer  # in the MILES image
        _TOK[path] = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    return _TOK[path]


def _default_postprocess():
    from miles.rollout.session.v2.postprocessor_hub.default_postprocess import default_postprocess
    return default_postprocess


def postprocess(leaf_samples: list[Any], session_metadata: dict, tokenizer: Any = None,
                plugin: Plugin | None = None) -> list[Any]:
    samples = _default_postprocess()(leaf_samples, session_metadata)
    plugin = plugin or plugin_for()
    views = call_views(session_metadata)
    st = {"strategy": plugin.name, "leaves": len(samples), "calls": len(session_metadata["tree"]["nodes"]),
          "own": 0, "own_trained": 0, "pieces": 0, "tagged": {}, "dropped_samples": 0, "provenance": views is not None}
    if views is None:
        for s in samples:
            s.remove_sample = True
            s.metadata = {**s.metadata, "mid_stats": st}
        return samples
    st["own"] = sum(v.harness is None for v in views.values())

    def trained(v: CallView) -> bool:
        return v.harness is not None or bool(plugin.train_own and plugin.train_own(v))

    tags = plugin.tags(views, session_metadata) if plugin.tags else None   # (a plug-in that tags from the whole tree)

    def tag(v: CallView) -> str | None:
        if tags is not None:
            return tags.get(v.node["id"])
        return plugin.alone(v) if plugin.alone else None

    out: list[Any] = []
    counted: set[int] = set()
    for s in samples:
        resp0 = len(s.tokens) - s.response_length
        calls, masked = [], []          # (node id, mask start, mask end, end in tokens, tag)
        for nid in s.metadata["leaf"]["path_node_ids"]:
            v = views[nid]
            cs, ce = v.node["completion_span"]
            ms, me = max(cs - resp0, 0), min(ce - resp0, s.response_length)
            if me <= ms or not any(s.loss_mask[ms:me]):
                continue                 # truncated away, or trained in an earlier leaf
            if not trained(v):
                s.loss_mask[ms:me] = [0] * (me - ms)
                masked.append(nid)
                continue
            if v.harness is None and nid not in counted:
                st["own_trained"] += 1
            counted.add(nid)
            calls.append((nid, ms, me, min(ce, len(s.tokens)), tag(v)))
        if not calls:
            st["dropped_samples"] += 1
            continue
        pieces: list[list[tuple]] = []
        for c in calls:
            if plugin.group_tags:        # consecutive calls with the same tag share a piece
                if not pieces or pieces[-1][-1][4] != c[4]:
                    pieces.append([c])
                else:
                    pieces[-1].append(c)
            elif c[4] is not None or not pieces or pieces[-1][-1][4] is not None:
                pieces.append([c])
            else:
                pieces[-1].append(c)
        for k, piece in enumerate(pieces):
            p = s if k == len(pieces) - 1 else copy.deepcopy(s)
            end = piece[-1][3]
            if end < len(p.tokens):
                p.strip_last_output_tokens(len(p.tokens) - end, tokenizer if tokenizer is not None else _tokenizer())
                p.status = type(p.status).TRUNCATED if views[piece[-1][0]].node.get("truncated") else type(p.status).COMPLETED
            if len(pieces) > 1:
                mask = [0] * p.response_length
                for _, ms, me, _, _ in piece:
                    mask[ms:me] = [1] * (me - ms)
                p.loss_mask = mask
            one = piece[0][4] if len(piece) == 1 or plugin.group_tags else None
            if one is not None:
                st["tagged"][one] = st["tagged"].get(one, 0) + 1
            p.metadata = {**p.metadata, "mid_calls": [c[0] for c in piece], "mid_masked": masked, "mid_tag": one}
            out.append(p)
            st["pieces"] += 1
    for s in out:
        s.metadata["mid_stats"] = st
    if plugin.annotate and out:
        plugin.annotate(out, session_metadata)
    if os.environ.get("MID_DUMP"):
        try:
            _dump(_session_record(samples, out, session_metadata, views, st,
                                  tokenizer if tokenizer is not None else _tokenizer()))
        except Exception as e:  # noqa: BLE001
            _dump({"kind": "dump_error", "error": repr(e)[:300]})
    return out


def post_process_rewards(args: Any, samples: list[Any], plugin: Plugin | None = None) -> tuple[list[float], list[float]]:
    plugin = plugin or plugin_for()
    import miles_hooks
    raw, out = plugin.rewards(args, samples) if plugin.rewards is not None else miles_hooks.post_process_rewards(args, samples)
    if os.environ.get("MID_DUMP"):
        try:
            _, generic = miles_hooks.post_process_rewards(args, samples)
            _dump({"kind": "rewards", "strategy": plugin.name, "rows": [
                {"session_id": (s.metadata or {}).get("session_id"), "group": getattr(s, "group_index", None),
                 "calls": (s.metadata or {}).get("mid_calls"), "tag": (s.metadata or {}).get("mid_tag"),
                 "removed": bool(getattr(s, "remove_sample", False)), "raw": r, "out": o, "generic": g}
                for s, r, o, g in zip(samples, raw, out, generic)]})
        except Exception as e:  # noqa: BLE001
            _dump({"kind": "dump_error", "error": repr(e)[:300]})
    return raw, out

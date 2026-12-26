"""MILES' session server for offline tests (prototype 2026-12-24): MILES' OWN tree code (tree_trajectory.py: find_attach_point,
create_node), strict matcher and default_postprocess, loaded by file path without the miles package (its imports pull
in torch / sglang). Tokens are emulated one per message (the reply: one completion token), extending the parent's
tokens as TITO does; leaf samples are built as build_leaf_material builds them (prompt = the first call's prompt,
loss mask 1 on every completion of the path).
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

if not os.environ.get("MILES_ROOT"):
    raise SystemExit("set MILES_ROOT to a MILES checkout (its miles/rollout/session/v2 and message_matcher_hub are loaded)")
MILES = Path(os.environ["MILES_ROOT"])
_PKG = MILES / "miles"


def _stub(name: str) -> types.ModuleType:
    parts = name.split(".")
    for i in range(1, len(parts) + 1):
        n = ".".join(parts[:i])
        if n not in sys.modules:
            m = types.ModuleType(n)
            m.__path__ = []
            sys.modules[n] = m
    return sys.modules[name]


def _load(name: str, path: Path) -> types.ModuleType:
    _stub(name.rpartition(".")[0])
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class Sample:
    """The fields of miles.utils.types.Sample the session hooks use."""

    class Status(Enum):
        PENDING = "pending"
        COMPLETED = "completed"
        TRUNCATED = "truncated"
        ABORTED = "aborted"
        FAILED = "failed"

    def __init__(self, tokens, response_length, loss_mask, metadata):
        self.tokens, self.response_length, self.loss_mask, self.metadata = tokens, response_length, loss_mask, metadata
        self.reward, self.status, self.remove_sample = None, Sample.Status.COMPLETED, False
        self.group_index, self.index, self.rollout_id, self.response = None, None, None, ""

    def strip_last_output_tokens(self, n: int, tokenizer) -> None:   # = Sample.strip_last_output_tokens
        if n <= 0:
            return
        assert n <= self.response_length
        self.tokens = self.tokens[:-n]
        self.response_length -= n
        if self.loss_mask is not None:
            self.loss_mask = self.loss_mask[:-n]


hub = "miles.utils.chat_template_utils.message_matcher_hub"
_utils = _load(f"{hub}.utils", _PKG / "utils/chat_template_utils/message_matcher_hub/utils.py")
_funcs = _load(f"{hub}.funcs", _PKG / "utils/chat_template_utils/message_matcher_hub/funcs.py")
strict_message_matches = _funcs.strict_message_matches
sys.modules[hub].SessionMessageMatcher = _utils.SessionMessageMatcher
sys.modules[hub].strict_message_matches = strict_message_matches
_stub("miles.rollout.session.types").SessionRecord = object
_stub("miles.utils.types").Sample = Sample
_tree = _load("miles.rollout.session.v2.tree_trajectory", _PKG / "rollout/session/v2/tree_trajectory.py")
_post = _load("miles.rollout.session.v2.postprocessor_hub.default_postprocess",
              _PKG / "rollout/session/v2/postprocessor_hub/default_postprocess.py")
SessionTree = _tree.SessionTree
default_postprocess = _post.default_postprocess


@dataclass
class SessionServer:
    """One MILES session: every call is committed under the attach point MILES finds for its messages."""
    tree: Any = field(default_factory=SessionTree)
    vocab: dict[str, int] = field(default_factory=dict)

    def _tok(self, m: dict) -> int:
        from keeper_tree import strict_key
        return self.vocab.setdefault(strict_key(m), len(self.vocab))

    def call(self, messages: list[dict], reply: dict, response_id: str, turn_args: dict | None = None):
        attach = self.tree.find_attach_point(messages, message_matcher=strict_message_matches)
        parent = attach.node
        delta = list(messages[attach.matched_messages:]) + [reply]
        toks = list(parent.token_ids if parent is not None else []) + [self._tok(m) for m in delta]
        return self.tree.create_node(parent, delta_messages=delta, token_ids=toks,
                                     completion_span=(len(toks) - 1, len(toks)), committed_at=0.0,
                                     response_id=response_id, record=None, finish_reason="stop",
                                     turn_args=turn_args or {})

    def metadata(self, agent: dict) -> dict:
        nodes = [{"id": n.seq, "parent": n.parent.seq if n.parent is not None else None, "seq": n.seq,
                  "truncated": n.truncated, "completion_span": list(n.completion_span), "num_tokens": len(n.token_ids),
                  "response_id": n.response_id, "turn_args": n.turn_args} for n in self.tree.nodes]
        leaves = [{"node_id": l.seq, "path_node_ids": [n.seq for n in l.path_nodes()]} for l in self.tree.leaves()]
        return {"tree": {"nodes": nodes, "leaves": leaves}, "agent": agent}

    def leaf_samples(self) -> list[Sample]:
        out = []
        for leaf in self.tree.leaves():
            path = leaf.path_nodes()
            toks = list(leaf.token_ids)
            first = path[0].completion_span[0]
            mask = [0] * (len(toks) - first)
            for n in path:
                cs, ce = n.completion_span
                mask[cs - first:ce - first] = [1] * (ce - cs)
            out.append(Sample(toks, len(toks) - first, mask, {"leaf": {
                "node_id": leaf.seq, "parent": leaf.parent.seq if leaf.parent is not None else None,
                "path_node_ids": [n.seq for n in path], "response_id": leaf.response_id}}))
        return out

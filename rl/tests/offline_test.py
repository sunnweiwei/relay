"""Offline test of the connection layer for every Relay strategy. No GPU, no network.

One scripted trajectory per strategy runs through the real code: harness history --Relay Engine.prepare(strategy)-->
request --notes keeper (only where the strategy's plug-in asks for it)--> MILES' own session tree (find_attach_point)
--> leaf samples --> MILES' default_postprocess + mid_core.postprocess (C) --> mid_core.post_process_rewards (D).
Relay's own requests (summaries, probes, recalls) take the same path, as on the cluster (same URL, same session).

Checks, per strategy:
  1 leak      the keeper only ever puts back a notice Relay showed the model on an earlier HARNESS call of the same
              path; never a prompt of Relay's own requests
  2 breaks    a harness call starts a new path (does not hang under the previous harness call) exactly when Relay's
              request does not continue its previous one (keeper on: allowing the dropped trailing notice)
  3 notices   notices are put back only for strategies with the keeper plug-in
  4 own       every harness call is trained exactly once; a request of Relay's own is trained only where the plug-in
              says so (autocompact: the summary answering a lone [compact]); where each own request sits in the tree
  5 bonus     D differs from the generic shared reward only on clm's edit pieces

    MILES_ROOT=<a MILES checkout> python rl/tests/offline_test.py [--keeper-all] [strategy ...]
    (from the repository root, in an environment with Relay's dependencies; MILES itself is not imported as a package:
    miles_emu.py loads its session-tree, matcher and postprocessor modules by file path)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent          # rl/tests
RL = HERE.parent                                 # rl/
sys.path[:0] = [str(HERE), str(RL / "middle"), str(RL / "adapter"), str(RL.parent)]   # RL.parent: Relay's package
import miles_emu  # noqa: E402  (first: MILES' modules by path)
from scenarios import EXTERNAL, OWN_REPLY, SCRIPTS, settings_for, tool_call, tool_result, work  # noqa: E402
from keeper_tree import TreeKeeper, strict_key  # noqa: E402
from mid_plugins import Plugin, plugin_for  # noqa: E402
import mid_core as core  # noqa: E402

os.environ.setdefault("CLM_FLOPS_MODEL", "4B")
KEEPER_ALL = False     # --keeper-all: the keeper on for every strategy (checks 1, 2, 4 must still hold)
# name -> (strategy, script[, Relay settings on top of settings_for, the run must end at the limit]); besides one per
# strategy. folding_end and mem1_last are the papers' RL environments (Relay's opt-in settings for RL).
SCENARIOS = {
    "autocompact_fallback": ("autocompact", work(10)),
    "folding_end": ("folding", work(2) + [('echo "[branch] 2 :: look up Djedefre"', "branch")] + work(14, 2),
                    {"folding_overflow": "end"}, True),
    "mem1_last": ("mem1", work(10), {"mem1_keep": "last"}),
}



def model_reply(echo: dict) -> dict:
    """The reply as the model's server returns it: what the harness echoes back differs in wire-only ways."""
    out = {**echo, "content": echo.get("content") or None}
    if echo.get("tool_calls"):
        out["tool_calls"] = [{**c, "index": i} for i, c in enumerate(echo["tool_calls"])]
    return out


@dataclass
class Call:
    kind: str                      # harness | own
    raw: list[dict]                # as Relay sent it
    sent: list[dict]               # as forwarded to MILES
    node: Any
    keeper: str
    history: list[dict] | None = None   # harness calls: the harness's own messages
    reply: dict | None = None
    command: str = ""


@dataclass
class Traj:
    strategy: str
    calls: list[Call] = field(default_factory=list)
    server: Any = None
    harness_calls: list[dict] = field(default_factory=list)
    error: str = ""
    ended: str = ""                # the run ended at the limit (Relay refused a request as too long)


def run(name: str, script: list, plugin: Plugin, tag: str, extra: dict | None = None) -> Traj:
    tmp = Path(tempfile.mkdtemp(prefix=f"mid_{name}_"))
    os.environ["RELAY_HOME"] = str(tmp / "home")
    (tmp / "home").mkdir()
    (tmp / "home" / "settings.json").write_text(json.dumps(settings_for(name, tmp) | (extra or {})))
    from relay import settings as relay_settings
    relay_settings._cache = (None, {})
    from relay.core.engine import Engine
    from relay.harnesses import Harness
    from relay.protocols import OpenAIChat
    from relay.strategies import STRATEGIES
    from interceptor import MirrorInterceptor

    t = Traj(name, server=miles_emu.SessionServer())
    try:
        engine = Engine(STRATEGIES[name].from_settings(), window=32768)
    except Exception as e:  # noqa: BLE001
        t.error = f"strategy setup: {type(e).__name__}: {e}"
        return t
    keeper = TreeKeeper() if (plugin.keeper or KEEPER_ALL) else None
    mirror = MirrorInterceptor(str(tmp / "ctx"))
    ctx_dir = str(tmp / "ctx")

    def through(raw: list[dict], reply: dict, rid: str, turn_args: dict) -> tuple[list[dict], str, Any]:
        if keeper is None:
            sent, kind, rec = list(raw), "off", None
        else:
            sent, info, rec = keeper.rewrite(f"rollout-{tag}", raw)
            kind = info["kind"]
        node = t.server.call(sent, reply, rid, turn_args)
        if rec is not None:
            keeper.commit(rec, reply)
        return sent, kind, node

    def post(request: dict) -> tuple[int, dict]:
        rid = f"{tag}-own-{sum(c.kind == 'own' for c in t.calls)}"
        reply = {"role": "assistant", "content": OWN_REPLY}
        raw = request.get("messages", [])
        sent, kind, node = through(raw, reply, rid, {k: v for k, v in request.items() if k != "messages"})
        t.calls.append(Call("own", raw, sent, node, kind, reply=reply))
        if sum(c.kind == "own" for c in t.calls) > 60:
            raise RuntimeError("more than 60 own requests")
        return 200, {"id": rid, "object": "chat.completion", "model": "m",
                     "choices": [{"index": 0, "message": reply, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": len(json.dumps(raw)) // 4, "completion_tokens": 40, "total_tokens": 0}}

    history = [{"role": "system", "content": "You are a helpful assistant that can interact with a computer."},
               {"role": "user", "content": "Please answer this question: who succeeded Khufu as pharaoh?"}]
    for turn, (command, expected) in enumerate(script):
        body = {"model": "m", "messages": json.loads(json.dumps(history)),
                "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]}
        try:
            ex = engine.prepare(OpenAIChat(), Harness(), body, tenant=f"rollout-{tag}", post=post)
        except Exception as e:  # noqa: BLE001
            if "maximum context length" in str(e):  # refused as too long: the harness stops, the run ends
                t.ended = f"turn {turn}"
            else:
                t.error = f"turn {turn} prepare: {type(e).__name__}: {e}"
            break
        raw = ex.body["messages"]
        mirror.learn(ex.body)
        if "{mirror}" in command:
            if not mirror.learned:
                t.error = f"turn {turn}: no context file named in Relay's guidance"
                break
            command = command.replace("{mirror}", sorted(mirror.learned)[0])
        cid, rid = f"c{turn}", f"{tag}-h-{turn}"
        echo = tool_call(cid, command)
        sent, kind, node = through(raw, model_reply(echo), rid, {k: v for k, v in ex.body.items() if k != "messages"})
        t.calls.append(Call("harness", raw, sent, node, kind, history=body["messages"], reply=echo, command=command))
        engine.record(ex, sum(len(json.dumps(m)) for m in sent) // 4)
        # the harness runs the command; run_mini's free-turn rule: a context file changed, silent, exit 0
        before = snapshot(command, ctx_dir)
        if command.startswith("echo ") or expected == "edit":
            p = subprocess.run(["bash", "-c", command], capture_output=True, text=True)
            out, rc = p.stdout + p.stderr, p.returncode
        else:
            out, rc = f"[{command}] " + ("result line with page text about Khufu and the Fourth Dynasty. " * 80), 0
        changed = snapshot(command, ctx_dir) != before
        t.harness_calls.append({"response_id": rid, "commands": [command],
                                "edit": bool(before) and changed and not out.strip() and rc == 0})
        history += [echo, tool_result(cid, out, rc)]
    return t


def snapshot(command: str, ctx_dir: str) -> dict:
    out = {}
    roots = "|".join(re.escape(d) for d in {ctx_dir, os.path.realpath(ctx_dir)})
    for path in re.findall(rf"(?:{roots})/[^\s'\"`;|&<>)]+", command):
        try:
            out[path] = hashlib.sha1(Path(path).read_bytes()).hexdigest()
        except OSError:
            out[path] = None
    return out


# ----------------------------------------------------------------------------------------------------------- checks
def keys(msgs: list[dict]) -> list[str]:
    return [strict_key(m) for m in msgs]


def prefix(head: list[dict], body: list[dict]) -> bool:
    h, b = keys(head), keys(body)
    return len(h) <= len(b) and b[:len(h)] == h


def has_notice(c: Call) -> bool:
    """Relay appended a message of its own after the harness's last one (a notice for this request)."""
    return bool(c.raw) and c.raw[-1].get("role") == "user" and strict_key(c.raw[-1]) != strict_key(c.history[-1])


def check(t: Traj, plugin: Plugin) -> dict:
    hs = [c for c in t.calls if c.kind == "harness"]
    own = [c for c in t.calls if c.kind == "own"]
    fails: list[str] = []
    node_call = {c.node.seq: c for c in t.calls}
    # 1 leak: what the layer added to a request must be notices of earlier harness calls
    harness_notes = {strict_key(c.raw[-1]) for c in hs if has_notice(c)}
    own_prompts = {strict_key(c.raw[-1]) for c in own if c.raw}
    put_back = 0
    for c in t.calls:
        added = Counter(keys(c.sent)) - Counter(keys(c.raw))
        put_back += sum(added.values())
        if bad := [k for k in added if k not in harness_notes]:
            fails.append(f"1 leak: {c.kind} call node {c.node.seq} got {len(bad)} message(s) that are no harness notice")
        if any(k in own_prompts for k in added):
            fails.append(f"1 leak: node {c.node.seq} got a prompt of Relay's own request")
    # 2 breaks
    rows = []
    for k in range(1, len(hs)):
        a, b = hs[k - 1], hs[k]
        base = a.raw[:-1] if has_notice(a) else a.raw
        relay_continues = prefix(base + [a.reply], b.raw)
        kept_notice = prefix(a.raw + [a.reply], b.raw)
        expected = kept_notice or ((plugin.keeper or KEEPER_ALL) and relay_continues)
        parent = b.node.parent
        actual = parent is a.node
        where = "new root" if parent is None else f"under {node_call[parent.seq].kind} node {parent.seq}"
        cause = "" if actual else ("Relay rewrote the history" if not relay_continues else "Relay dropped its notice (no keeper)")
        rows.append((k, actual, where, cause))
        if expected != actual:
            fails.append(f"2 breaks: harness call {k}: expected {'join' if expected else 'break'}, MILES: {where}")
    # 3 notices only with the keeper plug-in
    if not (plugin.keeper or KEEPER_ALL) and put_back:
        fails.append(f"3 notices: {put_back} put back without the keeper plug-in")
    dropped = sum(1 for k in range(1, len(hs)) if has_notice(hs[k - 1]) and not prefix(hs[k - 1].raw + [hs[k - 1].reply], hs[k].raw))
    # 4 own requests: where they sit; who is trained
    agent = {"harness_responses": t.harness_calls, "exit_status": "Submitted", "reward": 1.0}
    meta = t.server.metadata(agent)
    samples = core.postprocess(t.server.leaf_samples(), meta, tokenizer="offline", plugin=plugin)
    views = core.call_views(meta)
    trained = Counter()
    for s in samples:
        resp0 = len(s.tokens) - s.response_length
        nodes = {n["id"]: n for n in meta["tree"]["nodes"]}
        for n in (nodes[i] for i in s.metadata["leaf"]["path_node_ids"]):   # spans are in their own path's tokens
            cs, ce = n["completion_span"]
            ms, me = cs - resp0, ce - resp0
            if 0 <= ms < me <= s.response_length and ce <= len(s.tokens) and any(s.loss_mask[ms:me]):
                trained[n["id"]] += 1
    for c in hs:
        if trained[c.node.seq] != 1:
            fails.append(f"4 own: harness node {c.node.seq} trained {trained[c.node.seq]} times")
    places = Counter()
    for c in own:
        want = 1 if plugin.train_own and plugin.train_own(views[c.node.seq]) else 0
        if trained[c.node.seq] != want:
            fails.append(f"4 own: own node {c.node.seq} trained {trained[c.node.seq]} times, plug-in says {want}")
        p = c.node.parent
        place = "own root" if p is None else f"under {node_call[p.seq].kind} call"
        if any(node_call[ch.seq].kind == "harness" for ch in c.node.children):
            place += ", a harness call continues it"
        places[place] += 1
    edits = [c for c in hs if any(h["response_id"] == c.node.response_id and h["edit"] for h in t.harness_calls)]
    return {"strategy": t.strategy, "keeper": plugin.keeper or KEEPER_ALL, "calls": len(hs), "own": len(own),
            "joined": sum(r[1] for r in rows), "rows": rows, "put_back": put_back, "dropped_notices": dropped,
            "keeper_kinds": dict(Counter(c.keeper for c in hs)), "own_places": dict(places),
            "own_trained": sum(trained[c.node.seq] for c in own), "edits": len(edits),
            "pieces": len(samples), "tagged": (samples[0].metadata["mid_stats"]["tagged"] if samples else {}),
            "samples": samples, "fails": fails, "error": t.error}


class Args:
    advantage_estimator, grpo_std_normalization, reward_key = "grpo", True, None


def check_bonus(results: list[dict], plugin: Plugin) -> list[str]:
    """5: one prompt group of the strategy's two trajectories, both solved; D vs the generic shared reward."""
    import miles_hooks
    samples = []
    for r_id, res in enumerate(results):
        for s in res["samples"]:
            s.group_index, s.rollout_id = 0, r_id
            samples.append(s)
    if not samples:
        return []
    _, out = core.post_process_rewards(Args(), samples, plugin=plugin)
    _, gen = miles_hooks.post_process_rewards(Args(), samples)
    differ = [s for s, a, b in zip(samples, out, gen) if abs(a - b) > 1e-9]
    fails = []
    if any(s.metadata.get("mid_tag") != "edit" for s in differ):
        fails.append("5 bonus: a sample that is no edit piece got a different reward")
    if differ and plugin.name != "clm":
        fails.append(f"5 bonus: {plugin.name} got shaped rewards")
    if plugin.name == "clm" and not differ:
        fails.append("5 bonus: clm's edit pieces got no efficiency term")
    results[0]["bonus_samples"] = len(differ)
    return fails


def strict_parity(t: Traj) -> list[str]:
    """strict_key equality == MILES' strict_message_matches, on every pair of messages the run produced."""
    msgs = [m for c in t.calls for m in (*c.sent[-4:], c.reply) if m is not None]
    bad = sum((strict_key(a) == strict_key(b)) != miles_emu.strict_message_matches(a, b) for a in msgs for b in msgs)
    return [f"strict_key differs from MILES' matcher on {bad} pairs"] if bad else []


def main(argv: list[str]) -> int:
    global KEEPER_ALL
    KEEPER_ALL = "--keeper-all" in argv
    names = [a for a in argv if not a.startswith("--")]
    summary, total_fails = [], 0
    for name in names or [*SCRIPTS, *SCENARIOS, *EXTERNAL]:
        strategy, script0, *rest = SCENARIOS.get(name, (name, SCRIPTS.get(name)))
        extra, ends = (rest[0] if rest else {}), (rest[1] if len(rest) > 1 else False)
        if name in EXTERNAL:
            print(f"\n=== {name}: SKIPPED ({EXTERNAL[name]})")
            summary.append({"strategy": name, "skipped": EXTERNAL[name]})
            continue
        plugin = plugin_for(strategy)
        results = []
        for i, script in enumerate((script0, script0 + work(1, 90))):
            t = run(strategy, script, plugin, f"{name}{i}", extra)
            res = check(t, plugin)
            res["fails"] += strict_parity(t) if i == 0 else []
            res["ended"] = t.ended
            if t.error:
                res["fails"].append(f"run: {t.error}")
            if bool(t.ended) != ends:
                res["fails"].append(f"run: expected the run {'to end at the limit' if ends else 'not to end'}; "
                                    f"it {'ended at ' + t.ended if t.ended else 'did not'}")
            results.append(res)
        fails = [f for r in results for f in r["fails"]] + check_bonus(results, plugin)
        r = results[0]
        print(f"\n=== {name}{'' if name == strategy else f' ({strategy})'}: keeper {'on' if r['keeper'] else 'off'}; {r['calls']} harness calls, joined "
              f"{r['joined']}/{max(r['calls'] - 1, 0)}; Relay's own requests {r['own']} ({r['own_places']}), trained "
              f"{r['own_trained']}; notices put back {r['put_back']}, Relay dropped its notice {r['dropped_notices']} times; "
              f"pieces {r['pieces']}, tagged {r['tagged']}, edits {r['edits']}; bonus samples {r.get('bonus_samples', 0)}"
              + (f"; ended at the limit, {r['ended']}" if r["ended"] else "")
              + (f"\n  ERROR: {r['error']}" if r["error"] else ""))
        print("  keeper:", r["keeper_kinds"])
        for k, joined, where, cause in r["rows"]:
            if not joined:
                print(f"  break before harness call {k}: {where} -- {cause}")
        for f in fails:
            print("  FAIL", f)
        total_fails += len(fails)
        summary.append({k: v for k, v in r.items() if k != "samples"} | {"fails": fails})
    mode = "_keeper_all" if KEEPER_ALL else ""
    out = Path(tempfile.gettempdir()) / f"relay_rl_offline_summary{mode}.json"
    out.write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str))
    print(f"\n{'ALL CHECKS PASS' if not total_fails else f'{total_fails} FAILURE(S)'}; summary -> {out}")
    return 1 if total_fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

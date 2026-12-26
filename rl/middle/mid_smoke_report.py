"""Report of one connection-layer smoke test (prototype 2026-12-25): reads the run dir's mid_dump.jsonl (mid_core's
MID_DUMP) and, for strategies with the keeper, relay/keeper.jsonl; prints per check what it found and MIDSMOKE PASS /
MIDSMOKE FAIL (exit code 0 / 1).

  python3 mid_smoke_report.py <run dir> <strategy>

  1 provenance  every response the harness received is a node of its session's tree (response ids match)
  2 trained     every harness call is trained exactly once (0 only when MILES cut it off: max-seq-len, truncated);
                a request of Relay's own only where the plug-in trains it (autocompact: right after a lone [compact])
  3 keeper      every notice the keeper put back came from a harness call, never from a request of Relay's own
  4 rewards     a reward differs from the generic shared one only on clm's edit pieces, or (folding) on the pieces a
                FoldGRPO process reward applies to (tag fold:...) of a solved run
Also printed: where the harness calls and Relay's own requests sit in the trees (the shape of the trajectories).
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

COMPACT = re.compile(r"""\s*echo(?:\s+-[neE]+)*\s+(["']?)\[compact\][^"'\n]*\1\s*""")


def main(run: Path, strategy: str) -> int:
    rows = [json.loads(l) for l in open(run / "mid_dump.jsonl")] if (run / "mid_dump.jsonl").exists() else []
    sessions = [r for r in rows if r["kind"] == "session"]
    rewards = [x for r in rows if r["kind"] == "rewards" for x in r["rows"]]
    fails, notes = [], []
    if not sessions:
        fails.append("no session records (mid_dump.jsonl missing or empty)")
    for e in (r for r in rows if r["kind"] == "dump_error"):
        notes.append(f"dump error: {e['error']}")
    harness_rids: set[str] = set()
    shape, own_place, cut = Counter(), Counter(), 0
    for s in sessions:
        nodes = {n["id"]: n for n in s["nodes"]}
        hs = sorted((n for n in s["nodes"] if n["who"] == "harness"), key=lambda n: n["id"])
        harness_rids |= {n["rid"] for n in hs}
        # 1 provenance
        if not s["stats"].get("provenance"):
            fails.append(f"1 session {s['session_id']}: no harness record (rollout dropped)")
        elif len(hs) != s["agent"]["responses"]:
            fails.append(f"1 session {s['session_id']}: {s['agent']['responses']} responses recorded by the harness, "
                         f"{len(hs)} found in the tree")
        # 2 trained
        times = Counter(c for x in s["samples"] for c in (x["calls"] or []))
        for n in hs:
            if times[n["id"]] > 1:
                fails.append(f"2 session {s['session_id']}: harness node {n['id']} trained {times[n['id']]} times")
            elif times[n["id"]] == 0:
                cut += 1
        for n in (n for n in s["nodes"] if n["who"] == "relay"):
            p = nodes.get(n["parent"])
            allowed = (strategy == "autocompact" and p is not None and p["who"] == "harness"
                       and len(p["commands"]) == 1 and COMPACT.fullmatch(p["commands"][0]) is not None)
            if times[n["id"]] > (1 if allowed else 0):
                fails.append(f"2 session {s['session_id']}: Relay's own node {n['id']} trained {times[n['id']]} times")
            if allowed and times[n["id"]] == 0:
                fails.append(f"2 session {s['session_id']}: the summary after [compact] (node {n['id']}) was not trained")
            own_place["root" if p is None else f"under a {p['who']} call"] += 1
            if allowed and times[n["id"]] == 1:
                own_place["trained (summary after [compact])"] += 1
        prev = None
        for n in hs:
            p = n["parent"]
            shape["root" if p is None else "under the previous harness call" if p == prev
                  else "under Relay's own call" if nodes[p]["who"] == "relay" else "under an earlier harness call"] += 1
            prev = n["id"]
    # 3 keeper
    trace = run / "relay" / "keeper.jsonl"
    if not trace.exists():
        trace = run / "keeper.jsonl"
    if trace.exists():
        krows = [json.loads(l) for l in open(trace)]
        by_sid: dict[str, list] = {}
        for r in krows:
            by_sid.setdefault(r["sid"], []).append(r)
        # a keeper session is a trained one when its responses are nodes of a dumped tree; the others are
        # trajectories MILES dropped (surplus ones aborted once enough groups were collected): never trained
        trained_sids = {sid for sid, rs in by_sid.items() if any(r.get("rid") in harness_rids for r in rs)}
        kt = [r for r in krows if r["sid"] in trained_sids]
        bad = [r for r in kt if any(x not in harness_rids for x in r.get("notes_from") or [])]
        if bad:
            fails.append(f"3 keeper: {len(bad)} request(s) of trained trajectories carry a notice of a call that is not the harness's")
        breaks = sum(1 for rs in by_sid.values() for i, r in enumerate(rs) if i and (r["kind"] == "new" or r.get("parent") != i - 1))
        dv = [r["diverge"] for r in krows if r.get("diverge")]
        if dv:
            pat = Counter((d["old"].split(":")[0], d["new"].split(":")[0], "same length" if d["new_len"] == d["prev_len"] + 2 else
                           "shorter" if d["new_len"] < d["prev_len"] else "longer") for d in dv)
            notes.append(f"breaks with a diagnosis: {len(dv)}; (old role, new role, length vs previous+reply): "
                         f"{dict(pat.most_common(6))}")
            for d in dv[:3]:
                notes.append(f"  e.g. at message {d['at']}: old {d['old'][:90]!r} -> new {d['new'][:90]!r}")
        notes.append(f"keeper: {len(by_sid)} sessions ({len(trained_sids)} trained, {len(by_sid) - len(trained_sids)} dropped by MILES), "
                     f"{dict(Counter(r['kind'] for r in krows))}, notices put back in total "
                     f"{sum(len(r.get('notes_from') or []) for r in kt)} (trained trajectories), no reply {sum(not r.get('reply') for r in krows)}; "
                     f"requests not continuing the previous one: {breaks}")
    events = run / "relay" / "events.jsonl"
    if not events.exists():
        events = run / "events.jsonl"
    if events.exists():
        notes.append(f"Relay changed the context (its event log) {sum(1 for _ in open(events))} times")
    # 4 rewards
    differ = [x for x in rewards if not x["removed"] and abs(x["out"] - x["generic"]) > 1e-9]
    if strategy == "folding":
        if bad := [x for x in differ if not str(x["tag"] or "").startswith("fold:") or not x["raw"] > 0]:
            fails.append(f"4 rewards: {len(bad)} shaped reward(s) outside the process-reward pieces of solved runs")
        print(f"  folding: {sum(x['tag'] == 'fold:-1' for x in rewards)} penalised pieces, {len(differ)} shaped "
              f"(solved runs); {sum(x['raw'] > 0 for x in rewards)} of {len(rewards)} rows solved")
    elif any(x["tag"] != "edit" for x in differ) or (differ and strategy != "clm"):
        fails.append(f"4 rewards: {len(differ)} shaped reward(s) outside clm's edit pieces")
    print(f"strategy {strategy}: {len(sessions)} sessions, {sum(len(s['nodes']) for s in sessions)} calls "
          f"({len(harness_rids)} harness, {sum(n['who'] == 'relay' for s in sessions for n in s['nodes'])} Relay's own), "
          f"{sum(len(s['samples']) for s in sessions)} training sequences, tagged "
          f"{dict(Counter(x['tag'] for s in sessions for x in s['samples'] if x['tag']))}")
    print(f"  harness calls: {dict(shape)}; not trained (cut off by MILES): {cut}")
    print(f"  Relay's own requests: {dict(own_place)}")
    print(f"  rewards: {len(rewards)} rows, {len(differ)} shaped (edit pieces)")
    for n in notes:
        print("  " + n)
    for f in fails:
        print("  FAIL " + f)
    print("MIDSMOKE PASS" if not fails else f"MIDSMOKE FAIL: {len(fails)} problem(s)")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), sys.argv[2]))

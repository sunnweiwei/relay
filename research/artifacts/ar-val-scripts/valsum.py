"""Summarize an evaluation over repeats: per task and arm, the mean score (with min-max over repeats), mean wall time
and mean cost; per arm, the mean over tasks. Scores: P4 by content (regrade_p4.py), P1 by ProgramBench's evaluator
(p1grade.py), the rest from the verifier. python3 valsum.py RUN_ROOT TASKS_DIR PREFIX   (runs RUN_ROOT/PREFIX*)"""
import glob, json, os, statistics as st, subprocess, sys
from collections import defaultdict
from datetime import datetime

root, tasks_dir, prefix = sys.argv[1], sys.argv[2], sys.argv[3]
here = os.path.dirname(os.path.abspath(__file__))
PRICE = (0.10, 0.01, 0.50)
ARM = {"oracle_summary": "native", "context_folding": "folding"}
content = {}
out = subprocess.run([sys.executable, f"{here}/regrade_p4.py", root, tasks_dir], capture_output=True, text=True).stdout
for line in out.splitlines():
    d = json.loads(line)
    content[(d["run"], d["arm"], d["task"])] = d["content_reward"]
p1 = {}
if os.path.exists(f"{root}/p1grade.jsonl"):
    for line in open(f"{root}/p1grade.jsonl"):
        if line.startswith("{") and '"run"' in line:
            d = json.loads(line)
            p1[(d["run"], d["arm"], d["task"])] = d["passed"] / d["total"] if d["total"] else 0.0
t = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00"))
cells = defaultdict(list)
for trial in sorted(glob.glob(f"{root}/{prefix}*/*/*/jobs/*/*__*")):
    run, arm, task = trial[len(root) + 1:].split("/")[:3]
    if not os.path.exists(f"{trial}/result.json"):
        continue
    r = json.load(open(f"{trial}/result.json"))
    key = (run, arm, task)
    if "__" in task:
        score = p1.get(key)
    elif key in content:
        score = content[key]
    else:
        score = ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    ae = r.get("agent_execution") or {}
    mins = (t(ae["finished_at"]) - t(ae["started_at"])).total_seconds() / 60 if ae.get("finished_at") else None
    tin = tc = tout = 0
    for f in glob.glob(f"{trial}/agent/codex-turn-*.jsonl"):
        for line in open(f):
            if '"turn.completed"' in line:
                u = json.loads(line).get("usage") or {}
                tin, tc, tout = max(tin, u.get("input_tokens", 0)), max(tc, u.get("cached_input_tokens", 0)), max(tout, u.get("output_tokens", 0))
    own = [0, 0, 0]
    ev = f"{root}/{run}/{arm}/{task}/relay/events.jsonl"
    if os.path.exists(ev):
        for line in open(ev):
            for u in json.loads(line).get("summary_usage") or []:
                own[0] += u.get("input_tokens") or 0; own[1] += (u.get("input_tokens_details") or {}).get("cached_tokens") or 0
                own[2] += u.get("output_tokens") or 0
    cost = ((tin - tc) * PRICE[0] + tc * PRICE[1] + tout * PRICE[2] + (own[0] - own[1]) * PRICE[0] + own[1] * PRICE[1] + own[2] * PRICE[2]) / 1e6
    cells[(ARM.get(arm, arm), task)].append(dict(score=score, mins=mins, cost=cost,
                                                 exception=(r.get("exception_info") or {}).get("exception_type")))
arms = ["native", "clm", "acm", "jev", "folding"]
tasks = sorted({k[1] for k in cells})
print("| task | " + " | ".join(arms) + " |\n|---|" + "---|" * len(arms))
for task in tasks:
    row = []
    for a in arms:
        xs = [x for x in cells.get((a, task), []) if x["score"] is not None]
        if not xs:
            row.append("—")
            continue
        sc = [x["score"] for x in xs]
        rng = f" [{min(sc):.2f}-{max(sc):.2f}]" if len(sc) > 1 else ""
        row.append(f"{st.mean(sc):.2f}{rng} {st.mean(x['mins'] or 0 for x in xs):.0f}m ${st.mean(x['cost'] for x in xs):.2f}")
    print(f"| {task} | " + " | ".join(row) + " |")
print()
for a in arms:
    per = [st.mean(x["score"] for x in cells[(a, task)] if x["score"] is not None) for task in tasks
           if any(x["score"] is not None for x in cells.get((a, task), []))]
    if per:
        n = sum(len(cells.get((a, task), [])) for task in tasks)
        print(f"{a:8} mean {st.mean(per):.3f} over {len(per)} tasks ({n} cells)")

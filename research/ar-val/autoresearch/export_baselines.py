"""Export the strategies' runs on the frozen dev set (runs/v9/val2-*, harness relay-arval4/5) for the research
environment, one directory per arm and task in the local experiment layout (result.json, grade/details.json, agent/,
relay/). Leaves out logins, Relay's key store and conversation map; strips the reasoning blobs (encrypted_content)
from the trace and gzips it.

python3 export_baselines.py OUT"""
import glob, gzip, json, os, shutil, sys
from datetime import datetime
from pathlib import Path

AR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AR / "autoresearch/local"))
os.environ["AR_CONFIG"] = str(AR / "autoresearch/local/config.json")
import grading  # noqa: E402

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("--runs", default="runs/v9/val2-*", help="run directories (glob, relative to ar-val)")
ap.add_argument("--tasks", default="tasks/val-frozen")
ap.add_argument("--p1", default="runs/v9/p1grade.jsonl", help="ProgramBench grades (jsonl), or a baseline json with per-task scores")
args = ap.parse_args()
OUT = args.out
TASKS = AR / args.tasks
ARMS = {"oracle_summary": "native", "clm": "clm", "acm": "acm", "jev": "jev", "context_folding": "folding"}
HOW = {
    "native": "Codex's own compaction (no Relay strategy: Codex itself at the 128K window); harness-side skill: the "
              "ContextBench paper's 'summary' skill for the task family, inserted into the instruction",
    "clm": "Relay's clm strategy (relay/strategies/clm.py) with clm_nudges=off, clm_guard=off (the paper's setting); "
           "harness-side skill: the paper's CLM skill inserted into the instruction (in your experiments no skill is "
           "inserted: everything the model is told comes from the strategy)",
    "acm": "Relay's acm strategy; harness-side skill: the paper's ACM skill",
    "jev": "Relay's jev strategy (compaction fallback at 75%); harness-side skill: the paper's 'summary' skill",
    "folding": "Relay's folding strategy; harness-side skill: the paper's context-folding skill",
}
if args.p1.endswith(".jsonl"):
    p1 = {(r["arm"], r["task"]): r for r in map(json.loads, open(AR / args.p1))}
else:  # (per-task scores of one native run, e.g. baseline-test.json)
    p1 = {("oracle_summary", t): {"passed": v["score"], "total": 1} for t, v in json.load(open(AR / args.p1))["tasks"].items()}


def strip(o):
    if isinstance(o, dict):
        return {k: ("<stripped>" if k == "encrypted_content" else strip(v)) for k, v in o.items()}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


rows = []
for cell in sorted(glob.glob(str(AR / args.runs / "*/*"))):
    cell = Path(cell)
    arm_raw, task = cell.parent.name, cell.name
    if arm_raw not in ARMS or not (TASKS / task).is_dir():
        continue
    arm = ARMS[arm_raw]
    trials = glob.glob(str(cell / "jobs/*/*__*"))
    if not trials:
        continue
    trial = Path(trials[0])
    d = OUT / arm / task
    shutil.rmtree(d, ignore_errors=True)
    (d / "agent").mkdir(parents=True)
    (d / "relay").mkdir()
    (d / "grade").mkdir()
    for f in trial.glob("agent/*.json*"):
        shutil.copy(f, d / "agent" / f.name)
    if (trial / "agent/context_snapshots").is_dir():
        shutil.copytree(trial / "agent/context_snapshots", d / "agent/context_snapshots")
    rel = cell / "relay"
    for f in ("relay.log", "events.jsonl", "settings.json"):
        if (rel / f).exists():
            shutil.copy(rel / f, d / "relay" / f)
    if (rel / "live_ctx").is_dir():
        shutil.copytree(rel / "live_ctx", d / "relay/live_ctx")
    if (rel / "trace.jsonl").exists():
        with open(rel / "trace.jsonl") as src, gzip.open(d / "relay/trace.jsonl.gz", "wt") as dst:
            for line in src:
                dst.write(json.dumps(strip(json.loads(line))) + "\n")
    if (cell / "skill.md").exists():
        shutil.copy(cell / "skill.md", d / "skill-inserted-by-harness.md")
    r = json.load(open(trial / "result.json"))
    ae = r.get("agent_execution") or {}
    stamp = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00"))
    minutes = round((stamp(ae["finished_at"]) - stamp(ae["started_at"])).total_seconds() / 60, 1) if ae.get("finished_at") else None
    stream = json.load(open(trial / "agent/interactive_stream.json")) if (trial / "agent/interactive_stream.json").exists() else {}
    res = {"arm": arm, "task": task, "how": HOW[arm], "minutes": minutes,
           "ended": (r.get("exception_info") or {}).get("exception_type") or "ok",
           "terminated_by": stream.get("terminated_by"), "ops_delivered": stream.get("n_ops_delivered"),
           "ops_total": stream.get("n_ops_total"), **grading.cost(trial / "agent", rel)}
    if (TASKS / task / "tests/gold.json").exists():
        g = grading.grade_answers(TASKS / task, trial / "agent")
    elif "__" in task:
        pr = p1.get((arm_raw, task)) or {}
        g = {"score": round(pr["passed"] / pr["total"], 4) if pr.get("total") else 0.0, "grader": "programbench",
             "passed": pr.get("passed"), "total": pr.get("total")}
        ev = Path(str(AR / args.p1).replace(".jsonl", "")) / cell.parents[1].name / arm_raw / task / f"{task}.eval.json"
        if ev.exists():
            shutil.copy(ev, d / "grade/programbench-eval.json")
    else:
        g = {"grader": "tickets", **json.load(open(trial / "verifier/details.json"))}
        g["score"] = round(g.pop("reward"), 4)
        if (trial / "verifier/pytest.txt").exists():
            shutil.copy(trial / "verifier/pytest.txt", d / "grade/pytest.txt")
    (d / "grade/details.json").write_text(json.dumps(g, indent=1))
    res.update({k: v for k, v in g.items() if k != "questions"})
    (d / "result.json").write_text(json.dumps(res, indent=1))
    rows.append(res)
    print(arm, task, res["score"], res["cost_usd"], minutes, flush=True)

prev = json.loads((OUT / "summary.json").read_text()) if (OUT / "summary.json").exists() else []
keys = {(r["arm"], r["task"]) for r in rows}
(OUT / "summary.json").write_text(json.dumps([r for r in prev if (r["arm"], r["task"]) not in keys] + rows, indent=1))

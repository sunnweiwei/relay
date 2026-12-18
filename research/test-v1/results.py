"""The test set's scores per slice, queue (harness-model) and arm, scored as v4 did, beside v4's own Codex + gpt-6-luna
cells for the same arms: TB and Science the share of tests passed (the denominator the most tests a task reported),
ProgramBench its official grade (programbench eval: passed / all tests; pb-grading/), LHTB and ContextBench Harbor's
reward, EdgeBench SForge's best score and CL-Bench its score, each normalised within the task over every cell shown
(min-max; EdgeBench's direction from the task, CL-Bench's higher-is-better; CL-Bench's scale is open, one task reaching
19). A cell with no score counts 0; "(n/m)" is scored over expected cells; "$" the mean list-price cost per cell
(cost.jsonl, its `incomplete` cells left out; none for v4, whose own count missed Codex's remote compactions).
python3 results.py > results.md   (rows: results.jsonl)"""

import glob
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
B = ROOT.parent
sys.path.insert(0, str(B / "relay-arval9/evals"))
from terminal_bench import tests  # noqa: E402  (v4's partial credit: the verifier's own report)

TASKS = json.loads((ROOT / "v4-tasks.json").read_text())
SLICES = {"tb": "tb", "science": "science", "pb": "pb", "lhtb": "lhtb", "edgebench": "edgebench", "cl": "cl",
          "cb": "contextbench", "cbns": "contextbench-noskill"}
NAMES = {"tb": "Terminal-Bench (pass rate)", "science": "Science (pass rate)", "pb": "ProgramBench (official tests passed)",
         "lhtb": "LHTB (reward)", "edgebench": "EdgeBench (best score, normalised per task)", "cl": "CL-Bench (score, normalised per task)",
         "cb": "ContextBench (reward)", "cbns": "ContextBench, no skill (reward)"}
CUSTOM = tuple(a for a in os.environ.get("CUSTOM_ARMS", "").split(",") if a)  # (auto-research's strategies, run with
# testq.py --arms LABEL=FILE: CUSTOM_ARMS=label,label adds their columns; Codex + gpt-6-luna's are in codex-gpt-6-luna/)
ARMS = ("native", "compaction", "clm", "folding") + CUSTOM
CB_ARMS = {"native": "base", "compaction": "summary", "folding": "context_folding", "clm": "clm"} | {a: a for a in CUSTOM}
QUEUES = ("codex-gpt-6-luna (v4)", "opencode-gpt-6-luna", "claude_code-gpt-6-luna", "codex-gpt-5.6-luna",
          "codex-gpt-6.1-terra", "codex-gpt-6.2-sol")
MINIMIZE = {t for t in TASKS["edgebench"]
            if json.load(open(B / f"edgebench-work/tasks/{t}.json")).get("judge", {}).get("score_direction") == "minimize"}


def harbor(cell: Path, slice_: str) -> tuple[float | None, tuple[int, int] | None]:
    found = sorted(cell.glob("*/jobs/*/*/result.json")) or sorted(cell.glob("jobs/*/*/result.json"))
    if not found:
        return None, None
    data = json.loads(found[-1].read_text())
    reward = ((data.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    return reward, tests(found[-1].parent / "verifier") if slice_ in ("tb", "science") else None


def test_cell(queue: str, slice_: str, arm: str, task: str) -> dict:
    root = ROOT / queue / slice_
    if slice_ in ("cb", "cbns"):
        cell = root / CB_ARMS[arm] / task
        reward, _ = harbor(cell, slice_)
        return {"score": reward}
    cell = root / arm / task
    if slice_ in ("tb", "science", "lhtb"):
        reward, passed = harbor(cell, slice_)
        return {"score": reward, "tests": passed}
    if slice_ == "pb":
        grades = list((ROOT / "pb-grading" / queue / arm / task).glob("*.eval.json"))
        if not grades:
            return {"score": None, "pending": (cell / arm).exists()}
        res = json.loads(grades[0].read_text()).get("test_results") or []
        return {"score": sum(t.get("status") == "passed" for t in res) / len(res) if res else 0.0}
    log = root / arm / f"{task}.log"
    text = log.read_text(errors="replace") if log.exists() else ""
    if slice_ == "cl":
        m = re.search(r"Score: (-?[0-9.]+)", text)
        return {"score": float(m.group(1)) if m else None}
    m = re.findall(r'"best_score": (-?[0-9.]+|null)', text)  # edgebench: the raw best, normalised later
    return {"best": float(m[-1]) if m and m[-1] != "null" else None, "done": '"runtime_seconds"' in text}


def v4_cells() -> dict:
    """v4's Codex + gpt-6-luna cells (audit4's rows), for the same arms."""

    bench = {"tb": "tb", "science": "science", "pb": "pb", "lhtb": "lhtb", "edgebench": "edgebench", "cl": "cl",
             "cb": "contextbench", "cbns": "contextbench-noskill"}
    rows = {}
    for f in ("sa.jsonl", "sd.jsonl", "sf.jsonl"):
        for line in open(B / "audit4" / f):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            for s, b in bench.items():
                if d.get("bench") != b:
                    continue
                arm = {v: k for k, v in CB_ARMS.items()}.get(d.get("arm"), d.get("arm")) if s in ("cb", "cbns") else d.get("arm")
                if arm in ARMS:
                    rows[s, arm, d.get("task")] = d
    return rows


def main() -> None:
    v4 = v4_cells()
    v4_edge_best = json.loads((ROOT / "v4-edgebench-best.json").read_text())["best"]
    pb_v4 = {}
    for f in glob.glob(str(B / "pb-grading-v4*/*/*/*.eval.json")):
        arm, task = Path(f).parts[-3], Path(f).parts[-2]
        res = json.load(open(f)).get("test_results") or []
        pb_v4[arm, task] = sum(t.get("status") == "passed" for t in res) / len(res) if res else 0.0
    rows = []
    for slice_, bench in SLICES.items():
        for task in TASKS[bench]:
            for arm in ARMS:
                for queue in QUEUES:
                    if queue.endswith("(v4)") and arm in CUSTOM:  # (a strategy run after v4: the test set's own cells)
                        cell = test_cell("codex-gpt-6-luna", slice_, arm, task)
                    elif queue.endswith("(v4)"):
                        d = v4.get((slice_, arm, task))
                        if d is None:
                            continue
                        cell = {"score": d.get("score")}
                        if slice_ in ("tb", "science") and d.get("tests"):
                            cell["tests"] = (d["tests"].get("passed"), d["tests"].get("tests"))
                        if slice_ == "pb":
                            cell["score"] = pb_v4.get((arm, task))
                        if slice_ == "edgebench":  # (audit4's score is best_pass_rate: the raw best from the cell's log)
                            cell = {"best": v4_edge_best.get(arm, {}).get(task), "done": True}
                        if slice_ == "cbns" and d.get("score") in (None, "None"):  # (v4 left it without a result: the
                            cell = test_cell("codex-gpt-6-luna", slice_, arm, task)  # cell run 11-30 to fill it)
                    else:
                        cell = test_cell(queue, slice_, arm, task)
                    rows.append({"slice": slice_, "task": task, "arm": arm, "queue": queue, **cell})
    # TB / Science: the share of tests passed, over the most tests the task ever reported
    most = defaultdict(int)
    for r in rows:
        if r.get("tests") and r["tests"][1]:
            most[r["slice"], r["task"]] = max(most[r["slice"], r["task"]], r["tests"][1])
    for r in rows:
        if r["slice"] in ("tb", "science"):
            r["score"] = (r["tests"][0] / most[r["slice"], r["task"]]) if r.get("tests") and most[r["slice"], r["task"]] else (
                0.0 if r.get("score") is not None else None)
    # EdgeBench and CL-Bench: min-max within each task, the bounds frozen in anchors.json (the cells of the frozen test
    # run, 11-26; recomputed 11-29 with v4's EdgeBench cells read as raw best scores), so that arms added later (auto-research's strategies) neither move the others' scores nor get
    # rescaled themselves: a later cell can score below 0 or above 1
    anchors = json.loads((ROOT / "anchors.json").read_text()) if (ROOT / "anchors.json").exists() else None
    fresh = {"edgebench": {}, "cl": {}}
    for task in TASKS["edgebench"]:
        cells = [r for r in rows if r["slice"] == "edgebench" and r["task"] == task]
        values = [r["best"] for r in cells if isinstance(r.get("best"), (int, float))]
        fresh["edgebench"][task] = [min(values), max(values)] if values else None
        lo_hi = anchors["edgebench"].get(task) if anchors else fresh["edgebench"][task]
        for r in cells:
            x = r.get("best")
            if not isinstance(x, (int, float)) or not lo_hi or lo_hi[1] == lo_hi[0]:
                r["score"] = 0.0 if r.get("done") else None
            else:
                y = (x - lo_hi[0]) / (lo_hi[1] - lo_hi[0])
                r["score"] = 1 - y if task in MINIMIZE else y
    for task in TASKS["cl"]:  # (higher is better)
        cells = [r for r in rows if r["slice"] == "cl" and r["task"] == task]
        values = [r["score"] for r in cells if r.get("score") is not None]
        fresh["cl"][task] = [min(values), max(values)] if values else None
        lo_hi = anchors["cl"].get(task) if anchors else fresh["cl"][task]
        for r in cells:
            if r.get("score") is not None:
                r["raw"] = r["score"]
                r["score"] = (r["raw"] - lo_hi[0]) / (lo_hi[1] - lo_hi[0]) if lo_hi and lo_hi[1] > lo_hi[0] else 0.0
    if not anchors:  # (the first run writes them: freeze by keeping the file)
        (ROOT / "anchors.json").write_text(json.dumps(fresh, indent=1))
    cost = {}
    for line in open(ROOT / "cost.jsonl"):
        c = json.loads(line)
        if c["status"] != "incomplete" and "cost" in c:  # (no cost: a cell not run, e.g. a custom arm on another queue)
            cost[c["queue"], c["slice"], c["arm"], c["task"]] = c["cost"]["total"]
    for r in rows:
        if (r["queue"], r["slice"], r["arm"], r["task"]) in cost:
            r["cost"] = cost[r["queue"], r["slice"], r["arm"], r["task"]]
    with open(ROOT / "results.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(__doc__.split("\n\n")[0].replace("\n", " "), "\n")
    score, spend = {}, {}  # (slice, queue, arm): mean score over the slice's tasks, mean $ per costed cell
    for slice_ in SLICES:
        n = len(TASKS[SLICES[slice_]])
        for queue in QUEUES:
            for arm in ARMS:
                got = [r for r in rows if r["slice"] == slice_ and r["queue"] == queue and r["arm"] == arm]
                if got:
                    score[slice_, queue, arm] = (sum(r["score"] for r in got if r.get("score") is not None) / n,
                                                 sum(r.get("score") is not None for r in got))
                costed = [r["cost"] for r in got if "cost" in r]
                if costed:
                    spend[slice_, queue, arm] = sum(costed) / len(costed)
    main = [k for k in SLICES if k != "cb"]  # (the main score leaves out ContextBench with the paper's skills: the
    # CLM authors' per-task recipes, CLM's own above all; ContextBench counts once, as cbns. Owner, 11-25)
    for title, keys in ((f"Main score: mean over {len(main)} slices (ContextBench without skills; with them left out)", main),
                        (f"Reference: mean over all {len(SLICES)} slices (ContextBench with skills too)", list(SLICES))):
        print(f"## {title}; and $ per cell (slices with a cost)\n")
        print("| queue | " + " | ".join(ARMS) + " |\n|---|" + "---|" * len(ARMS))
        for queue in QUEUES:
            cells = []
            for arm in ARMS:
                s = [score[k, queue, arm][0] for k in keys if (k, queue, arm) in score]
                c = [spend[k, queue, arm] for k in keys if (k, queue, arm) in spend]
                cells.append(f"{sum(s) / len(s):.3f}" + (f" · ${sum(c) / len(c):.2f} ({len(c)})" if c else ""))
            print(f"| {queue} | " + " | ".join(cells) + " |")
        print()
    for slice_ in SLICES:
        n = len(TASKS[SLICES[slice_]])
        print(f"## {NAMES[slice_]} — {n} tasks\n")
        print("| queue | " + " | ".join(ARMS) + " |\n|---|" + "---|" * len(ARMS))
        for queue in QUEUES:
            cells = []
            for arm in ARMS:
                if (slice_, queue, arm) not in score:
                    cells.append("—")
                    continue
                mean, k = score[slice_, queue, arm]
                c = spend.get((slice_, queue, arm))
                cells.append(f"{mean:.3f} ({k}/{n})" + (f" · ${c:.2f}" if c is not None else ""))
            print(f"| {queue} | " + " | ".join(cells) + " |")
        print()


if __name__ == "__main__":
    main()

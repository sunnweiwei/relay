"""Copy lab cells (a lab container's /workspace/exp/<job>/cells/<cell>) into the baselines layout:
OUT/<arm>/<task>/ with result.json, grade/, agent/, relay/ (trace gzipped, reasoning blobs stripped), cell.json; no
Codex home or pids. python3 export_lab_cells.py EXP_DIR OUT ARM JOB_GLOB [--rename OLD=NEW ...]"""
import argparse, glob, gzip, json, shutil
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("exp", type=Path)
p.add_argument("out", type=Path)
p.add_argument("arm")
p.add_argument("jobs", help="job directory glob under EXP_DIR")
p.add_argument("--rename", nargs="*", default=[])
p.add_argument("--screens", help="a copy of the lab's /cells (for the screenshots of GUI cells)")
p.add_argument("--repeats", action="store_true", help="one directory per run: OUT/<arm>/<task>/r<k>/ (repeated runs, "
               "e.g. the evaluation panel's reference runs), k from the cell name <task>-r<k> plus --offset")
p.add_argument("--offset", type=int, default=0, help="added to each run's k (runs already exported keep their numbers)")
a = p.parse_args()
ren = dict(x.split("=", 1) for x in a.rename)


def strip(o):
    if isinstance(o, dict):
        return {k: ("<stripped>" if k == "encrypted_content" else strip(v)) for k, v in o.items()}
    if isinstance(o, str) and o.startswith("data:image"):
        return "<image stripped: see the screenshots in work/screens/>"
    return [strip(v) for v in o] if isinstance(o, list) else o


rows = []
for cell in sorted(glob.glob(str(a.exp / a.jobs / "cells/*"))):
    cell = Path(cell)
    if not (cell / "result.json").exists():
        continue
    r = json.loads((cell / "result.json").read_text())
    task = ren.get(r["task"], r["task"])
    d = a.out / a.arm / task
    if a.repeats:
        d = d / f"r{int(cell.name.rsplit('-r', 1)[1]) + a.offset}"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    for sub in ("agent", "grade"):
        if (cell / sub).is_dir():
            shutil.copytree(cell / sub, d / sub)
    (d / "relay").mkdir()
    for f in ("relay.log", "events.jsonl", "custom_strategy.py", "settings.json"):
        if (cell / "relay" / f).exists():
            shutil.copy(cell / "relay" / f, d / "relay" / f)
    if (cell / "relay/trace.jsonl").exists():
        with open(cell / "relay/trace.jsonl") as src, gzip.open(d / "relay/trace.jsonl.gz", "wt") as dst:
            for line in src:
                dst.write(json.dumps(strip(json.loads(line))) + "\n")
    for f in (d / "agent/context_snapshots").glob("*.json"):  # (snapshots: images as placeholders too)
        f.write_text(json.dumps(strip(json.loads(f.read_text()))))
    shots = Path("/cells") / cell.parents[1].name / cell.name / "work/screens"
    if a.screens and (Path(a.screens) / cell.parents[1].name / cell.name / "work/screens").is_dir():
        shutil.copytree(Path(a.screens) / cell.parents[1].name / cell.name / "work/screens", d / "work/screens")
    r.update(task=task, arm=a.arm)
    (d / "result.json").write_text(json.dumps(r, indent=1))
    rows.append(r)
    print(a.arm, task, r.get("score"), r.get("cost_usd"), r.get("minutes"))
s = a.out / "summary.json"
prev = json.loads(s.read_text()) if s.exists() else []
keys = {(r["arm"], r["task"]) for r in rows}
s.write_text(json.dumps([x for x in prev if (x["arm"], x["task"]) not in keys] + rows, indent=1))

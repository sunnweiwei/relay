"""Independent check of research picks on the panel: each candidate against reference runs of the start strategy,
paired by task, with the board's 95% interval (bootstrap over tasks and each task's runs, as in local/panel.py) for
score and for cost.  python3 ind_compare.py --ref DIR [DIR ...] --cand LABEL=DIR[,DIR] ... [--ref2 DIR ...]
A DIR holds cells (any depth) with result.json; --ref2 adds a second reference set (e.g. older runs) shown separately
and pooled with --ref."""
import argparse, json, random, statistics as st
from pathlib import Path


def runs(dirs):
    out = {}
    for d in dirs:
        for f in Path(d).rglob("result.json"):
            try:
                r = json.loads(f.read_text())
            except ValueError:
                continue
            if r.get("score") is None or not r.get("task"):
                continue
            out.setdefault(Path(r["task"]).name, []).append((float(r["score"]), float(r.get("cost_usd") or 0)))
    return out


def interval(mine, ref, k, draws=4000):
    tasks = sorted(t for t in mine if t in ref)
    point = st.mean(st.mean(x[k] for x in mine[t]) - st.mean(x[k] for x in ref[t]) for t in tasks)
    rng, ds = random.Random(0), []
    for _ in range(draws):
        pick = [rng.choice(tasks) for _ in tasks]
        ds.append(st.mean(st.mean(rng.choice(mine[t])[k] for _ in mine[t]) - st.mean(rng.choice(ref[t])[k] for _ in ref[t])
                          for t in pick))
    ds.sort()
    return point, ds[int(0.025 * draws)], ds[int(0.975 * draws) - 1], tasks


p = argparse.ArgumentParser()
p.add_argument("--ref", nargs="+", required=True)
p.add_argument("--ref2", nargs="*", default=[])
p.add_argument("--cand", nargs="+", required=True)
a = p.parse_args()
refs = {"fresh start runs": runs(a.ref)}
if a.ref2:
    refs["older start runs"] = runs(a.ref2)
    refs["all start runs"] = runs(a.ref + a.ref2)
cands = {lab: runs(d.split(",")) for lab, d in (c.split("=", 1) for c in a.cand)}
for name, ref in refs.items():
    print(f"against {name} ({min(map(len, ref.values()))}-{max(map(len, ref.values()))} runs per task, "
          f"mean score {st.mean(st.mean(x[0] for x in v) for v in ref.values()):.3f}, "
          f"cost ${st.mean(st.mean(x[1] for x in v) for v in ref.values()):.3f}/task):")
    for lab, mine in cands.items():
        s, slo, shi, tasks = interval(mine, ref, 0)
        c, clo, chi, _ = interval(mine, ref, 1)
        rc = st.mean(st.mean(x[1] for x in ref[t]) for t in tasks)
        print(f"  {lab:14s} tasks {len(tasks)}  runs>={min(len(mine[t]) for t in tasks)}  "
              f"score {s:+.3f} [{slo:+.3f}, {shi:+.3f}]  cost {c:+.4f} [{clo:+.4f}, {chi:+.4f}] $/task ({(rc + c) / rc:.2f}x)")
print("\nper task (mean score over runs):")
allref = runs(a.ref + a.ref2)
for t in sorted(allref):
    line = f"  {t:24s} " + "  ".join(f"{n.split()[0]} {st.mean(x[0] for x in r[t]):.2f} (n={len(r[t])})" for n, r in refs.items() if t in r)
    line += "  | " + "  ".join(f"{lab} {st.mean(x[0] for x in m[t]):.2f} (n={len(m[t])})" for lab, m in cands.items() if t in m)
    print(line)

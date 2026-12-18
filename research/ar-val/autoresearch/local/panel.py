"""The evaluation panel, the board and two trajectory tools (exp eval / board / facts / tickets).

A single run of a long task is noisy: the same strategy on the same task can score 0.1 apart from one run to the next.
So versions are compared on a fixed panel of long tasks (config `panel`), each run several times, paired by task
against the start strategy's own repeated runs on the same tasks (/opt/ar/baselines/panel/<arm>/<task>/r<k>/):
`exp board` shows each version's mean difference with a 95% interval (bootstrap over tasks and runs). `exp facts` and
`exp tickets` look at why: what the model still saw at each turn, and which tickets or questions changed."""
from __future__ import annotations

import argparse, glob, hashlib, json, random, re, statistics as st
from pathlib import Path

CONF = json.loads(Path("/opt/ar/config.json").read_text())
EXP = Path("/workspace/exp")
PANEL = CONF.get("panel") or []
REF_ARM = CONF.get("reference_arm")
BASE = Path("/opt/ar/baselines")


def _runs(cells: list[Path]) -> dict[str, list[tuple[float, float]]]:
    """{task: [(score, cost), ...]} over the cells' result.json (finished ones only)."""
    out: dict[str, list[tuple[float, float]]] = {}
    for c in cells:
        try:
            r = json.loads((c / "result.json").read_text())
        except (OSError, ValueError):
            continue
        if r.get("score") is None:
            continue
        out.setdefault(r.get("task") or c.name.rsplit("-r", 1)[0], []).append((float(r["score"]), float(r.get("cost_usd") or 0)))
    return out


def reference() -> dict[str, list[tuple[float, float]]]:
    """The start strategy's runs on the panel tasks: the repeated panel runs plus the baseline run itself."""
    if not REF_ARM:
        return {}
    cells = [Path(p).parent for p in glob.glob(str(BASE / "panel" / REF_ARM / "*" / "r*" / "result.json"))]
    runs = _runs(cells)
    for t in PANEL:
        one = BASE / REF_ARM / t
        if (one / "result.json").exists() and not any((BASE / "panel" / REF_ARM / t).glob("r*")):
            runs.setdefault(t, []).extend(_runs([one]).get(t, []))
    return {t: v for t, v in runs.items() if t in PANEL}


def versions() -> dict[str, dict]:
    """Every version that has panel cells: {key: {"label", "runs": {task: [(score, cost)]}}}, keyed by commit (or the
    strategy file's hash for uncommitted ones), over all jobs."""
    out: dict[str, dict] = {}
    for jf in sorted(EXP.glob("*/job.json")):
        spec = json.loads(jf.read_text())
        v = spec.get("version") or {}
        commit = v.get("commit")
        if commit and commit != "uncommitted":
            key, label = commit, f"{commit[:10]} {v.get('subject', '')[:48]}"
        else:
            h = hashlib.sha1((jf.parent / "strategy.py").read_bytes()).hexdigest() if (jf.parent / "strategy.py").exists() else jf.parent.name
            key, label = "file:" + h, f"uncommitted {h[:8]} ({jf.parent.name})"
        cells = [jf.parent / "cells" / c["name"] for c in spec.get("cells", [])]
        for t, rs in _runs(cells).items():
            if t in PANEL:
                out.setdefault(key, {"label": label, "runs": {}})["runs"].setdefault(t, []).extend(rs)
    return out


def _interval(mine: dict, ref: dict, draws: int = 2000) -> tuple[float, float, float]:
    """Mean over the tasks both have of (version mean - reference mean), and a 95% bootstrap interval (tasks
    resampled, and each task's runs on both sides)."""
    tasks = [t for t in mine if t in ref and mine[t] and ref[t]]
    point = st.mean(st.mean(s for s, _ in mine[t]) - st.mean(s for s, _ in ref[t]) for t in tasks)
    rng, ds = random.Random(0), []
    for _ in range(draws):
        pick = [rng.choice(tasks) for _ in tasks]
        ds.append(st.mean(st.mean(rng.choice(mine[t])[0] for _ in mine[t]) - st.mean(rng.choice(ref[t])[0] for _ in ref[t])
                          for t in pick))
    ds.sort()
    return point, ds[int(0.025 * draws)], ds[int(0.975 * draws) - 1]


def cmd_board(a) -> None:
    ref = reference()
    if not PANEL or not ref:
        raise SystemExit("no panel or no reference runs in this lab")
    print(f"panel: {len(PANEL)} tasks; reference: the start strategy ({REF_ARM}), "
          f"{min(len(v) for v in ref.values())}-{max(len(v) for v in ref.values())} runs per task")
    sds = [st.stdev(s for s, _ in v) for v in ref.values() if len(v) > 1]
    if sds:
        print(f"run-to-run noise of the reference (sd of one run's score, per task): median {st.median(sds):.3f}, "
              f"max {max(sds):.3f}")
    ref_cost = {t: st.mean(c for _, c in v) for t, v in ref.items()}
    rows = []
    for key, v in versions().items():
        tasks = [t for t in v["runs"] if t in ref]
        if len(tasks) < (a.min_tasks or len(PANEL)):
            continue
        point, lo, hi = _interval(v["runs"], ref)
        cost = st.mean(st.mean(c for _, c in v["runs"][t]) for t in tasks)
        rcost = st.mean(ref_cost[t] for t in tasks)
        n = min(len(v["runs"][t]) for t in tasks)
        rows.append((point, f"{v['label']:62s} tasks {len(tasks)}/{len(PANEL)}  runs>={n}  "
                            f"score {point:+.3f} [{lo:+.3f}, {hi:+.3f}]{' *' if lo > 0 else ' -' if hi < 0 else '  '}  "
                            f"cost ${cost:.3f}/task ({cost / rcost:.2f}x)"))
    print("versions on the panel (score: mean difference from the reference, paired by task; * the interval is above 0):")
    for _, line in sorted(rows, reverse=True):
        print("  " + line)
    if a.tasks:
        print("\nper task (mean over runs; reference first):")
        for t in PANEL:
            line = f"  {t:28s} ref {st.mean(s for s, _ in ref.get(t, [(0, 0)])):.2f} (n={len(ref.get(t, []))})"
            for key, v in versions().items():
                if t in v["runs"]:
                    line += f" | {v['label'][:10]} {st.mean(s for s, _ in v['runs'][t]):.2f} (n={len(v['runs'][t])})"
            print(line)


def cmd_facts(a) -> None:
    """For each saved context (what the model saw at each step): its size and whether each pattern is in it."""
    cell = Path(a.cell)
    snaps = sorted((cell / "agent" / "context_snapshots").glob("*.json"))
    if not snaps:
        raise SystemExit(f"no context snapshots in {cell}/agent/context_snapshots")
    pats = [re.compile(p, re.I) for p in a.patterns]
    print("step  tokens  " + "  ".join(f"[{i}]" for i in range(len(pats))) + "   (patterns: " +
          "; ".join(f"[{i}] {p}" for i, p in enumerate(a.patterns)) + ")")
    last = None
    for f in snaps:
        d = json.loads(f.read_text())
        text = json.dumps(d.get("messages", d), ensure_ascii=False)
        tokens = d.get("tokens")
        drop = " <- smaller: the context was managed" if last and tokens and tokens < 0.8 * last else ""
        print(f"{d.get('step', f.stem):>4}  {tokens or '-':>6}  " + "  ".join(" yes" if p.search(text) else "  - " for p in pats) + drop)
        last = tokens


def _items(cell: Path) -> dict[str, float]:
    """A cell's graded items: tickets (result.json per_ticket) or questions (grade/details.json)."""
    try:
        r = json.loads((cell / "result.json").read_text())
    except (OSError, ValueError):
        return {}
    if r.get("per_ticket"):
        return {k: float(v) for k, v in r["per_ticket"].items()}
    try:
        d = json.loads((cell / "grade" / "details.json").read_text())
    except (OSError, ValueError):
        return {}
    return {q["qid"]: 1.0 if q.get("right") else 0.0 for q in d.get("questions", [])}


def cmd_tickets(a) -> None:
    """Per task, the tickets or questions whose mean outcome differs between two jobs (over their runs)."""
    def collect(job):
        out: dict[str, dict[str, list[float]]] = {}
        for c in sorted((EXP / job / "cells").glob("*")):
            r = c / "result.json"
            if not r.exists():
                continue
            task = json.loads(r.read_text()).get("task") or c.name.rsplit("-r", 1)[0]
            for k, v in _items(c).items():
                out.setdefault(task, {}).setdefault(k, []).append(v)
        return out
    A, B = collect(a.job_a), collect(a.job_b)
    for task in sorted(set(A) & set(B)):
        diffs = [(k, st.mean(A[task][k]), st.mean(B[task][k])) for k in sorted(set(A[task]) & set(B[task]))
                 if abs(st.mean(A[task][k]) - st.mean(B[task][k])) > 1e-9]
        if diffs:
            print(f"{task}: " + ", ".join(f"{k} {x:.2f}->{y:.2f}" for k, x, y in diffs))


def add_commands(sub) -> None:
    s = sub.add_parser("board", help="every version's panel results against the start strategy, with intervals")
    s.add_argument("--min-tasks", type=int, default=0, help="list versions with at least this many panel tasks (default all)")
    s.add_argument("--tasks", action="store_true", help="also each task's means")
    s.set_defaults(f=cmd_board)
    s = sub.add_parser("facts", help="whether patterns are still in what the model saw, step by step")
    s.add_argument("cell", help="a cell directory (/workspace/exp/<job>/cells/<cell>, or a baseline's)")
    s.add_argument("patterns", nargs="+", help="regular expressions (case-insensitive)")
    s.set_defaults(f=cmd_facts)
    s = sub.add_parser("tickets", help="the tickets or questions whose outcome differs between two jobs")
    s.add_argument("job_a")
    s.add_argument("job_b")
    s.set_defaults(f=cmd_tickets)

"""README.md for a baselines directory (OUT/<arm>/<task>/ with result.json; summary.json): what the arms are and a
score · cost · minutes table per task.  python3 baselines_readme.py BASELINES_DIR"""
import json, sys
from pathlib import Path

d = Path(sys.argv[1])
rows = {}
for r in d.glob("*/*/result.json"):
    x = json.loads(r.read_text())
    rows.setdefault(r.parent.name, {})[r.parent.parent.name] = x
arms = ["compaction", "clm", "folding"]


def panel_note() -> str:
    """The evaluation panel's repeated reference runs (panel/<arm>/<task>/r<k>/), with each task's spread."""
    import statistics as st
    out = []
    for arm_dir in sorted((d / "panel").glob("*")) if (d / "panel").exists() else []:
        for t in sorted(arm_dir.iterdir()):
            sc = [json.loads(r.read_text())["score"] for r in t.glob("r*/result.json")]
            if len(sc) > 1:
                out.append(f"| {arm_dir.name} | {t.name} | {len(sc)} | {st.mean(sc):.3f} | {st.stdev(sc):.3f} |")
    if not out:
        return ""
    return ("\n## Repeated runs on the evaluation panel\n\n`panel/<arm>/<task>/r<k>/`: the start strategy run several "
            "times on each panel task (r1 is the run above), the reference `exp board` pairs versions with. The spread "
            "is the standard deviation of one run's score.\n\n| arm | task | runs | mean | sd |\n|---|---|---|---|---|\n"
            + "\n".join(out) + "\n")
man = json.loads(Path("/usr0/home/weiweis/marl-root/ar-val/tasks/seed-final/manifest.json").read_text())
lines = ["| task | kind | " + " | ".join(arms) + " |", "|---|---|" + "---|" * len(arms)]
for t in sorted(rows, key=lambda t: (not man.get(t, {}).get("core"), man.get(t, {}).get("kind", ""), t)):
    cells = []
    for a in arms:
        x = rows[t].get(a)
        cells.append(f"{x['score']:.2f} · ${x.get('cost_usd') or 0:.3f} · {x.get('minutes') or 0:.0f}m" if x and x.get("score") is not None else "-")
    kind = man.get(t, {}).get("kind", "") + (" (core)" if man.get(t, {}).get("core") else "")
    lines.append(f"| {t} | {kind} | " + " | ".join(cells) + " |")
(d / "README.md").write_text(f"""# Baselines on the seed tasks

The three start strategies, run on every seed task in this lab's setup, one directory per arm and task
(`<arm>/<task>/`): `result.json` (score, cost at list price, minutes, how it ended, peak context, the strategy's own
calls), `grade/` (per ticket, question or check), `agent/context_snapshots/turn-*.json` (what the model saw at each
turn), `agent/codex-turn-*.jsonl` (each turn's commands, outputs and messages), `agent/interactive_stream.json`,
`relay/` (`relay.log`, `events.jsonl`, `trace.jsonl.gz`: every request as sent and as forwarded, reasoning blobs and
image data replaced by placeholders), and for screenshot sessions `work/screens/`. `summary.json` lists every cell.

Arms (all with Codex 0.167, gpt-6-luna, effort medium, the 128K window, no text inserted by the harness, each task's
own time limit: 45 minutes for the short probes, 2 hours for long tasks, 3 hours for the long backlogs):
- `compaction`: Relay's compaction at Codex's threshold (close to Codex's own); `/workspace/baselines` keeps the file
  it ran.
- `clm`: CLM as shipped in Relay (the clm start strategy).
- `folding`: context folding as shipped in Relay (the folding start strategy).

The program-rebuild tasks ran through the official harness (`exp run --remote`). One run per cell: the same strategy
varies from run to run (a few points on short tasks, more on long sessions). Run more repeats yourself when a
difference matters.

Score · cost · minutes per cell:

""" + "\n".join(lines) + "\n" + panel_note())
print(len(rows), "tasks")

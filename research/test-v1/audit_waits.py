"""Seconds each cell's Relay held its requests back on upstream 429s ("sending again in N s"), per queue and slice, and
the time-limited cells (tb science pb lhtb edgebench: 2 h agent time) where that wait passed 5 % of the budget.
python3 audit_waits.py"""
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LIMITED, BUDGET = {"tb", "science", "pb", "lhtb", "edgebench"}, 7200
wait = re.compile(r"sending again in ([\d.]+) s")
totals, flagged = defaultdict(lambda: [0, 0.0, 0]), []
for log in ROOT.glob("*-gpt-*/*/*/*/**/relay.log"):
    if ".failed-" in str(log):
        continue
    queue, slice_, arm, task = log.relative_to(ROOT).parts[:4]
    seconds = sum(float(m) for m in wait.findall(log.read_text(errors="replace")))
    row = totals[queue, slice_]
    row[0] += 1
    row[1] += seconds
    if seconds:
        row[2] += 1
    if slice_ in LIMITED and seconds > 0.05 * BUDGET:
        flagged.append((queue, slice_, arm, task, seconds))
print("| queue | slice | cells with a Relay | cells that waited | mean wait (s) |\n|---|---|---|---|---|")
for (queue, slice_), (n, s, k) in sorted(totals.items()):
    print(f"| {queue} | {slice_} | {n} | {k} | {s / n:.0f} |")
print(f"\n{len(flagged)} time-limited cells waited more than 5 % of their 2 h:")
for queue, slice_, arm, task, s in sorted(flagged, key=lambda r: -r[4]):
    print(f"  {queue}/{slice_}/{arm}/{task}: {s / 60:.0f} min")

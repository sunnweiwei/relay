"""Per queue and slice, the states of one arm's cells (status.result), e.g. arm_status.py arcomp q1 q2 ..."""
import sys, collections
sys.path.insert(0, "/usr0/home/weiweis/marl-root/relay-evals-2026-11/test-v1")
import status
arm, queues = sys.argv[1], sys.argv[2:]
for q in queues:
    line = []
    for s in ("tb", "science", "pb", "lhtb", "edgebench", "cl", "cbns"):
        d = status.ROOT / q / s / arm
        if not d.is_dir():
            continue
        c = collections.Counter(); bad = []
        for cell in sorted(p for p in d.iterdir() if p.is_dir() and ".failed-" not in p.name):
            st, note = status.result(s, cell); c[st] += 1
            if st in ("failed", "infra"): bad.append(f"{cell.name}: {note[:70]}")
        line.append(f"{s} " + "/".join(f"{k[:4]}{v}" for k, v in sorted(c.items())))
        for b in bad[:3]: line.append(f"   ! {s} {b}")
    print(q, " | ".join(l for l in line if not l.startswith("   !")))
    for l in line:
        if l.startswith("   !"): print(l)

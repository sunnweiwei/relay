#!/usr/bin/env bash
# The deliverable is kept and checked to load (the real evaluation, on benchmarks the agent never sees, runs apart),
# and the agent's research is saved: notes, every strategy file it wrote, its own tasks, and each experiment's results
# and grades (not the large traces, snapshots or screenshots).
mkdir -p /logs/verifier
cp /workspace/strategy.py /workspace/NOTES.md /logs/verifier/ 2>/dev/null
cd / && tar czf /logs/verifier/research.tar.gz --exclude='*/trace.jsonl' --exclude='*/context_snapshots' \
  --exclude='*/screens' --exclude='*/codex-home' --exclude='*.csv' --ignore-failed-read \
  workspace/NOTES.md workspace/*.py workspace/exp tmp/*.py tmp/*.md workspace/mytasks 2>/dev/null
git -C /workspace bundle create /logs/verifier/history.bundle --all 2>/dev/null  # (every version, also kept live
ls -la /logs/verifier/research.tar.gz /logs/verifier/history.bundle             #  in runs/research/<name>/history.git)
if PYTHONPATH=/opt/relay-src python3 /opt/ar/harness/check_strategy.py /workspace/strategy.py > /logs/verifier/check.txt 2>&1; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi

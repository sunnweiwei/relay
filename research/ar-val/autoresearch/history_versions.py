"""The candidate versions of one research run: every commit on main of runs/research/<name>/history.git (oldest first),
its strategy.py written to versions/<n>-<sha>.py, and versions.json (n, sha, time, subject) for evaluating them all and
drawing score and cost over the run.  python3 history_versions.py RUN_DIR"""
import json, subprocess, sys
from pathlib import Path

run = Path(sys.argv[1])
git = ["git", "--git-dir", str(run / "history.git")]
log = subprocess.run(git + ["log", "--reverse", "--format=%H%x09%cI%x09%s", "main"], capture_output=True, text=True,
                     check=True).stdout.splitlines()
out = run / "versions"
out.mkdir(exist_ok=True)
rows = []
for n, line in enumerate(log):
    sha, when, subject = line.split("\t", 2)
    code = subprocess.run(git + ["show", f"{sha}:strategy.py"], capture_output=True, text=True)
    if code.returncode:
        continue
    path = out / f"{n:03d}-{sha[:10]}.py"
    path.write_text(code.stdout)
    rows.append({"n": n, "sha": sha, "time": when, "subject": subject, "file": path.name})
(out / "versions.json").write_text(json.dumps(rows, indent=1))
print(f"{len(rows)} versions in {out}")

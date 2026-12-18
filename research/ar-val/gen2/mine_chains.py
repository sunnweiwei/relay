"""Find runs of consecutive first-parent commits in a repo where every commit that changes the package's code also
changes its tests (a "task" commit); commits touching neither (docs, CI, version bumps) may sit in between. Such a run
replays as one work session: each task commit becomes a request, graded by the tests it added.

python3 mine_chains.py REPO_DIR PKG_PATH TEST_PATH [--since 2021-01-01] [--min 8]"""
import argparse, subprocess

p = argparse.ArgumentParser()
p.add_argument("repo")
p.add_argument("pkg")
p.add_argument("tests")
p.add_argument("--since", default="2021-01-01")
p.add_argument("--min", type=int, default=8)
a = p.parse_args()

log = subprocess.run(["git", "-C", a.repo, "log", "--first-parent", "--reverse", f"--since={a.since}", "--numstat",
                      "--format=@@%H %ad %s", "--date=short", "HEAD"], capture_output=True, text=True).stdout
commits = []
for block in log.split("@@")[1:]:
    head, *lines = block.strip("\n").split("\n")
    sha, date, subject = head.split(" ", 2)
    src = tst = 0
    for l in lines:
        parts = l.split("\t")
        if len(parts) != 3 or not parts[2].endswith(".py"):
            continue
        add = int(parts[0]) if parts[0].isdigit() else 0
        if parts[2].startswith(a.tests):
            tst += add
        elif parts[2].startswith(a.pkg):
            src += add + (int(parts[1]) if parts[1].isdigit() else 0)
    commits.append({"sha": sha, "date": date, "subject": subject, "src": src, "tests": tst})

runs, cur = [], []
for c in commits:
    if c["src"] and not c["tests"]:
        if cur:
            runs.append(cur)
        cur = []
        continue
    cur.append(c)
if cur:
    runs.append(cur)
for r in sorted(runs, key=lambda r: -sum(1 for c in r if c["src"])):
    tasks = [c for c in r if c["src"] and 5 <= c["src"] <= 400]
    if len(tasks) < a.min:
        continue
    print(f"run {r[0]['date']}..{r[-1]['date']}: {len(tasks)} task commits, {sum(c['src'] for c in tasks)} src lines")
    for c in tasks[:40]:
        print(f"   {c['sha'][:9]} {c['date']} src {c['src']:4d} tests {c['tests']:4d}  {c['subject'][:90]}")

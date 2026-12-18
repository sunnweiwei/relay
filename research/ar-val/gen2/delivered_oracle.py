"""Can a perfect agent reach every graded test from the tickets it is given? The session's starting code with only the
DELIVERED tickets' commits applied in order (each commit's change to the package, `git diff sha^ sha -- PKG`), graded
like a cell. A ticket that will not apply, or a graded test below 1.0, points at a change the session never asked for
(a commit dropped for having no test of its own). Run on the host: builds the tree, then grades in ar-gen:3.
python3 delivered_oracle.py TASK_DIR REPO PKG [--src-root .] [--work DIR]"""
import argparse, json, shutil, subprocess
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("task", type=Path)
p.add_argument("repo", type=Path)
p.add_argument("pkg")
p.add_argument("--src-root", default=".")
p.add_argument("--work", type=Path, default=Path("/usr0/home/weiweis/marl-root/tmp/delivered-oracle"))
a = p.parse_args()
src = json.loads((a.task / "tests/source.json").read_text())
work = a.work / a.task.name
shutil.rmtree(work, ignore_errors=True)
app = work / "app"
shutil.copytree(a.task / "environment/app", app)
subprocess.run(["git", "init", "-q", str(app)], check=True)
failed = []
for t in src["tickets"]:
    diff = subprocess.run(["git", "-C", str(a.repo), "diff", f"{t['sha']}^", t["sha"], "--", a.pkg],
                          capture_output=True, text=True, check=True).stdout
    if not diff.strip():
        continue
    r = subprocess.run(["git", "-C", str(app), "apply", "--3way" if False else "--whitespace=nowarn", "-"], input=diff,
                       capture_output=True, text=True)
    if r.returncode:
        failed.append(t["ticket"])
        print(f"{t['ticket']} {t['sha'][:9]} does not apply: {r.stderr.strip()[:200]}")
grade = f"""
import sys; sys.path.insert(0, '/h')
from pathlib import Path
import grading
work = Path('/w/app')
env = {{'PYTHONPATH': str(work / '{a.src_root}')}}
r = grading.grade_tickets(Path('/task'), work, Path('/w/out'), 0, env)
pt = r.get('per_ticket') or {{}}
print('delivered-only score', round(r['score'], 3), 'below 1:', {{k: v for k, v in pt.items() if v < 1}})
"""
(work / "out").mkdir(exist_ok=True)
subprocess.run(["docker", "run", "--rm", "-v", f"{work}:/w", "-v", f"{a.task}:/task:ro",
                "-v", "/usr0/home/weiweis/marl-root/ar-val/autoresearch/local:/h:ro", "--entrypoint", "bash", "ar-gen:3",
                "-c", f"mkdir -p /opt/ar && cp /h/config.json /opt/ar/config.json; python3 -c \"{grade}\""])
print("tickets that did not apply:", failed)

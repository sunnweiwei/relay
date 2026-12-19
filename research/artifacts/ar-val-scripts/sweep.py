"""Run a set of cells (tasks x arms) at once over several logins. Upstream rate limits are per login (11-20: a
login with 6 P4 cells drew 9% 429s while another login's cell drew none), so every login gets a share and runs
up to --per-login cells at a time (one run-stream4.sh per login, --parallel = that cap); a login only queues
cells beyond its own cap. Tasks are dealt to logins whole (all arms of a task on one login), balancing the number
of cells. Results land in runs/$VERSION/<name>-<login>.

python3 sweep.py NAME TASKS_DIR --tasks T... --arms A... [--logins auth2 auth3 auth4 auth_personal]
                 [--per-login 6] [--repeat 1] [--version v9] [--port 28000] [--launcher ./run-stream4.sh] [--dry-run]"""
import argparse, os, subprocess
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("name")
p.add_argument("tasks_dir")
p.add_argument("--tasks", nargs="+", required=True)
p.add_argument("--arms", nargs="+", required=True)
p.add_argument("--logins", nargs="+", default=["auth2", "auth3", "auth4", "auth_personal"])
p.add_argument("--per-login", type=int, default=6)
p.add_argument("--version", default=os.environ.get("RUN_VERSION", "v9"))
p.add_argument("--port", type=int, default=28000)
p.add_argument("--launcher", default="./run-stream5.sh")
p.add_argument("--repeat", type=int, default=1, help="runs per cell (each in its own run directory)")
p.add_argument("--dry-run", action="store_true")
a = p.parse_args()

here = Path(__file__).resolve().parent
units = [(task, r) for r in range(a.repeat) for task in a.tasks]  # (each repeat is its own run directory)
shares = {login: [] for login in a.logins}
for unit in units:  # (the login with the fewest cells so far takes the next task)
    min(shares.values(), key=len).append(unit)
n = 0
for login, mine in shares.items():
    reps = sorted({r for _, r in mine})
    for r in reps:
        tasks = [t for t, rr in mine if rr == r]
        cells = len(tasks) * len(a.arms)
        par = max(1, round(a.per_login * len(tasks) / len(mine)))  # (the login's cap, shared by its runs)
        run = f"{a.name}-{login}" + (f"-r{r + 1}" if a.repeat > 1 else "")
        cmd = [a.launcher, run, "--arms", *a.arms, "--tasks", *tasks, "--parallel", str(min(cells, par)),
               "--port", str(a.port + 10 * n), "--no-skills"]
        n += 1
        env = dict(os.environ, RUN_VERSION=a.version, RUN_LOGIN=login, CB_TASKS=str(Path(a.tasks_dir).resolve()))
        print(f"{login}: {len(tasks)} tasks x {len(a.arms)} arms = {cells} cells, {min(cells, par)} at a time -> "
              f"runs/{a.version}/{run}")
        if not a.dry_run:
            log = open(here / "runs" / f"{run}.log", "w")
            subprocess.Popen(cmd, cwd=here, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

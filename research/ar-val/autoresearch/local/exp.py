#!/usr/bin/env python3
"""Experiments on your strategy, run here in this container (no limit on how many; cells run in parallel up to the
login's slots). Each cell: a Relay with the strategy file, the evaluated agent (Codex, gpt-6-luna) fed the task's
stream one message per turn, graded by the official rules.

  exp run [TASK ...] [--strategy FILE] [--repeat K] [--label L] [--model M] [--effort E] [--seconds S] [--wait]
        TASK: a seed task's name (`exp tasks`) or the path of a task directory of your own; default: the local core
        set (manifest.json "core"). Returns at once with the job id; the job runs in the background.
  exp wait JOB...      wait until the jobs are done (safe to interrupt and re-run: it never cancels anything)
  exp show JOB [--cells]   per task: mean [min-max] score, cost, minutes, how cells ended; --cells: every cell
  exp compare JOB...   the jobs side by side, per task
  exp ls               every job
  exp cancel JOB
  exp tasks            the dev tasks (and which run only on the host: `exp run --remote`)
  exp eval [--strategy F] [--repeat K]   the evaluation panel, each task K times (a version's evidence for the board)
  exp board [--tasks]  every version's panel results against the start strategy, paired by task, with 95% intervals
  exp facts CELL PATTERN...   whether each pattern is still in what the model saw, step by step
  exp tickets JOB_A JOB_B     the tickets or questions whose outcome differs between two jobs
  exp spend            list-price spend of all cells so far, the cap, slots in use
  exp run --remote ... the official harness on the host (Docker per cell, the strategy sandboxed; also runs the
                       program-rebuild tasks); see /workspace/README.md

A cell's files: /workspace/exp/<job>/cells/<task>-r<k>/: result.json, grade/details.json (per question or ticket),
agent/ (context_snapshots/turn-*.json: what the model saw at each turn; codex-turn-*.jsonl: each turn's events;
interactive_stream.json: which message went in which turn), relay/ (relay.log, events.jsonl, trace.jsonl: every
request as the harness sent it and as Relay forwarded it, custom_strategy.py), cell.json; the work directory the
model used: /cells/<job>/<task>-r<k>/work."""
from __future__ import annotations

import argparse, fcntl, json, os, statistics as st, subprocess, sys, threading, time, tomllib
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
CONF = json.loads(Path("/opt/ar/config.json").read_text())
EXP = Path("/workspace/exp")
TASKS = Path("/opt/ar/tasks")
SLOTS = Path("/opt/ar/run")


def jobs():
    return sorted(p.name for p in EXP.iterdir() if (p / "job.json").exists()) if EXP.exists() else []


def load(job):
    return json.loads((EXP / job / "job.json").read_text())


def cells(job):
    out = []
    for c in load(job)["cells"]:
        r = EXP / job / "cells" / c["name"] / "result.json"
        out.append({**c, **(json.loads(r.read_text()) if r.exists() else {}),
                    "state": "done" if r.exists() else "running" if (EXP / job / "cells" / c["name"] / "cell.json").exists() else "queued"})
    return out


def spent():
    total = 0.0
    for job in jobs():
        for c in cells(job):
            total += c.get("cost_usd") or 0.0
    return round(total, 2)


def logins():
    """The lab's logins (each with its own slots and quota stop line); those whose file is missing are left out."""
    ls = CONF.get("logins") or [{"name": "lab1", "path": CONF["login"], "stop": CONF["quota_stop_percent"]}]
    return [x for x in ls if Path(x["path"]).exists()]


PER = CONF.get("slots_per_login", CONF.get("slots", 6))


def quota(name=None):
    """A lab login's weekly quota used (%), from the newest rate-limit record of a cell that used it (None before any)."""
    files = sorted(EXP.glob("*/cells/*/rate_limits.json"), key=lambda p: p.stat().st_mtime) if EXP.exists() else []
    for f in reversed(files):
        try:
            if name and json.loads((f.parent / "cell.json").read_text()).get("login", "lab1") != name:
                continue
            return (json.loads(f.read_text()).get("rateLimits") or {}).get("primary", {}).get("usedPercent")
        except (ValueError, AttributeError, OSError):
            continue
    return None


def open_logins():
    return [x for x in logins() if (quota(x["name"]) or 0) < x["stop"]]


def stopped():
    """Why no new cell may start now, or None."""
    if spent() >= CONF["spend_cap_usd"]:
        return f"spend cap reached (${spent()} of ${CONF['spend_cap_usd']} at list price)"
    if not open_logins():
        return "every lab login's weekly quota is at its stop line (" + ", ".join(
            f"{x['name']} {quota(x['name'])}%/{x['stop']}%" for x in logins()) + ")"
    return None


def resolve(name: str) -> Path:
    p = Path(name)
    if p.is_dir():
        return p.resolve()
    if (TASKS / name).is_dir():
        return TASKS / name
    raise SystemExit(f"no task {name!r}: a dev task's name (exp tasks) or a task directory")


def version(strategy: Path) -> dict:
    """Which committed version a strategy file is (/workspace is a git repository; a commit is a candidate version):
    the newest commit on any branch whose strategy.py has this file's content, else "uncommitted" (the job keeps the
    file itself either way)."""
    def git(*args):
        return subprocess.run(["git", "-C", "/workspace", *args], capture_output=True, text=True).stdout.strip()
    blob = git("hash-object", str(strategy))
    for line in git("log", "--all", "--format=%H %s", "--", "strategy.py").splitlines():
        commit, _, subject = line.partition(" ")
        if git("rev-parse", f"{commit}:strategy.py") == blob:
            return {"commit": commit, "subject": subject}
    return {"commit": "uncommitted", "head": git("rev-parse", "HEAD") or None}


def reference(task: str) -> dict | None:
    """The start strategy's baseline on a seed task (config reference_arm; /workspace/baselines/<arm>/<task>)."""
    arm = CONF.get("reference_arm")
    path = Path("/opt/ar/baselines") / arm / task / "result.json" if arm else None
    return json.loads(path.read_text()) if path and path.exists() else None


def cmd_tasks(_):
    from grading import local_task
    man = json.loads((TASKS / "manifest.json").read_text()) if (TASKS / "manifest.json").exists() else {}
    for t in sorted(p for p in TASKS.iterdir() if p.is_dir()):
        m = man.get(t.name, {})
        where = "local" if not local_task(t) else "host only (exp run --remote)"
        if not local_task(t) and m.get("remote"):
            where += ", or --remote"
        toml = t / "task.toml"
        limit = int((tomllib.loads(toml.read_text()).get("agent") or {}).get("timeout_sec") or 2700) if toml.exists() else 2700
        print(f"  {t.name:32s} {m.get('kind', ''):18s} {m.get('speed', ''):6s} {limit // 60:4d} min  {'core ' if m.get('core') else '     '}{where}"
              + (f"  ({m['notes']})" if m.get("notes") else ""))


def cmd_run(a):
    from grading import local_task
    if a.remote:
        import remote
        return remote.run(a)
    if stopped():
        raise SystemExit(f"no new cells: {stopped()}")
    man = json.loads((TASKS / "manifest.json").read_text()) if (TASKS / "manifest.json").exists() else {}
    names = a.tasks or [t.name for t in sorted(p for p in TASKS.iterdir() if p.is_dir())
                        if not local_task(t) and man.get(t.name, {}).get("core", True)]  # (default: the local core set)
    tasks = [resolve(t) for t in names]
    for t in tasks:
        why = local_task(t)
        if why:
            raise SystemExit(f"{t}: cannot run locally: {why}")
    strategy = Path(a.strategy).resolve()
    check = subprocess.run([sys.executable, str(HERE / "check_strategy.py"), str(strategy), "--quick"], capture_output=True, text=True)
    if check.returncode:
        raise SystemExit("the strategy does not load or plan() fails (check-strategy):\n" + (check.stdout + check.stderr)[-3000:])
    stamp = datetime.now(timezone.utc).strftime("%m%d-%H%M%S")
    job = f"{stamp}-{a.label}" if a.label else stamp
    d = EXP / job
    (d / "cells").mkdir(parents=True)
    (d / "strategy.py").write_text(strategy.read_text())
    spec = {"id": job, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "strategy_source": str(strategy),
            "version": version(strategy), "model": a.model, "effort": a.effort, "seconds": a.seconds, "state": "running",
            "cells": [{"name": f"{t.name}-r{k}", "task": str(t), "rep": k} for t in tasks for k in range(1, a.repeat + 1)]}
    (d / "job.json").write_text(json.dumps(spec, indent=1))
    log = open(d / "runner.log", "ab")
    subprocess.Popen([sys.executable, str(HERE / "exp.py"), "_runner", job], stdout=log, stderr=log,
                     stdin=subprocess.DEVNULL, start_new_session=True)
    v = spec["version"]
    print(f"job {job}: {len(spec['cells'])} cells ({len(tasks)} tasks x {a.repeat}); strategy copied from {strategy} "
          f"({'commit ' + v['commit'][:10] if v['commit'] != 'uncommitted' else 'uncommitted changes'})")
    print(f"  exp wait {job}    exp show {job}")
    if a.wait:
        cmd_wait(argparse.Namespace(jobs=[job]))


def slot():
    """A free slot (an flock held for the cell's life) on a login still under its stop line: at most PER cells at once
    per login, over all jobs. Returns (slot index, lock, login)."""
    SLOTS.mkdir(parents=True, exist_ok=True)
    while True:
        for li, login in enumerate(logins()):
            if login not in open_logins():
                continue
            for k in range(PER):
                i = li * PER + k
                f = open(SLOTS / f"slot-{i}", "w")
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return i, f, login
                except OSError:
                    f.close()
        if stopped():
            return None, None, None
        time.sleep(2)


def runner(job):
    spec, d = load(job), EXP / job
    (d / "runner.pid").write_text(str(os.getpid()))

    def one(c):
        if (d / "cancelled").exists():
            return
        i, lock, login = slot()
        if lock is None:
            out = d / "cells" / c["name"]
            out.mkdir(parents=True, exist_ok=True)
            (out / "result.json").write_text(json.dumps({"task": Path(c["task"]).name, "ended": f"not run: {stopped()}", "score": None}))
            return
        try:
            if (d / "cancelled").exists():
                return
            if stopped():
                out = d / "cells" / c["name"]
                out.mkdir(parents=True, exist_ok=True)
                (out / "result.json").write_text(json.dumps({"task": Path(c["task"]).name, "ended": f"not run: {stopped()}", "score": None}))
                return
            cmd = [sys.executable, str(HERE / "cell.py"), c["task"], str(d / "strategy.py"), str(d / "cells" / c["name"]),
                   "--slot", str(i), "--login", login["path"], "--login-name", login["name"],
                   "--model", spec["model"], "--effort", spec["effort"]]
            if spec.get("seconds"):
                cmd += ["--seconds", str(spec["seconds"])]
            (d / "cells" / c["name"]).mkdir(parents=True, exist_ok=True)
            with open(d / "cells" / c["name"] / "cell.log", "ab") as log:
                p = subprocess.Popen(cmd, stdout=log, stderr=log)
                (d / "cells" / c["name"] / "pid").write_text(str(p.pid))
                p.wait()
        finally:
            lock.close()

    threads = [threading.Thread(target=one, args=(c,)) for c in spec["cells"]]
    for t in threads:
        t.start()
        time.sleep(0.5)
    for t in threads:
        t.join()
    spec = load(job)
    spec["state"] = "cancelled" if (d / "cancelled").exists() else "done"
    spec["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (d / "job.json").write_text(json.dumps(spec, indent=1))


def summary(job):
    by = {}
    for c in cells(job):
        by.setdefault(Path(c["task"]).name, []).append(c)
    rows = {}
    for t, cs in by.items():
        done = [c for c in cs if c["state"] == "done"]
        sc = [c["score"] for c in done if c.get("score") is not None]
        rows[t] = {"n": len(cs), "done": len(done), "scores": sc,
                   "mean": round(st.mean(sc), 3) if sc else None,
                   "cost": round(st.mean(c.get("cost_usd") or 0 for c in done), 3) if done else None,
                   "minutes": round(st.mean(c.get("minutes") or 0 for c in done), 1) if done else None,
                   "ended": sorted({str(c.get("terminated_by") or c.get("ended")) for c in done})}
    return rows


def cmd_eval(a):
    if not CONF.get("panel"):
        raise SystemExit("this lab has no evaluation panel")
    v = version(Path(a.strategy).resolve())
    tag = v["commit"][:10] if v["commit"] != "uncommitted" else "uncommitted"
    cmd_run(argparse.Namespace(tasks=list(CONF["panel"]), strategy=a.strategy, repeat=a.repeat,
                               label=a.label or f"eval-{tag}", model=CONF["model"], effort=CONF["effort"], seconds=0,
                               wait=False, remote=False))


def cmd_show(a):
    spec = load(a.job)
    rows = summary(a.job)
    v = spec.get("version") or {}
    print(f"job {a.job}: {spec['state']}  model {spec['model']}  ({spec['strategy_source']}, "
          f"{'commit ' + v['commit'][:10] + ' ' + v.get('subject', '')[:50] if v.get('commit') not in (None, 'uncommitted') else 'uncommitted'})")
    arm = CONF.get("reference_arm")
    for t, r in sorted(rows.items()):
        rng = f"[{min(r['scores']):.2f}-{max(r['scores']):.2f}]" if len(r["scores"]) > 1 else ""
        ref = reference(t)
        start = (f"   {arm} baseline {ref.get('score')} ${ref.get('cost_usd')}" if ref else "") if arm else ""
        print(f"  {t:32s} {r['done']}/{r['n']} done  score {r['mean'] if r['mean'] is not None else '-'} {rng}  "
              f"cost ${r['cost'] if r['cost'] is not None else '-'}  {r['minutes'] if r['minutes'] is not None else '-'} min  {','.join(r['ended'])}{start}")
    means = [r["mean"] for r in rows.values() if r["mean"] is not None]
    costs = [r["cost"] for r in rows.values() if r["cost"] is not None]
    if means:
        print(f"  mean over {len(means)} tasks: score {st.mean(means):.3f}  cost ${st.mean(costs):.3f}/task")
    if a.cells:
        for c in cells(a.job):
            print(f"    {c['name']:36s} {c['state']:8s} score {c.get('score')}  cost ${c.get('cost_usd')}  "
                  f"{c.get('minutes')} min  ops {c.get('ops_delivered')}/{c.get('ops_total')}  {c.get('terminated_by') or c.get('ended') or ''}")


def cmd_compare(a):
    rows = {j: summary(j) for j in a.jobs}
    tasks = sorted({t for r in rows.values() for t in r})
    print("task".ljust(32) + "".join(j[-22:].rjust(24) for j in a.jobs))
    for t in tasks:
        line = t.ljust(32)
        for j in a.jobs:
            r = rows[j].get(t)
            line += (f"{r['mean']:.2f} ${r['cost']:.3f}" if r and r["mean"] is not None else "-").rjust(24)
        print(line)


def cmd_wait(a):
    while True:
        states = {j: load(j)["state"] for j in a.jobs}
        if all(s != "running" for s in states.values()):
            break
        for j in a.jobs:
            cs = cells(j)
            print(f"{datetime.now(timezone.utc).strftime('%H:%M:%S')} {j}: {sum(c['state'] == 'done' for c in cs)}/{len(cs)} done, "
                  f"{sum(c['state'] == 'running' for c in cs)} running", flush=True)
        time.sleep(60)
    for j in a.jobs:
        cmd_show(argparse.Namespace(job=j, cells=False))


def cmd_ls(_):
    for j in jobs():
        spec, cs = load(j), cells(j)
        v = (spec.get("version") or {}).get("commit")
        print(f"  {j:36s} {spec['state']:9s} {sum(c['state'] == 'done' for c in cs)}/{len(cs)} cells  "
              f"{v[:10] if v and v != 'uncommitted' else v or ''}")


def cmd_cancel(a):
    d = EXP / a.job
    if load(a.job).get("remote"):
        raise SystemExit("a remote job runs on the host until it is done; ignore its results if you do not need them")
    (d / "cancelled").touch()
    for pid in d.glob("cells/*/pid"):
        if not (pid.parent / "result.json").exists():
            try:
                os.kill(int(pid.read_text()), 15)
            except (ProcessLookupError, ValueError):
                pass
    print(f"cancelling {a.job}")


def cmd_spend(_):
    busy = 0
    SLOTS.mkdir(parents=True, exist_ok=True)
    for i in range(PER * len(logins())):
        with open(SLOTS / f"slot-{i}", "w") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                busy += 1
    print(f"spent ${spent()} of ${CONF['spend_cap_usd']} (list price, all cells); slots in use {busy}/{PER * len(logins())}; "
          + "; ".join(f"login {x['name']}: weekly quota {quota(x['name'])}% used (new cells stop at {x['stop']}%)" for x in logins()))


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "_runner":
        return runner(sys.argv[2])
    if len(sys.argv) > 2 and sys.argv[1] == "_remote":
        import remote
        return remote.poll(sys.argv[2])
    p = argparse.ArgumentParser(prog="exp", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("tasks", nargs="*")
    r.add_argument("--strategy", default="/workspace/strategy.py")
    r.add_argument("--repeat", type=int, default=1)
    r.add_argument("--label", default="")
    r.add_argument("--model", default=CONF["model"])
    r.add_argument("--effort", default=CONF["effort"])
    r.add_argument("--seconds", type=int, default=0)
    r.add_argument("--wait", action="store_true")
    r.add_argument("--remote", action="store_true")
    r.set_defaults(f=cmd_run)
    for name, f in (("wait", cmd_wait), ("compare", cmd_compare)):
        s = sub.add_parser(name)
        s.add_argument("jobs", nargs="+")
        s.set_defaults(f=f)
    s = sub.add_parser("show")
    s.add_argument("job")
    s.add_argument("--cells", action="store_true")
    s.set_defaults(f=cmd_show)
    s = sub.add_parser("cancel")
    s.add_argument("job")
    s.set_defaults(f=cmd_cancel)
    for name, f in (("ls", cmd_ls), ("tasks", cmd_tasks), ("spend", cmd_spend)):
        sub.add_parser(name).set_defaults(f=f)
    e = sub.add_parser("eval", help="the evaluation panel, each task run --repeat times (default config panel_repeats)")
    e.add_argument("--strategy", default="/workspace/strategy.py")
    e.add_argument("--repeat", type=int, default=CONF.get("panel_repeats", 3))
    e.add_argument("--label", default="")
    e.set_defaults(f=cmd_eval)
    import panel
    panel.add_commands(sub)
    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()

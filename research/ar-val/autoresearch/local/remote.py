"""`exp run --remote`: dev tasks through the official harness on the host (the evaluation service: Docker per cell,
the strategy sandboxed). The job is a local job like any other (exp wait/show/compare); a background poller submits
it, waits, and unpacks each cell's results and trajectories into /workspace/exp/<job>/cells/<task>-r<k>/."""
from __future__ import annotations

import io, json, os, socket, struct, subprocess, sys, tarfile, time, urllib.error, urllib.request
from datetime import datetime, timezone
from pathlib import Path

EXP = Path("/workspace/exp")


def gateway():
    for line in open("/proc/net/route").read().splitlines()[1:]:
        f = line.split()
        if f[1] == "00000000":
            return socket.inet_ntoa(struct.pack("<L", int(f[2], 16)))
    return "172.17.0.1"


def call(method, path, body=None, raw=False):
    port = dict(l.strip().split("=", 1) for l in open("/workspace/.ar/service") if "=" in l)["port"]
    base = os.environ.get("AR_SERVICE") or f"http://{gateway()}:{port}"
    token = open("/workspace/.ar/dev_token").read().strip()
    req = urllib.request.Request(base + path, method=method, data=json.dumps(body).encode() if body else None,
                                 headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        raise SystemExit(f"service: {e.code} {e.read().decode()[:500]}")
    return data if raw else json.loads(data)


def run(a):
    from exp import version
    tasks = a.tasks or None
    strategy = Path(a.strategy).resolve()
    stamp = datetime.now(timezone.utc).strftime("%m%d-%H%M%S")
    job = f"{stamp}-{a.label or 'remote'}"
    d = EXP / job
    (d / "cells").mkdir(parents=True)
    (d / "strategy.py").write_text(strategy.read_text())
    sub = call("POST", "/v1/eval", {"split": "dev", "strategy": strategy.read_text(), "tasks": tasks, "repeat": a.repeat})
    remote = call("GET", f"/v1/jobs/{sub['job']}")
    spec = {"id": job, "remote": sub["job"], "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "strategy_source": str(strategy), "version": version(strategy), "model": "gpt-6-luna (official harness)", "effort": "medium", "state": "running",
            "cells": [{"name": f"{t}-r{k}", "task": t, "rep": k} for t in remote["tasks"] for k in range(1, remote["repeat"] + 1)]}
    (d / "job.json").write_text(json.dumps(spec, indent=1))
    log = open(d / "runner.log", "ab")
    subprocess.Popen([sys.executable, str(Path(__file__).with_name("exp.py")), "_remote", job], stdout=log, stderr=log,
                     stdin=subprocess.DEVNULL, start_new_session=True)
    print(f"job {job} (on the host: {sub['job']}): {len(spec['cells'])} cells; the program-rebuild tasks take 30-60 min")
    print(f"  exp wait {job}    exp show {job}")


def poll(job):
    d = EXP / job
    spec = json.loads((d / "job.json").read_text())
    while True:
        try:
            r = call("GET", f"/v1/jobs/{spec['remote']}")
        except (OSError, SystemExit) as e:
            print("poll:", e, flush=True)
            time.sleep(60)
            continue
        if r["state"] != "running":
            break
        time.sleep(60)
    if r["state"] == "done":
        data = call("GET", f"/v1/jobs/{spec['remote']}/artifacts.tar.gz", raw=True)
        tarfile.open(fileobj=io.BytesIO(data)).extractall(d / "cells", filter="data")
    for c in spec["cells"]:
        res = d / "cells" / c["name"] / "result.json"
        if not res.exists():
            res.parent.mkdir(parents=True, exist_ok=True)
            res.write_text(json.dumps({"task": c["task"], "ended": f"no result ({r['state']}: {r.get('error') or ''})"[:500],
                                       "score": 0.0}))
    spec = json.loads((d / "job.json").read_text())
    spec.update(state="done" if r["state"] == "done" else "failed", finished=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                remote_results={k: v for k, v in (r.get("results") or {}).items() if k != "cells"})
    (d / "job.json").write_text(json.dumps(spec, indent=1))

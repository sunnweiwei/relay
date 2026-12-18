"""The auto-research evaluation service, on the host: it runs a submitted context-management strategy (one Python
file against relay.strategies.base) on the dev set or the hidden test set, with the `custom` arm (its Relay
sandboxed: no tasks, logins, docker or outside keys), spread over the logins, and returns scores, cost and time.

Sessions (sessions.json, kept by the operator): each has a dev token (the agent's: dev evaluations, budget-limited,
results with trajectories) and a test token (the verifier's: test evaluations, scores only).

    POST /v1/eval           {"split": "dev"|"test", "strategy": "<source>"}   Authorization: Bearer <token>
    GET  /v1/jobs/<id>      the job's state and, when done, its results
    GET  /v1/jobs/<id>/artifacts.tar.gz   (dev jobs) context snapshots, turn logs and Relay logs per cell
    GET  /v1/budget         the session's dev evaluations used and left

python3 evalsvc.py [--port 8780] [--sessions sessions.json]"""
import argparse, glob, gzip, io, json, os, re, secrets, statistics as st, subprocess, sys, tarfile, threading, time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
AR = HERE.parent  # ar-val
SPLITS = {"dev": AR / "tasks/seed-final", "test": AR / "tasks/test-frozen"}  # (dev: the seed tasks; remote runs take the ones with an image)
PRICE = (0.10, 0.01, 0.50)  # gpt-6-luna per M tokens: fresh input, cached input, output
lock = threading.Lock()


def remote_ok(task: Path) -> bool:
    """A task the official harness can run: it has an image (a Dockerfile or docker_image) and no background service."""
    return ((task / "environment/Dockerfile").exists() or "docker_image" in (task / "task.toml").read_text()) \
        and not (task / "environment/service").exists()


def load(path, default):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return default


class Service:
    def __init__(self, sessions: Path, logins, per_login: int, port0: int):
        self.sessions_path, self.logins, self.per_login, self.port0 = sessions, logins, per_login, port0
        self.jobs_dir = HERE / "jobs"
        self.jobs_dir.mkdir(exist_ok=True)
        self.jobs = {p.name: load(p / "job.json", {}) for p in self.jobs_dir.iterdir() if (p / "job.json").exists()}
        self.next_port = port0

    def sessions(self):
        return load(self.sessions_path, {})

    def who(self, token):
        for name, s in self.sessions().items():
            if token and token == s.get("dev_token"):
                return name, "dev"
            if token and token == s.get("test_token"):
                return name, "test"
        return None, None

    def used(self, session):
        return sum(1 for j in self.jobs.values() if j.get("session") == session and j.get("split") == "dev"
                   and j.get("state") != "rejected")

    def running_jobs(self, session):
        return sum(1 for j in self.jobs.values() if j.get("session") == session and j.get("split") == "dev"
                   and j.get("state") == "running")

    def submit(self, session, split, source, tasks=None, repeat=1):
        s = self.sessions()[session]
        known = sorted(p.name for p in SPLITS[split].iterdir() if (p / "task.toml").exists() and remote_ok(p))
        if split == "test":
            tasks, repeat = known, 1
        tasks = list(tasks or known)
        if any(t not in known for t in tasks):
            return None, f"unknown tasks {[t for t in tasks if t not in known]}; dev tasks: {known}"
        repeat = max(1, min(int(repeat or 1), 5))
        with lock:
            budget = s.get("dev_budget")  # (None: no limit on the number of dev evaluations, only on concurrency)
            if split == "dev" and budget and self.used(session) >= int(budget):
                return None, "dev budget used up"
            if split == "dev" and self.running_jobs(session) >= int(s.get("max_running", 2)):
                return None, f"{s.get('max_running', 2)} remote jobs of yours are running: wait for one to finish"
            try:
                compile(source, "strategy.py", "exec")
            except SyntaxError as e:
                return None, f"strategy does not compile: {e}"
            jid = f"{session}-{split}-{int(time.time())}-{secrets.token_hex(3)}"
            d = self.jobs_dir / jid
            d.mkdir()
            (d / "strategy.py").write_text(source)
            job = {"id": jid, "session": session, "split": split, "state": "running", "submitted": time.time(),
                   "tasks": tasks, "repeat": repeat}
            self.jobs[jid] = job
            self.save(job)
            taken = subprocess.run(["docker", "network", "ls", "--format", "{{.Name}}"], capture_output=True, text=True).stdout.split()
            while any(f"relay-cell-{q}" in taken for q in range(self.next_port, self.next_port + 100)):
                self.next_port += 100  # (a network left by an earlier run would make the cell fail to start)
            port, self.next_port = self.next_port, self.next_port + 100
        threading.Thread(target=self.run, args=(job, port), daemon=True).start()
        return jid, None

    def save(self, job):
        (self.jobs_dir / job["id"] / "job.json").write_text(json.dumps(job, indent=1))

    def run(self, job, port):
        """All cells at once over the logins (sweep.py: tasks dealt whole, up to per_login per login), then grading."""
        d = self.jobs_dir / job["id"]
        tasks_dir = SPLITS[job["split"]]
        tasks = job.get("tasks") or sorted(p.name for p in tasks_dir.iterdir() if (p / "task.toml").exists())
        logins = self.sessions()[job["session"]].get("remote_logins") or self.logins
        version = f"ar/{job['id']}"
        env = dict(os.environ, CB_CUSTOM_STRATEGY=str(d / "strategy.py"))
        try:
            name = "j" + job["id"].rsplit("-", 1)[-1]  # (unique per job: run and container names)
            subprocess.run([sys.executable, str(AR / "sweep.py"), name, str(tasks_dir), "--tasks", *tasks, "--arms", "custom",
                            "--logins", *logins, "--per-login", str(self.per_login), "--version", version,
                            "--repeat", str(job.get("repeat") or 1),
                            "--port", str(port), "--launcher", "./run-stream7.sh"], cwd=AR, env=env, check=True,
                           capture_output=True, text=True)
            root = AR / "runs" / version
            time.sleep(60)
            while self.running(root) and subprocess.run(["docker", "ps", "-q", "--filter", f"name=arval-cb-{name}-"],
                                                         capture_output=True, text=True).stdout.strip():
                time.sleep(60)  # (until every cell has a result, or no run of this job is left)
            job.update(results=self.grade(root, tasks_dir, tasks), state="done", finished=time.time())
        except Exception as e:  # (the job fails; it does not count against the budget only if it was rejected)
            job.update(state="failed", error=str(e)[-2000:], finished=time.time())
        self.save(job)

    @staticmethod
    def running(root: Path) -> bool:
        trials = glob.glob(f"{root}/*/*/*/jobs/*/*__*")
        return not trials or any(not os.path.exists(f"{t}/result.json") for t in trials)

    def grade(self, root: Path, tasks_dir: Path, tasks):
        """Per task: score (P4 by answer content, P1 by ProgramBench's evaluator, the rest by its verifier), cost at
        list price (the agent's tokens and the strategy's own model calls), minutes."""
        content = {}
        out = subprocess.run([sys.executable, str(AR / "regrade_p4.py"), str(root), str(tasks_dir)], capture_output=True, text=True).stdout
        for line in out.splitlines():
            r = json.loads(line)
            content[(r["run"], r["task"])] = r["content_reward"]
        p1 = {}
        if any("__" in t for t in tasks):
            out = subprocess.run([sys.executable, str(AR / "p1grade.py"), str(root), str(root / "p1grade"), "4", "8"],
                                 capture_output=True, text=True).stdout
            for line in out.splitlines():
                if line.startswith("{"):
                    r = json.loads(line)
                    p1[(r["run"], r["task"])] = r["passed"] / r["total"] if r["total"] else 0.0
        stamp = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00"))
        per, cells = {}, []
        for trial in sorted(glob.glob(f"{root}/*/*/*/jobs/*/*__*")):
            task = Path(trial).parents[2].name  # (root/<run>/<arm>/<task>/jobs/<task>/<trial>)
            run = Path(trial).parents[4].name
            r = load(f"{trial}/result.json", {})
            score = p1.get((run, task), 0.0) if "__" in task else content.get((run, task))
            if score is None:
                score = ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward") or 0.0
            ae = r.get("agent_execution") or {}
            mins = (stamp(ae["finished_at"]) - stamp(ae["started_at"])).total_seconds() / 60 if ae.get("finished_at") else None
            tin = tc = tout = 0
            for f in glob.glob(f"{trial}/agent/codex-turn-*.jsonl"):
                for line in open(f):
                    if '"turn.completed"' in line:
                        u = json.loads(line).get("usage") or {}
                        tin, tc, tout = max(tin, u.get("input_tokens", 0)), max(tc, u.get("cached_input_tokens", 0)), max(tout, u.get("output_tokens", 0))
            own = [0, 0, 0]
            ev = Path(trial).parents[2] / "relay/events.jsonl"
            if ev.exists():
                for line in open(ev):
                    for u in json.loads(line).get("summary_usage") or []:
                        own[0] += u.get("input_tokens") or 0
                        own[1] += (u.get("input_tokens_details") or {}).get("cached_tokens") or 0
                        own[2] += u.get("output_tokens") or 0
            cost = ((tin - tc) * PRICE[0] + tc * PRICE[1] + tout * PRICE[2]
                    + (own[0] - own[1]) * PRICE[0] + own[1] * PRICE[1] + own[2] * PRICE[2]) / 1e6
            rep = int(run.rsplit("-r", 1)[1]) if re.search(r"-r\d+$", run) else 1
            cells.append({"task": task, "rep": rep, "score": round(score, 4), "cost_usd": round(cost, 4),
                          "agent_cost_usd": round(cost - ((own[0] - own[1]) * PRICE[0] + own[1] * PRICE[1] + own[2] * PRICE[2]) / 1e6, 4),
                          "minutes": mins and round(mins, 1),
                          "ended": (r.get("exception_info") or {}).get("exception_type") or "ok", "trial": trial})
        for t in tasks:
            mine = [c for c in cells if c["task"] == t]
            if mine:
                per[t] = {"score": round(st.mean(c["score"] for c in mine), 4), "cost_usd": round(st.mean(c["cost_usd"] for c in mine), 4),
                          "minutes": round(st.mean(c["minutes"] or 0 for c in mine), 1), "n": len(mine),
                          "ended": ",".join(sorted({c["ended"] for c in mine})), "trial": mine[0]["trial"]}
        scores = [per[t]["score"] if t in per else 0.0 for t in tasks]  # (a task with no result counts 0)
        return {"tasks": per, "cells": cells, "mean_score": round(st.mean(scores), 4),
                "mean_cost_usd": round(st.mean(p["cost_usd"] for p in per.values()), 4) if per else None,
                "missing": [t for t in tasks if t not in per]}

    def view(self, job, split_view):
        """What the caller may see: dev jobs in full (no trial paths), test jobs as aggregates only."""
        out = {k: job.get(k) for k in ("id", "split", "state", "error", "submitted", "finished", "tasks", "repeat")}
        res = job.get("results")
        if res:
            if split_view == "dev":
                out["results"] = {**res, "tasks": {t: {k: v for k, v in p.items() if k != "trial"} for t, p in res["tasks"].items()},
                                  "cells": [{k: v for k, v in c.items() if k != "trial"} for c in res.get("cells", [])]}
            else:
                out["results"] = {k: res[k] for k in ("mean_score", "mean_cost_usd", "missing")}
        return out

    def artifacts(self, job) -> bytes:
        """Per dev cell, in the lab's cell layout (<task>-r<k>/): result.json, grade/details.json (per question,
        ticket or test), agent/ (snapshots, turn logs, delivery log), relay/ (relay.log, events.jsonl, live_ctx/,
        trace.jsonl.gz without reasoning blobs). Not the task's gold or tests."""
        sys.path.insert(0, str(HERE / "local"))
        os.environ.setdefault("AR_CONFIG", str(HERE / "local/config.json"))
        import grading

        def strip(o):
            if isinstance(o, dict):
                return {k: ("<stripped>" if k == "encrypted_content" else strip(v)) for k, v in o.items()}
            return [strip(v) for v in o] if isinstance(o, list) else o

        def add_bytes(tar, name, data):
            info = tarfile.TarInfo(name)
            info.size, info.mtime = len(data), time.time()
            tar.addfile(info, io.BytesIO(data))

        buf = io.BytesIO()
        tasks_dir = SPLITS[job["split"]]
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            for c in (job.get("results") or {}).get("cells", []):
                trial, cell = Path(c["trial"]), f"{c['task']}-r{c['rep']}"
                home = trial.parents[2] / "relay"
                add_bytes(tar, f"{cell}/result.json", json.dumps({k: v for k, v in c.items() if k != "trial"}, indent=1).encode())
                for f in sorted(trial.glob("agent/*.json*")) + sorted(trial.glob("agent/context_snapshots/*.json")):
                    tar.add(f, arcname=f"{cell}/{f.relative_to(trial)}")
                for f in ("relay.log", "events.jsonl", "custom_strategy.py"):
                    if (home / f).exists():
                        tar.add(home / f, arcname=f"{cell}/relay/{f}")
                if (home / "live_ctx").is_dir():
                    tar.add(home / "live_ctx", arcname=f"{cell}/relay/live_ctx")
                if (home / "trace.jsonl").exists():
                    gz = io.BytesIO()
                    with open(home / "trace.jsonl") as src, gzip.open(gz, "wt") as dst:
                        for line in src:
                            dst.write(json.dumps(strip(json.loads(line))) + "\n")
                    add_bytes(tar, f"{cell}/relay/trace.jsonl.gz", gz.getvalue())
                try:
                    if (tasks_dir / c["task"] / "tests/gold.json").exists():
                        details = grading.grade_answers(tasks_dir / c["task"], trial / "agent")
                    elif (trial / "verifier/details.json").exists():
                        details = json.load(open(trial / "verifier/details.json"))
                    else:
                        details = {"score": c["score"]}
                    ev = glob.glob(f"{trial.parents[5]}/p1grade/{trial.parents[4].name}/custom/{c['task']}/{c['task']}.eval.json")
                    for f in ev[:1]:
                        tar.add(f, arcname=f"{cell}/grade/programbench-eval.json")
                    if (trial / "verifier/pytest.txt").exists():
                        tar.add(trial / "verifier/pytest.txt", arcname=f"{cell}/grade/pytest.txt")
                except Exception as e:  # noqa: BLE001
                    details = {"score": c["score"], "details_error": str(e)[:300]}
                add_bytes(tar, f"{cell}/grade/details.json", json.dumps(details, indent=1).encode())
        return buf.getvalue()


def handler(svc: Service):
    class H(BaseHTTPRequestHandler):
        def reply(self, code, obj=None, body=None, ctype="application/json"):
            data = body if body is not None else json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def auth(self):
            token = (self.headers.get("Authorization") or "").removeprefix("Bearer ").strip()
            return svc.who(token)

        def do_POST(self):
            session, role = self.auth()
            if not session:
                return self.reply(401, {"error": "bad token"})
            if self.path != "/v1/eval":
                return self.reply(404, {"error": "not found"})
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            split = body.get("split", "dev")
            if split not in SPLITS or (split == "test" and role != "test") or (split == "dev" and role != "dev"):
                return self.reply(403, {"error": f"this token cannot run {split} evaluations"})
            jid, err = svc.submit(session, split, body.get("strategy") or "", body.get("tasks"), body.get("repeat") or 1)
            return self.reply(400 if err else 202, {"error": err} if err else {"job": jid})

        def do_GET(self):
            session, role = self.auth()
            if not session:
                return self.reply(401, {"error": "bad token"})
            parts = self.path.strip("/").split("/")
            if parts == ["v1", "budget"]:
                s = svc.sessions()[session]
                used, budget = svc.used(session), s.get("dev_budget")
                return self.reply(200, {"dev_used": used, "dev_left": (int(budget) - used) if budget else None,
                                        "running": svc.running_jobs(session), "max_running": s.get("max_running", 2)})
            if len(parts) >= 3 and parts[:2] == ["v1", "jobs"]:
                job = svc.jobs.get(parts[2])
                if not job or job.get("session") != session or job.get("split") != role:
                    return self.reply(404, {"error": "no such job"})
                if len(parts) == 4 and parts[3] == "artifacts.tar.gz" and role == "dev" and job.get("state") == "done":
                    return self.reply(200, body=svc.artifacts(job), ctype="application/gzip")
                return self.reply(200, svc.view(job, role))
            return self.reply(404, {"error": "not found"})

        def log_message(self, fmt, *args):
            sys.stderr.write("%s %s\n" % (time.strftime("%m-%d %H:%M:%S"), fmt % args))
    return H


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--sessions", type=Path, default=HERE / "sessions.json")
    ap.add_argument("--logins", nargs="+", default=["auth2", "auth3", "auth4", "auth_personal"])
    ap.add_argument("--per-login", type=int, default=10)
    ap.add_argument("--relay-port0", type=int, default=29000)
    a = ap.parse_args()
    svc = Service(a.sessions, a.logins, a.per_login, a.relay_port0)
    ThreadingHTTPServer(("0.0.0.0", a.port), handler(svc)).serve_forever()

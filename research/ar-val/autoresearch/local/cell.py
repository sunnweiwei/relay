"""One local experiment cell, no Docker: a Relay running the strategy file, one `codex app-server` (the evaluated
agent) fed the task's stream one message per turn, then graded. The same protocol as the official harness
(evals/context_bench.py, custom arm, CB_NATURAL_TURNS=1, CB_APP_SERVER=1): the next message arrives when the agent
ends its turn; the run ends when the stream is drained, the context passes the budget (budget_wall), or time is up.

Runs as root. The model's shell commands run as the cell's own uid (the bash wrapper drops to $AR_CELL_UID), so
they reach only the cell's work directory: not Codex's home, the snapshots, Relay's trace, the tasks' gold or
other cells.

python3 cell.py TASK_DIR STRATEGY OUT --slot N [--model gpt-6-luna] [--effort medium] [--seconds S]"""
from __future__ import annotations

import argparse, json, os, re, shutil, signal, socket, subprocess, sys, threading, time, tomllib
from pathlib import Path

sys.path.insert(0, "/opt/relay-src")
sys.path.insert(0, str(Path(__file__).parent))
from contextbench import stream as proto  # noqa: E402
from contextbench.harbor.turn_source import TurnSource  # noqa: E402
from contextbench.harbor.wrap import TURN_ENDED_TEXT, _codex_items  # noqa: E402
from contextbench.tokens import count_tokens, record_snapshot  # noqa: E402
import grading  # noqa: E402

CONF = json.loads(Path("/opt/ar/config.json").read_text())
WINDOW, RESERVE, OVERHEAD = CONF["window"], CONF["reserve"], CONF["overhead"]
RELAY_WINDOW = WINDOW + OVERHEAD
NEVER = 10**9
CODEX = Path(CONF["codex_package"])  # (the evaluated agent's Codex: the official harness's version)
LOGIN = Path(CONF["login"])
CELLS = Path("/cells")
CAP = {"input_budget_counter": "o200k_fields_reasoning_usage_framing8_gpt6_luna_png_jpeg_empirical_v1",
       "overflow_fallback": "truncate", "budget_unknown_opaque": "estimate", "budget_unknown_media": "estimate"}
PURE_CODEX = ('web_search = "disabled"\n\n[features]\nplugins = false\nremote_plugin = false\n'
              'plugin_discovery_prefetch = false\napps = false\ngoals = false\nmemories = false\nbrowser_use = false\n'
              'computer_use = false\nimage_generation = false\nshell_snapshot = false\n\n[skills]\n'
              'include_instructions = false\n\n[skills.bundled]\nenabled = false\n')


def kill_uid(uid: int) -> None:
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                if p.stat().st_uid == uid:
                    os.kill(int(p.name), signal.SIGKILL)
            except (OSError, ProcessLookupError):
                pass


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def flat(item):
    """A tool result's output as its text (Codex sends a list of parts)."""
    out = item.get("output")
    if item.get("type") in ("function_call_output", "custom_tool_call_output") and isinstance(out, list):
        return {**item, "output": "".join(str(p.get("text") or "") for p in out if isinstance(p, dict))}
    return item


def app_event(msg, usage):
    """An app-server notification as the `codex exec --json` event it stands for (as the official harness logs it)."""
    method, params = msg.get("method"), msg.get("params") or {}
    if method == "thread/tokenUsage/updated":
        total = (params.get("tokenUsage") or {}).get("total") or {}
        usage.update(input_tokens=total.get("inputTokens") or 0, cached_input_tokens=total.get("cachedInputTokens") or 0,
                     output_tokens=total.get("outputTokens") or 0)
        return None
    if method == "item/completed":
        item = dict(params.get("item") or {})
        kind = item.pop("type", None)
        if kind == "commandExecution":
            return {"type": "item.completed", "item": {"type": "command_execution", "command": item.get("command"),
                    "status": item.get("status"), "aggregated_output": item.get("aggregatedOutput") or "",
                    "exit_code": item.get("exitCode")}}
        if kind == "agentMessage":
            return {"type": "item.completed", "item": {"type": "agent_message", "text": item.get("text") or ""}}
        if kind == "fileChange":
            return {"type": "item.completed", "item": {"type": "file_change", "status": item.get("status"),
                    "changes": [{"path": c.get("path"), "kind": c.get("kind")} for c in item.get("changes") or []]}}
        return {"type": "item.completed", "item": {"type": re.sub(r"(?<!^)(?=[A-Z])", "_", kind or "unknown").lower(), **item}}
    if method == "turn/completed":
        turn = params.get("turn") or {}
        if turn.get("status") == "failed":
            return {"type": "turn.failed", "error": {"message": str((turn.get("error") or {}).get("message") or turn.get("error"))}}
        return {"type": "turn.completed", "usage": dict(usage), "status": turn.get("status")}
    if method == "error":
        return {"type": "error", "message": str(params.get("error") or params)[:2000]}
    return None


class AppServer:
    """`codex app-server` over stdio: JSON-RPC requests, notifications collected by a reader thread."""

    def __init__(self, cwd: Path, env: dict, log: Path):
        self.proc = subprocess.Popen([str(CODEX / "bin/codex"), "app-server"], cwd=cwd, env=env, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=open(log, "ab"), preexec_fn=lambda: os.umask(0))
        self.msgs: list[dict] = []
        self.cv = threading.Condition()
        self.rid = 0
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            with self.cv:
                self.msgs.append(msg)
                self.cv.notify_all()
        with self.cv:
            self.cv.notify_all()

    def send(self, obj):
        self.proc.stdin.write((json.dumps(obj) + "\n").encode())
        self.proc.stdin.flush()

    def wait(self, pred, start: int, timeout: float):
        """The first message from index `start` on that satisfies pred (None on timeout or exit)."""
        end = time.time() + timeout
        with self.cv:
            while True:
                for m in self.msgs[start:]:
                    if pred(m):
                        return m
                if self.proc.poll() is not None or time.time() >= end:
                    return None
                self.cv.wait(timeout=min(5, max(0.1, end - time.time())))

    def request(self, method, params, timeout=300):
        self.rid += 1
        rid, start = self.rid, len(self.msgs)
        self.send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        answer = self.wait(lambda m: m.get("id") == rid and "method" not in m, start, timeout)
        if answer is None or "error" in answer:
            raise RuntimeError(f"codex app-server {method} failed: {(answer or {}).get('error')}")
        return answer.get("result") or {}

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", type=Path)
    p.add_argument("strategy", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--slot", type=int, required=True)
    p.add_argument("--login", type=Path, default=LOGIN, help="the login file this cell's agent uses")
    p.add_argument("--login-name", default="lab1")
    p.add_argument("--model", default=CONF["model"])
    p.add_argument("--effort", default=CONF["effort"])
    p.add_argument("--seconds", type=int, default=0, help="the cell's time limit (default: the task's agent timeout)")
    a = p.parse_args()

    task, out = a.task.resolve(), a.out.resolve()
    meta = tomllib.loads((task / "task.toml").read_text()) if (task / "task.toml").exists() else {}
    seconds = a.seconds or int((meta.get("agent") or {}).get("timeout_sec") or 2700)
    agent, home = out / "agent", out / "relay"
    for d in (agent, home):
        d.mkdir(parents=True, exist_ok=True)
    uid = 30000 + a.slot
    area = CELLS / out.parents[1].name / out.name  # (the cell's own area, its uid's: work dir, home, shared dir)
    shutil.rmtree(area, ignore_errors=True)
    work, uhome, shared = area / "work", area / "home", area / "shared"
    for d in (work, uhome, shared):
        d.mkdir(parents=True)
    if (task / "environment/app").is_dir():  # (the task's files: what its image puts in the work directory)
        shutil.copytree(task / "environment/app", work, dirs_exist_ok=True)
    subprocess.run(["chown", "-R", f"{uid}:{uid}", str(area)], check=True)
    shared.chmod(0o777)  # (world-writable, so strategies such as CLM make their files the model's to edit; not sticky: the
    # kernel's protected_regular would refuse the model's writes to Relay's files there; other uids cannot reach the area)
    area.parent.chmod(0o711)  # (other cells' uids cannot list the job's cells; each area is its own uid's alone)
    area.chmod(0o700)
    (out / "cell.json").write_text(json.dumps({"task": str(task), "work": str(work), "shared": str(shared), "uid": uid,
                                               "model": a.model, "effort": a.effort, "seconds": seconds,
                                               "login": a.login_name}, indent=1))

    service = None
    if (task / "environment/service/start").exists():  # (a task's background app, e.g. a GUI the model sees only in
        state = out / "service"                         # screenshots: run as root, its state out of the model's reach)
        state.mkdir(exist_ok=True)
        state.chmod(0o700)
        service = subprocess.Popen([str(task / "environment/service/start"), str(work), str(state)],
                                   stdout=open(out / "service.log", "ab"), stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(100):
            if any(work.glob(".*.sock")) or service.poll() is not None:
                break
            time.sleep(0.1)

    instruction = (task / "instruction.md").read_text()
    workdir = (meta.get("environment") or {}).get("workdir") or "/app"
    instruction = instruction.replace(workdir.rstrip("/") + "/", str(work) + "/").replace(f"`{workdir}`", f"`{work}`")
    chunks = (task / "environment/stream/chunks.jsonl").read_text()
    feedback = ((meta.get("metadata") or {}).get("feedback") == "tickets")  # (a CI message after each ticket)
    ts = TurnSource.from_jsonl(chunks, logs_dir=agent)

    shutil.copy(a.strategy, home / "custom_strategy.py")
    port = free_port()
    settings = {"host": "127.0.0.1", "allow_network": "true", "port": port, "strategy": "custom",
                "context_window": RELAY_WINDOW, "upstream_429_wait": 300, "event_log": str(home / "events.jsonl"),
                "cache_path": str(home / "store.json"), **CAP, "input_budget_limit": RELAY_WINDOW,
                "trace": str(home / "trace.jsonl"), "custom_strategy": str(home / "custom_strategy.py"),
                "shared_dir": str(shared), "clm_dir": str(shared), "clm_reserve": RESERVE}
    (home / "settings.json").write_text(json.dumps(settings, indent=2))
    relay = subprocess.Popen([sys.executable, "-m", "relay.cli", "serve"], cwd="/opt/relay-src",
                             stdout=open(home / "relay.log", "ab"), stderr=subprocess.STDOUT,
                             preexec_fn=lambda: os.umask(0),  # (files it writes in the shared directory stay the model's to edit)
                             env={**os.environ, "RELAY_HOME": str(home), "PYTHONPATH": "/opt/relay-src",
                                  "TIKTOKEN_CACHE_DIR": os.environ.get("TIKTOKEN_CACHE_DIR", "/opt/ar/tiktoken")})
    for _ in range(150):
        try:
            socket.create_connection(("127.0.0.1", port), 0.5).close()
            break
        except OSError:
            if relay.poll() is not None:
                break
            time.sleep(0.2)

    codex_home = out / "codex-home"
    codex_home.mkdir(exist_ok=True)
    codex_home.chmod(0o700)
    (codex_home / "config.toml").write_text(
        "include_permissions_instructions = false\ninclude_apps_instructions = false\n"
        "include_collaboration_mode_instructions = false\ninclude_environment_context = false\n"
        f'model = "{a.model}"\nmodel_reasoning_effort = "{a.effort}"\nmodel_context_window = {NEVER}\n'
        f'model_auto_compact_token_limit = {NEVER}\nopenai_base_url = "http://127.0.0.1:{port}/backend-api/codex"\n'
        + PURE_CODEX)
    shutil.copy(a.login, codex_home / "auth.json")
    (codex_home / "auth.json").chmod(0o600)
    env = {"PATH": f"{CODEX / 'codex-path'}:/usr/local/bin:/usr/bin:/bin", "CODEX_HOME": str(codex_home),
           "HOME": str(uhome), "AR_CELL_UID": str(uid), "LANG": "C.UTF-8", "TMPDIR": str(uhome),
           "PYTHONPATH": str(work)}  # (as a repo task's image sets it)
    for k, v in ((meta.get("environment") or {}).get("env") or {}).items():  # (the task's own variables, its paths mapped)
        if not k.startswith("CONTEXTBENCH_"):
            env[k] = str(v).replace(workdir.rstrip("/"), str(work))

    started = time.time()
    status = {"ended": "ok"}
    usage: dict = {}
    trace_at = [0]
    last: list = []
    snap = [0]
    peak = [0]
    usable = WINDOW - RESERVE

    def snapshot(messages, kind):
        tokens, _ = count_tokens(messages)
        peak[0] = max(peak[0], tokens)
        record_snapshot(agent, snap[0], list(messages), {"kind": kind, "n_ops_delivered": ts.n_delivered,
                                                         "n_ops_total": ts.n_total, "budget": WINDOW, "reserve": RESERVE})
        snap[0] += 1
        return tokens

    def forwarded():
        path = home / "trace.jsonl"
        if not path.exists():
            return []
        with path.open("rb") as f:
            f.seek(trace_at[0])
            data = f.read()
        end = data.rfind(b"\n") + 1
        trace_at[0] += end
        res = []
        for line in data[:end].splitlines():
            r = json.loads(line)
            if "items" not in r or not isinstance(r.get("body"), dict):
                continue
            body = r.get("forwarded") or r["body"]
            system = [{"role": "system", "content": body["instructions"]}] if body.get("instructions") else []
            res.append(system + _codex_items([flat(i) for i in body.get("input") or []]))
        return res

    def session_messages():
        nonlocal last
        sent = forwarded()
        for m in sent[:-1]:
            if snapshot(m, "sent") > usable:
                return m
        last = sent[-1] if sent else last
        return last

    server = None
    n = 0
    timer = threading.Timer(seconds, lambda: os.kill(os.getpid(), signal.SIGUSR1))

    def time_up(*_):
        raise TimeoutError

    def cancelled(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGUSR1, time_up)
    signal.signal(signal.SIGTERM, cancelled)
    timer.start()
    try:
        if relay.poll() is not None:
            raise RuntimeError("Relay did not start: see relay/relay.log")
        server = AppServer(work, env, out / "codex-app-server.log")
        server.request("initialize", {"clientInfo": {"name": "codex_exec", "version": CONF["codex_version"]}})
        server.send({"jsonrpc": "2.0", "method": "initialized", "params": {}})
        thread = (server.request("thread/start", {"cwd": str(work), "model": a.model, "approvalPolicy": "never",
                                                  "sandbox": "danger-full-access"}).get("thread") or {}).get("id")
        first = ts.first_turn(turn=0)
        prompt = instruction.rstrip("\n") + ("\n\n" + first if first else "")
        failures = 0
        while not ts.done:
            server.rid += 1
            rid, start = server.rid, len(server.msgs)
            server.send({"jsonrpc": "2.0", "id": rid, "method": "turn/start",
                         "params": {"threadId": thread, "input": [{"type": "text", "text": prompt}]}})
            left = max(60, seconds - (time.time() - started) + 30)  # (a turn may take the task's whole time: the
            done = server.wait(lambda m: m.get("method") == "turn/completed" or (m.get("id") == rid and "error" in m),
                               start, left)                            # cell's own limit stops it, not this wait)
            events = []
            for m in server.msgs[start:]:
                if m.get("id") == rid and "error" in m:
                    events.append({"type": "turn.failed", "error": {"message": str(m["error"])}})
                e = app_event(m, usage)
                if e:
                    events.append(e)
            if done is None and usage:  # (an unfinished turn: its usage so far, so the cost counts it)
                events.append({"type": "turn.completed", "usage": dict(usage), "status": "unfinished"})
            (agent / f"codex-turn-{n:04d}.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
            if done is None:
                raise RuntimeError("codex app-server exited or the turn timed out: see codex-app-server.log")
            limits = [m for m in server.msgs[start:] if m.get("method") == "account/rateLimits/updated"]
            if limits:  # (the login's quota, for whoever watches the lab)
                (out / "rate_limits.json").write_text(json.dumps(limits[-1].get("params"), indent=1))
            subprocess.run(["chown", "-R", f"{uid}:{uid}", str(work)], capture_output=True)  # (files Codex wrote itself)
            n += 1
            failed = [e for e in events if e.get("type") == "turn.failed"]
            if failed and any("context_length_exceeded" in str(e.get("error")) for e in failed):
                ts.terminate("budget_wall")
                break
            if failed:
                failures += 1
                if failures >= 3:
                    raise RuntimeError("codex turn failed 3 times in a row: " + str(failed[-1]["error"])[:500])
                continue
            failures = 0
            tokens = snapshot(session_messages(), "turn")
            done_op = ts.ops[ts.n_delivered - 1] if ts.n_delivered else None
            texts = ts.pending(f"echo {proto.ADVANCE_MARKER}", 0, turn=n)
            if feedback and done_op is not None and texts and str(getattr(done_op, "header", "")).startswith("ticket "):
                note = grading.ticket_feedback(task, work, out / "grade", uid, done_op.header.split()[1],
                                               {k: v for k, v in env.items() if k == "PYTHONPATH"})
                if note:  # (CI on the item just finished, ahead of the next one)
                    texts = [note + "\n\n" + texts[0], *texts[1:]]
            if ts.done:
                break
            if tokens > usable:
                ts.terminate("budget_wall")
                break
            prompt = "\n\n".join(texts) if texts else TURN_ENDED_TEXT
    except TimeoutError:
        ts.terminate("timeout")
        status["ended"] = "timeout"
        if server is not None and usage:  # (the turn the time limit cut: its usage so far)
            with open(agent / f"codex-turn-{n:04d}.jsonl", "a") as f:
                f.write(json.dumps({"type": "turn.completed", "usage": dict(usage), "status": "cut by the time limit"}) + "\n")
    except KeyboardInterrupt:
        status["ended"] = "cancelled"
    except Exception as e:  # noqa: BLE001
        status["ended"] = f"error: {e}"[:500]
    finally:
        timer.cancel()
        signal.signal(signal.SIGUSR1, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        ts.write()
        if server:
            server.close()
        relay.terminate()
        try:
            relay.wait(10)
        except subprocess.TimeoutExpired:
            relay.kill()
        kill_uid(uid)  # (anything the model left running)
        if service and service.poll() is None:
            os.killpg(service.pid, signal.SIGTERM)
        (codex_home / "auth.json").unlink(missing_ok=True)
    minutes = (time.time() - started) / 60
    (agent / "codex_stream.json").write_text(json.dumps({"n_invocations": n, "peak_context_tokens": peak[0],
                                                         "natural_turns": True}, indent=1))
    result = {"task": task.name, "ended": status["ended"], "terminated_by": ts.terminated_by,
              "ops_delivered": ts.n_delivered, "ops_total": ts.n_total, "turns": n, "peak_context_tokens": peak[0],
              "minutes": round(minutes, 1), **grading.cost(agent, home)}
    if status["ended"] != "cancelled":
        result.update(grading.grade(task, work, agent, out / "grade", uid, {k: v for k, v in env.items() if k == "PYTHONPATH"}))
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result))


if __name__ == "__main__":
    main()

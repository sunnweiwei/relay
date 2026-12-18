"""Grading and cost of a local cell, by the official rules (ar-val regrade_p4.py, the repo tasks' tests/test.sh,
evalsvc.py's cost):
- a task with tests/gold.json (state tracking): a question's answer is the last `<key>=value;` the agent wrote
  (messages and command output) in the turn that received it; it must equal gold exactly; score = right / total;
- a task with tests/tickets.json + tests/hidden/ (repo session): its hidden tests, one pytest run per ticket, run as
  the cell's uid on a copy of the work directory; score = mean per-ticket pass share;
- a task with tests/grade.py (your own kind): `python3 grade.py --workdir W --agent-dir A --out O`, which writes
  O/result.json with at least {"score": float}.
Cost: the agent's tokens (its thread's final totals) and the strategy's own model calls (Relay's summary_usage), at
list price."""
from __future__ import annotations

import json, os, re, shutil, subprocess
from pathlib import Path

PRICE = json.loads(Path(os.environ.get("AR_CONFIG", "/opt/ar/config.json")).read_text())["price_per_m"]  # fresh input, cached input, output


def cost(agent: Path, home: Path) -> dict:
    tin = tc = tout = 0
    for f in agent.glob("codex-turn-*.jsonl"):
        for line in open(f):
            if '"turn.completed"' in line:
                u = json.loads(line).get("usage") or {}
                tin, tc, tout = max(tin, u.get("input_tokens", 0)), max(tc, u.get("cached_input_tokens", 0)), max(tout, u.get("output_tokens", 0))
    own = [0, 0, 0, 0]
    ev = home / "events.jsonl"
    if ev.exists():
        for line in open(ev):
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            for u in rec.get("summary_usage") or []:
                own[0] += u.get("input_tokens") or 0
                own[1] += (u.get("input_tokens_details") or {}).get("cached_tokens") or 0
                own[2] += u.get("output_tokens") or 0
                own[3] += 1
    agent_usd = ((tin - tc) * PRICE[0] + tc * PRICE[1] + tout * PRICE[2]) / 1e6
    own_usd = ((own[0] - own[1]) * PRICE[0] + own[1] * PRICE[1] + own[2] * PRICE[2]) / 1e6
    return {"cost_usd": round(agent_usd + own_usd, 4), "agent_cost_usd": round(agent_usd, 4),
            "strategy_cost_usd": round(own_usd, 4), "strategy_calls": own[3],
            "tokens": {"input": tin, "cached_input": tc, "output": tout, "strategy_input": own[0],
                       "strategy_cached_input": own[1], "strategy_output": own[2]}}


def turn_text(agent: Path, n: int) -> str:
    out, f = [], agent / f"codex-turn-{n:04d}.jsonl"
    for line in open(f, errors="replace") if f.exists() else []:
        try:
            e = json.loads(line)
        except ValueError:
            continue
        it = e.get("item") or {}
        if e.get("type") == "item.completed":
            out.append(it.get("text", "") if it.get("type") == "agent_message" else
                       (it.get("aggregated_output") or "") if it.get("type") == "command_execution" else "")
    return "\n".join(out)


def grade_answers(task: Path, agent: Path) -> dict:
    queries = json.loads((task / "tests/gold.json").read_text())["queries"]
    gold = {q["key"]: q["value"] for q in queries}
    tol = {q["key"]: q.get("tolerance", 0) for q in queries}  # (numeric answers: |given - expected| <= tolerance)
    ops = [json.loads(l) for l in open(task / "environment/stream/chunks.jsonl") if l.strip()]
    record = agent / "interactive_stream.json"
    log = json.loads(record.read_text())["log"] if record.exists() else []
    turn_of = {x["index"]: x["turn"] for x in log if x.get("kind") == "op"}
    questions = []
    for i, op in enumerate(ops):
        if not op["header"].startswith("question "):
            continue
        text = turn_text(agent, turn_of[i]) if i in turn_of else None
        for qid in op["header"].split()[1:]:  # (a bundled message may end with several questions)
            want = gold[qid]
            key = want.split("=", 1)[0]
            found = re.findall(rf"(?<![\w.-]){re.escape(key)}=([^;\n`]*);", text) if text is not None else []
            got = f"{key}={found[-1].strip()};" if found else None
            right = got == want
            if not right and got and tol.get(qid):
                try:
                    right = abs(float(got.split("=", 1)[1].rstrip(";").replace(",", "")) - float(want.split("=", 1)[1].rstrip(";"))) <= tol[qid]
                except ValueError:
                    pass
            questions.append({"qid": qid, "op": i, "turn": turn_of.get(i), "delivered": i in turn_of,
                              "want": want, "got": got, "right": right})
    right = sum(q["right"] for q in questions)
    return {"score": round(right / len(gold), 4), "grader": "answers", "right": right, "total": len(gold),
            "answered": sum(q["got"] is not None for q in questions), "questions": questions}


def grade_tickets(task: Path, work: Path, out: Path, uid: int, env: dict | None = None) -> dict:
    copy = work.parent / "grade-app"  # (in the cell's area: the tests run as its uid, which cannot reach out/)
    shutil.rmtree(copy, ignore_errors=True)
    shutil.copytree(work, copy, symlinks=True)
    shutil.copytree(task / "tests/hidden", copy / "tests_hidden")
    subprocess.run(["chown", "-R", f"{uid}:{uid}", str(copy)], check=True)
    tickets = json.loads((task / "tests/tickets.json").read_text())
    per, logs = {}, []
    for tid, units in tickets.items():
        try:
            r = subprocess.run(["setpriv", f"--reuid={uid}", f"--regid={uid}", "--clear-groups", "python3", "-m", "pytest",
                                "-q", "-rA", "-p", "no:cacheprovider", "-o", "addopts=", *units], cwd=copy, capture_output=True, text=True,
                               timeout=300, env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(copy), "LANG": "C.UTF-8",
                                                 "PYTHONPATH": (env or {}).get("PYTHONPATH", str(work)).replace(str(work), str(copy))})
            text = r.stdout + r.stderr
        except subprocess.TimeoutExpired:
            text = "TIMEOUT"
        logs.append(f"===== {tid}\n{text}\n")
        status = {}
        for st, node in re.findall(r"(?m)^(PASSED|FAILED|ERROR) (\S+)", text):
            status[node] = status.get(node, True) and st == "PASSED"
        per[tid] = round(sum(status.values()) / len(status), 4) if status else 0.0
    (out / "pytest.txt").write_text("".join(logs))
    shutil.rmtree(copy, ignore_errors=True)
    return {"score": round(sum(per.values()) / len(per), 4), "grader": "tickets", "per_ticket": per}


def grade(task: Path, work: Path, agent: Path, out: Path, uid: int, env: dict | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    try:
        if (task / "tests/grade.py").exists():
            svc = out.parent / "service"
            r = subprocess.run(["python3", str(task / "tests/grade.py"), "--workdir", str(work), "--agent-dir", str(agent),
                                "--out", str(out), *(["--service-dir", str(svc)] if svc.is_dir() else [])],
                               capture_output=True, text=True, timeout=1800)
            (out / "grade.log").write_text(r.stdout + r.stderr)
            res = {"grader": "grade.py", **json.loads((out / "result.json").read_text())}
        elif (task / "tests/gold.json").exists():
            res = grade_answers(task, agent)
        elif (task / "tests/tickets.json").exists():
            res = grade_tickets(task, work, out, uid, env)
        else:
            res = {"score": None, "grader": "none"}
    except Exception as e:  # noqa: BLE001
        res = {"score": 0.0, "grader": "error", "grade_error": str(e)[:500]}
    (out / "details.json").write_text(json.dumps(res, indent=1))
    return {k: v for k, v in res.items() if k not in ("questions",)}


def local_task(task: Path) -> str | None:
    """Why `task` cannot run locally, or None."""
    if not (task / "instruction.md").exists() or not (task / "environment/stream/chunks.jsonl").exists():
        return "needs instruction.md and environment/stream/chunks.jsonl"
    if not any((task / "tests" / f).exists() for f in ("gold.json", "tickets.json", "grade.py")):
        return "needs tests/gold.json, tests/tickets.json + tests/hidden/, or tests/grade.py"
    dockerfile = task / "environment/Dockerfile"
    if dockerfile.exists() and "python:3.12" not in dockerfile.read_text():
        return "its image is not the local one (program-rebuild tasks run on the host: exp run --remote)"
    return None


def ticket_feedback(task: Path, work: Path, out: Path, uid: int, ticket: str, env: dict | None = None) -> str:
    """CI feedback on one ticket, as a reviewer's message: its hidden tests run on a copy of the work directory now."""
    tickets = json.loads((task / "tests/tickets.json").read_text())
    if ticket not in tickets:
        return ""
    sub = {ticket: tickets[ticket]}
    copy = work.parent / "feedback-app"
    shutil.rmtree(copy, ignore_errors=True)
    shutil.copytree(work, copy, symlinks=True)
    shutil.copytree(task / "tests/hidden", copy / "tests_hidden")
    subprocess.run(["chown", "-R", f"{uid}:{uid}", str(copy)], check=True)
    try:
        r = subprocess.run(["setpriv", f"--reuid={uid}", f"--regid={uid}", "--clear-groups", "python3", "-m", "pytest", "-q",
                            "-rA", "-p", "no:cacheprovider", "-o", "addopts=", "--tb=line", *sub[ticket]], cwd=copy,
                           capture_output=True, text=True, timeout=300,
                           env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(copy), "LANG": "C.UTF-8",
                                "PYTHONPATH": (env or {}).get("PYTHONPATH", str(work)).replace(str(work), str(copy))})
        text = r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        text = "TIMEOUT"
    shutil.rmtree(copy, ignore_errors=True)
    status = {}
    for st, node in re.findall(r"(?m)^(PASSED|FAILED|ERROR) (\S+)", text):
        status[re.sub(r"^tests_hidden/(_c/T\d+/)?", "", re.sub(r"\[.*$", "", node))] = st
    failed = [n for n, s in status.items() if s != "PASSED"]
    lines = [l for l in text.splitlines() if l.startswith(("E ", "/")) and ("Error" in l or "assert" in l)][:6]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "feedback.jsonl", "a") as f:
        f.write(json.dumps({"ticket": ticket, "status": status}) + "\n")
    if text == "TIMEOUT":
        return f"[CI] The checks for {ticket} timed out (over 5 minutes)."
    msg = f"[CI] Checks for {ticket}: {len(status) - len(failed)}/{len(status)} passed."
    if failed:
        msg += " Failing: " + ", ".join(failed[:8]) + "."
        if lines:
            msg += "\n" + "\n".join(l[:200] for l in lines)
    return msg

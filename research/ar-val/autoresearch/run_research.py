"""Run one auto-research agent on the task: Codex (Harbor's Codex agent, kept working in one session until its time
is up: harbor_codex_loop.CodexLoop), its login a copy with the refresh token voided. Run inside relay-cb (see
research.sh), which builds the task with fresh session tokens first.

python3 run_research.py TASKS_DIR TASK OUT --login FILE --eval-login FILE [--model gpt-6.2-sol] [--effort high] [--hours 8]"""
import argparse, json, os, subprocess, sys
from pathlib import Path

sys.path.insert(0, "/relay/evals")
from terminal_bench import PURE_CODEX, codex_mounts, codex_toml, login  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("tasks_dir", type=Path)
p.add_argument("task")
p.add_argument("out", type=Path)
p.add_argument("--login", type=Path, required=True)
p.add_argument("--model", default="gpt-6-sol")
p.add_argument("--effort", default="high")
p.add_argument("--hours", type=float, default=8)
p.add_argument("--codex", default="0.171.0")  # (the research agent only: gpt-6.2 models need it; the evaluated agent stays on 0.167)
p.add_argument("--package", type=Path, default=Path("/usr0/home/weiweis/marl-root/relay-evals-2026-11/codex-0.171.0"))
p.add_argument("--eval-login", type=Path, required=True, help="the lab's login (the evaluated agent's), refresh token voided here")
p.add_argument("--eval-login2", type=Path, help="a second lab login (more cells at once)")
p.add_argument("--eval-codex", type=Path, default=Path("/usr0/home/weiweis/marl-root/relay-evals-2026-11/codex-0.167.0"))
p.add_argument("--baselines", type=Path, default=Path("/usr1/data/weiweis/ar-val-runs-archive/baselines-seed-final"))
a = p.parse_args()

a.out.mkdir(parents=True, exist_ok=True)
auth = login(a.out, a.login)  # (refresh token voided: the container's copy cannot outlive its access token)
(a.out / "lab").mkdir(exist_ok=True)
lab_login = login(a.out / "lab", a.eval_login)  # (the lab's cells: another account, so they do not slow the agent itself)
if a.eval_login2:
    (a.out / "lab2").mkdir(exist_ok=True)
    lab_login2 = login(a.out / "lab2", a.eval_login2)
mounts = codex_mounts(a.package) + [
    {"type": "bind", "source": str(a.eval_codex), "target": "/opt/codex-eval", "read_only": True},
    {"type": "bind", "source": str(lab_login), "target": "/opt/ar/secrets/login.json", "read_only": True},
    {"type": "bind", "source": str(a.baselines), "target": "/opt/ar/baselines", "read_only": True},
    {"type": "bind", "source": str(a.out / "history.git"), "target": "/opt/ar/history.git"}] + ([{"type": "bind", "source": str(lab_login2), "target": "/opt/ar/secrets/login2.json", "read_only": True}]
       if a.eval_login2 else [])
config = a.out / "codex.toml"
config.write_text(codex_toml({}, PURE_CODEX))  # (Codex as it ships, its own compaction, no web search or plugins)
seconds = int(a.hours * 3600)
command = ["harbor", "run", "-p", str(a.tasks_dir), "-i", a.task, "--agent-import-path", "harbor_codex_loop:CodexLoop",
           "-m", f"openai/{a.model}", "--ak", f"version={a.codex}", "--ak", f"reasoning_effort={a.effort}",
           "--ak", "web_search=disabled", "--ak", f"config={config}", "--mounts", json.dumps(mounts),
           "-o", str(a.out / "jobs"), "--job-name", a.task, "-n", "1", "-y"]
env = {**os.environ, "CODEX_AUTH_JSON_PATH": str(auth), "PYTHONPATH": "/relay/evals", "CODEX_LOOP_SECONDS": str(seconds),
       "CODEX_LOOP_CONTINUE": "Continue your research. Decide what is most useful next (analysis of trajectories, a "
                              "mechanism check, a panel evaluation, or a change to the strategy). Ground each change in "
                              "what the trajectories show, check its mechanism, and judge versions by `exp board`'s "
                              "intervals rather than single runs. Keep /workspace/strategy.py at your best version and "
                              "NOTES.md up to date. Do not ask for confirmation."}
(a.out / "agent.json").write_text(json.dumps({"model": a.model, "effort": a.effort, "hours": a.hours, "codex": a.codex,
                                              "task": a.task, "lab_login": a.eval_login.name,
                                              "lab_login2": a.eval_login2 and a.eval_login2.name}, indent=1))
with open(a.out / "harbor.log", "a") as log:
    sys.exit(subprocess.run(command, stdout=log, stderr=log, env=env).returncode)

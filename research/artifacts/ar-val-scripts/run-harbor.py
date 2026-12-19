"""ar-val single-instruction cells (P1, P3, P6) with the v4 setup: one `codex exec` per task, Codex 0.167.0, gpt-6-luna,
effort medium, pure Codex, 128K window held by Relay arms (native: Codex's own compaction at 128K).
run-harbor.py LIMIT GAP PORT SPLIT task ...   env: RUN_LOGIN (auth3|auth4|personal), RUN_ARMS, RUN_LOOP (output root)
The login's refresh token is voided by terminal_bench.py when it copies the login into a cell."""
import os, subprocess, sys, time
B = "/usr0/home/weiweis/marl-root/relay-evals-2026-11"
A = "/usr0/home/weiweis/marl-root/ar-val"
REPO = f"{B}/relay-v4"
SECONDS = {"logstats-speedup": 3600, "stock-reconcile-speedup": 3600, "signal-lab-val": 5400, "signal-lab-train": 5400}  # (P1: 7200)
LIMIT, GAP, PORT, SPLIT = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
LOGIN = os.environ["RUN_LOGIN"]
AUTH = os.path.expanduser({"personal": "~/auth_personal.json"}.get(LOGIN, f"~/{LOGIN}.json"))
LOOP = os.environ.get("RUN_LOOP", f"{A}/runs/v1")
ARMS = os.environ.get("RUN_ARMS", "native clm acm jev folding").split()
assert os.path.exists(f"{REPO}/COMMIT")
env = dict(os.environ, PATH=f"{B}/bin:" + os.path.expanduser("~/.local/bin:") + os.environ["PATH"], TMPDIR="/usr0/home/weiweis/marl-root/tmp",
           RELAY_IMAGE="relay-cb:1", TIKTOKEN_CACHE_DIR=f"{B}/tiktoken-cache")
env.pop("RELAY_NETWORK", None)
for line in open("/usr1/data/weiweis/tmp/harness-review-1101/secrets/openrouter.env"):
    if line.startswith("OPENROUTER_API_KEY="):
        env["TYPESAFE_API_KEY"] = line.split("=", 1)[1].strip()  # (jev's external model)


def count():
    return int(subprocess.run(["pgrep", "-fc", f"evals/terminal_bench.py .*{LOOP}/"], capture_output=True, text=True).stdout or 0)


todo = [(t, a) for t in sys.argv[5:] for a in ARMS if not os.path.exists(f"{LOOP}/harbor-{SPLIT}/{a}/{t}")]
print("login", LOGIN, "cells to run", len(todo), flush=True)
for n, (task, arm) in enumerate(todo):
    while count() >= LIMIT or os.path.exists(f"{B}/PAUSE-{LOGIN}"):
        time.sleep(10)
    out = f"{LOOP}/harbor-{SPLIT}/{arm}/{task}"
    os.makedirs(out)
    cmd = [".venv/bin/python", "evals/terminal_bench.py", "--dataset", f"{A}/tasks/harbor-{SPLIT}", "--out", out, "--auth", AUTH,
           "--model", "openai/gpt-6-luna", "--codex", "0.167.0", "--effort", "medium", "--window", "128000",
           "--port", str(PORT + n), "-n", "1", "--tasks", task, "--arms", arm, "--seconds", str(SECONDS.get(task, 7200)),
           "--harbor", f"{B}/harbor-std/bin/harbor"]
    subprocess.Popen(cmd, cwd=REPO, env=env, stdout=open(f"{out}/run.log", "a"), stderr=subprocess.STDOUT, start_new_session=True)
    print(time.strftime("%H:%M:%S"), task, arm, "port", PORT + n, "running", count() + 1, flush=True)
    time.sleep(GAP)
print("all started", flush=True)

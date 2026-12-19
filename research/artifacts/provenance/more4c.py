"""The v4 Harbor cells not started yet, at a pace the host can take (more4.py with MORE_AUTH: custom-strategy runs).
more4.py LIMIT GAP PORT name:task ...   (MORE_REPO: the Relay snapshot; MORE_LOOP: output root, default loop-v4;
MORE_ARMS: the arms; MORE_SECONDS: the agent's time cap, default 7200; MORE_STEP: LHTB's checkpoint interval)

Every arm: one `codex exec` per task (LHTB: its harness's checkpoints), Codex 0.167.0 from the static package,
pure Codex, effort medium, gpt-6-luna; Relay in a container of its own on the cell's network (RELAY_IMAGE); Harbor 0.22.0
with one dependency set on every host (harbor-std; LHTB: harbor-lhtb, the same plus its drop-in).
"""
import os, subprocess, sys, time
B = "/usr0/home/weiweis/marl-root/relay-evals-2026-11"
ARMS = "native native_default compaction clm folding jev headroom selfcompact autocompact prolong acm mem1".split()
LIMIT, GAP, PORT = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
SF = os.path.exists("/usr1/data/weiweis/relay")
LOOP, REPO = os.environ.get("MORE_LOOP", "loop-v4"), os.environ["MORE_REPO"]
SECONDS, STEP = os.environ.get("MORE_SECONDS", "7200"), os.environ.get("MORE_STEP", "1800")
DATASETS = {"tb": f"{B}/datasets-v4/tb", "science": f"{B}/datasets-v4/science", "pb": f"{B}/datasets-v4/pb", "lhtb": f"{B}/LHTB/tasks"}
LHTB = ["--harbor", f"{B}/harbor-lhtb/bin/harbor", "--official", "10800", "--step", STEP]  # (LHTB 2.0: 3 h, checkpoints)
AUTH = os.path.expanduser(os.environ["MORE_AUTH"])  # (the login for these cells)
assert os.path.exists(f"{REPO}/COMMIT"), "MORE_REPO must be a snapshot"
env = dict(os.environ, PATH=f"{B}/bin:" + os.path.expanduser("~/.local/bin:") + os.environ["PATH"],
           TMPDIR="/usr0/home/weiweis/marl-root/tmp" if SF else f"{B}/tmp", RELAY_IMAGE="relay-cb:1", TIKTOKEN_CACHE_DIR=f"{B}/tiktoken-cache")
env.pop("RELAY_NETWORK", None)
for line in open("/usr1/data/weiweis/tmp/harness-review-1101/secrets/openrouter.env" if SF else f"{B}/secrets/openrouter.env"):
    if line.startswith("OPENROUTER_API_KEY="):
        env["TYPESAFE_API_KEY"] = line.split("=", 1)[1].strip()
def count():
    return int(subprocess.run(["pgrep", "-fc", f"evals/terminal_bench.py .*/{LOOP}/"], capture_output=True, text=True).stdout or 0)
def paused():  # (the quota monitor's file: no new cell while it is there; running ones go on)
    return os.path.exists(f"{B}/PAUSE-{'personal' if os.path.exists('/usr1/data/weiweis/relay') else 'auth2'}")
todo = [(*spec.split(":"), arm) for spec in sys.argv[4:] for arm in os.environ.get("MORE_ARMS", " ".join(ARMS)).split()]
todo = [cell for cell in todo if not os.path.exists(f"{B}/{LOOP}/{cell[0]}/{cell[2]}/{cell[1]}")]
print("cells to run", len(todo), flush=True)
for n, (name, task, arm) in enumerate(todo):
    while count() >= LIMIT or paused():
        time.sleep(10)
    out = f"{B}/{LOOP}/{name}/{arm}/{task}"
    os.makedirs(out)
    cmd = [".venv/bin/python", "evals/terminal_bench.py", "--dataset", DATASETS[name], "--out", out, "--auth", AUTH,
           "--model", "openai/gpt-6-luna", "--codex", "0.167.0", "--effort", "medium", "--window", "128000",
           "--port", str(PORT + n), "-n", "1", "--tasks", task, "--arms", arm, "--seconds", SECONDS,
           *(LHTB if name == "lhtb" else ["--harbor", f"{B}/harbor-std/bin/harbor"])]  # (the same Harbor on every host)
    log = open(f"{out}/run.log", "a")
    subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=log, start_new_session=True)
    print(time.strftime("%H:%M:%S"), name, task, arm, "port", PORT + n, "running", count(), flush=True)
    time.sleep(GAP)
print("all started", flush=True)

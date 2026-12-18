#!/usr/bin/env bash
# One auto-research run: a fresh session (dev and test tokens) in sessions.json, the self-contained task built for it
# (build_env.py: the lab, the dev set, baselines, kit), then Codex on it in relay-cb (Harbor, CodexLoop) until its
# time is up; the verifier scores strategy.py on the hidden test set through evalsvc.py.
#   research.sh NAME START LOGIN LAB_LOGIN [HOURS] [MODEL] [REMOTE_LOGIN] [LAB_LOGIN2]
#   (env: MODE=improve|open, SLOTS=10, SPEND_CAP=150, PANEL_REPEATS=3, NOISE='median ..., up to ...')
#   e.g. research.sh clm-sol-4 clm auth3 auth4 8 gpt-6.2-sol auth_personal auth_personal
set -euo pipefail
NAME=$1; START=$2; LOGIN=$3; LAB=$4; HOURS=${5:-8}; MODEL=${6:-gpt-6.2-sol}; REMOTE=${7:-auth_personal}; LAB2=${8:-}
HERE=$(cd "$(dirname "$0")" && pwd); AR=$(dirname "$HERE")
B=/usr0/home/weiweis/marl-root/relay-evals-2026-11; S=$B/relay-arval9; ARCH=/usr1/data/weiweis/ar-val-runs-archive
TASKS=$HERE/tasks/$NAME; OUT=$AR/runs/research/$NAME
mkdir -p "$TASKS" "$OUT"
if [ -n "${RESUME:-}" ]; then  # (RESUME=<earlier run's name>: this run continues it; its history is the start of ours)
  git clone -q --bare "$AR/runs/research/$RESUME/history.git" "$OUT/history.git" && chmod -R a+rwX "$OUT/history.git"
else
  git init -q --bare --shared=0777 "$OUT/history.git"  # (each commit in the agent's workspace is pushed here at once)
fi
umask 077
python3 - "$HERE/sessions.json" "$NAME" "$REMOTE" <<'PY'
import json, os, secrets, sys
path, name, remote = sys.argv[1:]
s = json.load(open(path)) if os.path.exists(path) else {}
if name in s:
    sys.exit(f"session {name} exists")
s[name] = {"dev_token": secrets.token_hex(16), "test_token": secrets.token_hex(16), "dev_budget": None,
           "max_running": 2, "remote_logins": [remote]}
json.dump(s, open(path, "w"), indent=1)
PY
python3 - "$HERE" "$NAME" "$START" "$HOURS" <<'PY'
import json, os, subprocess, sys
here, name, start, hours = sys.argv[1:]
s = json.load(open(f"{here}/sessions.json"))[name]
subprocess.run(["python3", f"{here}/build_env.py", f"{here}/tasks/{name}", "context-strategy", "--start", start,
                *(["--mode", os.environ["MODE"]] if os.environ.get("MODE") else []),
                "--slots", os.environ.get("SLOTS", "10"), "--spend-cap", os.environ.get("SPEND_CAP", "150"),
                "--panel-repeats", os.environ.get("PANEL_REPEATS", "3"), "--noise", os.environ.get("NOISE", ""),
                "--session", name, "--dev-token", s["dev_token"], "--test-token", s["test_token"], "--hours", hours,
                *(["--resume", f"{os.path.dirname(here)}/runs/research/{os.environ['RESUME']}"] if os.environ.get("RESUME") else [])],
               check=True)
PY
umask 022
exec docker run --rm --name "ar-research-$NAME" --network host --user "$(id -u):$(id -g)" \
  --group-add "$(stat -c %g /var/run/docker.sock)" -e HOME=/tmp -e TMPDIR=/tmp -e PATH="$B/bin:/usr/local/bin:/usr/bin:/bin" \
  -v /var/run/docker.sock:/var/run/docker.sock -v "$S:/relay:ro" -v "$B:$B" -v "$AR:$AR" -v "$ARCH:$ARCH:ro" \
  -v "$HOME/$LOGIN.json:/auth/login.json:ro" -v "$HOME/$LAB.json:/auth/lab.json:ro" \
  ${LAB2:+-v "$HOME/$LAB2.json:/auth/lab2.json:ro"} -w /relay relay-cb:1 \
  python "$HERE/run_research.py" "$TASKS" context-strategy "$OUT" --login /auth/login.json --eval-login /auth/lab.json ${LAB2:+--eval-login2 /auth/lab2.json} \
  --model "$MODEL" --hours "$HOURS"

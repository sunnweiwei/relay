#!/usr/bin/env bash
# Grade the restored functions with the library's own tests, hidden until now: one pytest run per ticket (so a crash in
# one function costs only its own ticket); per ticket, the share of its tests that pass; the reward is the mean.
mkdir -p /logs/verifier
rm -rf /app/tests_hidden && cp -r /tests/hidden /app/tests_hidden
cd /app && python3 - <<'PY'
import json, re, subprocess
tickets = json.load(open("/tests/tickets.json"))
per, log = {}, open("/logs/verifier/pytest.txt", "w")
for tid, units in tickets.items():
    try:
        r = subprocess.run(["python", "-m", "pytest", "-q", "-rA", "-p", "no:cacheprovider", *units], capture_output=True, text=True, timeout=300)
        out = r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        out = "TIMEOUT"
    log.write(f"===== {tid}\n{out}\n")
    status = {}
    for st, node in re.findall(r"(?m)^(PASSED|FAILED|ERROR) (\S+)", out):
        status[node] = status.get(node, True) and st == "PASSED"
    per[tid] = sum(status.values()) / len(status) if status else 0.0
reward = sum(per.values()) / len(per)
json.dump({"per_ticket": per, "reward": reward}, open("/logs/verifier/details.json", "w"), indent=1)
open("/logs/verifier/reward.txt", "w").write(f"{reward:.4f}\n")
print(json.dumps(per), "reward", round(reward, 4))
PY

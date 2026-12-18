#!/usr/bin/env bash
# Score /workspace/strategy.py on the hidden test set through the evaluation service; reward = mean score - lam *
# log2(cost / baseline cost) when the cost is above the baseline's.
mkdir -p /logs/verifier
python3 - <<'PY'
import json, math, socket, struct, time, urllib.request
meta = json.load(open("/tests/meta.json"))
def gateway():
    for line in open("/proc/net/route").read().splitlines()[1:]:
        f = line.split()
        if f[1] == "00000000":
            return socket.inet_ntoa(struct.pack("<L", int(f[2], 16)))
base = "http://%s:%s" % (gateway(), meta["service_port"])
token = open("/tests/test_token").read().strip()
def call(method, path, body=None):
    req = urllib.request.Request(base + path, method=method, data=json.dumps(body).encode() if body else None,
                                 headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())
jid = call("POST", "/v1/eval", {"split": "test", "strategy": open("/workspace/strategy.py").read()})["job"]
while (job := call("GET", "/v1/jobs/" + jid))["state"] == "running":
    time.sleep(60)
res = job.get("results") or {}
score, cost = res.get("mean_score") or 0.0, res.get("mean_cost_usd")
ref = (meta.get("baseline") or {}).get("mean_cost_usd")
penalty = meta["lam"] * math.log2(cost / ref) if (cost and ref and cost > ref) else 0.0
reward = max(0.0, score - penalty) if job["state"] == "done" else 0.0
json.dump({"job": jid, "state": job["state"], "error": job.get("error"), "mean_score": score, "mean_cost_usd": cost,
           "baseline": meta.get("baseline"), "penalty": penalty, "reward": reward}, open("/logs/verifier/details.json", "w"), indent=1)
open("/logs/verifier/reward.txt", "w").write("%.4f\n" % reward)
print("test score", score, "cost", cost, "penalty", round(penalty, 4), "reward", round(reward, 4))
PY

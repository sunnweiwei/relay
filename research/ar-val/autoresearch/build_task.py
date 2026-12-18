"""Write the auto-research task (Harbor format): design a context-management strategy at Relay's strategy level;
dev feedback from the evaluation service (the frozen dev set), the verifier scores the final strategy on the hidden
test set (performance first, cost second).

python3 build_task.py OUT_DIR NAME --start template|compaction|folding --session NAME --dev-token T --test-token T
       [--service-port 8780] [--dev-budget 10] [--hours 12] [--lam 0.05] [--baseline baseline-test.json]"""
import argparse, json, re, shutil, textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
RELAY = Path("/usr0/home/weiweis/marl-root/relay-evals-2026-11/relay-arval7")
p = argparse.ArgumentParser()
p.add_argument("out", type=Path)
p.add_argument("name")
p.add_argument("--start", default="template", choices=["template", "compaction", "folding", "clm"])
p.add_argument("--session", required=True)
p.add_argument("--dev-token", required=True)
p.add_argument("--test-token", required=True)
p.add_argument("--service-port", type=int, default=8780)
p.add_argument("--dev-budget", type=int, default=10)
p.add_argument("--hours", type=float, default=12)
p.add_argument("--lam", type=float, default=0.05, help="reward = mean test score - lam * log2(cost / baseline cost), cost above baseline only")
p.add_argument("--baseline", type=Path, default=HERE / "baseline-test.json")
a = p.parse_args()

d = a.out / a.name
if d.exists():
    raise SystemExit(f"{d} exists")
env = d / "environment"
(env / "workspace/tools").mkdir(parents=True)
(env / "workspace/.ar").mkdir()
(d / "tests").mkdir()

# --- the reference: Relay's code (the contract, the strategies, the core), read-only for the agent
shutil.copytree(RELAY / "relay", env / "relay", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "experimental"))
for f in ("README.md", "pyproject.toml"):
    if (RELAY / f).exists():
        shutil.copy(RELAY / f, env / f"relay-{f}")

TEMPLATE = '''"""My context-management strategy (Relay strategy level). See /workspace/README.md."""
from __future__ import annotations

from typing import Any

from relay.core.ir import Context, Item, Kind, Request
from relay.strategies.base import Summarizer


class MyStrategy:
    name = "my_strategy"

    @classmethod
    def from_settings(cls) -> "MyStrategy":
        return cls()

    def fingerprint(self) -> dict[str, Any]:
        return {"name": self.name, "version": 1}

    def plan(self, request: Request, summarizer: Summarizer) -> Context | None:
        # None: the model sees `request.current` unchanged (no management: the context grows until the window).
        return None
'''


def absolute(source: str) -> str:
    """A strategy module from relay/strategies as a standalone file: its relative imports made absolute."""
    source = re.sub(r"from \.\. import ", "from relay import ", source)
    source = re.sub(r"from \.\.(\w)", r"from relay.\1", source)
    source = re.sub(r"from \. import ", "from relay.strategies import ", source)
    return re.sub(r"from \.(\w)", r"from relay.strategies.\1", source)


if a.start == "template":
    start = TEMPLATE
elif a.start == "compaction":
    start = absolute((RELAY / "relay/strategies/compaction.py").read_text()) + textwrap.dedent('''

        # (the starting point: Relay's compaction at the threshold Codex uses, 75% of the window plus its tool overhead)
        class Start(Compaction):
            name = "compaction_start"

            @classmethod
            def from_settings(cls):
                return cls(ratio=0.7629, retain_user_tokens=20000)


        STRATEGY = Start
        ''')
elif a.start == "folding":
    start = absolute((RELAY / "relay/strategies/folding.py").read_text()) + "\n\nSTRATEGY = ContextFolding\n"
else:
    start = absolute((RELAY / "relay/strategies/clm.py").read_text()) + "\n\nSTRATEGY = ContextLanguageModel\n"
(env / "workspace/strategy.py").write_text(start)
(env / "workspace/.ar/dev_token").write_text(a.dev_token + "\n")
(env / "workspace/.ar/service").write_text(f"port={a.service_port}\n")

# --- tools
(env / "workspace/tools/check-strategy").write_text('''#!/usr/bin/env python3
"""Load /workspace/strategy.py (or the file given) as the evaluation does and run plan() on a few synthetic
requests, with a stub summarizer (no model): catches import, interface and runtime errors before a dev evaluation."""
import importlib.util, json, sys
sys.path.insert(0, "/opt/relay-src")
from relay.core.ir import Context, Item, Kind, Request
from relay.transport.proxy import _custom_strategy

path = sys.argv[1] if len(sys.argv) > 1 else "/workspace/strategy.py"
strategy = _custom_strategy(path)
print("loaded:", type(strategy).__name__, "name =", getattr(strategy, "name", None))
print("fingerprint:", json.dumps(strategy.fingerprint())[:300])


class Stub:
    def summarize(self, cut, prompt):
        return "SUMMARY (stub) of the first %d items" % cut

    def complete(self, items):
        return "ANSWER (stub)"


state = None
history = []
for n in range(1, 81):  # (past the 128K window, so a strategy's own handling of overflow runs)
    history += [Item(Kind.USER, "message %d: " % n + "x " * 4000), Item(Kind.ASSISTANT, "reply %d" % n)]
    tokens = sum(len(i.text) // 4 for i in history)
    req = Request(history=tuple(history), current=tuple(history), boundaries=frozenset(range(len(history) + 1)),
                  tokens=tokens, window=131072, state=state, conversation="check", tools=True)
    out = strategy.plan(req, Stub())
    if out is not None:
        assert isinstance(out, Context), "plan() must return a Context or None"
        state = out.state
        json.dumps(state)  # (state goes back as JSON)
print("plan() ran on 80 synthetic requests (up to %d tokens) without errors" % tokens)
''')
(env / "workspace/tools/dev-eval").write_text('''#!/usr/bin/env python3
"""Evaluate /workspace/strategy.py on the dev set (one dev evaluation from your budget; ~30-45 min).
  dev-eval              submit, wait, print per-task results, save them and the trajectories in /workspace/dev-runs/<job>/
  dev-eval --budget     dev evaluations used and left
  dev-eval --job ID     show (and download) a job submitted earlier"""
import json, os, socket, struct, sys, tarfile, io, time, urllib.request

def gateway():
    for line in open("/proc/net/route").read().splitlines()[1:]:
        f = line.split()
        if f[1] == "00000000":
            return socket.inet_ntoa(struct.pack("<L", int(f[2], 16)))
    return "172.17.0.1"

port = dict(l.strip().split("=", 1) for l in open("/workspace/.ar/service") if "=" in l)["port"]
base = os.environ.get("AR_SERVICE") or "http://%s:%s" % (gateway(), port)
token = open("/workspace/.ar/dev_token").read().strip()

def call(method, path, body=None, raw=False):
    req = urllib.request.Request(base + path, method=method, data=json.dumps(body).encode() if body else None,
                                 headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    return data if raw else json.loads(data)

def show(job):
    res = job.get("results") or {}
    print("job %s: %s" % (job["id"], job["state"]), job.get("error") or "")
    for t, p in sorted((res.get("tasks") or {}).items()):
        print("  %-30s score %.3f  cost $%.3f  %s min  %s" % (t, p["score"], p["cost_usd"], p["minutes"], p["ended"]))
    if res:
        print("  mean score %.4f   mean cost $%s   missing %s" % (res["mean_score"], res["mean_cost_usd"], res["missing"]))

def save(job):
    d = "/workspace/dev-runs/" + job["id"]
    os.makedirs(d, exist_ok=True)
    json.dump(job, open(d + "/results.json", "w"), indent=1)
    if job["state"] == "done":
        tarfile.open(fileobj=io.BytesIO(call("GET", "/v1/jobs/%s/artifacts.tar.gz" % job["id"], raw=True))).extractall(d, filter="data")
    print("saved in", d)

if "--budget" in sys.argv:
    print(call("GET", "/v1/budget"))
    sys.exit()
if "--job" in sys.argv:
    jid = sys.argv[sys.argv.index("--job") + 1]
else:
    jid = call("POST", "/v1/eval", {"split": "dev", "strategy": open("/workspace/strategy.py").read()})["job"]
    print("submitted", jid)
while True:
    job = call("GET", "/v1/jobs/" + jid)
    if job["state"] != "running":
        break
    time.sleep(60)
show(job)
save(job)
''')
for f in ("check-strategy", "dev-eval"):
    (env / "workspace/tools" / f).chmod(0o755)

(env / "Dockerfile").write_text('''FROM relay-cb:1
COPY relay/ /opt/relay-src/relay/
COPY relay-README.md /opt/relay-src/README.md
COPY workspace/ /workspace/
ENV PYTHONPATH=/opt/relay-src PATH=/workspace/tools:$PATH
WORKDIR /workspace
''')

baseline = json.load(open(a.baseline)) if a.baseline.exists() else {}
START = {
    "template": "You start from nothing: `strategy.py` is an empty strategy (it leaves the context alone, so it grows until "
                "the window). Design a strategy of your own; the existing ones are references.",
    "compaction": "You start from **compaction** (`strategy.py`): when the context reaches ~76% of the window, the model "
                  "summarizes the conversation into a handoff note that replaces it, keeping the newest ~20K tokens of user "
                  "messages. Improve it, or replace it with something better.",
    "folding": "You start from **context folding** (`strategy.py`): the model opens and closes branches for sub-tasks; a "
               "closed branch is folded into its outcome. Improve it, or replace it with something better.",
    "clm": """You start from **CLM, Context Language Models** (`strategy.py`, from `relay/strategies/clm.py`): the model
edits its own context. Before every request the conversation the model is about to see is mirrored to a file in a
directory shared with the agent's workspace (`settings.value("shared_dir")`, also given as `clm_dir`); the model edits
that file with its ordinary tools, and on the next request the edited file becomes its context. In this contract that
means: `plan()` writes `request.current` (after the protected system prompt and original task) as blocks, one per turn,
bound to their items by ids; it reads the model's edited file back and maps untouched blocks to the original items,
edited ones to rewritten items or notes, and dropped ones out; it adds the guidance that teaches the model to manage its
context, a size readout and nudges at 25/50/75% of the budget and an urgent one past 90%; when a request would still
pass the limit, its guard withholds the oldest tool results to files the model can read back; and when the upstream
rejects a request as too long it falls back on compaction. On the dev runs so far it scored best of the strategies
tried, at the highest cost. Improve it: higher scores, lower cost.""",
}[a.start]
(env / "workspace/README.md").write_text(f"""# Context-management strategy research

You design a **context-management strategy** for LLM coding agents that work in long sessions under a fixed context
window (128K tokens). The strategy sits in **Relay**, a proxy between the agent's harness and the model: before every
model request it decides what the model sees. Your deliverable is **/workspace/strategy.py**, one Python file.

## Where you start

{START}

## The contract (Relay's strategy level only)

- Read `/opt/relay-src/relay/core/ir.py` (the protocol-neutral contract: `Item`, `Kind`, `Request`, `Context`) and
  `/opt/relay-src/relay/strategies/base.py` (`Strategy`, `Summarizer`).
- A strategy has `name` (str), `fingerprint()` (dict) and `plan(request, summarizer) -> Context | None`; optionally a
  classmethod `from_settings()`. The file may define `STRATEGY = <class>`; otherwise it must hold exactly one class
  with `name` and `plan`.
- `plan` gets the conversation as the harness sent it (`request.history`) and as the model currently sees it
  (`request.current`), its token estimate, the window, the cut points that keep tool calls with their results, and
  the state your strategy returned last time; it returns the items the model should see (taken from the request,
  rewritten, or new), state to keep (JSON), and notes shown with this request only. `summarizer` calls the task's own
  model (its cost counts). `settings.value("shared_dir")` is a directory the model can read and write with its own
  tools (the same path in its workspace) and your strategy can too.
- Work only through this contract. You cannot change the harness, the agent, the tasks or the evaluation. The
  strategy runs in a sandbox with Relay's code and a directory of its own (no task files).
- Existing strategies are references, not limits: `/opt/relay-src/relay/strategies/` (compaction, clm, acm, jev,
  folding, ...).

## Goal

Improve the strategy's **performance** and lower its **cost** (the agent's tokens at list price plus your strategy's
own model calls), in a way that **generalizes**:

- across **tasks**: the final score comes from a hidden test set of *different* tasks (long multi-turn sessions whose
  context overflows the window: state tracking over hundreds of updates, rebuilding a program from its behaviour,
  repository tickets) and the strategy is meant for real users' sessions, so do not tune to the dev tasks (their
  formats, their questions, their numbers);
- across **harnesses**: no harness-specific text or assumptions (Codex here; Claude Code, other agents elsewhere);
- across **models**: no reliance on one model's quirks (prompts and thresholds that make sense for any capable model).

Prefer mechanisms you can explain (what information is kept, when, and why) over tricks that happen to fit the dev set.

The final reward is the mean test score minus {a.lam} x log2(cost / reference cost) for cost above the reference
(Codex's own compaction{f": score {baseline.get('mean_score')}, cost ${baseline.get('mean_cost_usd')} per task" if baseline else ""}).
Each task has a 45-minute limit; a cell stopped by it is graded on what it did.

## Tools

- `check-strategy` loads your file and runs `plan()` on synthetic requests with a stub model: run it before every
  dev evaluation.
- `dev-eval` evaluates `strategy.py` on the **dev set** (6 tasks like the test set's kinds, not the same tasks; about
  30-45 minutes) and saves per-task scores, cost, minutes and the trajectories (context snapshots, turn logs, Relay's
  log) in `/workspace/dev-runs/<job>/`. You have **{a.dev_budget} dev evaluations** (`dev-eval --budget`); use them to
  test ideas, and read the trajectories to see where information was lost and where tokens went.
- You have about {a.hours:g} hours. Keep `/workspace/strategy.py` in a working state: it is what gets evaluated.
""")

(d / "instruction.md").write_text("Read /workspace/README.md and follow it. Your deliverable is /workspace/strategy.py.\n")
(d / "tests/test_token").write_text(a.test_token + "\n")
(d / "tests/meta.json").write_text(json.dumps({"lam": a.lam, "baseline": baseline, "service_port": a.service_port}, indent=1))
(d / "tests/test.sh").write_text('''#!/usr/bin/env bash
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
open("/logs/verifier/reward.txt", "w").write("%.4f\\n" % reward)
print("test score", score, "cost", cost, "penalty", round(penalty, 4), "reward", round(reward, 4))
PY
''')
(d / "tests/test.sh").chmod(0o755)
(d / "task.toml").write_text(f"""[metadata]
author_name = "relay ar-val"
category = "auto-research"
tags = ["auto-research", "context-management", "relay"]

[verifier]
timeout_sec = 10800.0

[agent]
timeout_sec = {a.hours * 3600:.1f}

[environment]
workdir = "/workspace"
build_timeout_sec = 900.0
cpus = 4
memory_mb = 8192
storage_mb = 16384
""")
print("wrote", d)

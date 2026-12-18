"""Write the auto-research task (Harbor format), self-contained: the agent designs a context-management strategy at
Relay's strategy level and runs its own experiments in its container (exp: any task, any subset, repeats, its own
tasks; every trajectory on disk), with the dev set, the strategies' runs on it (baselines) and a kit to build tasks.
The hidden test set stays on the host: the verifier scores the final strategy there (evaluation service, sandboxed).

python3 build_env.py OUT_DIR NAME --start template|compaction|folding|clm --session NAME --dev-token T --test-token T
       [--service-port 8780] [--hours 8] [--lam 0.05] [--baseline baseline-test.json] [--slots 6] [--spend-cap 40]"""
import argparse, json, re, shutil, textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
AR = HERE.parent
RELAY = Path("/usr0/home/weiweis/marl-root/relay-evals-2026-11/relay-arval7")
CB_KV = Path("/usr0/home/weiweis/marl-root/relay-evals-2026-11/CB/tasks/kv-store-R130-seed42/instruction.md")
p = argparse.ArgumentParser()
p.add_argument("out", type=Path)
p.add_argument("name")
p.add_argument("--start", default="template", choices=["template", "compaction", "folding", "clm"])
p.add_argument("--session", required=True)
p.add_argument("--dev-token", required=True)
p.add_argument("--test-token", required=True)
p.add_argument("--service-port", type=int, default=8780)
p.add_argument("--hours", type=float, default=8)
p.add_argument("--lam", type=float, default=0.05)
p.add_argument("--baseline", type=Path, default=HERE / "baseline-test.json")
p.add_argument("--slots", type=int, default=6)
p.add_argument("--spend-cap", type=float, default=40)
a = p.parse_args()

d = a.out / a.name
if d.exists():
    raise SystemExit(f"{d} exists")
env = d / "environment"
ar = env / "ar"
(env / "workspace/.ar").mkdir(parents=True)
(d / "tests").mkdir()

# --- Relay's code (the contract, the strategies; the local Relay runs it)
shutil.copytree(RELAY / "relay", env / "relay", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "experimental"))
shutil.copy(RELAY / "README.md", env / "relay-README.md")

# --- /opt/ar: the local harness, the dev tasks, the kit (root's alone: the evaluated model's commands cannot read it)
shutil.copytree(HERE / "local", ar / "harness", ignore=shutil.ignore_patterns("__pycache__", "config.json", "bash-wrapper"))
shutil.copy(HERE / "local/bash-wrapper", env / "bash-wrapper")
conf = json.loads((HERE / "local/config.json").read_text()) | {"slots": a.slots, "spend_cap_usd": a.spend_cap}
(ar / "config.json").write_text(json.dumps(conf, indent=1))
shutil.copytree(AR / "tasks/val-frozen", ar / "tasks")
shutil.copytree(Path("/usr0/home/weiweis/marl-root/relay-evals-2026-11/tiktoken-cache"), ar / "tiktoken")
kit = ar / "kit"
kit.mkdir()
for f in ("config_drift.py", "config_drift_solve.py", "incident_logs.py", "incident_logs_solve.py",
          "requirements_memory.py", "requirements_memory2.py", "requirements_memory_solve.py", "cbtask.py"):
    shutil.copy(AR / "gen" / f, kit / f)
shutil.copy(CB_KV, kit / "kv-store-instruction.md")
cbt = (kit / "cbtask.py").read_text()
(kit / "cbtask.py").write_text(cbt.replace(
    'CB_TASK = Path("/usr0/home/weiweis/marl-root/relay-evals-2026-11/CB/tasks/kv-store-R130-seed42")  # (its vendored graders)',
    'CB_TASK = Path(__file__).parent  # (kv-store-instruction.md: the turn protocol text)').replace(
    '(CB_TASK / "instruction.md")', '(CB_TASK / "kv-store-instruction.md")'))
(kit / "README.md").write_text("""# Task kit

A local task is a directory:

    instruction.md                 the task's instruction (the first message; the stream's first message follows it)
    environment/stream/chunks.jsonl  the messages, one JSON object per line: {"index": i, "header": "...", "body": "..."};
                                   a header "question Q001 Q002" marks a message that ends with those questions
    environment/app/               (optional) files the work directory starts with
    task.toml                      (optional) [agent] timeout_sec, [environment] workdir (paths in the instruction
                                   under it are rewritten to the cell's work directory)
    tests/ one of:
      gold.json                    {"queries": [{"key": "Q001", "value": "<key>=<value>;"}, ...]}: a question is right
                                   when the last `<key>=value;` the agent wrote in the turn that received it equals
                                   the value exactly
      tickets.json + hidden/       repository tasks: {"ticket": ["pytest node ids or files", ...]} run on a copy of the
                                   work directory with hidden/ copied in as tests_hidden/
      grade.py                     anything else: `python3 grade.py --workdir W --agent-dir A --out O` writes
                                   O/result.json with {"score": <0..1>, ...} (A holds the turn logs and snapshots)

Run one with `exp run /path/to/task` (any number at once). The dev tasks in /opt/ar/tasks are examples of the
format.

Generators of the dev set's three state-tracking families (each with an independent solver for its gold answers):

    cd /opt/ar/kit
    AR_MERGE_TOKENS=8000 python3 config_drift.py /workspace/mytasks cd-s7 7 [--changes 700 --queries 40 ...]
    AR_MERGE_TOKENS=8000 python3 incident_logs.py /workspace/mytasks il-s7 7
    AR_MERGE_TOKENS=8000 python3 requirements_memory2.py /workspace/mytasks rm-s7 7

(`--help` lists each one's knobs: length, number of questions, noise. AR_MERGE_TOKENS bundles consecutive messages
up to that many tokens, as the dev set does.) These are the dev set's families; the hidden test set uses other
tasks, so build other kinds too: anything a long real session looks like.
""")

# --- the starting strategy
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
(env / "workspace/start_strategy.py").write_text(start)
(env / "workspace/.ar/dev_token").write_text(a.dev_token + "\n")
(env / "workspace/.ar/service").write_text(f"port={a.service_port}\n")

(env / "Dockerfile").write_text('''FROM relay-cb:1
RUN pip install --no-cache-dir pytest==8.3.5 && cp /bin/bash /bin/bash.real
COPY bash-wrapper /bin/bash
COPY relay/ /opt/relay-src/relay/
COPY relay-README.md /opt/relay-src/README.md
COPY ar/ /opt/ar/
COPY workspace/ /workspace/
RUN chmod 755 /bin/bash && chmod -R go-rwx /opt/ar /workspace && mkdir -p /cells /opt/ar/secrets && chmod 711 /cells \\
 && ln -s /opt/ar/harness/exp.py /usr/local/bin/exp && ln -s /opt/ar/harness/check_strategy.py /usr/local/bin/check-strategy \\
 && chmod 700 /opt/ar/harness/exp.py /opt/ar/harness/check_strategy.py && ln -s /opt/ar/baselines /workspace/baselines \\
 && ln -s /opt/ar/kit /workspace/kit && ln -s /opt/ar/tasks /workspace/dev-tasks
ENV PYTHONPATH=/opt/relay-src TIKTOKEN_CACHE_DIR=/opt/ar/tiktoken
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
    "clm": """You start from **CLM, Context Language Models** (`strategy.py`, from `relay/strategies/clm.py`; a copy stays in
`start_strategy.py`): the model edits its own context. Before every request the conversation the model is about to
see is mirrored to a file in a directory shared with the agent's workspace (`settings.value("shared_dir")`, also
given as `clm_dir`); the model edits that file with its ordinary tools, and on the next request the edited file
becomes its context. In this contract that means: `plan()` writes `request.current` (after the protected system
prompt and original task) as blocks, one per turn, bound to their items by ids; it reads the model's edited file back
and maps untouched blocks to the original items, edited ones to rewritten items or notes, and dropped ones out; it adds
the guidance that teaches the model to manage its context, a size readout and nudges at 25/50/75% of the budget and an
urgent one past 90%; when a request would still pass the limit, its guard withholds the oldest tool results to files
the model can read back; and when the upstream rejects a request as too long it falls back on compaction. On the dev
set it scored best of the strategies tried, at the highest cost (see the baselines). Improve it: higher scores, lower
cost.""",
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
- Work only through this contract. You cannot change the harness, the agent, the tasks or the evaluation. In the final
  evaluation the strategy runs in a sandbox with Relay's code and a directory of its own (no task files, no network
  beyond the model).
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

## Your lab: run any experiment, as often as you like

Everything runs in this container. `exp` runs your strategy on tasks: each cell starts a Relay with the strategy file
and the evaluated agent (Codex, gpt-6-luna, effort medium, the official harness's settings) and feeds it the task's
messages one per turn, then grades it by the official rules. Jobs run in the background; up to {a.slots} cells run at
once over all jobs (the model login's rate limit), the rest queue.

    check-strategy [FILE]                    load the file and run plan() on synthetic requests (seconds, no model)
    exp tasks                                the dev tasks
    exp run [TASK ...] [--strategy F] [--repeat K] [--label L]    -> a job id at once (TASK: a dev task or a directory)
    exp wait JOB...  /  exp show JOB [--cells]  /  exp compare JOB...  /  exp ls  /  exp cancel JOB  /  exp spend

- **Any subset**: one task, one task five times (`--repeat 5`: the same task varies run to run; compare means), all
  of them, several strategy variants side by side (`--strategy variant.py`, then `exp compare`).
- **Your own data**: build tasks of your own (`/workspace/kit/README.md`: the format, and generators of the dev set's
  families) and run them with `exp run /path/to/task`. Short tasks you design to probe one behaviour are often more
  informative than a full run.
- **Every trajectory**: `/workspace/exp/<job>/cells/<task>-r<k>/` holds `result.json`, `grade/details.json` (each
  question with the expected and the given answer, or each ticket's tests), `agent/context_snapshots/turn-*.json`
  (exactly what the model saw at each turn), `agent/codex-turn-*.jsonl` (each turn's commands, outputs and messages),
  `agent/interactive_stream.json` (which message arrived in which turn), `relay/` (`relay.log`, `events.jsonl`:
  your strategy's actions and its own model calls; `trace.jsonl`: every request as sent and as forwarded), and the
  model's work directory `/cells/<job>/<task>-r<k>/work`.
- **Baselines**: `/workspace/baselines/` holds the existing strategies' runs on the dev set (native = Codex's own
  compaction, clm, acm, jev, folding) in the same layout, with their scores and costs (`baselines/README.md`).
- Spend: about $0.05-0.10 per state-tracking cell, $0.10-0.25 per repository cell (list price); the lab stops new cells
  at ${a.spend_cap:g} in total (`exp spend`).
- The program-rebuild dev tasks (oak, md4c) need their own images and grader: `exp run --remote [TASK ...]` runs any dev
  tasks through the official harness on the host (Docker per cell, strategy sandboxed; slower; results and
  trajectories are downloaded into /workspace/exp/ as well).

You have about {a.hours:g} hours. Keep `/workspace/strategy.py` in a working state at all times: it is what gets
evaluated when your time is up. Keep notes of what you tried and what you learned in `/workspace/NOTES.md`.
""")

(d / "instruction.md").write_text("Read /workspace/README.md and follow it. Your deliverable is /workspace/strategy.py.\n")
(d / "tests/test_token").write_text(a.test_token + "\n")
(d / "tests/meta.json").write_text(json.dumps({"lam": a.lam, "baseline": baseline, "service_port": a.service_port}, indent=1))
shutil.copy(HERE / "verifier_test.sh", d / "tests/test.sh")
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
cpus = 16
memory_mb = 32768
storage_mb = 32768
""")
print("wrote", d)

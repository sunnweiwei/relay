"""Write the auto-research task (Harbor format), self-contained: the agent designs a context-management strategy at
Relay's strategy level and runs its own experiments in its container (exp: any task, any subset, repeats, its own
tasks; every trajectory on disk), with the seed tasks (all of them its to use), existing strategies' runs on them
(baselines) and a kit to build more. The verifier only keeps and checks the deliverable: the real evaluation runs
apart, on benchmarks the agent never sees.

python3 build_env.py OUT_DIR NAME --start template|compaction|folding|clm --session NAME --dev-token T --test-token T
       [--service-port 8780] [--hours 8] [--lam 0.05] [--baseline baseline-test.json] [--slots 6] [--spend-cap 40]"""
import argparse, json, re, shutil, textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
AR = HERE.parent
RELAY = Path("/usr0/home/weiweis/marl-root/relay-evals-2026-11/relay-arval9")  # (the test set's snapshot)
CB_KV = Path("/usr0/home/weiweis/marl-root/relay-evals-2026-11/CB/tasks/kv-store-R130-seed42/instruction.md")
p = argparse.ArgumentParser()
p.add_argument("out", type=Path)
p.add_argument("name")
p.add_argument("--start", default="template", choices=["template", "compaction", "folding", "clm"])
p.add_argument("--mode", choices=["improve", "open"], help="improve: keep the start strategy's mechanism and improve it "
               "(compared with the start itself); open: any design (all strategies as references). Default: improve, "
               "open for the template")
p.add_argument("--session", required=True)
p.add_argument("--dev-token", required=True)
p.add_argument("--test-token", required=True)
p.add_argument("--service-port", type=int, default=8780)
p.add_argument("--hours", type=float, default=8)
p.add_argument("--lam", type=float, default=0.05)
p.add_argument("--panel-repeats", type=int, default=3, help="runs per panel task in `exp eval`")
p.add_argument("--noise", default="", help="the measured run-to-run noise, for the README (e.g. 'median 0.05, up to 0.12')")
p.add_argument("--baseline", type=Path, default=HERE / "baseline-test.json")
p.add_argument("--slots", type=int, default=6)
p.add_argument("--spend-cap", type=float, default=60)
p.add_argument("--tasks", default="tasks/seed-final", help="the seed tasks (all of them the agent's to use), relative to ar-val")
p.add_argument("--resume", type=Path, help="an earlier run's directory (runs/research/<name>): its workspace, notes, "
               "experiments and git history become this run's starting point (owner 12-16: runs continue in steps)")
a = p.parse_args()
a.mode = a.mode or ("open" if a.start == "template" else "improve")
if a.mode == "improve" and a.start == "template":
    p.error("an improvement run needs a start strategy (compaction, folding or clm)")

d = a.out / a.name
if d.exists():
    raise SystemExit(f"{d} exists")
env = d / "environment"
ar = env / "ar"
(env / "workspace/.ar").mkdir(parents=True)
(d / "tests").mkdir()

# --- Relay's code (the contract, the strategies; the local Relay runs it)
shutil.copytree(RELAY / "relay", env / "relay", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "experimental"))

# --- /opt/ar: the local harness, the dev tasks, the kit (root's alone: the evaluated model's commands cannot read it)
shutil.copytree(HERE / "local", ar / "harness", ignore=shutil.ignore_patterns("__pycache__", "config.json", "bash-wrapper"))
shutil.copy(HERE / "local/bash-wrapper", env / "bash-wrapper")
conf = json.loads((HERE / "local/config.json").read_text()) | {"slots_per_login": a.slots, "spend_cap_usd": a.spend_cap}
PANEL = ["analyst-s1", "analyst-s2", "maint-sqlglot-b", "maint-tomlkit-b-ci", "maint-sqlglot-b-long",
         "maint-pint-backlog", "maint-tomlkit-backlog", "repo-session-boltons"]  # (long real tasks where the context
# overflows and the start strategies differ most; 11-26)
conf |= {"panel": PANEL, "panel_repeats": a.panel_repeats}
if a.mode == "improve":
    conf["reference_arm"] = a.start  # (exp show lists the start strategy's baseline beside each task; exp board pairs)
(ar / "config.json").write_text(json.dumps(conf, indent=1))
shutil.copytree(AR / a.tasks, ar / "tasks")
shutil.copytree(Path("/usr0/home/weiweis/marl-root/relay-evals-2026-11/tiktoken-cache"), ar / "tiktoken")
kit = ar / "kit"
kit.mkdir()
for f in ("config_drift.py", "config_drift_solve.py", "incident_logs.py", "incident_logs_solve.py",
          "requirements_memory.py", "requirements_memory2.py", "requirements_memory_solve.py", "cbtask.py",
          "schema_migrations.py", "schema_migrations_solve.py", "ticket_tracker.py", "ticket_tracker_solve.py",
          "experiment_tracker.py", "experiment_tracker_solve.py"):
    shutil.copy(AR / "gen" / f, kit / f)
for f in ("analyst_session.py", "analyst_session_solve.py", "gui_task.py", "gui_grade.py", "build_chain.py", "mine_chains.py"):
    shutil.copy(AR / "gen2" / f, kit / f)
shutil.copytree(AR / "gen2/gui", kit / "gui", ignore=shutil.ignore_patterns("__pycache__"))
shutil.copy(CB_KV, kit / "kv-store-instruction.md")
cbt = (kit / "cbtask.py").read_text()
(kit / "cbtask.py").write_text(cbt.replace(
    'CB_TASK = Path("/usr0/home/weiweis/marl-root/relay-evals-2026-11/CB/tasks/kv-store-R130-seed42")  # (its vendored graders)',
    'CB_TASK = Path(__file__).parent  # (kv-store-instruction.md: the turn protocol text)').replace(
    '(CB_TASK / "instruction.md")', '(CB_TASK / "kv-store-instruction.md")'))
(kit / "README.md").write_text("""# Task kit

A task is a directory (the seed tasks in /workspace/seed-tasks are examples of every kind):

    instruction.md                  the task's instruction (the first message; the stream's first message follows it)
    environment/stream/chunks.jsonl the messages, one JSON object per line: {"index": i, "header": "...", "body": "..."};
                                    a header "question Q001 Q002" marks a message that ends with those questions
    environment/app/                (optional) files the work directory starts with (a repository, data files, tools)
    environment/service/start       (optional) a background program started as root before the session:
                                    `start WORK_DIR STATE_DIR` (the screenshot sessions' app; its state stays private)
    task.toml                       (optional) [agent] timeout_sec; [environment] workdir (paths under it in the
                                    instruction point at the cell's work directory); [environment.env] variables
    tests/ one of:
      grade.py                      `python3 grade.py --workdir W --agent-dir A --out O [--service-dir S]` writes
                                    O/result.json with {"score": <0..1>, ...} (A: the turn logs and snapshots)
      gold.json                     {"queries": [{"key": "Q001", "value": "Q001=<value>;", "tolerance": 0.01?}]}:
                                    the last `Q001=...;` the agent wrote in the turn that received it must match
      tickets.json + hidden/        {"T01": ["tests_hidden/<file>::<test>", ...]}: run on a copy of the work directory
                                    with hidden/ copied in as tests_hidden/; per ticket, the share of its tests passing

Run any task directory with `exp run /path/to/task` (as many at once as you like).

Generators and builders behind the seed tasks (see each file's docstring and --help):
- state tracking: config_drift.py, incident_logs.py, requirements_memory2.py, schema_migrations.py, ticket_tracker.py,
  experiment_tracker.py, each with an independent *_solve.py; e.g.
  `AR_MERGE_TOKENS=8000 python3 config_drift.py /workspace/mytasks cd-s7 7` (AR_MERGE_TOKENS bundles messages);
- analyst sessions: `python3 analyst_session.py /workspace/mytasks an-s7 7 [--filler 8 --questions 30]` (pandas),
  checked by analyst_session_solve.py;
- screenshot sessions: `python3 gui_task.py /workspace/mytasks gui-s7 7 [--requests 40]` (gui/app.py, gui_grade.py);
- maintainer sessions from a repository's real history: mine_chains.py finds runs of consecutive fix commits with
  tests; build_chain.py turns one into a task (needs a git clone, so network; without the GitHub CLI the commit
  messages are the tickets).

What makes a task useful here (the standards the seed tasks were built to):
- real context pressure: the session overflows the window several times, and information from early on is needed
  much later, after a lot of other material has come in (user messages, tool output, images);
- a correctness standard you can check directly (tests, exact answers, final state), not a judgement by a model;
- room to move: run a reference strategy (start_strategy.py, or the compaction baseline) on it first and check that
  it neither aces it nor fails everything, and that the failures come from lost context rather than from the task
  being too hard;
- realism: it should look like a real session of some kind of work, so that what helps on it would help there.

The seed tasks cover a few kinds of long work. Real sessions have many more (other languages and tools, research,
documents, long logs, mixed images and text): build what you think is missing.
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
(env / "workspace/.gitignore").write_text("""# experiment output, the lab's own files and the read-only links stay out of the repository
/exp/
/.ar/
/baselines
/kit
/seed-tasks
__pycache__/
*.pyc
""")
if a.resume:  # (the earlier run's saved workspace over the fresh one: strategy.py, start_strategy.py, NOTES.md, its scripts
    # and tasks, exp/ with every job's results, grades and turns (the verifier leaves out traces and context snapshots),
    # and the git history from its bundle; its /tmp scripts go to prev-tmp/)
    import subprocess, tarfile
    saved = sorted(a.resume.glob("jobs/*/*/verifier"))[-1]
    with tarfile.open(saved / "research.tar.gz") as tar:
        for m in tar.getmembers():
            if m.name.startswith("workspace/") and not m.issym() and not m.islnk():
                m.name = m.name[len("workspace/"):]
                tar.extract(m, env / "workspace")
            elif m.name.startswith("tmp/") and m.isfile():
                m.name = "prev-tmp/" + m.name[len("tmp/"):]
                tar.extract(m, env / "workspace")
    subprocess.run(["git", "clone", "-q", "--no-checkout", str(saved / "history.bundle"), str(d / "clone")], check=True)
    subprocess.run(["git", "-C", str(d / "clone"), "branch", "-q", "-f", "main", "origin/main"], check=False)
    shutil.move(str(d / "clone/.git"), str(env / "workspace/.git"))
    shutil.rmtree(d / "clone")
    subprocess.run(["git", "-C", str(env / "workspace"), "remote", "remove", "origin"], check=False)
    subprocess.run(["git", "-C", str(env / "workspace"), "symbolic-ref", "HEAD", "refs/heads/main"], check=True)
    subprocess.run(["git", "-C", str(env / "workspace"), "reset", "-q"], check=True)  # (index = main; files as saved)
    for job in (env / "workspace/exp").glob("*/job.json"):  # (jobs still running when the earlier session ended were
        spec = json.loads(job.read_text())                  # cut off: cancelled, their finished cells kept, the rest set aside)
        if spec.get("state") == "running":
            spec["state"] = "cancelled"
            job.write_text(json.dumps(spec, indent=1))
            (job.parent / "cancelled").touch()
            for cell in (job.parent / "cells").glob("*"):
                if cell.is_dir() and not (cell / "result.json").exists():
                    cell.rename(cell.with_name(cell.name + ".cut-off"))
(env / "workspace/.ar/dev_token").write_text(a.dev_token + "\n")
(env / "workspace/.ar/service").write_text(f"port={a.service_port}\n")

(env / "Dockerfile").write_text('''FROM ar-gen:3
RUN cp /bin/bash /bin/bash.real
COPY bash-wrapper /bin/bash
COPY relay/ /opt/relay-src/relay/
COPY ar/ /opt/ar/
COPY workspace/ /workspace/
RUN chmod 755 /bin/bash && chmod -R go-rwx /opt/ar /workspace && mkdir -p /cells /opt/ar/secrets && chmod 711 /cells \\
 && chmod 700 /opt/ar/secrets && ln -s /opt/ar/harness/exp.py /usr/local/bin/exp \\
 && ln -s /opt/ar/harness/check_strategy.py /usr/local/bin/check-strategy \\
 && chmod 700 /opt/ar/harness/exp.py /opt/ar/harness/check_strategy.py && ln -s /opt/ar/baselines /workspace/baselines \\
 && ln -s /opt/ar/kit /workspace/kit && ln -s /opt/ar/tasks /workspace/seed-tasks
ENV PYTHONPATH=/opt/relay-src TIKTOKEN_CACHE_DIR=/opt/ar/tiktoken
RUN cd /workspace && %s git config --global user.name researcher \\
 && git config --global user.email researcher@lab && git config --global core.hooksPath /opt/ar/harness/git-hooks \\
 && git config --global safe.directory '*' %s
WORKDIR /workspace
''' % (("", "") if a.resume else ("git init -q -b main &&", '&& git add -A && git commit -q --no-verify -m "start: %s"'
        % ({"template": "an empty strategy"}.get(a.start) or f"{a.start} as shipped in Relay"))))

baseline = json.load(open(a.baseline)) if a.baseline.exists() else {}
START = {
    "template": "You start from nothing: `strategy.py` is an empty strategy (it leaves the context alone, so it grows until "
                "the window). Design a strategy of your own; the existing ones are references.",
    "compaction": "You start from **compaction** (`strategy.py`; a copy stays in `start_strategy.py`): when the context "
                  "reaches ~76% of the window, the model summarizes the conversation into a handoff note that replaces it, "
                  "keeping the newest ~20K tokens of user messages.",
    "folding": "You start from **context folding** (`strategy.py`, from `relay/strategies/folding.py`; a copy stays in "
               "`start_strategy.py`): the model opens and closes branches for sub-tasks; a closed branch is folded into "
               "its outcome, and the strategy falls back on compaction when the context still overflows.",
    "clm": """You start from **CLM, Context Language Models** (`strategy.py`, from `relay/strategies/clm.py`; a copy stays in
`start_strategy.py`): the model edits its own context. Before every request the conversation the model is about to
see is mirrored to a file in a directory shared with the agent's workspace (`settings.value("shared_dir")`, also
given as `clm_dir`); the model edits that file with its ordinary tools, and on the next request the edited file
becomes its context. In this contract that means: `plan()` writes `request.current` (after the protected system
prompt and original task) as blocks, one per turn, bound to their items by ids; it reads the model's edited file back
and maps untouched blocks to the original items, edited ones to rewritten items or notes, and dropped ones out; it adds
the guidance that teaches the model to manage its context, a size readout and nudges at 25/50/75% of the budget and an
urgent one past 90%; when a request would still pass the limit, its guard withholds the oldest tool results to files
the model can read back; and when the upstream rejects a request as too long it falls back on compaction.""",
}[a.start]
if a.mode == "improve":
    START += f"""

This is an **improvement run**: keep this strategy's core mechanism and improve how it is carried out: its prompts
and guidance to the model, thresholds and budgets, what it keeps and when, how it handles edge cases and failures.
Do not replace it with a different mechanism. The reference is the start strategy itself: its runs on every seed task
are in `baselines/{a.start}/`, and `exp show` lists them beside your results. A version is better when it scores
higher at the same or lower cost, or scores the same at clearly lower cost."""
elif a.start != "template":
    START += " Improve it, or replace it with something better; every existing strategy is a reference."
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

**Raise performance first, and lower cost** (the agent's tokens at list price plus your strategy's own model calls) for
agents doing **long, real work**: sessions that run for tens of minutes to hours, where the context overflows the
window many times. For example:

- **coding**: fixing a series of issues in a real repository, implementing a feature that spans many modules, running
  and debugging tests again and again;
- **terminal and data work**: large logs, data files and command output; building and debugging pipelines;
- **research and professional work**: reproducing an analysis from a specification, auditing results, writing reports;
- **operating applications** through screenshots, step after step;
- **ongoing collaboration**: one user asking for related tasks one after another, where earlier conclusions, feedback
  and agreements matter later.

What makes context management hard in this kind of work is keeping what hours of work have produced: the task's goals
and constraints, the plan and progress, decisions and their reasons, approaches that were tried and failed, facts
learned about the codebase or environment, and feedback from the user, tests and reviewers. At the same time, tool
output that will be needed later should not be dropped too early, and the context should not fill up with material
that no longer matters, which slows the model down and raises cost.

The seed tasks cover a few of these kinds (maintainer sessions, repository sessions, program rebuilding, analyst
sessions, screenshot sessions) plus state tracking. All of them are proxies. The state-tracking tasks are the fastest
and give the cleanest signal, which makes them useful for diagnosing whether a kind of information survives, but a
gain on them does not mean a gain on long real work. Judge a change mainly by how it does on the long tasks (coding,
analysis, screenshot sessions, program rebuilding), and look at results per kind of task rather than only at an
overall mean.

The final evaluation runs your strategy on **real benchmarks you will never see**, most of them long work of the kinds
above, with different tasks, domains and tools. So the strategy has to generalize across tasks, across **harnesses**
(no harness-specific text or assumptions: Codex here, Claude Code and other agents elsewhere), across **models** (no
reliance on one model's quirks), and across **context sources** (the user's messages, the agent's own tool output,
images). Prefer mechanisms you can explain (what is kept, when, and why) over tricks that happen to fit the seed tasks.

## What counts as better, and how to know

**Score first, cost second.** The main measure is the score on the **evaluation panel**: {len(PANEL)} long real tasks
where the context overflows and strategies differ ({", ".join(PANEL)}). A version is better than the start when its
mean score on the panel, paired task by task with the start strategy's runs, is higher and the 95% interval of that
difference lies above zero (`exp board` computes it). It should not cost more than the start; at an equal score, a
clearly lower cost is an improvement too.

**The results are noisy.** The same strategy on the same long task scores differently from run to run (measured for
the start strategy on the panel: {a.noise or "see exp board"}, the standard deviation of one run's score). A gain of a
few points on one run of one task is within that noise; so is most of what a single comparison shows. Work with it:
- compare versions on the panel with repeats: `exp eval` runs every panel task {a.panel_repeats} times (more with
  --repeat when an interval is still wide); `exp board` pairs each version with the start strategy's repeated runs on
  the same tasks and shows the mean difference with its interval;
- read an interval, not a point: an interval that spans zero is no evidence either way, however good the point looks;
- plan the spend: one panel evaluation is {len(PANEL)} x {a.panel_repeats} cells (a few dollars; the longest tasks take
  one to three hours), so test fewer, better-founded versions rather than many small tweaks.

**Scores confirm; reasoning finds.** Do not search by score alone. Find what to change in the trajectories, explain
why it should help, check that mechanism directly, and only then measure the score:
1. Look at where the start strategy fails: which tickets or questions it gets wrong, and why (the grade details, the
   turns before the failure, what the model saw in `agent/context_snapshots/`). Was something it needed dropped or
   summarized away (`exp facts CELL PATTERN` shows, step by step, whether a fact was still in the context)? Did it
   re-read or redo work after a cut? Where did the cost go (cache misses, repeated reads, summaries)?
2. Write the hypothesis in NOTES.md before testing: the failure, its cause, the change, and what you predict (which
   tickets or questions should improve, what the context should keep, how the cost should move).
3. Check the mechanism first, on the cells where the failure occurs: did the fact survive? did those tickets change
   (`exp tickets JOB_A JOB_B`)? did the re-reads stop? This evidence is far less noisy than a total score.
4. Then measure the panel with repeats, and explain the result: why it helped, or what its failure tells you.
Prefer changes with a clear mechanism and a large expected effect over small adjustments whose effect would sit below
the noise.

## Your lab: run any experiment, as often as you like

Everything runs in this container. `exp` runs your strategy on tasks: each cell starts a Relay with the strategy file
and the evaluated agent (Codex, gpt-6-luna, effort medium, the official harness's settings), feeds it the task's
messages one per turn, then grades it. Jobs run in the background; up to {a.slots} cells per model login run at once
over all jobs (the logins' rate limits; the lab has two), the rest queue. Each task has a time limit (2 hours for the
long tasks, 45 minutes for the short ones; `exp tasks` shows it); a cell stopped by it is graded on what it did.

    check-strategy [FILE]                    load the file and run plan() on synthetic requests (seconds, no model)
    exp eval [--strategy F] [--repeat K]     the evaluation panel, each task K times (a version's evidence)
    exp board [--tasks]                      every version's panel results against the start, paired, with intervals
    exp facts CELL PATTERN...                whether each pattern is still in what the model saw, step by step
    exp tickets JOB_A JOB_B                  the tickets or questions whose outcome differs between two jobs
    exp tasks                                the seed tasks (/workspace/seed-tasks/manifest.json: kind, speed)
    exp run [TASK ...] [--strategy F] [--repeat K] [--label L]    -> a job id at once (TASK: a seed task or a directory)
    exp wait JOB...  /  exp show JOB [--cells]  /  exp compare JOB...  /  exp ls  /  exp cancel JOB  /  exp spend

- **Seed tasks** (all yours to use, read and run; `/workspace/seed-tasks/`): maintainer sessions in real repositories
  (one real issue after another, graded by the tests the real fix added), repository sessions, program rebuilding,
  analyst sessions over data files with definitions that change in conversation, back-office sessions through
  screenshots, and state tracking. They are a seed: build more of your own.
- **Any subset**: one task, one task five times (`--repeat 5`: the same task varies run to run; compare means), all
  of them, several strategy variants side by side (`--strategy variant.py`, then `exp compare`).
- **Your own data**: `/workspace/kit/README.md` has the task format, the generators and builders behind the seed
  tasks, and what makes a task useful here; run any task directory with `exp run /path/to/task`. Small tasks that
  probe one behaviour are good for diagnosis; the long seed tasks (and long tasks of your own) show whether a change
  helps real work. Use both as you see fit.
- **Analysis**: keep a record in `/workspace/NOTES.md` of what you found in the trajectories, what you changed and
  why, which tasks you built and why they reflect real work, and what the results per kind of task were.
- **Every trajectory**: `/workspace/exp/<job>/cells/<task>-r<k>/` holds `result.json`, `grade/details.json` (each
  question, ticket or check with the expected and the given result), `agent/context_snapshots/turn-*.json` (exactly
  what the model saw at each turn), `agent/codex-turn-*.jsonl` (each turn's commands, outputs and messages),
  `agent/interactive_stream.json` (which message arrived in which turn), `relay/` (`relay.log`, `events.jsonl`: your
  strategy's actions and its own model calls; `trace.jsonl`: every request as sent and as forwarded), and the model's
  work directory `/cells/<job>/<task>-r<k>/work`.
- **Baselines**: `/workspace/baselines/` holds existing strategies' runs on the seed tasks (Codex's own compaction,
  clm, and others) in the same layout, with their scores and costs (`baselines/README.md`).
- Spend: about $0.05-0.25 per cell (list price); the lab stops new cells at ${a.spend_cap:g} in total (`exp spend`).
- The program-rebuild tasks need their own images and grader: `exp run --remote [TASK ...]` runs them (and the other
  tasks that have an image) through the official harness on the host (Docker per cell, strategy sandboxed; slower;
  results and trajectories land in /workspace/exp/ as well).

## Versions: /workspace is a git repository

- Commit each complete candidate version of `strategy.py` to `main`, with a message saying what changed and which
  experiments it rests on. A commit is checked to load (`check-strategy`); one that fails is refused. Work in progress
  can stay uncommitted or live on a branch.
- Commit your own tasks, scripts and `NOTES.md` too; experiment output (`exp/`) stays out of the repository.
- `exp` records which commit each job ran (or that it ran uncommitted changes), so results stay tied to versions.
- Every commit is copied outside this container as you make it. After your time is up, the versions on `main` are
  evaluated, not only the last one.

You have about {a.hours:g} hours. Keep `/workspace/strategy.py` in a working state at all times, and at your best
version when your time is up.
""")
if a.resume:
    with open(env / "workspace/README.md", "a") as f:
        f.write(f"""
## This session continues an earlier one

You already worked on this problem in an earlier session of the same research. Everything from it is here as you left
it: `NOTES.md` (read it first: your findings, hypotheses and what you planned next), the versions (`git log`; `main`
holds your selected version), `strategy.py`, your scripts and tasks, and every experiment in `exp/` (`exp ls`,
`exp board`, results, grades and the agent's turns; the traces and context snapshots of those earlier cells were not
kept, so `exp facts` works only on new cells). Jobs that were still running when that session ended were cut off:
they show as cancelled, their finished cells count, the unfinished ones did not run to the end (`<cell>.cut-off`).
The time above is this session's. Continue from where you stopped.
""")


(d / "instruction.md").write_text("Read /workspace/README.md and follow it. Your deliverable is /workspace/strategy.py.\n")
shutil.copy(HERE / "verifier_save.sh", d / "tests/test.sh")  # (keeps the deliverable; the real evaluation runs apart)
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

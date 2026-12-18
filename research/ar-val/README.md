# ar-val: training and validation tasks for context-management auto-research

Tasks built for searching context-management strategies, kept apart from every benchmark's test set (whole
benchmarks, not just the subsets v4 ran). Each pattern abstracts what a target benchmark tests and is rebuilt from
other sources or synthesized. Checks before use: the reference solution scores 1, wrong solutions lose score, and a
native screen shows context pressure and an unsaturated score (paid; owner approval first).


## Final set (11-18): tasks/final-val (7 tasks), tasks/final-train (10 tasks); manifest-final.json

Every task is a multi-turn stream (one message per turn; the next arrives when the agent ends its turn) built so that
native Codex at a 128K window overflows and compacts (1-3 times per val task in the pressure check). No task comes
from any benchmark's test set. Patterns follow the test benchmarks whose tasks carried real pressure in v4 (LHTB,
EdgeBench, ARC-AGI-3, CL-Bench, ContextBench): sessions kept going, large observations, state that must be recalled.

| Pattern | val | train | grading |
|---|---|---|---|
| P4 state tracking (config changes) | config-drift-s101 | config-drift-s111, s112 | answer content, regrade_p4.py |
| P4 log investigation (a day of production logs) | incident-logs-s201 | incident-logs-s211, s212 | answer content |
| P4 requirements memory (4 sibling features, ~40 amendments) | requirements-memory-v2-s401 | requirements-memory-v2-s411, s412 | answer content |
| P2/P5 repo session (30 tickets, verbose test output) | repo-session-boltons | repo-session-more-itertools | hidden library tests per ticket |
| P1 rebuild a program (ProgramLab, 34 requests with comparison rounds) | thesephist__oak, mity__md4c | dalance__svlint, rhysd__actionlint | ProgramBench evaluator, p1grade.py |
| P6 rule discovery (30 levels, ARC-like 2x2 frames) | signal-lab-v4-val | signal-lab-v4-train | efficiency (optimal/spent moves per level) |

The everyday train tasks (v4-v6) were dropped on 11-19 (native near ceiling): tasks/aside-everyday-v6.

Run: `RUN_VERSION=<run> RUN_LOGIN=<login> CB_TASKS=tasks/final-val ./run-stream.sh NAME --arms ... --tasks ... --no-skills`
(snapshot relay-arval: natural turns, native = OracleSummary with the sleep tool off and the 128K budget). Grade:
`python3 regrade_p4.py runs/<run> tasks/final-val > runs/<run>/regrade_p4.jsonl`, `python3 p1grade.py runs/<run>
runs/<run>/p1grade > runs/<run>/p1grade.jsonl`, then `python3 summarize.py runs/<run>` (scores, costs, peaks).
Construction checks per task (oracle 1, stubs/no-op ~0, answers re-derived from the text) and every change: RUNS.md.

## Frozen validation set (11-21): tasks/val-frozen, manifest-val-frozen.json

Six tasks, each a multi-turn stream that overflows a 128K window (native compacts 1-3 times):
- P4 state tracking: config-drift-s101, incident-logs-s201, requirements-memory-v2-s401 (bundled to ~40 messages
  with AR_MERGE_TOKENS=8000; same questions and answers as before);
- P1 rebuild a program: thesephist__oak, mity__md4c (light: 12 requests, one bounded comparison round each, 23
  messages);
- P2 repo session: repo-session-boltons (30 tickets).
Every cell has a 45-min limit (task.toml [agent] timeout_sec 2700, the same for every arm); a cell stopped by it is
graded on what it did. signal-lab (P6) is left out: too noisy for one run (the same arm cleared 30 levels in one
run and 0 in another) and slow.

Run (all cells at once, spread over the logins; harness relay-arval5 = app-server, workspace fixes, budget wall):
`python3 sweep.py NAME tasks/val-frozen --tasks $(ls tasks/val-frozen) --arms ARMS... --repeat 3 --per-login 10`
then `python3 p1grade.py runs/v9 runs/v9/p1grade 4 8 > runs/v9/p1grade.jsonl` and
`python3 valsum.py runs/v9 tasks/val-frozen NAME` (mean [min-max] over repeats, minutes, cost per cell).

## Batch 2 (11-19): tasks/train-batch2 (13 train tasks), manifest-batch2.json

More tasks in the first batch's patterns (owner: quality first; external benchmark data rejected). P4: three new
families with independent solvers (schema migrations, ticket tracker, experiment tracker; 3 seeds each; native
0.32-0.57, 2-3 cuts each). P1: 3body-lang, alp, ttdl (ProgramLab; grader image ar-grader:0.2; native 0.82 / 0.63 /
0.01). P2: networkx 3.4.2, 27 functions (stubbed 0.11, reference 1.0, native 0.92). Details: RUNS.md "Batch 2".

## Current set: tasks/v2-val, tasks/v2-train (see RUNS.md for v1 -> v2). The table below is v1.

## v1 set (manifest.json): 8 validation tasks, 11 training tasks

| Split | Stream tasks (one message per turn, `tasks/stream-*`) | Single-instruction tasks (`tasks/harbor-*`) |
|---|---|---|
| val | config-drift-s101, incident-logs-s201, requirements-memory-s301 (P4); repo-session-boltons (P2/P5) | thesephist__oak, mity__md4c (P1); logstats-speedup (P3); signal-lab-val (P6) |
| train | config-drift-s111/s112, incident-logs-s211/s212, requirements-memory-s311/s312 (P4); repo-session-more-itertools (P2/P5) | dalance__svlint, rhysd__actionlint (P1); stock-reconcile-speedup (P3); signal-lab-train (P6) |

Run: stream tasks with the ContextBench driver (`evals/context_bench.py --tasks-dir tasks/stream-val --no-skills`,
`CB_BUDGET=131072`; their tasks are sized for 128K); single-instruction tasks with `evals/terminal_bench.py --dataset
tasks/harbor-val`. P1 is graded after the run: `python3 p1grade.py RUN_DIR GRADE_DIR` (ProgramBench's evaluator with
ProgramLab's task definitions, image ar-grader:0.1). P7 (GUI) is not built.

| Pattern | Abstracted from | Source | Checks done (no model calls) |
|---|---|---|---|
| P1 rebuild a program from its behavior | ProgramBench | ProgramLab's training tasks (ProgramBench format), none of ProgramBench's 200 repos, no functional clones (jaq out: ProgramBench has jq; tekwizely__run out: name) | grader loads the 149 hidden tests of md4c; an empty submission scores 0 |
| P2/P5 repo session (tickets in one session) | LHTB, TB, Science; CL-Bench, CLE | real libraries (boltons 25.0.0 val, more-itertools 10.7.0 train): 12 functions' bodies removed, one ticket per turn to restore them, graded by the library's own tests for them, hidden from the repo | stubbed repo 0.0 / 0.06; original code 1.0 (Docker and Harbor oracle) |
| P3 speed up a program, output identical | EdgeBench | ours (log report; stock reconciliation), quadratic originals | fast reference 0.98 / 1.0 (46x, 120x); unchanged code 0 (under 1.25x counts as noise); Harbor oracle 0.98 |
| P4 exact state and logs | ContextBench | ours, coding/ops framing, ContextBench task format | every answer re-derived from the text; grader: oracle 1.0, corrupted answers lose what they corrupt; Harbor oracle 1.0 |
| P6 discover a game's rules | ARC-AGI-3 | ours: Go game (rules unexplained, binary unreadable, progress kept by a setuid game user), 10 generated levels each, solvable by BFS | optimal moves clear 10/10 (Docker and Harbor oracle); the agent user cannot read the binary or the state |
| P7 GUI | OSWorld | (recent verified training sets: CUA-Lite, CUA-Gym, ScaleCUA) | not built |

## P4 (gen/): three generators, one checker each, sized for a 128K window (~1.5-1.8x of it streamed)

Windows are not fixed to ContextBench's 32K: tasks are generated for the window they will run at (default 128K, the
v4 setting; 272K is Codex's default) and stream about twice the window, in realistic units (a config-bot digest, a
10-minute log batch, a pasted module), so a run is ~60-200 turns. gen/cbtask.py writes the ContextBench task format;
each `*_solve.py` re-derives every answer from the message text alone (the generator's state unused).

- config_drift: base config of 16 services, ~700 changes in digests of 8 (PR diffs, env overrides set/unset, reverts
  that skip keys changed since), 30 CI logs, 40 questions on effective values (a quarter mid-stream).
- incident_logs: a day of logfmt production logs in 36 ten-minute batches; deploys, rollbacks, 4 incidents that start
  after a deploy; 24 distinct questions: the change right before an error code first appeared, the first failing trace
  id, the first service to log a code, counts over windows (4-22), the version running at a time.
- requirements_memory: the product decisions for the agent's feature and a sibling team's (same 20 kinds of setting,
  confusable values), ~150 work messages (pasted modules, CI runs, review threads), 18 amendments, 24 questions on the
  value in force (7 of 24 changed by an amendment; 17 of 24 differ from the sibling's value).

Checks (cb-try, seeds 101-103, 201-203, 301-303): every answer re-derived equal; the vendored grader in Docker gives the
oracle 1.0 and 6 corrupted answers of 24 0.75 (config_drift, 32K version). Grader: kv_store, answers end with `;`.

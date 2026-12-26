# ar-val runs

## v1: validation set, 5 strategies (owner OK 11-18), from 11-18 00:59 UTC on sf

Setup as v4: Codex 0.167.0, gpt-6-luna, effort medium, pure Codex, 128K window (stream tasks: CB_BUDGET=131072),
no skills. Arms: native, clm, acm, jev, folding (stream tasks: oracle_summary = Codex compacting itself, clm, acm, jev,
context_folding). Logins: auth3 (stream cells, ContextBench driver, run-stream.sh), auth4 (single-instruction cells,
terminal_bench.py, run-harbor.py); both ~50% used by others at the start, reset ~4.5 h later; monitor4c.py pauses at
95%, hard stop 97%. Output: runs/v1/<run>/<arm>/<task>; status.py, watch.sh -> runs/v1/status.log.

- Stream tasks were refused at first (StreamIdentityError: the driver needs the stream's count and canonical sha256 in
  task.toml [environment.env]); gen/stream_identity.py adds them (and copies the stream into Dockerfile-built images).
  The refused smoke went to runs/aside/smoke-identity-1 (no model call made).
- Native stream arm: v4's OracleSummary leaves Codex's `sleep` tool on; on config-drift the model called sleep for
  12 h waiting for the next op. Relay arms run with `--disable sleep_tool` (RelayCodexStream); snapshot relay-arval =
  relay-v4 + the same flag on OracleSummary (only diff). The four native stream trials started on relay-v4 were stopped
  (their containers: smoke/oracle_summary/*, stream-val-b/oracle_summary/*) and rerun on relay-arval in
  runs/v1/stream-val-native. (v4's ContextBench oracle_summary timeouts may share this cause: not checked.)
- signal-lab: native stopped after 10 moves on level 1 ("the o tile blocks the route") and ended its turn, which ends
  a single-instruction task. The instruction now says to keep playing until every level is cleared or time is up
  (val and train task, p6/make_task.py); the first cell is in runs/aside/harbor-val-native; rerun.
- P1 (ProgramLab): with ProgramBench's official prompt the agents stopped early (native oak: 2 minutes, an implementation
  it called incomplete). The instruction now ends with a "## Time" section (2 hours; ending the turn ends the task; use
  the time to compare with the reference), for val and train. The 10 val cells started on the old prompt were stopped
  (process groups, containers) and moved to runs/aside/harbor-val-p1-official-prompt; rerun (runs/v1/harbor-p1.log).
- Native stream arm, second fix: v4's driver gives OracleSummary no budget, so ContextBench's CodexStream used its
  default wall of 32768 tokens (Codex itself was set for 128K): incident-logs ended at a budget wall at 31.5K. relay-arval
  now also gives OracleSummary the harness budget WINDOW (CB_BUDGET) like the Relay arms (two diffs from relay-v4 in all:
  sleep tool off, budget). The native stream cells run so far moved to runs/aside/stream-val-native-budget32k; rerun as
  runs/v1/stream-val-native. (v4 ran at 32K, where the default was right.)
- acm incident-logs: budget wall at 130K after 25 of 61 ops (ACM's pinned content, as in v4): a method outcome.
- 11-18 ~01:25: single-instruction P1 and P6 cells stopped (owner: keep only tasks with high context pressure). With
  gpt-6-luna under `codex exec` they ended within minutes (P1 2-5 min, the game after 10-22 moves) even with "keep going"
  lines. Moved to runs/aside/harbor-val-single-instruction. P1 and P6 are being rebuilt as multi-turn streams. P3 moved
  out of the set (tasks/extra-lowpressure; ~10 requests per run): kept as a low-pressure control only.
- 11-18 ~01:20: all stream cells restarted on natural turns. ContextBench releases the next op only after a standalone
  `echo READY_FOR_NEXT_OP`; clm looped on that command inside one turn (300+ calls in 13 min, no op delivered), as jev
  did once in v4. relay-arval's CodexStream loop (CB_NATURAL_TURNS=1, run-stream.sh) delivers the next op when the agent
  ends its turn, as a user's next message comes; every stream task's instruction now says so (gen/natural_protocol.py).
  The marker-protocol cells are in runs/aside/stream-marker-protocol. relay-arval is now the snapshot of every stream arm.
- Stream tasks start as root (the harness seals Codex's home and wraps /bin/bash); `USER agent` in the P6/P1 images broke
  that (runs/aside/smoke2-user-agent). Agent commands run as root through /bin/sh, so in signal-lab the game's state and
  binary are readable by the agent in principle (a known limit; the levels are not in the instruction or the stream).
- v1 finished 11-18 ~03:15 UTC: 35 cells (5 arms x 7 val tasks). P4 graded by content (regrade_p4.py: the last
  `<id>=value;` in the turn that got the question; the vendored kv grader also wants the ANSWER wrapper, which several
  arms dropped after a context cut). P1 graded with p1grade.py (ar-grader:0.1). clm / thesephist__oak: the verifier saved
  no submission (verifier dir empty, result reward 0): ungraded, not 0. Costs: Codex's turn.completed usage is the
  session's running total (the largest is used); strategy calls from Relay's events; jev's external model not counted.
  summarize.py -> runs/v1/summary.json.
- Pressure: P4 tasks peak at 102-130K (native 102-109K); P1, P6 and the repo session peak at 25-85K (native 36-56K):
  at 128K these sessions are too short to overflow. requirements-memory saturates (1.0 for 4 of 5 arms).

## v2: longer, harder tasks for context pressure (owner 11-18: keep only high-pressure tasks), from 11-18 04:37 UTC

v1 showed that only the P4 tasks reach the window (peaks 102-130K); P1, P6 and the repo session peaked at 25-85K, and
requirements-memory saturated. Rebuilt (tasks/v2-val, tasks/v2-train):
- repo sessions: 30 tickets (27 functions + 3 checkpoints that run the whole suite and doctests); boltons val (stub 0.03,
  original 1.0), more-itertools train (stub 0.07, original 1.0). remap/default_exit/reverse_iter_lines dropped (no tests
  of their own, or only uncollected `_test_*` helpers).
- P1: each request but the last followed by a comparison round (40+ new inputs through both executables, fix the
  differences): 23 requests.
- requirements_memory v2: four sibling features with the same settings, ~40 amendments, 32 questions (current value,
  value before the latest change, number of changes); 2.1x the window streamed.
- P6: 30 levels (generating).
- config_drift and incident_logs unchanged: their v1 results stand.
v2 cells: runs/v2 (v2-a auth3: repo session, requirements v2; v2-b auth4: oak, md4c), natural turns, relay-arval.
- 11-18 05:30: signal-lab v2 (30 levels, 13x13 with smaller-board fallbacks; optimal replay clears 30/30) launched on auth4 (runs/v2/v2-c). 429 waits on auth3 reached 1000-1700 s per v2 cell (no run-level time limit in stream cells).

## v3: pressure modelled on the test benchmarks that had it (11-18 ~07:20 UTC)
In v4, native's median peak request was 113-117K on LHTB, EdgeBench, ARC-AGI-3 and CL-Bench (compacting in 50-100% of
cells) and 20-34K on ProgramBench, TB and Science. The pressure came from sessions kept going (LHTB checkpoints, EdgeBench's
hours of experiments) and large observations (ARC frames), not from task count. v2's P1, repo and game sessions peaked
at 58-86K (native 71-86K, no compaction), so in v3 (tasks/v3-val, v3-train):
- signal-lab: frames drawn 2x2 per cell with separators (722 tokens a frame, ARC-like); 30 levels; optimal replay 30/30.
- P1: two comparison rounds after each request (ordinary/edge, then invalid/unusual input), printing both executables'
  full output for every difference: 34 requests.
- repo sessions: every ticket ends by reading the rest of the module and running its tests verbosely, showing the full
  output; checkpoints run the whole suite with -v (same stubs and hidden tests as v2).
- P4 unchanged (v1 config_drift/incident_logs, v2 requirements_memory).
Pressure check first: native only on the four v3 val tasks (runs/v3/v3-native, auth3).
- v3 game: native skipped every level within a few moves a round (the round text offered `skip`); peak 31K, 0 cleared. `skip` removed (ARC has none) and the end message now says how many were cleared; first cell in runs/aside/v3-native-game-skip; native rerun (runs/v3/v3-native-game). Repo session v3 native: peak 96K (v2: 71K), 0.86.
- 08:40: native v3 cuts its context 1-3 times on every v3 task (snapshot drops; v1: none on these tasks): v3 tasks kept. v2 clm P1 cells (superseded) stopped, runs/aside/v2-clm-p1-superseded. v3 cells for clm/acm (auth3, v3-a) and jev/folding (auth4, v3-b) launched.

## v4: train set doubled with everyday sessions (owner 11-18: 10 more, more general and diverse, still with pressure)
tasks/final-train now 20 tasks: the 10 before plus (sessions/, all multi-turn, natural turns):
- perf-logstats, perf-stock-reconcile: profile-and-speed-up sessions (full cProfile output each round); P3's grader.
- data-shop-s501, data-saas-s601: analysis sessions on generated e-commerce / product-event data (2.8 MB / 8.8 MB),
  20 / 18 questions building on earlier answers; answers computed by the generator (5 spot-checked independently).
- codebase-qa-rich-s701, codebase-qa-click-s702: onboarding Q&A on real repos (32 questions from `ast`: where a class is
  defined, defaults, method counts, bases, call-site counts; walk-throughs in between, ungraded).
- bugfix-toolz, bugfix-click: 8 injected bugs each, reported one per turn with the full verbose CI run (huge logs cut
  head-and-tail at 60K chars); a bug counts when every test it broke passes (buggy 0.0 / 0.125, original 1.0).
- testwriting-humanize: rebuild a lost test suite; graded on a pristine copy: tests must pass, share of 10 hidden mutants
  caught (each caught by the library's own suite; 2 uncaught ones dropped); trivial test 0, original suite 1.0.
- code-review-humanize-s901: 20 PRs as whole-file diffs (renames/comments verified harmless by the suite; 10 carry one
  mutant each): name the function that changes, or none.
P4 seed variants made first (config-drift s113/s114, incident-logs s213/s214, requirements v2 s413/s414) are kept in
tasks/final-train-extra-seeds, outside the set (too similar to existing tasks).
Fixes from the v3 val run: repo sessions graded one pytest run per ticket (jev's restored code made pytest crash with a
RecursionError, zeroing all 30 tickets); signal-lab saturated (all arms 30/30: models write a solver) -> scored by
efficiency as ARC-AGI-3 is (optimal moves / moves spent per level, 0 if uncleared): signal-lab-v4-val/-train.
- 11-19: v4's native check of the 10 everyday tasks: only bugfix-click compacted (peaks: data 15K, Q&A 50-56K, perf
  66-76K, review 80K, testwriting 88K, bugfix 77-92K). Lengthened (owner OK): Q&A ~100 questions + 12 walk-throughs;
  perf 23 rounds (large-file profiles); testwriting 22 requests; review PRs touch 2-3 files (one may carry the bug),
  129K tokens of diffs; data 44 / 41 questions with full row-level tables (tie-breaks stated); bugfix 13 / 11 bugs (all
  caught by the suites; buggy 0.0 / 0.09, original 1.0). Native check again: runs/v5/tr-native.
- v5 native check: 7 of 10 everyday tasks compact (bugfix x2, testwriting 3 cuts, review, perf x2, Q&A rich); not Q&A click (89K) and data (39-47K). Rebuilt: data x3 rounds of the templated families (92 / 87 questions), Q&A click 179 questions + walk-throughs of every large file; rechecked in runs/v5/tr-native2 (old builds in tasks/aside-old-builds/v5-short).
- Q&A click now compacts (100K, 1 cut, 0.98). Data still under (78K / 56K, no cut): families x6 (shop) / x8 (saas); rechecked in runs/v5/tr-native3 (rep-3 builds in tasks/aside-old-builds/v5-data-rep3).
- Data now compacts: tr-native3 (families x6 shop -> 164 questions, x8 saas -> 202): peaks 100K / 97K, 1 cut each; native
  scores 1.00 / 0.98. All 10 everyday train tasks now compact for native (peaks 79-113K, 1-3 cuts). Caveat: native is
  near ceiling on 9 of 10 (bugfix 1.0/1.0, testwriting 1.0, perf 0.98/1.0, data 1.0/0.98, Q&A 0.95/0.98); only code
  review leaves room (0.70). They test that a strategy does not break everyday work under pressure, not that it wins.

## v6 everyday tasks (11-19): later turns depend on earlier ones (owner: longer, with dependencies and pressure)
Native was near ceiling on 9 of 10 v5 everyday tasks: compaction lost nothing the later turns needed. Each task now
carries state announced mid-session that later turns must apply; old builds in tasks/aside-old-builds/v5-final-everyday,
v5 generators kept as *_v5.py.
- data-shop / data-saas (228 / 226 questions): test accounts to exclude (30-36 ids, then 12-16 more, then 3 withdrawn),
  terms defined (high-value order, lapsed / engaged, activated) and redefined later, back-references ("same question as
  Q053, but for country DE", ~25-33 per task). ~70% of the later answers change with the notes. Gold re-derived from the
  message text by an independent solver (sessions/data_solve.py): 208/208 templated answers match per task.
- codebase-qa click / rich (224 / 160 questions): path convention switched to package-relative at 30%, back at 80%;
  method counts drop dunders from 50%; back-references (swap the entity, or ask about "the class from Q0xx"). Independent
  solver (sessions/qa_solve.py): 224/224 and 160/160.
- code-review (40 PRs): verdict = the function whose behaviour changes in a way not approved at that point. Release
  notes approve 3 changes (PR 2), 2 more (PR 16), withdraw 1 (PR 27); 8 feature PRs land before approval, after it,
  after the withdrawal, or are never approved (a lookalike); 10 mutants, 22 harmless. Every behaviour change turns the
  suite red, every harmless PR keeps it green; verdicts re-checked against the note timeline (features 8/8).
- bugfix toolz / click: reports numbered; a regression-test rule (from report 4) and a CHANGELOG rule (from report 8 /
  9), checkpoints every 2 reports. Reward 0.6 fixed + 0.25 regression tests (pass now, fail with that bug put back) +
  0.15 changelog lines. No-op 0.0 / 0.05, fix only 0.6, reference 1.0 (both).
- testwriting: release planning announces changes the tests must not pin (intword default format, naturalsize unit
  words; later naturalday default, which naturaldate uses), 28 requests. Reward = mutants caught x (0.75 if the tests
  fail on the library with the announced changes). Trivial test 0, reference (library tests minus the 40 pinned cases)
  0.9 (M09 needs an explicit-format test), unfiltered library tests 0.75.
- perf x2: ops requirements mid-session (stdin on `-`, then .gz input), each missing costs a quarter. No-op 0, reference
  0.98 / 1.0 (meets both).
Native check: runs/v5/tr-native4 (auth3).
- Gold fix (Q&A): "default value exactly as written" was graded against ast.unparse (quotes normalized: 27 of 349 click
  defaults differ from the source); now the source segment. Same streams; 2 / 4 gold answers changed (old builds in
  tasks/aside-old-builds/v6-qa-quote-gold).
- tr-native4 (native, content-graded where answers): bugfix 1.0 / 1.0 (all rules followed), Q&A click 0.98, rich 0.99,
  data shop 0.97, saas 0.96, review 0.93 (its 3 errors: approved changes flagged right after the 3rd cut), testwriting
  0.75 (pinned an announced change), perf 0.93 / 1.0 (both requirements kept). Every task compacts (1-3 cuts, peaks
  87-109K). Mid-session rules survive Codex's summary: still near ceiling on 9 of 10.

## Batch 2 (11-19): more train tasks in the first batch's patterns, higher construction quality (tasks/train-batch2)
Owner 11-19: external benchmark data rejected; build more tasks like the first batch (P4, P1, P2 discriminated best on
val: native 0.65 / clm 0.80 / acm 0.07 on config-drift, 0.15 / 0.56 on oak), with quality first.
- P4, three new families (gen/*.py, each with an independent solver re-deriving every answer from the text; 3 seeds
  each, 44 questions, all 44/44 re-derived):
  - schema_migrations: schema dump + sql-migrate files (Up/Down); `migrate down -limit=N` output names the migrations
    only, so the Down SQL shown when each landed must be recalled; column and table renames (PostgreSQL semantics,
    indexes follow); types by column name, only widening type changes. Questions: column definition, where a column a
    migration created lives now, a table's indexes, column count, head migration. ~200K tokens streamed.
  - ticket_tracker: Jira-style digests over ~250 tickets (assignee/status/priority/component, labels, blocks links,
    duplicates, bulk edits applied to the tickets matching at that moment), long comment threads with traces.
    Questions: assignee+status, end of a duplicate chain, open blockers, labels, count by component and status.
  - experiment_tracker: ~540 runs launched/finished/crashed, tags moving, eval fixes replacing val_acc, deletions,
    training-log tails. Questions: a run's current val_acc, the best finished run under two config filters (scan of
    all runs), OOM counts by config, a tag's holder. ~235K tokens.
- P1, three new ProgramLab programs (decontaminated, no functional overlap with ProgramBench): rustq/3body-lang
  (interpreter, Rust, 136 hidden tests), tkuchiki/alp (log profiler, Go, 139), vladimirmarkelov/ttdl (todo.txt
  manager, Rust, 266); 12 requests each written from the program's docs (p1s/tickets.json), 34 messages with the
  comparison rounds. Grader image ar-grader:0.2 = 0.1 + these task definitions; empty submission 0 on all three.
- P2, networkx 3.4.2 (spec-networkx-v3.json): 27 algorithm functions stubbed (DAG, clustering, tournaments, Wiener /
  Gutman, broadcasting, triads, domination, matching, Euler, ...) + 3 checkpoints; numpy/scipy installed as in the
  library's own test setup; build.py now leaves test helpers visible (only test functions/classes are hidden).
  Stubbed 0.107, reference 1.0; three tickets whose hidden tests mostly passed without the function were replaced.
Native check: runs/v7/b2-native (12 cells), runs/v7/b2-native-p2 (networkx), auth3.
- Native (runs/v7/b2-native, content-graded): schema 0.57 / 0.45 / 0.34, tickets 0.45 / 0.57 / 0.32, experiments
  0.39 / 0.36 / 0.34; every P4 cell compacts 2-3 times (peaks 102-108K). Errors are memory losses after cuts (answers
  `unknown`/`absent`/`undetermined`, missed renames, default guesses), not ambiguity: by type, schema head 9/9 and
  experiment tags 22/22 right, counts and full scans (OOM counts 1/26, best run 7/42, column counts 2/13) lowest.
  3body 112/136 (3 cuts); networkx 0.921 (1 cut, peak 96K).
- alp cell invalid: Codex's sandbox refused writes to /workspace from the first turn (`touch: Permission denied`; the
  image is the same as the others: root, /workspace owned by agent 1000), so nothing was built (0/139). Rerun once:
  runs/v7/b2-native-alp.
- Experiment answer keys contained `=` (`best.batch=512...=r-0173;`), which ContextBench's kv grader cannot parse
  (content grading was consistent). Keys now use `:` (`best.batch:512.lr:3e-4.val_acc=r-0173;`, `oom.data:web-v4=11;`);
  same streams otherwise, 44/44 re-derived; old builds in tasks/aside-old-builds/b2-experiment-eqkeys. The kv grader
  scores the reference answers 1.0 on all three new families.
- P1 native: 3body 112/136 (0.82, 3 cuts), alp rerun 88/139 (0.63, 6 cuts, peak 89K; the rerun's sandbox wrote
  normally, so the first cell's refusal was a one-off), ttdl 2/266 (11 cuts, peak 90K): its build exits with "Cannot
  open todo file" before parsing arguments, so even `--version` and `--help` fail; an agent bug that zeroes the hidden
  tests, kept as the result.
- 11-19 (owner): the 10 everyday train tasks (native near ceiling) are dropped from the train set: moved to
  tasks/aside-everyday-v6; final-train keeps the 10 first-batch-pattern tasks, manifest-final.json updated.
- 11-19 harness bug (found from P1 cells writing nothing): relay-arval's bash wrapper drops the model's commands to the
  host user only when the bash's direct parent is `codex`; commands Codex starts through its sandbox helper ran as
  root. So a cell mixed uid 0 and uid 25738 commands; the work directory (owned by the image's agent user, or root in
  P2 images) and files root had written became unwritable to the dropped user mid-run. Every P1 and P2 cell so far
  shows `Permission denied` (v3 val too: oak, md4c, boltons; native oak mentions a read-only workspace 22 times),
  so all P1 and P2 results so far are suspect; P4 tasks need no writes (notes on disk could fail). Fix in snapshot
  relay-arval2 (launcher run-stream2.sh): any `codex` ancestor drops to the host user, and the seal hands /workspace
  and /app (files owned by root or uid 1000, except `executable`, setuid files and stream/) to the host user.
  Checked offline in the alp image: harness commands root; Codex-spawned commands, direct and nested, uid 25738,
  create and modify files, `git status` works; the reference executable stays execute-only. The 5 P1 cells still
  running in b2-arms-b (hundreds of denials each) were stopped as invalid.
- Fix, second part: once the workspace belonged to the model's user, the first smoke cell (native alp) replaced the
  reference `./executable` with its own build (ProgramBench names both `./executable`; a directory owner may remove
  any file in it), losing the reference for the rest of the session: stopped. Now /workspace keeps its owner and gets
  mode 1777 (its contents go to the host user): the model creates and edits files and commits, but cannot remove,
  rename or overwrite the root-owned, execute-only reference (checked offline: rm / mv / cp refused, `--version`
  runs). P2's /app goes to the host user whole (no reference there; checked: module edits, pytest cache).
- Reruns on relay-arval2 (all 5 arms): batch-2 P1 x3 and networkx; val P1 (oak, md4c) and P2 (boltons).
- Fix, third part: a root-only ancestry log in the wrapper showed the model's shell commands now all drop; the
  root-owned files came from Codex's own apply_patch (Codex runs as root, unsandboxed). Each Codex turn now runs
  under `umask 000` (its home and logs stay in root-only 700 directories) and the work-directory handover reruns
  after every turn. Smoke 4 (native alp, runs/v8/smoke-alp4, kept as the native alp cell): after each turn every
  workspace file belongs to the host user; the only denials left are writes to the protected reference and a chmod
  of a file apply_patch created in the same turn.
- Reruns launched on relay-arval2: runs/v8/b2-rerun-a (auth3; 3body, ttdl, networkx x 5 arms), b2-rerun-alp (auth4;
  alp x 4 arms), val-rerun (auth4; oak, md4c, boltons x 5 arms).
- Fix, fourth part: in the first reruns a file apply_patch created stayed root's until the turn ended, so in that turn
  the model could edit but not chmod it (`./compile.sh: Permission denied` in folding and acm cells). The handover now
  also runs every 5 s during the turn (a file Codex wrote belongs to the model's user within seconds). The first
  reruns were stopped after 15 minutes (runs/v8/aside) and relaunched: runs/v8/b2-r2-a (auth3), b2-r2-alp and val-r2
  (auth4), 35 cells, all 5 arms.
- Reruns graded (30 of 35; runs/v8, p1grade.jsonl): with a writable workspace P1 and P2 change a lot: val oak native
  0.15 -> 0.50, ttdl native 0.01 -> 0.17, md4c 0.74 -> 0.71, boltons 0.86 -> 0.78. So every earlier P1/P2 number
  (v1-v7) is void; runs/v8 replaces them.
- One rerun cell invalid: acm 3body. Codex (root) wrote its own script over `./executable` with apply_patch in turn 0
  (root ignores the sticky bit); the reference was gone and the script, left execute-only, could not run, so every
  comparison failed (3/136). The other 24 P1 rerun cells kept the reference (its size seen unchanged in every listing;
  no apply_patch on it). Fix in relay-arval3 (run-stream3.sh): the seal keeps a root-only copy of the reference and
  the 5-s handover puts it back whenever ./executable differs or is missing (logged in /root/cb_ref.restored).
  The cell moved to runs/v8/aside/b2-r2-a-acm-3body-refoverwritten; rerun runs/v8/b2-r3-acm.
- clm oak and md4c (val-r2) failed: one Codex turn (oak turn 7, md4c turn 11) did not return within the 3600-s turn
  limit, so no submission. Its log is lost with the turn; cause unknown yet (a command that never ends, or a stall).
  Moved to runs/v8/aside/val-r2-clm-timeout; rerun runs/v8/val-r3-clm (auth4, relay-arval3), watched live.
- p1grade keys its output by arm/task and skips graded ones: the acm 3body rerun was first shown with the old
  invalid cell's grade; that grade moved to runs/v8/aside/p1grade-old and the rerun graded.
- acm 3body rerun (relay-arval3): 65/136 (0.48).
- clm alp and ttdl (b2-r2) hit the task's 4-h agent limit (14400 s, the same for every arm) after 27 and 13 of 34
  requests (every other arm finished all 34); graded on the workspace at the limit: alp 0.53, ttdl 0.02. clm is 2-3x
  slower per request on P1 (many short turns: 650-830 snapshots). Kept as results under the time limit, flagged.
- Current P1/P2 table (runs/v8, fixed harness; clm oak and md4c rerunning):
  oak 0.50 / - / 0.46 / 0.30 / 0.34 (native / clm / acm / jev / folding), md4c 0.71 / - / 0.66 / 0.76 / 0.77,
  boltons 0.78 / 0.85 / 0.49 / 0.80 / 0.83, networkx 0.89 / 0.91 / 0.67 / 0.90 / 0.94, 3body 0.82 / 0.90 / 0.48 /
  0.77 / 0.84, alp 0.46 / 0.53* / 0.40 / 0.60 / 0.50, ttdl 0.17 / 0.02* / 0.11 / 0.29 / 0.31 (* stopped by the limit).
- The clm "turn timeout" is not a hang: watched live in val-r3-clm (oak), Codex had no command running for 23 min
  while its Relay log showed a successful upstream request every 20-30 s; clm's P1 turns make many model requests
  each and can exceed the 3600-s turn limit. Same cause as clm reaching 13-27 of 34 requests in 4 h. A method
  outcome under the harness's limits (turn 3600 s, task 4 h, equal for all arms), recorded as such.
- 11-20 ~03:30: /usr0 filled up (51 MB free; shared disk). The clm md4c rerun (val-r3-clm) crashed writing its
  snapshots (OSError 28): invalid, moved to /usr1/data/weiweis/ar-val-runs-archive/aside/val-r3-clm-md4c-diskfull;
  rerun runs/v8/val-r4-clm. clm oak (val-r3-clm) hit the 3600-s turn limit again after 15 of 34 requests: kept as
  clm's outcome under the limit. To free /usr0 without deleting anything, runs v1, v2, v3 and aside (37 GB) moved to
  /usr1/data/weiweis/ar-val-runs-archive with symlinks in runs/ (/usr0 back to 37 GB free).

## Speed (11-20): infra and workload
- Measured per turn (P4, exec mode): 4.0 s median = harness + Codex start 0.6 s, Codex init 1.2 s, model, then 1.8 s to
  the turn's end. P1 turns are real work (jev 3body: 288 model requests, 246 commands, ~15.6 s per request). clm's
  slowness is its design (model-kept context file: 76 edits, +28% requests, cache hit 93% vs 98%).
- relay-arval4 (run-stream4.sh, CB_APP_SERVER=1): one `codex app-server` per session in the task container (FIFO in,
  root-only log out), each message a turn of the same thread; client identity `codex_exec` (same originator and
  User-Agent as `codex exec`, checked in Relay's trace); one exec per turn (send, wait, hand over, read); native reads
  Codex's rollout incrementally. Same per-turn input tokens as exec mode (checked turn by turn).
- Upstream 429s (ChatGPT): a conversation gets ~5 requests through, then ~1 min of 429 (exec mode too, A/B on auth3);
  episodes match our concurrency on sf (monitor: 11-18 04:45, 11-19 17:04, 11-20 04:17) and hit every login on sf at
  once, so the limit is at least partly per host/IP: more logins on sf do not add throughput; other hosts would.
- Workload knob: gen/cbtask.py AR_MERGE_TOKENS bundles consecutive messages up to N tokens (a question ends its
  message, at most 8 per message); regrade_p4 reads several question ids per message. tasks/train-batch2-fast
  (N=8000): 38-44 turns instead of 223-250, same text streamed, same questions/answers/order (checked).
- First check (runs/v9/fast1-*, 18 cells, native + jev, auth2-4) is running under heavy 429s.
- Bottleneck measured (11-20): not CPU (sf 64 cores, 78% idle under 18 cells). Upstream 429s are per login, not per
  host: at the same time auth2 with 6 jev cells got 257 requests through and 26 refused (9%), auth3 with 1 cell 50 and
  0; a lone cell on another login saw no 429 at ~9 requests/min. So throughput scales with logins; on one login,
  P4-type cells start drawing 429s at ~6 concurrent (fast1: 3 native + 3 jev per login, heavier).
- fast1 results (bundled P4, app-server): every cell finished all messages; native 2-3 cuts, peak 104-109K (as the
  original tasks); native mean 0.42 -> 0.40, jev 0.42 -> 0.36 vs the original tasks (single runs); wall time native
  25-30 min, jev ~50 min, under heavy 429s.
- clm md4c (val-r4-clm, rerun after the disk-full crash): 129/149 (0.87), stopped by the 4-h limit after 27 of 34
  requests. Final fixed-harness P1/P2 table: oak 0.50 / - / 0.46 / 0.30 / 0.34 (native / clm / acm / jev / folding),
  md4c 0.71 / 0.87* / 0.66 / 0.76 / 0.77, boltons 0.78 / 0.85 / 0.49 / 0.80 / 0.83, networkx 0.89 / 0.91 / 0.67 /
  0.90 / 0.94, 3body 0.82 / 0.90 / 0.48 / 0.77 / 0.84, alp 0.46 / 0.53* / 0.40 / 0.60 / 0.50, ttdl 0.17 / 0.02* /
  0.11 / 0.29 / 0.31 (* clm stopped by a time limit; oak clm: turn limit, no submission).

## Val set v2 (11-21, candidate for freezing): tasks/final-val-v2
- P4 x3 regenerated with AR_MERGE_TOKENS=8000 (same seeds and defaults: questions, answers, order identical to
  final-val): config-drift 175 -> 37 messages, incident-logs 61 -> 39, requirements-memory 256 -> 45.
- P1 light (p1s/make_p1_stream.py knobs --rounds --inputs --repeat --show): oak and md4c with 1 comparison round of
  20 inputs per request, both outputs printed for every input, one fixing pass (the old wording "repeat until a fresh
  batch shows none" had no end): 23 messages instead of 34.
- P2 boltons and P6 signal-lab unchanged.
- First full run runs/v9/val2-* (5 arms, all 35 cells at once over auth2/3/4/personal, relay-arval4): P4 cells 1.4-7
  min (were 6-96), native 2-3 cuts (pressure kept). acm on bundled P4 ends with Relay refusing an over-budget request
  (context_length_exceeded, 3 failed turns -> RuntimeError) instead of the harness's budget wall: relay-arval5
  (run-stream5.sh, sweep.py's default) ends that as budget_wall. sweep.py --repeat k: repeats in their own runs;
  p1grade grades per run (GRADE/<run>/<arm>/<task>); valsum.py: mean [min-max] over repeats, time, cost.

## Auto-research environment (11-21): autoresearch/
Owner: two modes (improve a strategy, or a new one from scratch, existing ones as references); goal performance
first, then cost; only Relay's strategy level (the abstract contract), nothing harness-specific.
- relay-arval6 (run-stream6.sh): `strategy=custom` loads a strategy class from a file (module registered in
  sys.modules first: dataclasses need it); arm `custom` copies $CB_CUSTOM_STRATEGY into the cell's Relay directory
  and runs that Relay in a container of its own (Contained, image relay-cb:1): mounts only Relay's code (read-only,
  RELAY_REPO_HOST = its host path), the cell's Relay directory and the tokenizer cache; no tasks, logins, docker
  socket or outside keys (TYPESAFE_API_KEY not passed); the task's containers join the cell's network
  (HARBOR_EXTERNAL_NET). Checked: summary-like custom strategy ran on config-drift; mounts and env inspected.
- tasks/test-frozen (hidden test set, disjoint from val-frozen): 9 bundled batch-2 P4, networkx, light P1 for 3body,
  alp, ttdl; 45-min limit per cell.
- autoresearch/evalsvc.py (host, port 8780): sessions.json (mode 600) gives each session a dev token (the agent's:
  budget-limited dev evaluations, per-task results and trajectories) and a test token (the verifier's: test
  evaluations, aggregates only); runs the custom arm via sweep.py over the logins, grades (regrade_p4, p1grade,
  verifier), cost at list price incl. the strategy's own calls.
- autoresearch/build_task.py: the Harbor task (--start template|compaction|folding; clm not offered: it needs a
  directory shared with the task container, harness wiring); image FROM relay-cb:1 with Relay's code at
  /opt/relay-src (reference), /workspace/strategy.py, tools check-strategy (offline, 80 synthetic requests past
  the window, stub model) and dev-eval; verifier tests/test.sh: reward = mean test score - lam*log2(cost/baseline)
  for cost above Codex's own compaction (lam 0.05 default).
- End-to-end run started (session e2e): dev-eval and test.sh from containers of the task image reach the service;
  native baseline on the test set: runs/ar/base-test-*.
- relay-arval7 (run-stream7.sh): the custom arm gets a shared directory (the cell's live_ctx, mode 1777, mounted at the
  same path in the task's container and the sandbox; settings `shared_dir`, and `clm_dir` + `clm_reserve` so CLM's
  code runs unchanged). build_task.py --start clm; README goal rewritten: performance up, cost down, generalizing
  across tasks (hidden test set of different tasks; real sessions), harnesses and models, explainable mechanisms.
- evalsvc grading bug (task name taken from the wrong path level: every task "missing", mean 0) fixed; e2e jobs
  regraded. E2E (start = compaction, from task containers): dev mean 0.545 ($0.088/task), test mean 0.431
  ($0.080/task). Native baseline on the test set (runs/ar/base-test-*): mean 0.425, $0.090/task -> baseline-test.json.
- autoresearch/research.sh NAME START LOGIN [HOURS] [MODEL] [DEV_BUDGET]: new session, task built, Codex
  (harbor_codex_loop.CodexLoop: resumes the same session until its time is up; login copy with refresh token voided)
  via run_research.py in relay-cb; the verifier scores strategy.py on the test set.

## Self-contained research environment (11-21, owner: the agent runs any experiment itself)
Owner: the agent must be able to run its own research freely (no fixed number of dev evaluations; any subset, single
tasks, its own data, every trajectory), with the baselines' full runs (clm's trajectories and grades especially) in
its environment. Why the old design ran experiments on the host: per-cell Docker (task images, sandboxed Relay); only
the hidden test set and the verifier need the host.
- autoresearch/local/ (the lab, in the agent's container, no Docker): cell.py = one cell: a Relay (strategy=custom,
  the strategy file, shared dir, trace) + one `codex app-server` (Codex 0.167, gpt-6-luna, effort medium, the official
  config.toml) fed the stream by TurnSource with CB_NATURAL_TURNS semantics, snapshots from Relay's forwarded requests,
  budget wall, task timeout; then grading.py (P4 answers per question as regrade_p4, P2 hidden tests per ticket as
  test.sh, or the task's own tests/grade.py) and cost as evalsvc. The model's commands run as the cell's own uid
  (/bin/bash wrapper: setpriv when AR_CELL_UID is set), so they reach only /cells/<job>/<cell> (not Codex's home,
  snapshots, trace, gold, baselines or other cells). exp.py: run/wait/show/compare/ls/cancel/tasks/spend; jobs
  detached, cells over flock slots (6 = one login), spend cap ($40 list) and quota stop line (85%, from the
  app-server's rate-limit notices). remote.py: `exp run --remote` = evalsvc dev job (official harness, P1 too).
- Fixes found by the smoke runs: the cell area path; Relay's files in the shared dir must be writable by the model
  (umask 0 for Relay; dir 777, NOT 1777: the kernel's protected_regular=2 refuses writes to another user's file in a
  sticky dir, so CLM's mirror could not be edited and the context ran into the budget wall); no pkill in the image.
  pytest was missing from the image (the repo task's image has pytest 8.3.5: the model could not test, and every
  ticket graded 0): installed; ticket tests now run in the cell's own area (its uid cannot reach the job directory).
- Checks (auth3, compaction start; official = the e2e dev job on the host): config-drift 0.40 / 0.475 (official 0.45),
  incident-logs 0.75 / 0.54 (0.71), requirements-memory 0.06 / 0.75 (0.59; the 0.06 run lost the `Qnnn=` answer
  format after its first compaction: a real failure, same grader), cost within 5%, P4 cells ~25% faster; boltons
  regraded 0.86 / 0.80 (0.78). CLM start: config-drift 0.90 $0.083 7.7 min (baseline 0.90 $0.081 7 min),
  incident-logs 0.75. Remote: config-drift through evalsvc 0.45, artifacts unpacked in the lab layout.
  boltons with pytest in the image: 0.76 / 0.78, $0.13, 25-32 min (official 0.78, $0.128, 16 min: the model now
  runs the tests more). Research run clm-sol-2 launched (gpt-6.2-sol, CLM start, 8 h; agent auth3, lab auth4 x6
  slots, remote auth_personal).
- evalsvc.py: dev jobs take tasks (subset) and repeat (<= 5); no count budget (dev_budget None), at most max_running
  remote jobs per session; remote_logins per session; grading per cell (repeats); artifacts in the lab's cell layout
  (result.json, grade/details.json per question, agent/, relay/ with trace.jsonl.gz minus reasoning blobs).
- Baselines: export_baselines.py -> /usr1/data/weiweis/ar-val-runs-archive/baselines-val (val2 runs: native, clm, acm,
  jev, folding x 6 tasks, 1.1G; no logins or Relay key store), README with the table and the differences (those runs
  had harness-inserted paper skills and no 45-min limit; acm's P4 cells ended in the old error).
- build_env.py (replaces build_task.py): image FROM relay-cb:1 + bash wrapper + /opt/ar (harness, val tasks, kit with
  the three val P4 generators and solvers, tiktoken cache; root-only) + workspace (README, strategy.py,
  start_strategy.py); research.sh NAME START LOGIN LAB_LOGIN [HOURS] [MODEL] [REMOTE_LOGIN] mounts the lab's Codex
  0.167, the lab login (voided) and the baselines.
- clm-sol-2 result (8 h, ended 17:47 UTC): test mean 0.810, $0.136/task (native 0.425, $0.090); reward 0.780
  (penalty 0.030). Per task: P4 0.64-1.00 (native 0.32-0.55), networkx 0.87 (0.90), 3body 0.80 (0.77), alp 0.47 (0.37),
  ttdl 0.11 (0.00); alp and ttdl hit the 45-min limit. 76 `exp run` calls (own probe tasks, a second model) + 12 remote.
  Final strategy: exact archive of messages and tool results in numbered files in the shared dir, batched pruning of
  closed tool exchanges (cache-friendly), checkpoints citing archive files, folding of repeated bulk output, CLM's
  editable view offered conditionally and retired. Agent's own local means: start 0.745 $0.129 -> final 0.938 $0.117.
  Problems: /workspace (NOTES.md, exp results, its probe tasks) was lost with the container (NOTES reconstructed from
  codex.txt: runs/research/clm-sol-2/NOTES-reconstructed.md); 4 of 12 remote jobs lost cells (stale docker network
  relay-cell-29400 after the evalsvc restart reused its port range; one md4c cell without a grade), so the start
  strategy on oak was never measured remotely. No CLM-start control on the test set yet. Quota after: auth3 5%,
  auth4 6%, personal 67%.

## Seed set v3 (11-21/22): tasks/seed-v3, the agent's data (owner: no synthetic test set)
Owner: the synthetic val and "hidden test" tasks are all the agent's to use (a seed; it builds more); the final
evaluation is the real benchmarks (never in its environment); weight real work (coding, analysis, GUI) over state
tracking; the seed itself must be hard, diverse, realistic, with context pressure from users, tool output and images.
- 28 tasks, 15 core (manifest.json: kind, speed, core, local/remote, notes). New kinds (gen2/):
  - maintainer sessions (build_chain.py, mine_chains.py, add_regression.py): a repo at the commit before a run of
    consecutive fix commits, one real issue/PR text per message, graded by the tests each commit added (kept only if
    they pass on the real final code and fail just before the commit; sqlglot: tests as of each commit, its test
    methods accumulate asserts) + a regression ticket. tomlkit-a/b (10/14 tickets, 2026-06/07), sqlglot-a/b (17/19,
    2026-10 and 2026-11-17..19, most with real issue text), semver (8, easy).
  - analyst sessions (analyst_session.py + independent solver): 120K orders in CSV, definitions only in ~150K tokens of
    meeting notes/threads (internal domains, revenue, FX table, NY dates, category merge, bulk cut-off and its
    correction, revised rates, Sunday weeks, two pasted lists of excluded customer ids), 28-30 questions incl. deltas
    against earlier answers; numeric tolerance 0.011.
  - GUI sessions (gui_task.py, gui/app.py, gui_grade.py): a back-office app seen only through screenshots (root
    service; ./gui shot|click|type|key with numbered marks), 40 requests, later ones referring to earlier requests
    (followups by request number, recalls of values seen only in screenshots, undos); graded on final records + answers.
  - Lab: task services (environment/service/start), task env vars, grade.py precedence, pytest -o addopts=, numeric
    tolerance; evalsvc remote = image-backed tasks only, ports skip stale relay-cell networks.
- Calibration in the lab (auth4; compaction start vs clm start, 1 run): analyst 0.33/0.68 vs 0.37/0.82; tomlkit-a
  0.56 vs 0.70; sqlglot-b 0.30 vs 0.25 (clm timed out at 10/19); GUI 0.97/0.92 vs 0.95/0.56 (33-45 min, ~$0.36);
  semver 1.0 vs 1.0. First analyst version (65K tokens) never compacted (0.93): lengthened; first GUI version (24
  independent requests) 1.0: made dependent. $3 list so far.
- Baselines: /usr1/data/weiweis/ar-val-runs-archive/baselines-seed-v3 (57 cells: native on 19 old tasks, the four
  paper arms on six, lab compaction/clm on the new ones; image data and reasoning blobs stripped).
- build_env.py: FROM ar-gen:1 (pandas, pillow, matplotlib, pytest); /workspace/seed-tasks, kit with every generator;
  README: real work is the target, seed tasks are proxies; verifier only keeps/checks strategy.py (verifier_save.sh).
- Last calibration (after the freeze; not in the agent's baselines): tomlkit-b compaction 0.68 $0.061 10 min, clm 0.88
  $0.173 32 min; sqlglot-a compaction 0.51 $0.068 8 min, clm 0.37 (timed out at 11/17). Frozen 11-22 03:37 UTC;
  research run clm-sol-3 launched (gpt-6.2-sol, CLM start, 8 h; agent auth3, lab auth4, remote auth_personal).
- clm-sol-2 timeline (4 local val tasks): start 0.745 -> 0.815 after 5 min -> ~0.93 at 1h20 -> 0.938 at 1h50; flat
  after (cost -20% at ~5 h); last 3 h robustness work, no score gain. Program tasks noisy throughout.

## Real-benchmark check of clm-sol-3's strategy (11-22): relay-evals-2026-11 relay-arval8, loop-custom etc.
Strategy: runs/research/clm-sol-3/saved (archive-checkpoint v21) -> relay-evals-2026-11/strategies/clm-sol-3.py.
relay-arval8 = arval7 + `custom` arm in terminal_bench.py (strategy file from CB_CUSTOM_STRATEGY, sandboxed Relay: no
keys, live_ctx shared like clm) and cl_bench.py (contained Relay published on the bridge: RELAY_PUBLISH, CL's nested
containers reach 172.17.0.1). Launchers more4c.py (MORE_AUTH), clq4c.py, cb4c.sh (no-skill condition); v4 settings.
Plan B (no EdgeBench/ARC/OSWorld/CLE). One run per cell. Score (cost/cell, list price) vs v4:
- ContextBench no-skill 0.764 ($0.128) vs clm 0.641 ($0.27): best of all arms.
- LHTB 0.511 ($0.487) vs native 0.531 ($0.379), clm 0.490 ($0.390), native_default 0.591.
- CL-Bench 0.329 (codebase_adaptation: Codex exit 1 at interaction 56, counted 0) vs clm 0.648, native 0.326.
- ProgramBench 0.158 (official evaluator) vs clm 0.206, compaction 0.151, native 0.131.
- TB 0.000, Science 0.000 (all v4 arms ~0; native Science 0.167).
Reading: gains on state tracking (ContextBench), none on long real work; costlier than CLM on LHTB.
Launcher bug: v4 launchers' concurrency count is shared across launchers (pgrep over loop dir): PB waited 1 h.

## Seed set v4 (11-22): tasks/seed-v4, baselines-seed-v4 (owner: emphasize long real work; 2-hour limit like the benchmarks)
- README goal (English): raise performance and lower cost on long real work (coding, terminal/data, research,
  GUI, ongoing collaboration); what must survive hours of work; seed tasks are proxies, state tracking for diagnosis;
  judge by long tasks and per kind. Probes and the core set both optional; task standards in the kit README; analysis
  in NOTES.md; neutral continue prompt (CODEX_LOOP_CONTINUE).
- 38 tasks, 24 core. New: maintainer sessions Python-Markdown a/b (issue texts written from diffs+tests by subagents,
  each case run on the pre-fix code; a-T07 dropped: its own test expects lost text), cattrs (6, written texts),
  dateutil (4, extra: both refs 1.0); variants (make_variants.py) -ci (CI result of each ticket opens the next
  message: lab feature `feedback = "tickets"`) and -long (whole backlog in one instruction + 8 "keep going" passes;
  without them the agent quit after 3-5 min); P1 light svlint, actionlint (remote). Long kinds: 2 h limit.
- Lab: two logins (slots_per_login 6, per-login stop lines, cell.json records the login), spend cap $60, turn wait up
  to the task's remaining time (a 60-min per-turn wait broke a long cell), usage of unfinished turns kept, pytest-cov,
  hypothesis, freezegun etc. in ar-gen:2.
- Calibration (compaction / clm): markdown-a 0.70/1.00, markdown-b 0.80/1.00, cattrs 0.84/1.00, dateutil 1.00/1.00,
  tomlkit-b-ci 0.73/0.93, sqlglot-b-ci 0.37/0.26 (clm $0.63, 108 min), tomlkit-b-long 0.73/0.87, sqlglot-b-long
  0.26/0.32 (clm $0.71, 101 min).
- clm-sol-4 (seed-v4, CLM start, stopped at ~5.5 h; saved runs/research/clm-sol-4/saved; strategy archive-context v22)
  on plan B: ContextBench 0.836 ($0.134), CL-Bench 0.587 (own accounting $0.64; clm-sol-3 0.329), LHTB 0.526 ($0.507),
  TB pass rate 0.455 (clm-sol-3 0.574, native 0.532, clm 0.399), Science pass rate 0.726 (native 0.730, clm 0.486),
  ProgramBench 0.154 (miller 0/16070; clm 0.206, clm-sol-3 0.158). Pass rates for TB/Science (owner: binary reward too
  sparse): ctrf.json or pytest counts, denominator = the largest test count seen for the task; v4 arms' files on sa.
- Owner (11-23): cost must go down too; we kept comparing to CLM (an expensive start). Two auto-research modes:
  (1) improve a given strategy (prompt/details; compare to it), (2) open-ended from a template (all strategies as
  references; compare to the cost-score frontier of all baselines). Runs so far were nominally (1), in practice (2).

## Final seed round, git lab, mode-1 runs (11-26)
- Dev set frozen as tasks/seed-final (FROZEN.md, SHA256SUMS; 40 tasks, 22 core = real work only; state tracking and
  GUI non-core). New: maint-pint-backlog and maint-tomlkit-backlog (50 real issues each, 3 h; 2-3 compactions per run,
  peak 83-104K), maint-click-a, rebuilt pint-a and sqlglot-b(+ci/long). Builder fixes in gen2/build_chain.py:
  --keep-ungraded (deliver every code commit; the old builds dropped untested commits, so tests could be unreachable:
  gen2/delivered_oracle.py found pint-a and sqlglot-b), --absolute-imports (tests inside the package), not-found /
  uncollectable nodes no longer sink a batch, --continue-on-collection-errors. gen2/lazy_imports.py guards hidden-test
  imports of names the start lacks. Ticket texts from PR bodies rewritten by subagents (desc-*.json under tmp/).
- Lab = ar-gen:3 (scipy, pint deps, pytest-subtests), Relay relay-arval9 (= test set), git workspace (hooks in
  autoresearch/local/git-hooks: pre-commit check-strategy, post-commit push to runs/research/<run>/history.git),
  exp records each job's commit, improvement mode (build_env --mode improve: keep the mechanism, compare to the start;
  exp show lists the start's baseline). history_versions.py exports every version for the curve.
- Baselines: /usr1/data/weiweis/ar-val-runs-archive/baselines-seed-final, clm/compaction/folding x 40 tasks (120
  cells; ~$25 list), README table by autoresearch/baselines_readme.py.
- Mode-1 runs (4 h, gpt-6.2-sol, MODE=improve), started 09:23 UTC: clm-imp-1, compaction-imp-1, folding-imp-1.

## v2 pilot (compaction-v2-1) and independent check (11-27)

- Pilot: compaction start, improvement mode, 8 h, $35 of $150; 52 commits, 12 distinct strategies, 6 versions with
  3 runs on all 8 panel tasks. Final pick 4addeed (60% user-boundary compaction, summary through the latest completed
  evidence): board +0.055 [-0.002, +0.128], 0.97x cost. The agent followed the method (trajectory hypotheses, replay
  checks, paired board decisions, leave-one-task-out check).
- Lab flaw it found: local cells (analyst tasks) share /tmp; same-name temp scripts collide (7 pilot cells, 1 reference
  run). Fix pending the owner's choice (private /tmp needs SYS_ADMIN + apparmor unconfined; or umask 077 + cleanup).
- Independent check on sa (ar-cal, same Relay and cell code as the pilot): start, 4addeed and e952f23 together, 8 tasks
  x 3, 72 cells, all ended normally ($16.6). autoresearch/ind_compare.py (board bootstrap, score and cost):
  - against the fresh start runs: 4addeed +0.035 [-0.048, +0.143], 1.00x; e952f23 +0.046 [-0.018, +0.114], 1.08x.
  - against all 8 start runs: 4addeed +0.033 [-0.052, +0.141]; e952f23 +0.043 [-0.010, +0.106].
  - the gain is in the analyst tasks: analyst-s1 0.45 -> 0.80 (4addeed) / 0.64 (e952f23), reproduced; the fresh start
    runs scored 0.43, so it is not a lab difference. Coding tasks flat (sqlglot-long and tomlkit-ci slightly lower for
    4addeed). The pilot's 0.97x cost did not hold (1.00x).
  - results: /usr1/data/weiweis/tmp/ind-v2-1 (result.json copies); cells in ar-cal /workspace/exp/1127-0442*-ind-*.
- Test set (main axis, Codex + gpt-6-luna, 7 main slices, 61 cells, arm `arcomp` = 4addeed; owner OK 11-27): cells in
  relay-evals-2026-11/test-v1/codex-gpt-6-luna/<slice>/arcomp (run on sa, CL on sf), $10.08 list. results-arcomp.md
  (CUSTOM_ARMS=arcomp): main 0.433 vs v4 compaction 0.351; per slice arcomp/compaction: TB 0.521/0.410, Science
  0.780/0.770, PB 0.159/0.151, LHTB 0.569/0.535, EdgeBench 0.207/0.115, CL 0.355/0.207, CBns 0.442/0.270.
  Not a clean comparison: v4's four arms all score ~0.115 on EdgeBench (newer luna queues give compaction 0.18-0.25);
  v4 compaction's CBns has 7/16 cells with no outcome counted 0 (on the 9 with one: 0.480 vs arcomp 0.496). PB grades
  of pandoc and miller for arcomp have a failed test branch (sf at load 60-140; regrade via pb_recheck.py). A same-time
  start-file control (~$10) awaits the owner's OK. cost.py/results.py: custom arms on Harbor slices and rows without
  cost handled; results.md reproduces unchanged.
  PB regraded at lower load (pb_recheck.py): pandoc 0.025 -> 0.092, miller 0.134 -> 0.181 (old grades kept as
  *.flaky-1127). Final: main 0.435 vs v4 compaction 0.351; PB 0.170 vs 0.151 (v4's own pandoc grade, 0.026, has the
  same branch failure).
- 11-29 baseline fix (owner: "修复一下这个baseline的测试结果"): results.py read v4's EdgeBench cells from audit4's
  `score`, which is best_pass_rate, as if it were SForge's raw best_score, so v4's four arms sat near the floor
  (~0.115) and those values set several tasks' frozen minimum bounds. Fixed: v4's raw best scores from the cells' own
  logs (test-v1/v4-edgebench-best.json, 36 values), anchors.json recomputed from the 11-26 cells (old file
  anchors.json.before-1129, old report results.md.before-1129). Main score, v4 row: native 0.351 -> 0.367, compaction
  0.351 -> 0.364, clm 0.380 -> 0.394, folding 0.367 -> 0.372; other queues -0.002 to -0.013 (EdgeBench minima rose);
  CLM still leads in every queue. arcomp: main 0.426, EdgeBench 0.146 (v4 compaction 0.204).
  Main axis rerun launched (testq, 4 arms, 8 slices, 308 cells; sa + CL on sf) to replace v4's reused cells
  (ContextBench-no-skill holes) and serve as arcomp's same-time comparison.
  Rerun spread over hosts (owner: any machine with spare CPU): testq --peer HOST [--reverse] makes the queues on sf
  and sa one pool (a cell the peer has started is skipped, checked again before each start; sa takes the list from the
  end); testq gates on cpu_load() = 1-min load less disk-blocked processes (sf 11-29: another job's 50 processes
  blocked on /usr1 put the load at 80 with the CPUs ~80% idle). sd (98% disk, load 61/48) and pitt (99% disk) unused.
  11-30: sa's queue moved to the personal login (auth4 drew 429s on a single cell: used elsewhere); testq's refusal
  rule changed from "no 429 in 5 min" to "at most a fifth of the requests refused" (ContextBench's dense cells always
  draw some per-conversation 429s, which held both hosts to ~1 new cell an hour). Audit 429 waits afterwards
  (audit_waits.py). PB grading of the 40 rerun cells started early on sf (grader container keeps going if the wrapper
  is stopped).
  11-30 ~05:20: owner stopped the full rerun ("永远不重复跑任何东西"). All rerun queues, cells and the PB grading of
  rerun cells stopped (the partial cells stay in test-v1/codex-gpt-6-luna/<slice>/{native,compaction,clm,folding}, not
  used). Kept running: ContextBench-no-skill native log-triage-L3200-seed42 (one of v4's 11 cells with no result).
  The "environment changed" reason for the rerun was wrong: v4's EdgeBench gap was the scoring bug, fixed from logs.
  11-30 06:43: the 10 remaining v4 ContextBench-no-skill cells without a result were run (testq --tasks): all 7
  compaction cells and 1 folding cell ended "Command timed out after 3600 seconds" (an operation past CodexStream's
  hour: the method's own end, scored 0, few 429s), the other 2 folding cells and the native one scored 0.0. So v4's
  "holes" were these timeouts, not run failures, and the baseline numbers stand: main score native 0.367, compaction
  0.364, clm 0.394, folding 0.372 (after the EdgeBench fix); arcomp 0.426. On the 7 tasks where compaction times out,
  arcomp finishes 6 (log-triage L3200-s43 and L6400-s43 at 1.0). Baseline work closed.

## arcomp across harnesses and models (12-03, owner OK: every queue but codex-gpt-6.2-sol)
- 4 queues x 7 main slices x 61 tasks = 244 cells, one run each, arm `arcomp` (strategies-ar/compaction-v2-1-4addeed.py);
  sa ran tb/science/pb/lhtb/edgebench/cbns, sf ran CL-Bench, claude_code's EdgeBench and 5.6's last 6 cells. $123.7 list.
- Main score arcomp vs compaction (results-arcomp.md): codex-gpt-6-luna 0.426 vs 0.364; opencode-gpt-6-luna 0.367 vs 0.377;
  claude_code-gpt-6-luna 0.257 vs 0.249; codex-gpt-5.6-luna 0.394 vs 0.398; codex-gpt-6.1-terra 0.587 vs 0.546. Better on
  3 of 5 (the pre-set rule for "generalizes" was 4 of 5): not met. $ per cell on the slices both have (cost-summary-arcomp.md):
  0.56x (opencode), 0.86x (claude_code), 0.76x (5.6-luna), 0.79x (terra); none for v4's luna cells.
- By slice: ContextBench-no-skill up on all 5 (+0.01 to +0.54; compaction's timeouts); EdgeBench down on 3 (-0.06 to
  -0.14), TB mixed, LHTB/PB/Science within a few points.
- Validity notes: gpt-5.6-luna is limited per model on auth3 (its ContextBench cells on sa drew 1.2-3x more 429s than
  200s; baselines on personal ~0; opencode on auth3 0); 2 cells ended by the 4 h AgentTimeoutError (log-triage L3200
  s42 0.0, s43 0.708): bias against arcomp, kept. 5.6 CL database_exploration: no score (agent's SQL returned ~317K
  chars; CL-Bench passes the prompt as one docker-exec argument, Linux's 128 KB limit), counted 0. opencode pb delta 0
  (its build left no executable; the agent's). PB regraded at low load: claude_code skeema 1073 -> 1189, 5.6 pandoc
  114 -> 500 (old grades *.flaky-1203).
- Setup failures, all before any model call ($0), set aside as .failed-infra-0 and run again: CLAUDE_BIN missing on sa
  (Harbor and ContextBench; testq now sets it and passes it into ContextBench's container), EdgeBench judge stopped since
  11-30 (testq now starts it), claude_code EdgeBench moved to sf (edgebench_login.py does not pass CLAUDE_BIN). sa idled
  13:07-14:50: testq counted 5.6's 429s for every queue on its logins (new --own-root / --own-slices). sa build cache
  older than 48 h pruned on the owner's ask (+83 GB).

## Test-set curve of the compaction-v2-1 pilot (12-15/16, owner OK; main axis, Codex + gpt-6-luna, 7 slices)
- 3 intermediate versions x 61 cells (arms ar-a7f7323 0.2 h, ar-56186cf 2.4 h, ar-e952f23 4.8 h; files
  strategies-ar/compaction-v2-1-<sha>.py), $28.5 list. results-curve.md, cost-summary-curve.md.
- Main score: start (v4 compaction) 0.364; 0.2 h 0.403; 2.4 h 0.440; 4.8 h 0.405; 6.0 h (4addeed, arcomp) 0.426.
  Dev-set board vs start for the same versions: +0.062, +0.040, +0.070, +0.055. Every version beats compaction on the
  test set by +0.04 to +0.08 (and CLM 0.394); the order among versions does not follow the dev board (all within noise).
  Most of the gain is ContextBench-no-skill (0.27 -> 0.55-0.60) and CL-Bench; EdgeBench flat or lower except e952f23.
- Cells counted 0: ar-a7f7323 tb cumulative-layout-shift (Docker compose failed 3 times, the task's Next.js; INFRA
  retries exhausted), ar-56186cf lhtb unison-paper-reproduction (interim verifier timed out, agent not resumable),
  ar-e952f23 one ContextBench turn timeout (the method's own). Setup failures on sa before any model call (images pruned
  by someone, expired login copies) set aside and re-run. $/cell (mean over slices): 0.151, 0.147, 0.144 vs arcomp 0.157.
- Time: agent cells 19:05-01:13 (~6 h, long LHTB/EdgeBench/ContextBench tails, one login near 190 req/min), PB grading
  01:15-06:00 (php-src/sqlite/miller 20-60 min each): next time grade PB cells as they finish.

## Panel references for folding and CLM; resumable research runs (12-16, owner OK)
- Board pairs versions with the start's repeated panel runs (baselines-seed-final/panel/<arm>/<task>/r<k>); only
  compaction had them (5). Owner: add 2 more runs for folding and CLM (r2, r3; r1 = the single baseline run). The
  calibration lab ar-cal had been removed from sa with its image (sa pruned by someone); rebuilt as ar-env-cal2 on sf
  (build_env.py --start clm, starts/{clm,compaction,folding}.py, dev set checksums OK), loaded on sa, container ar-cal2,
  jobs 1216-073345-panel-folding and 1216-073346-panel-clm (16 cells each), lab logins auth4/auth3 (refreshed copies).
- Resume (owner: continue a run in steps): RESUME=<earlier run> ./research.sh <new name> ... restores the earlier run's
  saved workspace (strategy.py, start_strategy.py, NOTES.md, scripts, tasks, exp/ without traces and context snapshots;
  its /tmp scripts in prev-tmp/), its git history (from history.bundle; the new history.git is a clone of the old one, so
  history_versions.py covers both) and adds a "this session continues an earlier one" section to the README.
  build_env.py --resume RUN_DIR. Tested without model calls on compaction-v2-1: 52 commits, strategy.py = 4addeed, exp ls
  and exp board reproduce the pilot's board (4addeed +0.055 [-0.002, +0.128], 0.97x). Baselines are mounted at run time
  (run_research.py), so new reference runs are seen without rebuilding.
- 12-16 results. Folding references (r2, r3) all ended normally: panel noise median sd 0.030, max 0.090 (compaction
  0.058/0.114). They were throttled (~170-240 429s per long cell vs <10 in r1; 25-60% slower) but within time limits.
  CLM references: 8 of 16 (r2, r3 of maint-pint-backlog, maint-sqlglot-b, maint-sqlglot-b-long, maint-tomlkit-backlog)
  ended at the task's time limit after ~210-240 429s each (r1 had <10): throttling-caused, not CLM's own result. Moved
  out of the panel to baselines-seed-final/panel-set-aside/clm-throttled-1216 (kept). CLM panel now: 3 runs on 4 tasks,
  1 run on the 4 long ones. CLM research held for the owner's decision on re-running those 8 at low concurrency.
- Folding research folding-v2-2 started 09:50 UTC on sf (2 h; research agent auth4 only, lab auth3 only, slots 20).
  First launch folding-v2-1 aborted after 1.5 min with 0 cells: its second lab login was auth2 (46% of the 50% line).
  Research agent quota: auth4 17% -> 17% in the first hour (negligible); the lab is what spends quota.
- Folding research folding-v2-2 ended 11:50 (2 h): 12 commits; selected 4fdb708 (= the acknowledgement version 348b648:
  exact handoffs, intact working tail, direct work for brief steps, folded returns acknowledged). Evidence: 3 panel
  tasks x 3 only, +0.041 [-0.040, +0.135], 1.19x cost on those tasks; the earlier candidate 49d22dc's full panel had
  18/24 cells at the deadline (+0.043 [-0.032, +0.126], 1.32x) and its last 6 cells, plus a new panel for 47f7d1c
  (branch offered at ~2/3 of the window, to cut cost), were cut off by the time limit. Long panel cells took 75-95 min
  under ~12% 429s, so a 2 h window leaves no fully measured version. Quota: auth4 (research agent) 17 -> 18%, auth3
  (lab) 30 -> 33%.
- 12-16 17:33 owner: continue folding to 8 h in total. folding-v2-3 = RESUME=folding-v2-2, 6 h (ends ~23:35), same logins
  (auth4 research agent, auth3 lab, slots 20). build_env.py --resume now also marks jobs cut off by the earlier
  session's end as cancelled (finished cells kept, unfinished cells renamed <cell>.cut-off) and says so in the README;
  tested on folding-v2-2 without model calls. First action of the continuation: re-launched the cut-off panel for
  47f7d1c (1216-173347-branch-on-pressure-resumed). auth3 was 36% at the start (33% at 11:50; others use it too).
- Folding research, 8 h in total (folding-v2-2 2 h + folding-v2-3 6 h, ended 23:35 UTC 12-16): 38 commits, lab $41.75
  (spend counted over both sessions), quota auth4 (research agent) 17 -> 26%, auth3 (lab) 30 -> 42% (others use auth3
  too). Board vs start (full panel, 3 runs/task): 47f7d1c branch at ~2/3 window -0.006 [-0.044, +0.040] 1.05x; 5e25c3e
  user-turn boundaries +0.016 [-0.021, +0.063] 1.11x; d7d27c8 verbatim user tables through folding handoffs +0.045
  [-0.007, +0.105] 1.09x; ba70fff compact completed tool exchanges -0.013 [-0.053, +0.034] 1.00x; 287da67 inline
  handoffs + file-status retry +0.033 [-0.024, +0.099] 1.02x. Selected: strategy file a13777a (d7d27c8 + a forced-
  recovery token-estimate fix, commit 352ed6f; main at 3842226). No version's interval excludes 0.
- Test set, main axis, arm ar-fold-3842226 (strategies-ar/folding-v2-3842226.py): sa's logins refreshed, images
  present; smoke of one cell per runner on sa passed (all calling the model); full run from ~23:55 UTC (sa 49 + 6 smoke
  cells, sf CL 6).
- Test set, main axis, folding pick ar-fold-3842226 (12-16 23:55 - 12-17 03:09 incl. PB grading started while long
  cells ran): main score 0.409 vs folding 0.372 (+0.037); $10.01 list, $0.158/cell (as arcomp). By slice vs folding: TB
  0.419/0.410, Science 0.598/0.651, PB 0.162/0.166, LHTB 0.528/0.509, EdgeBench 0.168/0.152, CL 0.383/0.412, ContextBench
  no-skill 0.603/0.302. As with the compaction pick, the gain is ContextBench (state tracking); the long real-work slices
  move within noise and Science is lower. Dev board for the pick was +0.045 [-0.007, +0.105]. No failures; all cells
  made real model requests. results-fold.md, cost-summary-fold.md.
- 12-17 CLM reference rerun (owner OK): the 8 throttled cells re-run alone (job 1217-035732-panel-clm2 in ar-cal2,
  03:57-07:0x UTC, 0 429s in all 8), exported as panel/clm/<task>/r2, r3. Four ended at the task's time limit with no
  throttling (sqlglot-b x1, sqlglot-b-long x2, pint-backlog x1): CLM's own slowness, kept (its r1 on sqlglot-b also timed
  out). CLM panel noise: median sd 0.035, max 0.134 (pint-backlog); panel mean 0.751 (folding 0.732). Lab spend for all
  reference jobs in ar-cal2: $15.11.
- 12-17 07:19 UTC (owner OK): CLM research clm-v2-1, 4 h, MODE=improve SLOTS=20, research agent auth4 (31% at start),
  lab auth3 (48% at start), reference = CLM panel 3 runs/task (noise median 0.035, max 0.134). Resumable.
- CLM research clm-v2-1 ended 11:21 UTC (4 h): 15 commits; lab ~$25. Board vs CLM (panel, 3 runs/task): 8ce59ee
  edit recovery + keep active evidence +0.011 [-0.032, +0.053] 1.00x (selected, file 28e3ebb); c5fc385 safe bulk edits
  -0.006 [-0.063, +0.054] 1.94x (>=1 run/task at 10:48). Other ideas (edit targeting, pacing, prose handoffs) only got
  2-3-cell checks. Last-hour finding in NOTES: CLM's cost is driven by small in-place edits of the working note near the
  start of the prompt (76 low-yield edits freed 529 tokens net and coincided with 6.62M uncached input tokens in one
  run), breaking the cache prefix; next hypothesis (untested): append progress at the end, condense in place only when it
  frees real space. Quota: auth4 (research agent) 31 -> 32%, auth3 (lab) 48 -> ~54%.
- 12-18 00:35 UTC (owner OK): CLM continuation clm-v2-2 = RESUME=clm-v2-1, 4 more hours (ends ~04:37), same settings.
  Restored 15 versions, jobs (the cut-off final-coding check shows cancelled 2/3) and board. auth4 was 44% at the start
  (32% at 12-17 11:20: others used it in between), auth3 55%.
- CLM continuation clm-v2-2 ended 04:38 UTC 12-18 (8 h in total, 32 commits, lab ~$45 over both sessions). It tested
  the cache-prefix hypothesis first: bc96ddc keeps the prompt prefix for short progress updates; f10cbfd (+ live
  evidence through overflow, recovery of interrupted mirror edits) is the pick (file 9fa0f5f): +0.031 [-0.005, +0.074]
  vs CLM at 0.83x cost (3 runs/task). 6fa6169 (recover before the hard window) +0.024 [-0.013, +0.068], ~0.82x; 8ce59ee
  +0.011 1.00x; c5fc385 -0.021 1.93x. Last hour: a no-model replay of structured excerpts (table/list rows from the last
  user request kept at a handoff, ~159 tokens vs ~5.4K for the message) recovered every lost source ID in 9 recorded
  cuts; not yet a strategy change. Quota at the end: auth4 ~52%, auth3 ~62% (others also use both).
- 12-18 (owner OK): test set, main axis, CLM pick f10cbfd (arm ar-clm-f10cbfd, strategies-ar/clm-v2-f10cbfd.py) all on
  sf: sa's /usr0 was at 14 GB free again (others' build cache ~368 GB; testq gate 30 GB), nothing deleted. Smoke of one
  cell per runner (7 cells) passed on sf; full queue (54 more) from ~06:20 UTC, --gate 30. auth3 70%, auth4 55% at start.
- Test set, main axis, CLM pick ar-clm-f10cbfd (sf only, 12-18 06:07-10:26 UTC + PB grading): main 0.373 vs CLM 0.394
  (-0.021); $10.82 list, $0.186/cell (compaction/folding picks $0.157/$0.158; on the luna queues with costs CLM itself is
  0.9-1.1x compaction). By slice vs CLM: TB 0.408/0.266, Science 0.563/0.486, LHTB 0.537/0.490, EdgeBench 0.284/0.213
  (all up), PB 0.157/0.206, CL 0.401/0.454 (cohort_studies no score after 4 attempts: Codex exits ~30 s in with "failed
  to connect to Responses WebSocket", only with this strategy; counted 0), ContextBench no-skill 0.257/0.641: kv-store
  and log-triage all 0.0 where CLM had 0.5-1.0. Likely mechanism: the pick appends short progress updates instead of
  rewriting the note in place (to keep the cache prefix), so superseded values stay in the note; the dev panel has no
  state-tracking task (those seeds are non-core), so it could not see this. PB delta: hash_executable_failed (agent's).

## 2026-12-21 ProLong development run

- `prolong-v1` and its continuation `prolong-v2` ran for 4 h each, with 114 scored candidate cells across
  18 jobs. The agent selected `ecdab39` (preserve journal records across
  interleaved histories).
- On the 8-task panel (three runs per task per arm), mean scores were 0.7182 for the selected
  strategy and 0.6964 for ProLong as shipped. The paired difference was +0.022 [−0.071, +0.104]
  (95% bootstrap interval). Mean list-price cost per cell was $0.228 vs $0.312 (0.73×).
- Eight cells ended early with a provider error and were rerun on 2026-12-22. The comparison uses
  all eight replacements. [ProLong run record](../runs/prolong-v2/README.md)

## 2026-12-22 to 2026-12-23 ProLong test-v1 run

- The pick `ecdab39` ran as `prolongv2` on Codex 0.167.0 + `gpt-6-luna` (medium effort).
  It scored 0.427 on the main axis with 61/61 scores. The historical v4 ProLong arm scores
  0.379 (+0.049 before rounding), with 54/61 scores. Its seven missing ContextBench
  rewards count as zero. EdgeBench was reconstructed from v4 raw best scores with the
  frozen anchors. [ProLong test results](../test-v1/results-prolong.md)
- Recorded list-price cost was $21.33 over 60 measured cells, or $0.371 per cell averaged over
  the seven slices. [ProLong cost](../test-v1/cost-summary-prolong.md)

## 2026-12-24 ACM development run

- `acm-v1` and its continuation `acm-v2` ran for 4 h each. The export records 108 scored
  cells across 14 jobs and $54.90 in lab cell usage at list price.
- The agent selected `aa73015` (reject old task answers returned as ACM summaries). The
  pick scored 0.6858 on the eight-task panel with 23 scored runs. Original ACM scored
  0.4253 over 24 reference runs. The paired difference was +0.260 [ +0.115, +0.403 ]
  (95% bootstrap interval), at $0.365 vs $0.384 per evaluation. [ACM run record](../runs/acm-v2/README.md)

## 2026-12-25 to 2026-12-26 ACM test-v1 run

- The pick `aa73015` ran as `acmv2` on Codex 0.167.0 + `gpt-6-luna` (medium effort).
  It scored 0.379 on the main axis (60/61 scored) vs 0.319 for original ACM in the
  v4 archive (53/61 scored). ContextBench without skills rose from 0.089 to 0.507.
  The mean over the other six suites was 0.358 vs 0.357. [ACM test results](../test-v1/results-acm.md)
- List-price cost was $18.42 across the 61 retained attempts, including one estimate for
  a ContextBench timeout. Mean cost over the seven suite averages was $0.284 per evaluation.
  [ACM cost](../test-v1/cost-summary-acm.md)

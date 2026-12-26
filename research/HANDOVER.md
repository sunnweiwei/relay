# Context-strategy research: handover (2026-12-18)

Relay is a proxy between an agent harness (Codex, OpenCode, Claude Code) and the model; a *strategy* decides what the
model sees on every request (compaction, folding, CLM, ...). This branch holds everything needed to continue the work:
the exact code the evaluations ran on, the test set's runner and scores, the auto-research lab and its dev set, every
research run's versions and notes, and the results so far.

## Layout of this branch

| Path | What |
|---|---|
| `relay/`, `evals/` (repo root) | the frozen snapshot `relay-arval9` = commit b14b310 + in-place edits listed in `COMMIT.note*` (checksums `EVALS.sha256`). Every test-set cell and every lab cell ran this code. |
| `research/test-v1/` | the test set's runner (`testq.py`), scoring (`results.py`), list-price cost (`cost.py`), cell status (`status.py`, `arm_status.py`), ProgramBench grading (`pbgrade.py`, `pb_recheck.py`), quota guard (`quota.py`), frozen normalisation bounds (`anchors.json`), result tables (`results*.md`, `cost-summary*.md`) and per-cell rows (`results.jsonl`, `cost.jsonl`) |
| `research/strategies-ar/` | strategy files produced by auto-research and tested on the test set |
| `research/ar-val/` | the auto-research lab: `autoresearch/` (env builder `build_env.py`, launcher `research.sh`, `run_research.py`, lab harness `local/`, evaluation service, `history_versions.py`, `export_lab_cells.py`, `ind_compare.py`), task builders (`gen2/`, `grader/`), the frozen dev set `tasks/seed-final/` (40 tasks, `FROZEN.md`, `SHA256SUMS`), and the run log `RUNS.md` (every run, decision and incident, dated) |
| `research/runs/<run>/` | each research run: every committed version (`versions/*.py`, `versions.json`), the agent's final `NOTES.md` and delivered `strategy.py` |
| `research/dev-baselines/` | dev-set baseline summary (clm / compaction / folding on all 40 tasks) |

Large data stays on the hosts (see "Data on the hosts").

## Test set (test-v1)

- **Main axis:** Codex + gpt-6-luna (effort medium). **Harness axis:** OpenCode, Claude Code (luna). **Model axis:**
  Codex + gpt-5.6-luna, 6.1-terra, 6.2-sol. Baselines native / compaction / clm / folding on all 6 combinations.
- **Slices (61 tasks):** Terminal-Bench 5, Science 6, ProgramBench 10, LHTB 9, EdgeBench 9, CL-Bench 6, ContextBench
  without skills 16. **Main score** = mean of these 7 (ContextBench with skills is reference only). EdgeBench and
  CL-Bench are min-max normalised with the frozen bounds in `anchors.json`. One run per cell; a cell without a score
  counts 0.
- The main axis reuses v4's baseline cells (no reliable cost: v4's count missed Codex's remote compactions).
- **Not yet in test-v1:** CLE (20), ARC-AGI-3 (5), OSWorld (7) from the full v4 suite. v4 baselines exist for them on
  the main axis; the owner asked to add them on the main axis for the research picks (their runners need the
  custom-strategy arm first). The model axis for these three is not wanted for now.
- One strategy on the main axis: ~4-5 h wall clock, ~$10 list, ~4% of one ChatGPT login's weekly quota.

Run a custom strategy (example: the CLM pick):

```
cd test-v1   # on the host, B=/usr0/home/weiweis/marl-root/relay-evals-2026-11
python3 testq.py --harness codex --model gpt-6-luna --arms LABEL=$B/strategies-ar/FILE.py \
  --slices tb science pb lhtb edgebench cl cbns --auth ~/auth4.json --login auth4 \
  --fallback-auth ~/auth3.json --fallback-login auth3 --gate 30 --own-root
python3 pbgrade.py 8 4                      # ProgramBench grades (start as soon as the PB cells finish)
CUSTOM_ARMS=arcomp,...,LABEL python3 results.py > results-X.md
CUSTOM_ARMS=... python3 -I cost.py > cost-summary-X.md
```

## Auto-research

- The research agent is Codex 0.171 with gpt-6.2-sol (effort high) in a container. It edits `strategy.py`, runs
  experiments with `exp` on the dev set, and every commit is a candidate version. Lab cells: Codex + gpt-6-luna.
- **Dev set** `seed-final`: 40 tasks, 22 core (real maintainer sessions incl. 50-issue backlogs, program rebuilds,
  analyst sessions); state-tracking probes are non-core. **Panel**: 8 long tasks, each run 3x per version, compared
  task-paired with the start strategy's repeated runs (`baselines-seed-final/panel/<arm>/<task>/r1..`; compaction 5,
  folding 3, CLM 3). Run-to-run noise (sd of one run, per task): compaction median 0.058 / max 0.114, folding
  0.030 / 0.090, CLM 0.035 / 0.134.
- Launch and continue:

```
MODE=improve SLOTS=20 NOISE='median X, up to Y across the 8 panel tasks' \
  ./research.sh NAME START RESEARCH_LOGIN LAB_LOGIN HOURS gpt-6.2-sol REMOTE_LOGIN [LAB_LOGIN2]
RESUME=NAME ... ./research.sh NAME-2 ...      # continue a finished run (workspace, notes, experiments, git history)
python3 history_versions.py ../runs/research/NAME   # every version, for a curve
```

- Cost: the research agent itself uses ~1% of a login's weekly quota per hour; lab cells are the spend (~$5-10/h).
- A 2 h window is too short for folding/CLM (one panel evaluation takes 1.2-3 h); runs are resumable.
- **ProLong** ran for 8 h in two resumed rounds. On the 8-task development panel with three repeats
  per task, the selected `ecdab39` scored 0.7182 vs 0.6964 for ProLong as shipped
  (paired difference +0.022, 95% bootstrap interval [−0.071, +0.104]) at 0.73× the list-price
  cost per cell. [ProLong run record](runs/prolong-v2/README.md)
- **ACM** ran for 8 h in two resumed rounds. On the eight-task development panel, the
  selected `aa73015` scored 0.6858 vs 0.4253 for the ACM reference (paired difference
  +0.260, 95% bootstrap interval [+0.115, +0.403]). The pick has 23 scored runs and cost
  0.95× the reference per evaluation at list price. [ACM run record](runs/acm-v2/README.md)

## Results (test set, main axis, Codex + gpt-6-luna)

| Strategy | Main (7 slices) | Without ContextBench (6) | ContextBench no-skill | $/cell |
|---|---|---|---|---|
| native | 0.367 | 0.377 | 0.304 | - |
| compaction | 0.364 | 0.380 | 0.270 | - |
| CLM | 0.394 | 0.353 | 0.641 | - |
| folding | 0.372 | 0.383 | 0.302 | - |
| compaction pick 4addeed (`arcomp`) | 0.426 | 0.423 | 0.442 | 0.157 |
| folding pick a13777a (`ar-fold-3842226`) | 0.409 | 0.376 | 0.603 | 0.158 |
| CLM pick f10cbfd (`ar-clm-f10cbfd`) | 0.373 | 0.392 | 0.257 | 0.186 |
| ProLong (v4) | 0.379 | 0.388 | 0.324 (9/16) | - |
| ProLong pick ecdab39 (`prolongv2`) | 0.427 | 0.449 | 0.299 | 0.371 |
| ACM (v4) | 0.319 | 0.357 | 0.089 (11/16) | - |
| ACM pick aa73015 (`acmv2`) | 0.379 | 0.358 | 0.507 (15/16) | 0.284 |

The ProLong pick scored on all 61 tasks. Its historical baseline has seven missing ContextBench
rewards, counted as zero in the main score. [ProLong test results](test-v1/results-prolong.md)

The ACM pick's gain over the v4 ACM arm came from ContextBench without skills. The v4
arm has eight missing scores and the pick has one. [ACM test results](test-v1/results-acm.md)

- **Compaction research curve** (versions at 0.2 / 2.4 / 4.8 / 6.0 h): 0.403 / 0.440 / 0.405 / 0.426; the dev board's
  order among versions did not predict the test order (all within noise).
- **Across harnesses and models** (arcomp vs compaction): better on 3 of 5 combinations, cheaper on all 4 measurable
  (0.56-0.86x); the pre-set "generalizes" rule (4 of 5) was not met.
- **Dev boards** (vs start): compaction pick +0.055 (independent re-check +0.035); folding pick +0.045 [-0.007, +0.105]
  at 1.09x cost; CLM pick +0.031 [-0.005, +0.074] at 0.83x cost. In every run the best version appeared within ~2.5 h.
- **CLM pick:** better than CLM on TB, Science, LHTB and EdgeBench, but ContextBench fell 0.641 -> 0.257 (kv-store and
  log-triage all 0). Likely cause: to keep the cache prefix it appends progress notes instead of rewriting them, so
  superseded values stay visible. The dev panel has no state-tracking task, so the lab could not see it. One CL-Bench
  cell (cohort_studies) failed 4x with "failed to connect to Responses WebSocket" only with this strategy (counted 0,
  cause not found).

## Open items and suggested next steps

1. Add 1-2 state-tracking tasks (e.g. kv-store) to the dev panel before the next research round, so a strategy cannot
   trade ContextBench away unseen (all three runs moved ContextBench by 0.2-0.4 in either direction).
2. CLE / ARC-AGI-3 / OSWorld on the main axis for arcomp and the picks (owner-approved; runners need the custom arm).
3. A test-set confidence interval for the gains (bootstrap over tasks from existing rows; no new runs needed).
4. arcomp was not run on Codex + gpt-6.2-sol.
5. Lab flaw: local cells share /tmp (same-name temp scripts can collide); fix not chosen yet.

## Operating rules (from the owner)

- Never re-run anything that already has a result; run only missing cells, named, after asking. Ask before any paid run.
- Smoke one cell per runner on the host that will run it before a full launch; after a pause re-check images, judges
  and login copies (sa's images were pruned by others twice; voided-refresh login copies expire).
- A cell that dies before its first model call can still be graded 0 ("fake zero"): check relay.log request counts.
- Copies of logins on other hosts have their refresh token voided (mode 600 in a 700 dir); never commit credentials.
- Quota stop lines: auth3/auth4 90%, auth2 50% (shared with another user), personal 60%.
- testq gates: CPU idle (`--gate`), load, free disk (`--min-free`, 30 GB), per-login 429s (`--own-root` counts only
  the queue's own harness-model; gpt-5.6-luna is rate-limited per model on auth3).

## Data on the hosts

| What | Where |
|---|---|
| test-set cells (trajectories, Relay logs) | `sf:/usr0/home/weiweis/marl-root/relay-evals-2026-11/test-v1/<harness>-<model>/<slice>/<arm>/` (copies of sa's in the same path on sa) |
| v4 main-axis baseline cells | `relay-evals-2026-11/audit4` and the v4 run dirs it points to |
| ProgramBench grades | `test-v1/pb-grading/` |
| dev-set baselines and panel references | `sf:/usr1/data/weiweis/ar-val-runs-archive/baselines-seed-final/` (`panel/`, `panel-set-aside/`) |
| research runs (full jobs, workspaces, history.git) | `sf:/usr0/home/weiweis/marl-root/ar-val/runs/research/<run>/` |
| calibration lab container | `sa: ar-cal2` (image `ar-env-cal2`) |

Hosts: sf (64 cores, main node; keep headroom), sa (80 cores; disk often filled by others, check `df /usr0`), sd and pitt
(disks nearly full). `research/test-v1/HOSTS.md` has more.

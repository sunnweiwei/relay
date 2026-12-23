# ProLong auto-research on the development panel

The research phase of the `prolong` arm, run on the migrated lab on 2026-12-21. Two 4-hour rounds
(`prolong-v1`, then `prolong-v2` resuming it), 101 commits and 18 experiment jobs. The export
contains 114 scored candidate cells and 24 scored starting-strategy cells.

This record covers the development run. The selected strategy was later evaluated on
`test-v1`. [ProLong test results](../../test-v1/results-prolong.md)

## What was selected

`ecdab39b699d6cdc8b443c5bb6819caf125714ae` ("Preserve journal records across interleaved histories").
The selected [strategy.py](strategy.py) has SHA-256
`7e858cb2b6619ea2f849088fcb4b2a0fbb14626c897391ec60fd3bca0e9af94c`.

This is the agent's selection recorded in [NOTES.md](NOTES.md). The delivered file matches the
selected version in the archived history and the file at the research workspace's final commit.

Two later commits do touch `strategy.py` (`62f2cd9`, `d67a3e1`), and both are one-line probes the agent
reverted within 46 seconds — it committed the probe, launched a job against it, and immediately restored
`cf066a4b` so that whenever its time ran out the selected version was the one on disk. They are candidates
in the board, not successors.

### Panel coverage of the leading probes

Two versions have an interval entirely above zero: `fc12b336` (+0.091 [+0.017, +0.222]) and `d67a3e1b`
(+0.071 [+0.024, +0.119]). Neither is the pick, for reasons the agent recorded itself:

- They cover 2 and 1 of the 8 panel tasks. Run-to-run noise on this panel is a median of 0.093 and up to
  0.184 per task, so one or two tasks cannot separate a change from sampling.
- Paired against the agent's *then-working* version rather than against the start, `fc12b336` gives
  −0.001 [−0.030, +0.028] and `d67a3e1b` gives +0.012 [−0.024, +0.048]. The gain is in what both versions
  share with the working file, not in what was added.
- `fc12b336`'s evidence is confined to the two analyst tasks, where the agent then found a grading artifact:
  the generator varies the USD rate but omits USD when rendering the rate table, so 6 of 30 analyst-s1 and
  5 of 28 analyst-s2 questions are unanswerable regardless of context handling (`audit_analyst_usd.py` in
  the run's workspace reproduces this).
- `d67a3e1b` was committed 47 minutes before the run ended. Its 3 Pint repeats never finished; `NOTES.md`
  ends with "the three Pint grades are pending".

`ecdab39` is the only version with 8/8 task coverage at 3 repeats and a positive point estimate. The only
other version at full coverage is the uncommitted probe `aeb26e77`, at −0.003 [−0.113, +0.088].

## Headline numbers

Panel: the 8 tasks in `setup/lab-config.json`, 3 repeats each, scored against `prolong` as shipped
(`reference_arm: prolong`). Costs are list price, comparable across arms, not a provider bill.

| | start (prolong as shipped) | selected (`ecdab39`) |
|---|---:|---:|
| mean score over 8 tasks | **0.6964** | **0.7182** |
| paired difference vs start | — | **+0.022 [−0.071, +0.104]** |
| cost per task | $0.312 | **$0.228 (0.73x)** |
| minutes per task | 71 | 54 |

The paired 95% bootstrap interval includes zero. Mean list-price cost per cell fell by 27%.
The selected version has 24 scored cells, including the eight [reruns](rerun/README.md).

| task | start | selected | delta |
|---|---:|---:|---:|
| analyst-s1 | 0.6778 | 0.8000 | +0.1222 |
| analyst-s2 | 0.7262 | 0.7857 | +0.0595 |
| maint-tomlkit-b-ci | 0.7206 | 0.9318 | +0.2112 |
| maint-tomlkit-backlog | 0.7665 | 0.7696 | +0.0031 |
| repo-session-boltons | 0.8130 | 0.8217 | +0.0087 |
| maint-pint-backlog | 0.7003 | 0.6481 | −0.0522 |
| maint-sqlglot-b | 0.6250 | 0.5518 | −0.0732 |
| maint-sqlglot-b-long | 0.5415 | 0.4372 | −0.1043 |

Per-task costs and minutes are in `dev/cells.csv`; every version's board row is in `dev/board.txt`, and
`dev/board-tasks.txt` adds each task's means.

## Contents

```
start_strategy.py     ProLong as shipped in Relay, the arm's start and the panel reference (d9e1df4cff)
strategy.py           the selected version (ecdab39b69), byte-identical to main's tip
NOTES.md              the agent's research record
dev/
  cells.csv           one row per cell: arm, job, commit, task, repeat, score, cost, minutes, ops, how it ended
  board.txt           exp board --min-tasks 1: all 11 evaluated versions against the start, paired by task
  board-tasks.txt     the same with each task's means
  candidates/<job>/   job.json for all 18 jobs and result.json for each scored cell
  baseline-prolong/   ProLong as shipped on the same 8 panel tasks x 3, from archive/baselines-seed-final
versions/
  versions.json       101 commits on main: n, sha, time, subject, file
  NNN-<sha>.py        each commit's strategy.py (history_versions.py output)
rerun/
  README.md           the eight cells a provider fault killed, and how they were replaced
  bad8.json           which cell, which job, the score it had before
  contaminated-originals/<job>__<cell>/result.json   the superseded results, kept for audit
setup/
  lab-config.json     the lab as built: window, model, effort, prices, panel, repeats, reference arm
  agent-round1.json   the research agent for round 1 (model, effort, hours, codex version)
  agent-round2.json   the same for round 2
  migration-patches.diff   the run host's Relay changes with endpoint and local path placeholders
```

Full trajectories and grading details are stored on the run host. Setup files omit login paths
and provider endpoint details. The eight superseded result files have provider request IDs redacted.

## Setup

| | |
|---|---|
| run names | `prolong-v1` (round 1), `prolong-v2` (round 2, `RESUME=prolong-v1`) |
| round 1 | 2026-12-21 11:27:23 → 15:28:32 UTC (4.0 h, ended on the agent's time limit) |
| round 2 | 2026-12-21 16:22:02 → 20:23:52 UTC (4.0 h, ended on the agent's time limit) |
| research agent | Codex 0.171.0, `gpt-6.2-sol`, effort high |
| evaluated agent (lab cells) | Codex 0.167.0, `gpt-6-luna`, effort medium, 128K window, each task's own limit (45 min short probes, 2 h long tasks, 3 h long backlogs) |
| Relay | `528fe15cd0b312ebfcb744e3144e915d9284f734` plus the uncommitted patches in `setup/migration-patches.diff` |
| panel | 8 tasks x 3 repeats; reference `prolong`; noise median 0.093, max 0.184 (sd of one run, per task) |
| dev set | 40 tasks total (33 local + 7 program-rebuild, remote only), with 8 panel tasks used for selection |
| lab slots | 20 (two logins x 10), spend cap $150 |
| NOISE given to the agent | prolong's own panel noise, `median 0.093, up to 0.184` |

Recorded list-price costs

| | round 1 | round 2 | total |
|---|---:|---:|---:|
| research agent (litellm list price for `gpt-6.2-sol`) | $72.35 | not recorded by the harness; 179.1M input / 153.6M cached / 281K output | — |
| retained candidate cells (`price_per_m` in the lab config) | $12.41 | $11.76 | **$24.17** over 114 scored cells |

The round 1 research agent estimate comes from token counts. The candidate cell total covers retained
scored records, including replacement runs, so the table does not give total billed spend.

The two rounds are 4 hours each because the research task's own agent timeout is 4 hours; an 8-hour budget
is spent as two resumed rounds, the same as the other arms on this host.

### Why there are migration patches

This host reaches the model through an API key rather than a login, and the lab's two logins sit on
different providers. The patches add a per-login `openai_base_url` (`local/cell.py` for lab cells,
`evals/context_bench.py` for remote cells, `research.sh` passes `AR_OPENAI_BASE_URL` through). They change
where requests go, not what is sent.

## Unfinished and failed cells

`dev/cells.csv` records the outcome of each cell.

- 104 candidate cells ended `stream_exhausted` and 10 reached the task's time limit. The grader
  scores timed-out cells on the same scale as completed cells.
- 20 were cut off when round 1's 4 hours ended (`.cut-off`, no result).
- 4 were still running when round 2's time ran out (no result; they are not renamed because no round 3
  followed to restore the workspace).
- The job manifests list three additional cells with no CSV row or result file:
  `1221-133301-openingbrief-panel/repo-session-boltons-r2`,
  `1221-134226-resume-handoff/maint-sqlglot-b-long-r2`, and
  `1221-142948-journal-prefix/maint-sqlglot-b-long-r3`. In total the manifests list 141 candidate
  cells and the CSV records 138.
- 8 were killed mid-run by a provider fault and have been rerun; see `rerun/README.md`.
- The reference has 19 `stream_exhausted` cells and 5 timeouts, all scored.

## Reproducing the board

With a lab container that has `exp`, mount `dev/candidates/` at `/workspace/exp/` and
`dev/baseline-prolong/` at `/opt/ar/baselines/panel/prolong/`. Use the panel and reference arm
from `setup/lab-config.json`.

```
exp board --min-tasks 1           # every version against the start, paired by task
exp board --min-tasks 1 --tasks   # the same, plus each task's means
```

The archived [board](dev/board.txt) preserves the original labels and grouping for uncommitted probes.
Those jobs lack their per-job strategy files in this export, which `exp board` uses to group them
by file hash.

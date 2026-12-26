# ACM auto-research on the development panel

ACM ran for two resumed four-hour rounds on December 24, 2026. The agent selected
`aa73015270462eff9e0c99a3d25e5b21d053ff96` ("Reject old task answers returned as ACM summaries").
The [delivered strategy](strategy.py) matches its archived version and the strategy at the
final commit `bf28ae1`. Its SHA-256 is
`4f3ca0eefd6ea4fce0bbc6c80158fbf7387bdb8790e20e4b76ff3c73b8c5db0a`.
The [starting strategy](start_strategy.py), `df674b1`, is the ACM implementation in Relay
`528fe15` with absolute imports and a standalone strategy entry point. The selected
strategy was later evaluated on `test-v1`. [ACM test results](../../test-v1/results-acm.md)

## Results

The fixed panel has eight tasks. The original ACM reference scored three runs per task.
The selected strategy has 23 scored runs across all eight tasks, including one pilot run.
The main selected-strategy job scored 22 of its 24 planned runs. `maint-sqlglot-b-r3` and
`maint-tomlkit-b-ci-r1` have no result file. The pilot adds a fourth scored run for
`analyst-s2`, so the board uses two to four scored runs per task for the pick.

| Metric (mean over tasks) | Original ACM | ACM pick |
|---|---:|---:|
| Score | 0.4253 | 0.6858 |
| Paired difference (95% bootstrap interval) | — | **+0.260 [+0.115, +0.403]** |
| List-price cost per evaluation | $0.384 | $0.365 (0.95×) |
| Minutes per evaluation | 38.1 | 51.7 |

The board averages repeated scores within each task before giving the eight tasks equal
weight. It bootstraps over tasks and runs. Six reference runs ended at the context budget
wall and have scores. The selected strategy includes one timed-out run with a score.

The attachment probe `da78eadf` had the highest panel estimate (+0.334 with 23 scored runs
across all eight tasks). Its list-price cost was $1.168 per evaluation, or 3.04× the
reference and about 3.20× the pick. The agent kept `aa73015` after finding that the
attachment change did not affect the panel's text-only inputs. The summary-history probes
`2fffa34f` and `4ea510f6` covered five and seven panel tasks, respectively.
[Research notes](NOTES.md) · [Full board](board/board.txt) · [Task breakdown](board/board-tasks.txt)

## Run configuration

| Round | UTC window | Research commits |
|---|---|---:|
| `acm-v1` | 2026-12-24 07:58–12:01:55 | 48 |
| `acm-v2` (resumed from `acm-v1`) | 2026-12-24 16:51–20:52:41 | 1 additional |

- Research agent Codex 0.171.0 used `gpt-6.2-sol` with high effort. The lab used
  Codex 0.167.0 with `gpt-6-luna`, medium effort, and a 128K window.
- There were two lab logins with ten slots each and an $80 spend cap. The lab priced fresh
  input, cached input and output at $0.10, $0.01 and $0.50 per million tokens, respectively.
- Exported lab result records total **$54.90** at list price ($20.74 in the first round and
  $34.16 in the continuation). This total covers the recorded lab activity and excludes
  research-agent usage.
- The server export reports that the continuation preserved the 77 first-round result
  files byte for byte. Three bounded SQLGlot runs and one GUI run encountered repeated
  HTTP 429 responses in the first round. [Run configuration](config/)

## Archive contents

- `exp/<job>/` contains the job manifest, the evaluated strategy snapshot and each exported
  `cells/<cell>/result.json`. Across 14 jobs there are 149 scheduled cells, 108 with scores,
  four cancellation results without a score and 37 without a result file. The archived
  board excludes cells without a score.
- `baseline-panel/acm/` contains the 24 scored reference runs. `versions/` contains 49
  committed snapshots and the final uncommitted narrow-summary-history probe.
- `config/` contains the lab and launcher settings with login paths removed and the
  provider URL replaced by a placeholder. The archive keeps source, manifests and score
  records. Runtime state, Python bytecode and full traces stay with the server export.

To reproduce the board in a lab container, mount `exp/` at `/workspace/exp/`, mount
`baseline-panel/` at `/opt/ar/baselines/panel/` and use the exported panel configuration.
Run `exp board --min-tasks 1` or add `--tasks` for per-task means. Enumerating baseline
repeats in `r1`, `r2`, `r3` order reproduces the archived bootstrap bounds.

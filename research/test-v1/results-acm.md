# ACM on test-v1

The development pick `aa73015` ran as `acmv2` on December 25–26, 2026. It scored
**0.379** on the seven-suite main axis, with scores for 60 of 61 tasks. The original ACM
arm in the v4 archive scored **0.319** using the same aggregation rule. The historical
difference was **+0.060**, driven by ContextBench without skills. The two runs used different
upstream configurations and had different score coverage.

| Suite | Original ACM (v4) | ACM research pick | Scored tasks, v4 / pick |
|---|---:|---:|---:|
| Terminal-Bench | 0.452 | 0.274 | 5/5 and 5/5 |
| Science | 0.743 | 0.600 | 6/6 and 6/6 |
| ProgramBench | 0.143 | 0.191 | 10/10 and 10/10 |
| LHTB | 0.487 | 0.486 | 9/9 and 9/9 |
| EdgeBench | 0.116 | 0.182 | 9/9 and 9/9 |
| CL-Bench | 0.203 | 0.413 | 3/6 and 6/6 |
| ContextBench without skills | 0.089 | 0.507 | 11/16 and 15/16 |
| **Main score (mean of seven suites)** | **0.319** | **0.379** | **53/61 and 60/61** |
| Mean without ContextBench | 0.357 | 0.358 | 42/45 and 45/45 |

The main score counts missing scores as zero. The v4 baseline lacks three CL-Bench and five
ContextBench rewards. The pick's one missing reward was `needle-retention-K4-C24-seed43`,
which timed out twice. Its cost is estimated. ContextBench with skills is outside the main
axis and was skipped for the pick.

Historical ACM scores come from the v4 audit and official ProgramBench grades. The eight
available ACM EdgeBench raw scores were taken from `final.best_score` and normalized using
the checked-in task directions and [frozen anchors](anchors.json). The historical forklift
run finished without a numeric raw best and receives zero under the completed-cell rule.
ProgramBench uses each run's official passed/total counts. Rumdl, Skeema, and StGit report
different test totals between the two grading runs. [v4 artifacts](../artifacts/README.md)

## Test configuration and reruns

- Codex 0.167.0, `gpt-6-luna`, medium effort, 128K context window (32K for ContextBench).
  The server-reported strategy SHA-256 matches the archived development pick and the copy
  under `strategies-ar/`. [Strategy](../strategies-ar/acm-v2-aa73015.py) · [Development run](../runs/acm-v2/README.md)
- Relay ran at `528fe15` with the same local restricted-network adaptations as the ProLong
  evaluation. This run used a Responses API provider through Relay for all 61 tasks. The
  historical baseline used ChatGPT logins.
- Two CL-Bench cells (`codebase_adaptation` and `sales_prediction`) were retried after missing
  images and temporary storage failures. Their final raw scores were 0.6658 and 0.6548.
  `distributed-dedup` and several ContextBench cells were retried after timeouts. The score
  and usage rows reflect the retained attempts.
- EdgeBench Anchorhead hit its task time limit without a submission and scored zero. All ten
  ProgramBench tasks received official judgments, including SQLite at 101/16,801.
  [ProgramBench grades](../artifacts/pb-grades/test-v1-pb-grading/codex-gpt-6-luna/acmv2/)

The combined [score rows](results.jsonl) label the v4 arm `acm` and the pick `acmv2`.
Both appear on the existing `codex-gpt-6-luna (v4)` comparison row. [List-price cost](cost-summary-acm.md)

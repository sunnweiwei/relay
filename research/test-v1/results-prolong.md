# ProLong on test-v1

The development pick `ecdab39` ran as `prolongv2` on December 22–23, 2026. It scored
**0.427** on the seven-slice main axis, with scores for all 61 tasks. The historical v4
ProLong arm scored **0.379** under the same aggregation rule, with scores for 54 tasks.
The difference is **+0.049** before rounding. The runs used different upstream configurations.

| Suite | Original ProLong (v4) | ProLong research pick | Scored tasks, v4 / pick |
|---|---:|---:|---:|
| Terminal-Bench | 0.421 | 0.488 | 5/5 and 5/5 |
| Science | 0.613 | 0.676 | 6/6 and 6/6 |
| ProgramBench | 0.171 | 0.253 | 10/10 and 10/10 |
| LHTB | 0.539 | 0.465 | 9/9 and 9/9 |
| EdgeBench | 0.174 | 0.264 | 9/9 and 9/9 |
| CL-Bench | 0.409 | 0.547 | 6/6 and 6/6 |
| ContextBench without skills | 0.324 | 0.299 | 9/16 and 16/16 |
| **Main score (mean of seven suites)** | **0.379** | **0.427** | **54/61 and 61/61** |
| Mean without ContextBench | 0.388 | 0.449 | 45/45 and 45/45 |

The main score counts missing rewards as zero. All seven missing v4 scores are on ContextBench
without skills. On the nine ContextBench tasks with rewards for both arms, scores were 0.576
for v4 and 0.486 for the pick. The pick scored zero on all eight kv-store and log-triage tasks.
ContextBench with skills is outside the main axis and was skipped for the pick.

The shipped `v4-edgebench-best.json` covers four other strategies. For ProLong, the nine raw
scores were recovered from `final.best_score` in the v4 audit and normalized with the checked-in
task directions and [frozen anchors](anchors.json). The other v4 scores were verified against the
audit and official ProgramBench grades. [v4 artifacts](../artifacts/README.md)

## Test configuration and reruns

- Codex 0.167.0, `gpt-6-luna`, medium effort, 128K context window (32K for ContextBench).
  The tested strategy matches the development pick byte for byte. [Strategy](../strategies-ar/prolong-v2-ecdab39.py) · [Development run](../runs/prolong-v2/README.md)
- The run used Relay `528fe15` with local changes for offline setup, provider routing, and container
  connectivity. Most tasks used a Responses API provider through Relay. The accepted
  `cl/codebase_adaptation` run used another provider after the first run ended without a score
  and a retry was rejected by the upstream. Its accepted raw score was 0.8645.
- Two ContextBench sudoku cells timed out without a reward and were rerun. The accepted
  runs for `sudoku-sketchpad-t30-seed43` and `sudoku-sketchpad-t60-seed42` each scored 1.0.
- ProgramBench was regraded after restoring dependency access. All ten tasks have official
  judgments. The SQLite submission lacked `compile.sh` and scored zero. EdgeBench Anchorhead
  reached its time limit without a submission and scored zero. [ProgramBench grades](../artifacts/pb-grades/test-v1-pb-grading/codex-gpt-6-luna/prolongv2/)

The combined [score rows](results.jsonl) use `prolong` for v4 and `prolongv2` for the pick.
Both appear on the existing `codex-gpt-6-luna (v4)` comparison row. [List-price cost](cost-summary-prolong.md)

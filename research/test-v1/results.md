The test set's scores per slice, queue (harness-model) and arm, scored as v4 did, beside v4's own Codex + gpt-6-luna cells for the same arms: TB and Science the share of tests passed (the denominator the most tests a task reported), ProgramBench its official grade (programbench eval: passed / all tests; pb-grading/), LHTB and ContextBench Harbor's reward, EdgeBench SForge's best score and CL-Bench its score, each normalised within the task over every cell shown (min-max; EdgeBench's direction from the task, CL-Bench's higher-is-better; CL-Bench's scale is open, one task reaching 19). A cell with no score counts 0; "(n/m)" is scored over expected cells; "$" the mean list-price cost per cell (cost.jsonl, its `incomplete` cells left out; none for v4, whose own count missed Codex's remote compactions). python3 results.py > results.md   (rows: results.jsonl) 

## Main score: mean over 7 slices (ContextBench without skills; with them left out); and $ per cell (slices with a cost)

| queue | native | compaction | clm | folding |
|---|---|---|---|---|
| codex-gpt-6-luna (v4) | 0.367 | 0.364 | 0.394 | 0.372 |
| opencode-gpt-6-luna | 0.330 · $0.12 (6) | 0.377 · $0.15 (6) | 0.436 · $0.15 (6) | 0.287 · $0.06 (6) |
| claude_code-gpt-6-luna | 0.231 · $0.22 (7) | 0.249 · $0.28 (7) | 0.300 · $0.25 (7) | 0.200 · $0.23 (7) |
| codex-gpt-5.6-luna | 0.331 · $0.57 (7) | 0.398 · $0.44 (7) | 0.382 · $0.41 (7) | 0.358 · $0.42 (7) |
| codex-gpt-6.1-terra | 0.505 · $1.29 (7) | 0.546 · $1.42 (7) | 0.680 · $1.47 (7) | 0.534 · $1.21 (7) |
| codex-gpt-6.2-sol | 0.708 · $3.46 (7) | 0.695 · $3.39 (7) | 0.838 · $3.90 (7) | 0.744 · $3.38 (7) |

## Reference: mean over all 8 slices (ContextBench with skills too); and $ per cell (slices with a cost)

| queue | native | compaction | clm | folding |
|---|---|---|---|---|
| codex-gpt-6-luna (v4) | 0.359 | 0.355 | 0.446 | 0.363 |
| opencode-gpt-6-luna | 0.327 · $0.11 (7) | 0.367 · $0.20 (7) | 0.477 · $0.16 (7) | 0.288 · $0.06 (7) |
| claude_code-gpt-6-luna | 0.211 · $0.19 (8) | 0.252 · $0.32 (8) | 0.280 · $0.25 (8) | 0.186 · $0.23 (8) |
| codex-gpt-5.6-luna | 0.314 · $0.50 (8) | 0.392 · $0.48 (8) | 0.447 · $0.42 (8) | 0.326 · $0.37 (8) |
| codex-gpt-6.1-terra | 0.480 · $1.30 (8) | 0.511 · $1.62 (8) | 0.720 · $1.42 (8) | 0.504 · $1.28 (8) |
| codex-gpt-6.2-sol | 0.654 · $3.10 (8) | 0.645 · $3.92 (8) | 0.858 · $3.67 (8) | 0.685 · $3.01 (8) |

## Terminal-Bench (pass rate) — 5 tasks

| queue | native | compaction | clm | folding |
|---|---|---|---|---|
| codex-gpt-6-luna (v4) | 0.410 (5/5) | 0.410 (5/5) | 0.266 (5/5) | 0.410 (5/5) |
| opencode-gpt-6-luna | 0.410 (5/5) · $0.06 | 0.410 (5/5) · $0.02 | 0.521 (5/5) · $0.08 | 0.155 (5/5) · $0.02 |
| claude_code-gpt-6-luna | 0.177 (5/5) · $0.04 | 0.252 (5/5) · $0.04 | 0.366 (5/5) · $0.12 | 0.177 (5/5) · $0.05 |
| codex-gpt-5.6-luna | 0.455 (5/5) · $0.05 | 0.477 (5/5) · $0.03 | 0.274 (5/5) · $0.03 | 0.277 (5/5) · $0.19 |
| codex-gpt-6.1-terra | 0.177 (5/5) · $0.15 | 0.563 (5/5) · $0.18 | 0.566 (5/5) · $0.35 | 0.374 (5/5) · $0.19 |
| codex-gpt-6.2-sol | 0.866 (5/5) · $1.63 | 0.877 (5/5) · $1.44 | 0.877 (5/5) · $2.17 | 0.996 (5/5) · $1.20 |

## Science (pass rate) — 6 tasks

| queue | native | compaction | clm | folding |
|---|---|---|---|---|
| codex-gpt-6-luna (v4) | 0.730 (6/6) | 0.770 (6/6) | 0.486 (6/6) | 0.651 (6/6) |
| opencode-gpt-6-luna | 0.434 (6/6) · $0.01 | 0.683 (6/6) · $0.01 | 0.749 (6/6) · $0.02 | 0.516 (6/6) · $0.01 |
| claude_code-gpt-6-luna | 0.489 (6/6) · $0.02 | 0.319 (6/6) · $0.01 | 0.618 (6/6) · $0.06 | 0.387 (6/6) · $0.14 |
| codex-gpt-5.6-luna | 0.598 (6/6) · $0.07 | 0.634 (6/6) · $0.08 | 0.583 (6/6) · $0.10 | 0.673 (6/6) · $0.06 |
| codex-gpt-6.1-terra | 0.812 (6/6) · $0.45 | 0.773 (6/6) · $0.40 | 0.820 (6/6) · $0.72 | 0.875 (6/6) · $0.32 |
| codex-gpt-6.2-sol | 0.963 (6/6) · $1.69 | 0.919 (6/6) · $2.03 | 0.958 (6/6) · $2.07 | 0.947 (6/6) · $1.36 |

## ProgramBench (official tests passed) — 10 tasks

| queue | native | compaction | clm | folding |
|---|---|---|---|---|
| codex-gpt-6-luna (v4) | 0.131 (10/10) | 0.151 (10/10) | 0.206 (10/10) | 0.166 (10/10) |
| opencode-gpt-6-luna | 0.160 (10/10) · $0.01 | 0.149 (10/10) · $0.01 | 0.186 (10/10) · $0.01 | 0.143 (10/10) · $0.01 |
| claude_code-gpt-6-luna | 0.137 (10/10) · $0.01 | 0.143 (10/10) · $0.01 | 0.172 (10/10) · $0.01 | 0.128 (10/10) · $0.02 |
| codex-gpt-5.6-luna | 0.180 (10/10) · $0.02 | 0.184 (10/10) · $0.02 | 0.227 (10/10) · $0.05 | 0.179 (10/10) · $0.08 |
| codex-gpt-6.1-terra | 0.278 (10/10) · $0.06 | 0.272 (10/10) · $0.05 | 0.351 (10/10) · $0.22 | 0.301 (10/10) · $0.07 |
| codex-gpt-6.2-sol | 0.524 (10/10) · $2.16 | 0.513 (10/10) · $2.00 | 0.526 (10/10) · $2.70 | 0.525 (10/10) · $3.12 |

## LHTB (reward) — 9 tasks

| queue | native | compaction | clm | folding |
|---|---|---|---|---|
| codex-gpt-6-luna (v4) | 0.531 (9/9) | 0.535 (9/9) | 0.490 (9/9) | 0.509 (9/9) |
| opencode-gpt-6-luna | 0.536 (9/9) | 0.522 (9/9) | 0.478 (9/9) | 0.491 (9/9) |
| claude_code-gpt-6-luna | 0.441 (9/9) · $0.42 | 0.495 (9/9) · $0.39 | 0.492 (9/9) · $0.24 | 0.375 (9/9) · $0.46 |
| codex-gpt-5.6-luna | 0.582 (9/9) · $1.01 | 0.566 (9/9) · $0.90 | 0.532 (9/9) · $1.13 | 0.527 (9/9) · $0.88 |
| codex-gpt-6.1-terra | 0.677 (9/9) · $3.54 | 0.622 (9/9) · $3.45 | 0.656 (9/9) · $3.72 | 0.665 (9/9) · $2.57 |
| codex-gpt-6.2-sol | 0.701 (9/9) · $7.06 | 0.705 (9/9) · $6.78 | 0.684 (9/9) · $6.86 | 0.605 (9/9) · $6.86 |

## EdgeBench (best score, normalised per task) — 9 tasks

| queue | native | compaction | clm | folding |
|---|---|---|---|---|
| codex-gpt-6-luna (v4) | 0.223 (9/9) | 0.204 (9/9) | 0.213 (9/9) | 0.152 (9/9) |
| opencode-gpt-6-luna | 0.055 (9/9) · $0.40 | 0.190 (9/9) · $0.20 | 0.173 (9/9) · $0.22 | 0.135 (9/9) · $0.15 |
| claude_code-gpt-6-luna | 0.127 (9/9) · $0.73 | 0.089 (9/9) · $0.54 | 0.152 (9/9) · $0.65 | 0.035 (9/9) · $0.70 |
| codex-gpt-5.6-luna | 0.047 (9/9) · $2.48 | 0.104 (9/9) · $1.53 | 0.170 (9/9) · $0.68 | 0.233 (9/9) · $1.42 |
| codex-gpt-6.1-terra | 0.556 (9/9) · $3.60 | 0.572 (9/9) · $3.39 | 0.713 (9/9) · $3.70 | 0.503 (9/9) · $4.15 |
| codex-gpt-6.2-sol | 0.763 (9/9) · $8.53 | 0.759 (9/9) · $7.54 | 0.892 (9/9) · $10.15 | 0.900 (9/9) · $8.95 |

## CL-Bench (score, normalised per task) — 6 tasks

| queue | native | compaction | clm | folding |
|---|---|---|---|---|
| codex-gpt-6-luna (v4) | 0.239 (6/6) | 0.207 (6/6) | 0.454 (6/6) | 0.412 (6/6) |
| opencode-gpt-6-luna | 0.403 (6/6) · $0.22 | 0.389 (6/6) · $0.16 | 0.481 (6/6) · $0.24 | 0.322 (6/6) · $0.16 |
| claude_code-gpt-6-luna | 0.179 (6/6) · $0.23 | 0.141 (6/6) · $0.36 | 0.137 (6/6) · $0.42 | 0.208 (5/6) · $0.16 |
| codex-gpt-5.6-luna | 0.309 (6/6) · $0.31 | 0.473 (6/6) · $0.23 | 0.433 (6/6) · $0.37 | 0.369 (6/6) · $0.28 |
| codex-gpt-6.1-terra | 0.731 (6/6) · $0.86 | 0.727 (6/6) · $0.74 | 0.678 (6/6) · $0.87 | 0.712 (6/6) · $0.76 |
| codex-gpt-6.2-sol | 0.866 (6/6) · $2.70 | 0.812 (6/6) · $1.84 | 0.929 (6/6) · $1.85 | 0.967 (6/6) · $1.75 |

## ContextBench (reward) — 16 tasks

| queue | native | compaction | clm | folding |
|---|---|---|---|---|
| codex-gpt-6-luna (v4) | 0.305 (13/16) | 0.294 (9/16) | 0.807 (16/16) | 0.299 (14/16) |
| opencode-gpt-6-luna | 0.303 (16/16) · $0.04 | 0.297 (12/16) · $0.50 | 0.759 (16/16) · $0.27 | 0.298 (16/16) · $0.05 |
| claude_code-gpt-6-luna | 0.069 (16/16) · $0.04 | 0.271 (9/16) · $0.63 | 0.140 (16/16) · $0.25 | 0.089 (16/16) · $0.22 |
| codex-gpt-5.6-luna | 0.189 (16/16) · $0.05 | 0.346 (12/16) · $0.72 | 0.901 (16/16) · $0.47 | 0.097 (16/16) · $0.03 |
| codex-gpt-6.1-terra | 0.303 (14/16) · $1.38 | 0.268 (11/16) · $3.01 | 0.999 (16/16) · $1.07 | 0.295 (13/16) · $1.74 |
| codex-gpt-6.2-sol | 0.279 (16/16) · $0.58 | 0.297 (13/16) · $7.59 | 0.998 (16/16) · $2.06 | 0.272 (16/16) · $0.41 |

## ContextBench, no skill (reward) — 16 tasks

| queue | native | compaction | clm | folding |
|---|---|---|---|---|
| codex-gpt-6-luna (v4) | 0.304 (16/16) | 0.270 (9/16) | 0.641 (16/16) | 0.302 (15/16) |
| opencode-gpt-6-luna | 0.311 (16/16) · $0.04 | 0.297 (12/16) · $0.51 | 0.465 (16/16) · $0.31 | 0.248 (16/16) · $0.04 |
| claude_code-gpt-6-luna | 0.070 (15/16) · $0.08 | 0.305 (12/16) · $0.59 | 0.164 (16/16) · $0.25 | 0.089 (16/16) · $0.11 |
| codex-gpt-5.6-luna | 0.149 (16/16) · $0.04 | 0.349 (13/16) · $0.32 | 0.453 (15/16) · $0.51 | 0.251 (16/16) · $0.07 |
| codex-gpt-6.1-terra | 0.303 (16/16) · $0.36 | 0.292 (13/16) · $1.72 | 0.975 (16/16) · $0.69 | 0.305 (16/16) · $0.42 |
| codex-gpt-6.2-sol | 0.272 (16/16) · $0.46 | 0.277 (16/16) · $2.13 | 0.998 (16/16) · $1.52 | 0.267 (16/16) · $0.44 |


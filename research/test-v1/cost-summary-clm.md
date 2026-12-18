Cost per cell of the test set (read-only): every billed call's tokens priced at list price, per queue (harness-model), slice, arm and task. python3 -I cost.py   (rows: cost.jsonl; markdown summary on stdout) 

## Mean $ per cell — queue × slice × arm

Mean over cells with complete token data; (n/m) = such cells / expected cells. `~` = some of the $ rests on an estimated cached share (Claude Code calls the CLI never reported) or estimated output.

| queue | slice | native | compaction | clm | folding | arcomp | ar-a7f7323 | ar-56186cf | ar-e952f23 | ar-fold-3842226 | ar-clm-f10cbfd |
|---|---|---|---|---|---|---|---|---|---|---|---|
| opencode-gpt-6-luna | tb | 0.06 (5/5) | 0.02 (5/5) | 0.08 (5/5) | 0.02 (5/5) | 0.02 (5/5) | — (0/5) | — (0/5) | — (0/5) | — (0/5) | — (0/5) |
| opencode-gpt-6-luna | science | 0.01 (6/6) | 0.01 (6/6) | 0.02 (6/6) | 0.01 (6/6) | 0.01 (6/6) | — (0/6) | — (0/6) | — (0/6) | — (0/6) | — (0/6) |
| opencode-gpt-6-luna | pb | 0.01 (10/10) | 0.01 (10/10) | 0.01 (10/10) | 0.01 (10/10) | 0.01 (10/10) | — (0/10) | — (0/10) | — (0/10) | — (0/10) | — (0/10) |
| opencode-gpt-6-luna | lhtb | — (0/9) | — (0/9) | — (0/9) | — (0/9) | 0.35 (9/9) | — (0/9) | — (0/9) | — (0/9) | — (0/9) | — (0/9) |
| opencode-gpt-6-luna | edgebench | 0.40 (9/9) | 0.20 (9/9) | 0.22 (9/9) | 0.15 (8/9) | 0.20 (9/9) | — (0/9) | — (0/9) | — (0/9) | — (0/9) | — (0/9) |
| opencode-gpt-6-luna | cl | 0.22 (6/6) | 0.16 (6/6) | 0.24 (6/6) | 0.16 (6/6) | 0.14 (6/6) | — (0/6) | — (0/6) | — (0/6) | — (0/6) | — (0/6) |
| opencode-gpt-6-luna | cb | 0.04 (16/16) | ~0.50 (16/16) | ~0.27 (16/16) | 0.05 (16/16) | — (0/16) | — (0/16) | — (0/16) | — (0/16) | — (0/16) | — (0/16) |
| opencode-gpt-6-luna | cbns | ~0.04 (16/16) | ~0.51 (16/16) | 0.31 (16/16) | 0.04 (16/16) | 0.12 (16/16) | — (0/16) | — (0/16) | — (0/16) | — (0/16) | — (0/16) |
| claude_code-gpt-6-luna | tb | 0.04 (5/5) | 0.04 (5/5) | 0.12 (5/5) | 0.05 (5/5) | 0.05 (5/5) | — (0/5) | — (0/5) | — (0/5) | — (0/5) | — (0/5) |
| claude_code-gpt-6-luna | science | 0.02 (6/6) | 0.01 (6/6) | 0.06 (6/6) | 0.14 (6/6) | 0.06 (6/6) | — (0/6) | — (0/6) | — (0/6) | — (0/6) | — (0/6) |
| claude_code-gpt-6-luna | pb | 0.01 (10/10) | 0.01 (10/10) | ~0.01 (10/10) | 0.02 (10/10) | 0.01 (10/10) | — (0/10) | — (0/10) | — (0/10) | — (0/10) | — (0/10) |
| claude_code-gpt-6-luna | lhtb | ~0.42 (9/9) | ~0.39 (9/9) | ~0.24 (9/9) | ~0.46 (9/9) | ~0.47 (9/9) | — (0/9) | — (0/9) | — (0/9) | — (0/9) | — (0/9) |
| claude_code-gpt-6-luna | edgebench | ~0.73 (9/9) | ~0.54 (9/9) | ~0.65 (9/9) | ~0.70 (9/9) | ~0.40 (9/9) | — (0/9) | — (0/9) | — (0/9) | — (0/9) | — (0/9) |
| claude_code-gpt-6-luna | cl | 0.23 (6/6) | 0.36 (6/6) | 0.42 (6/6) | 0.16 (6/6) | 0.22 (6/6) | — (0/6) | — (0/6) | — (0/6) | — (0/6) | — (0/6) |
| claude_code-gpt-6-luna | cb | 0.04 (16/16) | 0.63 (16/16) | 0.25 (16/16) | 0.22 (16/16) | — (0/16) | — (0/16) | — (0/16) | — (0/16) | — (0/16) | — (0/16) |
| claude_code-gpt-6-luna | cbns | 0.08 (16/16) | 0.59 (16/16) | 0.25 (16/16) | 0.11 (16/16) | 0.48 (16/16) | — (0/16) | — (0/16) | — (0/16) | — (0/16) | — (0/16) |
| codex-gpt-5.6-luna | tb | 0.05 (5/5) | 0.03 (5/5) | 0.03 (5/5) | 0.19 (5/5) | 0.05 (5/5) | — (0/5) | — (0/5) | — (0/5) | — (0/5) | — (0/5) |
| codex-gpt-5.6-luna | science | 0.07 (6/6) | 0.08 (6/6) | 0.10 (6/6) | 0.06 (6/6) | 0.04 (6/6) | — (0/6) | — (0/6) | — (0/6) | — (0/6) | — (0/6) |
| codex-gpt-5.6-luna | pb | 0.02 (10/10) | 0.02 (10/10) | 0.05 (10/10) | 0.08 (10/10) | 0.02 (10/10) | — (0/10) | — (0/10) | — (0/10) | — (0/10) | — (0/10) |
| codex-gpt-5.6-luna | lhtb | 1.01 (9/9) | 0.90 (9/9) | 1.13 (9/9) | 0.88 (9/9) | 0.34 (9/9) | — (0/9) | — (0/9) | — (0/9) | — (0/9) | — (0/9) |
| codex-gpt-5.6-luna | edgebench | 2.48 (9/9) | 1.53 (9/9) | 0.68 (9/9) | 1.42 (9/9) | 1.42 (9/9) | — (0/9) | — (0/9) | — (0/9) | — (0/9) | — (0/9) |
| codex-gpt-5.6-luna | cl | 0.31 (6/6) | 0.23 (6/6) | 0.37 (6/6) | 0.28 (6/6) | 0.23 (6/6) | — (0/6) | — (0/6) | — (0/6) | — (0/6) | — (0/6) |
| codex-gpt-5.6-luna | cb | 0.05 (16/16) | ~0.72 (16/16) | 0.47 (16/16) | 0.03 (16/16) | — (0/16) | — (0/16) | — (0/16) | — (0/16) | — (0/16) | — (0/16) |
| codex-gpt-5.6-luna | cbns | 0.04 (16/16) | ~0.32 (16/16) | ~0.51 (16/16) | ~0.07 (16/16) | 0.27 (16/16) | — (0/16) | — (0/16) | — (0/16) | — (0/16) | — (0/16) |
| codex-gpt-6.1-terra | tb | 0.15 (5/5) | 0.18 (5/5) | 0.35 (5/5) | 0.19 (5/5) | 0.16 (5/5) | — (0/5) | — (0/5) | — (0/5) | — (0/5) | — (0/5) |
| codex-gpt-6.1-terra | science | 0.45 (6/6) | 0.40 (6/6) | 0.72 (6/6) | 0.32 (6/6) | 0.35 (6/6) | — (0/6) | — (0/6) | — (0/6) | — (0/6) | — (0/6) |
| codex-gpt-6.1-terra | pb | 0.06 (10/10) | 0.05 (10/10) | 0.22 (10/10) | 0.07 (10/10) | 0.06 (10/10) | — (0/10) | — (0/10) | — (0/10) | — (0/10) | — (0/10) |
| codex-gpt-6.1-terra | lhtb | 3.54 (9/9) | 3.45 (9/9) | 3.72 (9/9) | 2.57 (9/9) | 2.35 (9/9) | — (0/9) | — (0/9) | — (0/9) | — (0/9) | — (0/9) |
| codex-gpt-6.1-terra | edgebench | 3.60 (9/9) | 3.39 (9/9) | 3.70 (9/9) | 4.15 (9/9) | 2.88 (9/9) | — (0/9) | — (0/9) | — (0/9) | — (0/9) | — (0/9) |
| codex-gpt-6.1-terra | cl | 0.86 (6/6) | 0.74 (6/6) | 0.87 (6/6) | 0.76 (6/6) | 0.71 (6/6) | — (0/6) | — (0/6) | — (0/6) | — (0/6) | — (0/6) |
| codex-gpt-6.1-terra | cb | ~1.38 (16/16) | ~3.01 (16/16) | 1.07 (16/16) | ~1.74 (16/16) | — (0/16) | — (0/16) | — (0/16) | — (0/16) | — (0/16) | — (0/16) |
| codex-gpt-6.1-terra | cbns | 0.36 (16/16) | ~1.72 (16/16) | 0.69 (16/16) | 0.42 (16/16) | 1.33 (16/16) | — (0/16) | — (0/16) | — (0/16) | — (0/16) | — (0/16) |
| codex-gpt-6.2-sol | tb | 1.63 (5/5) | 1.44 (5/5) | 2.17 (5/5) | 1.20 (5/5) | — (0/5) | — (0/5) | — (0/5) | — (0/5) | — (0/5) | — (0/5) |
| codex-gpt-6.2-sol | science | 1.69 (6/6) | 2.03 (6/6) | 2.07 (6/6) | 1.36 (6/6) | — (0/6) | — (0/6) | — (0/6) | — (0/6) | — (0/6) | — (0/6) |
| codex-gpt-6.2-sol | pb | 2.16 (10/10) | 2.00 (10/10) | 2.70 (10/10) | 3.12 (10/10) | — (0/10) | — (0/10) | — (0/10) | — (0/10) | — (0/10) | — (0/10) |
| codex-gpt-6.2-sol | lhtb | 7.06 (9/9) | 6.78 (9/9) | 6.86 (9/9) | 6.86 (9/9) | — (0/9) | — (0/9) | — (0/9) | — (0/9) | — (0/9) | — (0/9) |
| codex-gpt-6.2-sol | edgebench | 8.53 (9/9) | 7.54 (9/9) | 10.15 (9/9) | 8.95 (9/9) | — (0/9) | — (0/9) | — (0/9) | — (0/9) | — (0/9) | — (0/9) |
| codex-gpt-6.2-sol | cl | 2.70 (6/6) | 1.84 (6/6) | 1.85 (6/6) | 1.75 (6/6) | — (0/6) | — (0/6) | — (0/6) | — (0/6) | — (0/6) | — (0/6) |
| codex-gpt-6.2-sol | cb | 0.58 (16/16) | ~7.59 (16/16) | 2.06 (16/16) | 0.41 (16/16) | — (0/16) | — (0/16) | — (0/16) | — (0/16) | — (0/16) | — (0/16) |
| codex-gpt-6.2-sol | cbns | 0.46 (16/16) | 2.13 (16/16) | 1.52 (16/16) | 0.44 (16/16) | — (0/16) | — (0/16) | — (0/16) | — (0/16) | — (0/16) | — (0/16) |
| codex-gpt-6-luna | tb | — (0/0) | — (0/0) | — (0/0) | — (0/0) | 0.02 (5/5) | 0.02 (4/5) | 0.04 (5/5) | 0.03 (5/5) | 0.06 (5/5) | 0.11 (5/5) |
| codex-gpt-6-luna | science | — (0/0) | — (0/0) | — (0/0) | — (0/0) | 0.04 (6/6) | 0.03 (6/6) | 0.02 (6/6) | 0.04 (6/6) | 0.01 (6/6) | 0.10 (6/6) |
| codex-gpt-6-luna | pb | — (0/0) | — (0/0) | — (0/0) | — (0/0) | 0.01 (10/10) | 0.00 (10/10) | 0.01 (10/10) | 0.00 (10/10) | 0.01 (10/10) | 0.01 (10/10) |
| codex-gpt-6-luna | lhtb | — (0/0) | — (0/0) | — (0/0) | — (0/0) | 0.40 (9/9) | 0.40 (9/9) | 0.38 (9/9) | 0.38 (9/9) | 0.36 (9/9) | 0.47 (9/9) |
| codex-gpt-6-luna | edgebench | — (0/0) | — (0/0) | — (0/0) | — (0/0) | 0.33 (9/9) | 0.29 (9/9) | 0.29 (9/9) | 0.27 (9/9) | 0.34 (9/9) | 0.36 (9/9) |
| codex-gpt-6-luna | cl | — (0/0) | — (0/0) | — (0/0) | — (0/0) | 0.18 (6/6) | 0.17 (6/6) | 0.16 (6/6) | 0.15 (6/6) | 0.19 (6/6) | 0.17 (5/6) |
| codex-gpt-6-luna | cb | — (0/0) | — (0/0) | — (0/0) | — (0/0) | — (0/16) | — (0/16) | — (0/16) | — (0/16) | — (0/16) | — (0/16) |
| codex-gpt-6-luna | cbns | — (0/0) | — (0/0) | — (0/0) | — (0/0) | 0.13 (16/16) | 0.13 (16/16) | 0.14 (16/16) | 0.13 (16/16) | 0.13 (16/16) | 0.08 (16/16) |

## Mean $ per cell — queue × arm, averaged over slices

The mean of the per-slice means above; [k] = slices with data (of 8).

| queue | native | compaction | clm | folding | arcomp | ar-a7f7323 | ar-56186cf | ar-e952f23 | ar-fold-3842226 | ar-clm-f10cbfd |
|---|---|---|---|---|---|---|---|---|---|---|
| opencode-gpt-6-luna | 0.11 [7] | 0.20 [7] | 0.16 [7] | 0.06 [7] | 0.12 [7] | — | — | — | — | — |
| claude_code-gpt-6-luna | 0.19 [8] | 0.32 [8] | 0.25 [8] | 0.23 [8] | 0.24 [7] | — | — | — | — | — |
| codex-gpt-5.6-luna | 0.50 [8] | 0.48 [8] | 0.42 [8] | 0.37 [8] | 0.34 [7] | — | — | — | — | — |
| codex-gpt-6.1-terra | 1.30 [8] | 1.62 [8] | 1.42 [8] | 1.28 [8] | 1.12 [7] | — | — | — | — | — |
| codex-gpt-6.2-sol | 3.10 [8] | 3.92 [8] | 3.67 [8] | 3.01 [8] | — | — | — | — | — | — |
| codex-gpt-6-luna | — | — | — | — | 0.16 [7] | 0.15 [7] | 0.15 [7] | 0.14 [7] | 0.16 [7] | 0.19 [7] |

## Cells left out

- claude_code-gpt-6-luna cb: 96 missing — e.g. arcomp/kv-store-R2000-seed42: no cell folder
- claude_code-gpt-6-luna cbns: 80 missing — e.g. ar-a7f7323/kv-store-R2000-seed42: no cell folder
- claude_code-gpt-6-luna cl: 30 missing — e.g. ar-a7f7323/blind_spectrum_monitoring: no cell folder
- claude_code-gpt-6-luna edgebench: 45 missing — e.g. ar-a7f7323/anchorhead_text_adventure: no cell folder
- claude_code-gpt-6-luna lhtb: 45 missing — e.g. ar-a7f7323/alp-paper-reproduction: no cell folder
- claude_code-gpt-6-luna pb: 50 missing — e.g. ar-a7f7323/dandavison__delta.acd758f: no cell folder
- claude_code-gpt-6-luna science: 30 missing — e.g. ar-a7f7323/ambient-rna-correction: no cell folder
- claude_code-gpt-6-luna tb: 25 missing — e.g. ar-a7f7323/cumulative-layout-shift: no cell folder
- codex-gpt-5.6-luna cb: 96 missing — e.g. arcomp/kv-store-R2000-seed42: no cell folder
- codex-gpt-5.6-luna cbns: 80 missing — e.g. ar-a7f7323/kv-store-R2000-seed42: no cell folder
- codex-gpt-5.6-luna cl: 30 missing — e.g. ar-a7f7323/blind_spectrum_monitoring: no cell folder
- codex-gpt-5.6-luna edgebench: 45 missing — e.g. ar-a7f7323/anchorhead_text_adventure: no cell folder
- codex-gpt-5.6-luna lhtb: 45 missing — e.g. ar-a7f7323/alp-paper-reproduction: no cell folder
- codex-gpt-5.6-luna pb: 50 missing — e.g. ar-a7f7323/dandavison__delta.acd758f: no cell folder
- codex-gpt-5.6-luna science: 30 missing — e.g. ar-a7f7323/ambient-rna-correction: no cell folder
- codex-gpt-5.6-luna tb: 25 missing — e.g. ar-a7f7323/cumulative-layout-shift: no cell folder
- codex-gpt-6-luna cb: 96 missing — e.g. arcomp/kv-store-R2000-seed42: no cell folder
- codex-gpt-6-luna cl: 1 incomplete — e.g. ar-clm-f10cbfd/cohort_studies: harness recorded 3 of Relay's 9 successful upstream calls
- codex-gpt-6-luna tb: 1 no-data — e.g. ar-a7f7323/cumulative-layout-shift: no harness log, gateway log or Relay trace
- codex-gpt-6.1-terra cb: 96 missing — e.g. arcomp/kv-store-R2000-seed42: no cell folder
- codex-gpt-6.1-terra cbns: 80 missing — e.g. ar-a7f7323/kv-store-R2000-seed42: no cell folder
- codex-gpt-6.1-terra cl: 30 missing — e.g. ar-a7f7323/blind_spectrum_monitoring: no cell folder
- codex-gpt-6.1-terra edgebench: 45 missing — e.g. ar-a7f7323/anchorhead_text_adventure: no cell folder
- codex-gpt-6.1-terra lhtb: 45 missing — e.g. ar-a7f7323/alp-paper-reproduction: no cell folder
- codex-gpt-6.1-terra pb: 50 missing — e.g. ar-a7f7323/dandavison__delta.acd758f: no cell folder
- codex-gpt-6.1-terra science: 30 missing — e.g. ar-a7f7323/ambient-rna-correction: no cell folder
- codex-gpt-6.1-terra tb: 25 missing — e.g. ar-a7f7323/cumulative-layout-shift: no cell folder
- codex-gpt-6.2-sol cb: 96 missing — e.g. arcomp/kv-store-R2000-seed42: no cell folder
- codex-gpt-6.2-sol cbns: 96 missing — e.g. arcomp/kv-store-R2000-seed42: no cell folder
- codex-gpt-6.2-sol cl: 36 missing — e.g. arcomp/blind_spectrum_monitoring: no cell folder
- codex-gpt-6.2-sol edgebench: 54 missing — e.g. arcomp/anchorhead_text_adventure: no cell folder
- codex-gpt-6.2-sol lhtb: 54 missing — e.g. arcomp/alp-paper-reproduction: no cell folder
- codex-gpt-6.2-sol pb: 60 missing — e.g. arcomp/dandavison__delta.acd758f: no cell folder
- codex-gpt-6.2-sol science: 36 missing — e.g. arcomp/ambient-rna-correction: no cell folder
- codex-gpt-6.2-sol tb: 30 missing — e.g. arcomp/cumulative-layout-shift: no cell folder
- opencode-gpt-6-luna cb: 96 missing — e.g. arcomp/kv-store-R2000-seed42: no cell folder
- opencode-gpt-6-luna cbns: 80 missing — e.g. ar-a7f7323/kv-store-R2000-seed42: no cell folder
- opencode-gpt-6-luna cl: 30 missing — e.g. ar-a7f7323/blind_spectrum_monitoring: no cell folder
- opencode-gpt-6-luna edgebench: 1 incomplete — e.g. folding/nethack_dungeon_agent: harness recorded 319 of Relay's 378 successful upstream calls
- opencode-gpt-6-luna edgebench: 45 missing — e.g. ar-a7f7323/anchorhead_text_adventure: no cell folder
- opencode-gpt-6-luna lhtb: 36 incomplete — e.g. native/alp-paper-reproduction: OpenCode's log starts 119 min after the agent did
- opencode-gpt-6-luna lhtb: 45 missing — e.g. ar-a7f7323/alp-paper-reproduction: no cell folder
- opencode-gpt-6-luna pb: 50 missing — e.g. ar-a7f7323/dandavison__delta.acd758f: no cell folder
- opencode-gpt-6-luna science: 30 missing — e.g. ar-a7f7323/ambient-rna-correction: no cell folder
- opencode-gpt-6-luna tb: 25 missing — e.g. ar-a7f7323/cumulative-layout-shift: no cell folder

## Claude Code: calls whose cached share is estimated

Per slice: share of prompt tokens with no cached count (the CLI was killed or retried before reporting them), and the mean $ per cell with those calls at a cached share of 0.995 – pooled estimate – 0.90.

| slice | estimated share | native | compaction | clm | folding | arcomp | ar-a7f7323 | ar-56186cf | ar-e952f23 | ar-fold-3842226 | ar-clm-f10cbfd |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lhtb | 84% | 0.35 – 0.42 – 0.58 | 0.38 – 0.39 – 0.64 | 0.23 – 0.24 – 0.36 | 0.46 – 0.46 – 0.76 | 0.44 – 0.47 – 0.51 | — | — | — | — | — |
| edgebench | 100% | 0.61 – 0.73 – 1.02 | 0.52 – 0.54 – 0.89 | 0.61 – 0.65 – 1.02 | 0.69 – 0.70 – 1.18 | 0.32 – 0.40 – 0.54 | — | — | — | — | — |

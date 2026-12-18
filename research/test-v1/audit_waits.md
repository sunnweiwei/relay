| queue | slice | cells with a Relay | cells that waited | mean wait (s) |
|---|---|---|---|---|
| claude_code-gpt-6-luna | cb | 64 | 28 | 4 |
| claude_code-gpt-6-luna | cbns | 64 | 2 | 0 |
| claude_code-gpt-6-luna | cl | 18 | 2 | 7 |
| claude_code-gpt-6-luna | edgebench | 27 | 27 | 203 |
| claude_code-gpt-6-luna | lhtb | 27 | 27 | 228 |
| claude_code-gpt-6-luna | pb | 30 | 0 | 0 |
| claude_code-gpt-6-luna | science | 18 | 6 | 10 |
| claude_code-gpt-6-luna | tb | 15 | 4 | 8 |
| codex-gpt-5.6-luna | cb | 64 | 32 | 43 |
| codex-gpt-5.6-luna | cbns | 64 | 10 | 2 |
| codex-gpt-5.6-luna | cl | 18 | 15 | 101 |
| codex-gpt-5.6-luna | edgebench | 27 | 25 | 235 |
| codex-gpt-5.6-luna | lhtb | 27 | 27 | 341 |
| codex-gpt-5.6-luna | pb | 30 | 4 | 13 |
| codex-gpt-5.6-luna | science | 18 | 4 | 21 |
| codex-gpt-5.6-luna | tb | 15 | 5 | 19 |
| codex-gpt-6.1-terra | cb | 64 | 33 | 34 |
| codex-gpt-6.1-terra | cbns | 64 | 20 | 3 |
| codex-gpt-6.1-terra | cl | 18 | 8 | 40 |
| codex-gpt-6.1-terra | edgebench | 27 | 17 | 16 |
| codex-gpt-6.1-terra | lhtb | 27 | 19 | 256 |
| codex-gpt-6.1-terra | pb | 30 | 0 | 0 |
| codex-gpt-6.1-terra | science | 18 | 0 | 0 |
| codex-gpt-6.1-terra | tb | 15 | 3 | 45 |
| codex-gpt-6.2-sol | cb | 64 | 0 | 0 |
| codex-gpt-6.2-sol | cbns | 64 | 14 | 5 |
| codex-gpt-6.2-sol | cl | 18 | 11 | 22 |
| codex-gpt-6.2-sol | edgebench | 27 | 0 | 0 |
| codex-gpt-6.2-sol | lhtb | 27 | 9 | 9 |
| codex-gpt-6.2-sol | pb | 30 | 23 | 20 |
| codex-gpt-6.2-sol | science | 18 | 0 | 0 |
| codex-gpt-6.2-sol | tb | 15 | 0 | 0 |
| opencode-gpt-6-luna | cb | 64 | 26 | 32 |
| opencode-gpt-6-luna | cbns | 64 | 4 | 7 |
| opencode-gpt-6-luna | cl | 18 | 0 | 0 |
| opencode-gpt-6-luna | edgebench | 27 | 8 | 4 |
| opencode-gpt-6-luna | lhtb | 27 | 0 | 0 |
| opencode-gpt-6-luna | pb | 30 | 0 | 0 |
| opencode-gpt-6-luna | science | 18 | 0 | 0 |
| opencode-gpt-6-luna | tb | 15 | 0 | 0 |

35 time-limited cells waited more than 5 % of their 2 h:
  claude_code-gpt-6-luna/lhtb/folding/modflow6-groundwater-regression-audit: 25 min
  codex-gpt-5.6-luna/lhtb/compaction/unison-paper-reproduction: 17 min
  codex-gpt-5.6-luna/lhtb/compaction/foldseek-paper-reproduction: 14 min
  codex-gpt-5.6-luna/lhtb/compaction/su2-airfoil-regression: 13 min
  claude_code-gpt-6-luna/lhtb/folding/matpower-opf-regression: 13 min
  codex-gpt-5.6-luna/lhtb/folding/foldseek-paper-reproduction: 13 min
  codex-gpt-5.6-luna/edgebench/folding/borden_source_inversion: 12 min
  claude_code-gpt-6-luna/edgebench/folding/borden_source_inversion: 12 min
  codex-gpt-5.6-luna/lhtb/folding/unison-paper-reproduction: 12 min
  codex-gpt-6.1-terra/lhtb/compaction/super-mario: 11 min
  codex-gpt-5.6-luna/edgebench/folding/warehouse_forklift_routing: 10 min
  codex-gpt-5.6-luna/edgebench/folding/k12_math_recommendation: 10 min
  codex-gpt-6.1-terra/lhtb/clm/super-mario: 10 min
  codex-gpt-5.6-luna/lhtb/folding/su2-airfoil-regression: 10 min
  claude_code-gpt-6-luna/edgebench/compaction/ordinal_notation_well_foundedness: 10 min
  codex-gpt-5.6-luna/edgebench/folding/ordinal_notation_well_foundedness: 10 min
  claude_code-gpt-6-luna/edgebench/folding/ordinal_notation_well_foundedness: 9 min
  codex-gpt-5.6-luna/edgebench/folding/nethack_dungeon_agent: 9 min
  codex-gpt-5.6-luna/edgebench/folding/anchorhead_text_adventure: 9 min
  codex-gpt-5.6-luna/lhtb/folding/alp-paper-reproduction: 9 min
  claude_code-gpt-6-luna/lhtb/folding/su2-airfoil-regression: 9 min
  codex-gpt-6.1-terra/lhtb/compaction/su2-airfoil-regression: 9 min
  codex-gpt-5.6-luna/edgebench/folding/cta_risk_budget_optimization: 8 min
  codex-gpt-5.6-luna/lhtb/folding/dicom-radiology-audit: 8 min
  codex-gpt-5.6-luna/lhtb/folding/modflow6-groundwater-regression-audit: 7 min
  codex-gpt-6.1-terra/lhtb/folding/alp-paper-reproduction: 7 min
  codex-gpt-6.1-terra/lhtb/compaction/alp-paper-reproduction: 7 min
  codex-gpt-6.1-terra/lhtb/clm/su2-airfoil-regression: 6 min
  codex-gpt-6.1-terra/lhtb/clm/foldseek-paper-reproduction: 6 min
  codex-gpt-6.1-terra/lhtb/compaction/foldseek-paper-reproduction: 6 min
  codex-gpt-5.6-luna/edgebench/clm/ordinal_notation_well_foundedness: 6 min
  claude_code-gpt-6-luna/edgebench/compaction/borden_source_inversion: 6 min
  codex-gpt-5.6-luna/lhtb/clm/alp-paper-reproduction: 6 min
  claude_code-gpt-6-luna/edgebench/compaction/anchorhead_text_adventure: 6 min
  codex-gpt-5.6-luna/edgebench/folding/jagua_nesting_optimization: 6 min

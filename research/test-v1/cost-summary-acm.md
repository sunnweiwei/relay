# ACM test-v1 list-price cost

The ACM research pick (`acmv2`, Codex + `gpt-6-luna`) recorded **$18.42** in list-price cost
for 61 retained attempts. Mean cost was **$0.302 per task**. The mean of the seven suite
averages was **$0.284 per evaluation**, matching the weighting in the handover table.

| Suite | Mean list-price cost per evaluation | Usage coverage |
|---|---:|---:|
| Terminal-Bench | $0.031 | 5/5 |
| Science | $0.018 | 6/6 |
| ProgramBench | $0.012 | 10/10 |
| LHTB | $0.273 | 9/9 |
| EdgeBench | $0.515 | 9/9 |
| CL-Bench | $0.729 | 6/6 |
| ContextBench without skills | $0.411 | 16/16, including one estimate |

The ContextBench `needle-retention-K4-C24-seed43` attempt has no reward after a timeout.
Its $0.3119 usage estimate is included. The harness reported about 25% of the input tokens
seen by Relay and the cost script scaled the recorded output. The other 60 cells have
complete usage. [Cost rows](cost.jsonl)

The v4 archive does not provide reliable cost for the original ACM comparison. [Test scores](results-acm.md)

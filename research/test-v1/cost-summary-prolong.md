# ProLong test-v1 list-price cost

The ProLong research pick (`prolongv2`, Codex + `gpt-6-luna`) had **$21.33** in list-price cost
across 60 of 61 main-axis cells with complete usage. The mean of the seven suite averages was
**$0.371 per cell**. These figures use the exported per-cell token counts for the retained runs.

| Suite | Mean list-price cost per cell | Cells with complete usage |
|---|---:|---:|
| Terminal-Bench | $0.415 | 5/5 |
| Science | $0.202 | 6/6 |
| ProgramBench | $0.029 | 9/10 |
| LHTB | $0.945 | 9/9 |
| EdgeBench | $0.501 | 9/9 |
| CL-Bench | $0.327 | 6/6 |
| ContextBench without skills | $0.175 | 16/16 |

The SQLite cell is excluded from the cost averages because usage was recorded for 13 of 46
successful upstream requests. Its official score is included. The exported usage row for the
retained `cl/codebase_adaptation` cell accounts for all 137 successful requests and is included.
The server's Markdown export showed an incomplete count of 86/101 for that cell, so this
summary uses the per-cell JSONL record. [Cost rows](cost.jsonl)

The v4 archive does not provide reliable cost for the original ProLong comparison. [Test scores](results-prolong.md)

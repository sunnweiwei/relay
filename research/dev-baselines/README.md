# Baselines on the seed tasks

The three start strategies, run on every seed task in this lab's setup, one directory per arm and task
(`<arm>/<task>/`): `result.json` (score, cost at list price, minutes, how it ended, peak context, the strategy's own
calls), `grade/` (per ticket, question or check), `agent/context_snapshots/turn-*.json` (what the model saw at each
turn), `agent/codex-turn-*.jsonl` (each turn's commands, outputs and messages), `agent/interactive_stream.json`,
`relay/` (`relay.log`, `events.jsonl`, `trace.jsonl.gz`: every request as sent and as forwarded, reasoning blobs and
image data replaced by placeholders), and for screenshot sessions `work/screens/`. `summary.json` lists every cell.

Arms (all with Codex 0.167, gpt-6-luna, effort medium, the 128K window, no text inserted by the harness, each task's
own time limit: 45 minutes for the short probes, 2 hours for long tasks, 3 hours for the long backlogs):
- `compaction`: Relay's compaction at Codex's threshold (close to Codex's own); `/workspace/baselines` keeps the file
  it ran.
- `clm`: CLM as shipped in Relay (the clm start strategy).
- `folding`: context folding as shipped in Relay (the folding start strategy).

The program-rebuild tasks ran through the official harness (`exp run --remote`). One run per cell: the same strategy
varies from run to run (a few points on short tasks, more on long sessions). Run more repeats yourself when a
difference matters.

Score · cost · minutes per cell:

| task | kind | compaction | clm | folding |
|---|---|---|---|---|
| analyst-s1 | analyst-session (core) | 0.50 · $0.074 · 17m | 0.77 · $0.083 · 22m | 0.57 · $0.082 · 19m |
| analyst-s2 | analyst-session (core) | 0.61 · $0.079 · 16m | 0.82 · $0.095 · 21m | 0.64 · $0.080 · 35m |
| maint-cattrs | maintainer-session (core) | 1.00 · $0.047 · 16m | 0.86 · $0.116 · 31m | 1.00 · $0.052 · 19m |
| maint-click-a | maintainer-session (core) | 0.45 · $0.089 · 12m | 0.45 · $0.162 · 27m | 0.46 · $0.065 · 9m |
| maint-markdown-a | maintainer-session (core) | 0.99 · $0.037 · 14m | 0.95 · $0.098 · 27m | 0.99 · $0.030 · 12m |
| maint-markdown-b | maintainer-session (core) | 0.80 · $0.016 · 7m | 0.96 · $0.212 · 42m | 0.80 · $0.023 · 9m |
| maint-pint-a | maintainer-session (core) | 0.66 · $0.194 · 26m | 0.76 · $0.430 · 73m | 0.65 · $0.258 · 40m |
| maint-pint-backlog | maintainer-session (core) | 0.70 · $0.294 · 40m | 0.73 · $0.822 · 178m | 0.77 · $0.440 · 71m |
| maint-sqlglot-a | maintainer-session (core) | 0.70 · $0.202 · 33m | 0.78 · $0.361 · 83m | 0.74 · $0.182 · 30m |
| maint-sqlglot-b | maintainer-session (core) | 0.78 · $0.382 · 48m | 0.53 · $0.640 · 120m | 0.75 · $0.379 · 44m |
| maint-sqlglot-b-ci | maintainer-session (core) | 0.59 · $0.386 · 120m | 0.56 · $0.552 · 120m | 0.72 · $0.496 · 71m |
| maint-sqlglot-b-long | maintainer-session (core) | 0.72 · $0.271 · 40m | 0.59 · $0.894 · 112m | 0.56 · $0.437 · 60m |
| maint-tomlkit-a | maintainer-session (core) | 0.74 · $0.064 · 19m | 0.74 · $0.178 · 43m | 0.74 · $0.105 · 25m |
| maint-tomlkit-b | maintainer-session (core) | 0.87 · $0.118 · 24m | 0.87 · $0.252 · 60m | 0.70 · $0.124 · 25m |
| maint-tomlkit-b-ci | maintainer-session (core) | 0.70 · $0.139 · 29m | 0.93 · $0.240 · 58m | 0.93 · $0.123 · 31m |
| maint-tomlkit-b-long | maintainer-session (core) | 0.82 · $0.118 · 26m | 0.68 · $0.219 · 49m | 0.82 · $0.099 · 25m |
| maint-tomlkit-backlog | maintainer-session (core) | 0.89 · $0.378 · 54m | 0.91 · $0.725 · 150m | 0.86 · $0.401 · 57m |
| dalance__svlint.98e84ce | program-rebuild (core) | 0.23 · $0.244 · 44m | 0.43 · $0.605 · 120m | 0.44 · $0.281 · 49m |
| mity__md4c.472c417 | program-rebuild (core) | 0.56 · $0.096 · 15m | 0.77 · $0.581 · 108m | 0.64 · $0.155 · 34m |
| rhysd__actionlint.914e7df | program-rebuild (core) | 0.19 · $0.334 · 59m | 0.01 · $0.538 · 120m | 0.29 · $0.284 · 51m |
| thesephist__oak.cba620a | program-rebuild (core) | 0.23 · $0.155 · 30m | 0.49 · $0.542 · 120m | 0.15 · $0.082 · 15m |
| repo-session-boltons | repo-session (core) | 0.76 · $0.137 · 29m | 0.83 · $0.314 · 87m | 0.83 · $0.136 · 29m |
| gui-s1 | gui-session | 0.95 · $0.310 · 54m | 0.92 · $0.464 · 85m | 0.97 · $0.370 · 50m |
| gui-s2 | gui-session | 1.00 · $0.404 · 50m | 0.97 · $0.431 · 65m | 0.95 · $0.337 · 41m |
| rustq__3body-lang.fa2a7d5 | program-rebuild | 0.05 · $0.110 · 22m | 0.84 · $0.548 · 114m | 0.00 · $0.036 · 8m |
| tkuchiki__alp.971c46c | program-rebuild | 0.50 · $0.155 · 27m | 0.45 · $0.617 · 120m | 0.47 · $0.225 · 31m |
| vladimirmarkelov__ttdl.f0e6ecb | program-rebuild | 0.20 · $0.227 · 41m | 0.22 · $0.567 · 120m | 0.11 · $0.269 · 46m |
| repo-session-networkx | repo-session | 0.91 · $0.151 · 31m | 0.90 · $0.246 · 67m | 0.90 · $0.137 · 26m |
| config-drift-s101 | state-tracking | 0.42 · $0.057 · 7m | 0.80 · $0.087 · 19m | 0.38 · $0.057 · 8m |
| experiment-tracker-s931 | state-tracking | 0.23 · $0.072 · 9m | 0.66 · $0.171 · 26m | 0.39 · $0.071 · 12m |
| experiment-tracker-s932 | state-tracking | 0.36 · $0.072 · 8m | 1.00 · $0.112 · 19m | 0.43 · $0.072 · 10m |
| experiment-tracker-s933 | state-tracking | 0.36 · $0.072 · 9m | 0.98 · $0.101 · 16m | 0.36 · $0.070 · 10m |
| incident-logs-s201 | state-tracking | 0.62 · $0.056 · 7m | 0.62 · $0.196 · 18m | 0.46 · $0.055 · 6m |
| requirements-memory-v2-s401 | state-tracking | 0.47 · $0.069 · 8m | 0.91 · $0.109 · 12m | 0.53 · $0.071 · 7m |
| schema-migrations-s911 | state-tracking | 0.50 · $0.058 · 7m | 0.43 · $0.119 · 24m | 0.59 · $0.059 · 5m |
| schema-migrations-s912 | state-tracking | 0.50 · $0.058 · 7m | 0.61 · $0.090 · 15m | 0.55 · $0.071 · 7m |
| schema-migrations-s913 | state-tracking | 0.48 · $0.055 · 5m | 0.73 · $0.107 · 15m | 0.48 · $0.062 · 6m |
| ticket-tracker-s921 | state-tracking | 0.34 · $0.061 · 8m | 0.52 · $0.101 · 13m | 0.39 · $0.053 · 7m |
| ticket-tracker-s922 | state-tracking | 0.50 · $0.051 · 7m | 0.64 · $0.111 · 20m | 0.68 · $0.052 · 7m |
| ticket-tracker-s923 | state-tracking | 0.41 · $0.052 · 6m | 0.84 · $0.173 · 19m | 0.52 · $0.059 · 6m |

## Repeated runs on the evaluation panel

`panel/<arm>/<task>/r<k>/`: the start strategy run several times on each panel task (r1 is the run above), the reference `exp board` pairs versions with. The spread is the standard deviation of one run's score.

| arm | task | runs | mean | sd |
|---|---|---|---|---|
| compaction | analyst-s1 | 5 | 0.453 | 0.069 |
| compaction | analyst-s2 | 5 | 0.621 | 0.041 |
| compaction | maint-pint-backlog | 5 | 0.717 | 0.025 |
| compaction | maint-sqlglot-b | 5 | 0.687 | 0.070 |
| compaction | maint-sqlglot-b-long | 5 | 0.644 | 0.105 |
| compaction | maint-tomlkit-b-ci | 5 | 0.812 | 0.114 |
| compaction | maint-tomlkit-backlog | 5 | 0.830 | 0.046 |
| compaction | repo-session-boltons | 5 | 0.761 | 0.046 |

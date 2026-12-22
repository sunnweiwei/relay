# The eight cells a provider fault killed

Eight cells of round 2 were killed mid-run by the API returning `invalid_encrypted_content` ("The
encrypted conversation context could not be validated"). All eight were on the same login (one of the
lab's two providers), and all eight sat in the selected version's own panel jobs — so the version being
delivered was the one whose board row the fault distorted.

Each killed cell wrote a `result.json` with the provider error in `ended` and no
`terminated_by` value. Its score reflects the operations delivered before the fault.
`contaminated-originals/` preserves those results with request IDs redacted.

## What was done

Each of the eight was rerun on 2026-12-22 against the same strategy file (md5
`cf066a4b6eb2db361422164f4bbdb2e0`, commit `ecdab39b69`, the delivered version) on a single provider, in a
lab built the same way. All eight reruns completed normally (`stream_exhausted`, every operation
delivered). The reruns replace the killed cells in `dev/candidates/`; the superseded files are kept here.

| job | cell | ops when killed | killed score | rerun ops | rerun score |
|---|---|---:|---:|---:|---:|
| 1221-171105-prefix-conditional | maint-pint-backlog-r1 | 23/50 | 0.3222 | 50/50 | 0.6309 |
| 1221-171105-prefix-conditional | maint-pint-backlog-r2 | 24/50 | 0.3093 | 50/50 | 0.6852 |
| 1221-171105-prefix-conditional | maint-pint-backlog-r3 | 32/50 | 0.4247 | 50/50 | 0.6282 |
| 1221-171105-prefix-conditional | maint-tomlkit-backlog-r1 | 26/50 | 0.4498 | 50/50 | 0.8249 |
| 1221-171105-prefix-conditional | maint-tomlkit-backlog-r2 | 26/50 | 0.4043 | 50/50 | 0.6185 |
| 1221-171105-prefix-conditional | maint-tomlkit-backlog-r3 | 30/50 | 0.5089 | 50/50 | 0.8653 |
| 1221-171105-prefix-conditional | maint-sqlglot-b-long-r3 | 1/9 | 0.4686 | 9/9 | 0.1242 |
| 1221-172341-prefix-conditional-panel | maint-sqlglot-b-r1 | 22/29 | 0.5938 | 29/29 | 0.3745 |

Effect on the delivered version's board row:

| | score vs start |
|---|---|
| with the killed cells | −0.031 [−0.166, +0.092] |
| with the reruns (this package) | **+0.022 [−0.071, +0.104]** |

## Two reruns came out lower, and were kept

The six backlog cells rose; the two sqlglot cells fell. Both of the lower ones were checked for a repeat of
the fault and are clean: no `invalid_encrypted_content`, 2–3 HTTP 429s, no rate-limit record, every
operation delivered, turn counts and per-turn event counts in line with healthy runs. They are ordinary bad
runs — in both, the agent worked roughly twice as fast as usual (sqlglot-b-long 15.3 min against a 44–120
min history, sqlglot-b 37.9 min against 67–86 min) and failed most of the early tickets.

Substituting only the six that improved was considered and rejected: the reason the eight were invalid is
that a provider fault ended them, which was established before any rerun score was known. Keeping two of
them because the rerun scored lower would select data on its outcome. For the record, that variant gives
+0.045 [−0.019, +0.112].

The honest remaining caveat is that `maint-sqlglot-b-long` now rests on 0.5311 / 0.6562 / 0.1242, and the
0.1242 pulls its task mean down by roughly a tenth. Adding repeats (rather than dropping the run) is the
way to settle it; that was not done.

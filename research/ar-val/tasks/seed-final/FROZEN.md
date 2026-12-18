# seed-final: the auto-research dev set (frozen 2026-11-26)

The seed tasks every auto-research run gets (`build_env.py --tasks tasks/seed-final`, the evaluation service's dev
split). Frozen: no task, text or grade changes after this point; a new round makes a new directory.

Composition (manifest.json; 40 tasks, 22 core):
- core, real work: 15 maintainer sessions (cattrs, Python-Markdown a/b, tomlkit a/b/-ci/-long, sqlglot a/b/-ci/-long,
  pint-a, click-a, and two long backlogs of 50 real issues each: maint-pint-backlog, maint-tomlkit-backlog), 4
  program rebuilds (oak, md4c, svlint, actionlint; host only), 1 repository session (boltons), 2 analyst sessions.
- non-core: 12 state-tracking probes (synthetic, for diagnosis), 2 screenshot sessions (near the ceiling for every
  start strategy), networkx, 3 more program rebuilds.

What this round changed from seed-v4 (11-26):
- removed maint-dateutil and maint-semver (both start strategies at 1.0);
- added maint-pint-a (rebuilt), maint-pint-backlog, maint-tomlkit-backlog, maint-click-a; replaced maint-sqlglot-b and
  its -ci/-long variants with a rebuild. All are built with every code commit delivered as a ticket
  (gen2/build_chain.py --keep-ungraded): the older builds dropped commits without a test of their own, so a perfect
  agent could not reach some graded tests (gen2/delivered_oracle.py found it in pint-a and sqlglot-b);
- ticket texts taken from pull-request bodies were rewritten as user reports where they named the fix or left a
  tested requirement out (markdown-a T01, markdown-b T01, cattrs T03/T04/T06 and the new sessions');
- markdown-a graded with Python-Markdown's extension entry points registered (20 graded tests instead of 9);
- hidden tests that import, at module level, a name the starting code lacks are guarded (gen2/lazy_imports.py);
- state tracking and screenshot sessions moved out of the core set.

Checks every maintainer session passed: the real final code scores 1.0 on every graded ticket; the starting code 0
(regression ticket 1.0); the starting code with only the delivered tickets' commits applied scores 1.0.

Baselines (lab setup, one run per cell): /usr1/data/weiweis/ar-val-runs-archive/baselines-seed-final (clm,
compaction, folding on all 40 tasks).

Integrity: `SHA256SUMS` holds every file's checksum at the freeze (all but this note) (`sha256sum -c --quiet SHA256SUMS` from this
directory shows any change). The directory is not made read-only: cells copy task files into their work
directories, and read-only modes would follow them.

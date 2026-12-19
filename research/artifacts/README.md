# Artifacts for a standalone run (answers issue #60)

Everything here is data or provenance the code under `research/` reads, or that a new host needs to reproduce the
setup. Login files and tokens are not included anywhere. Large items (task folders with big files, container images) are
assets of the GitHub release `research-handover-artifacts` (see the release notes for checksums).

## Contents

| Path | What | Used by |
|---|---|---|
| `baselines-seed-final/<arm>/<task>/result.json` | dev-set baselines (clm, compaction, folding; 40 tasks, one run each) | `exp show`, lab reference |
| `baselines-seed-final/panel/<arm>/<task>/r<k>/result.json` | the start strategies' repeated panel runs (compaction r1-r5, folding r1-r3, clm r1-r3) | `exp board` (mount this folder at `/opt/ar/baselines`, as `run_research.py --baselines` does) |
| `audit4/{sa,sd,sf}.jsonl` | v4's main-axis cell rows (Codex + gpt-6-luna baselines) | `test-v1/results.py` (`B/audit4/`) |
| `pb-grades/pb-grading-v4/<arm>/<task>/*.eval.json` | v4's ProgramBench grades | `results.py` (`B/pb-grading-v4/`) |
| `pb-grades/test-v1-pb-grading/<queue>/<arm>/<task>/*.eval.json` | test-v1 ProgramBench grades | `results.py` (`test-v1/pb-grading/`) |
| `ar-val-scripts/gen/` | the task-generation kit `build_env.py` copies into the lab (`ar-val/gen`) | `build_env.py` |
| `ar-val-scripts/{sweep.py,run-stream*.sh,regrade_p4.py,p1grade.py,...}` | the older remote dev-run path and its graders | optional |
| `test-set-tasks/pb/` | the ten ProgramBench tasks as run (`datasets-v4/pb`) | `testq.py` (`B/datasets-v4/pb`) |
| `test-set-tasks/edgebench-tasks/` | SForge task definitions (`edgebench-work/tasks`) | `edgebench_login.py` |
| `provenance/` | versions, patches, pinned images, checksums (below) | reproduction |

The ProgramBench grades are slimmed: test names are dropped and each test's status is kept in order, which is all
`results.py` and `pbgrade.py`'s summary read (passed / all tests).

Paths on the original host: `B = /usr0/home/weiweis/marl-root/relay-evals-2026-11`, the lab in
`/usr0/home/weiweis/marl-root/ar-val`, the dev baselines in `/usr1/data/weiweis/ar-val-runs-archive/baselines-seed-final`.
`testq.py`, `results.py`, `build_env.py` and `research.sh` hard-code these; on a new host either recreate them (symlinks)
or edit the constants at the top of each file.

## Versions and provenance

**Harbor.** Both installs are Harbor **0.22.0** (PyPI). `harbor-std` is stock. `harbor-lhtb` is 0.22.0 with LHTB's
continue-until-timeout patch to `harbor/trial/single_step.py` (the one described in LHTB's
`harbor/skills/apply-lhtb-patches/PATCH.md`); the exact diff is `provenance/harbor-lhtb.patch`.

**Harbor egress-control sidecar.** Not a separately pinned image: Harbor 0.22.0 builds it from the source it ships
(`harbor/environments/docker/harbor-docker-egress-control-sidecar/`) the first time a task needs it; on sf it is
`harbor-prebuilt:harbor-docker-egress-control-sidecar--9af3dc172792cee8` (the suffix is Harbor's hash of that source). It is
used by Harbor tasks with the network off (ProgramBench). EdgeBench does not run under Harbor and does not use it (SForge
starts its own work and judge containers).

**Terminal-Bench (5 tasks).** From Terminal-Bench 4.0's task folders, adapted by `provenance/datasets_v4.py` (stated
time = the agent's real 7200 s). Each task pins its environment and verifier images by digest in `task.toml`
(`provenance/tb-pinned-images.txt`). Full task folders: release asset `datasets-v4-tb-science.tar.gz`.

**Science (6 tasks).** TB-Science, adapted the same way. These pin no image: Harbor builds each from the task's
`environment/Dockerfile`, so the full folders (release asset) are needed.

**ProgramBench (10 tasks).** The official baseline's prompt from mini-swe-agent at `04d809c` (`programbench.yaml`), 6 h,
20 CPUs, 60 GB, no network. Task folders in `test-set-tasks/pb/`. Grading: `programbench eval` in `marl-grader:0.1`.

**LHTB.** `github.com/zli12321/LHTB` at `7ca0cacea9bf6a0694eaad7306bed794eaaaabce`, no local changes (tasks from
`tasks/`, nine listed in `test-v1/v4-tasks.json`).

**ContextBench.** `github.com/RulinShao/ContextBench` at `fb533c18c78a82d3f1b2047a9c1700735cf829ae`, no local changes.

**CL-Bench.** `github.com/pgasawa/continual-learning-bench` at `5f8c50eb1e84b2eda2ef4faff757dfc812a0ea26`, no local
changes. The source inside `relay-cl:2` (`/src/CL`, plus its `.venv`) is identical to that commit, file by file.

**EdgeBench / SForge.** SForge **1.1.0** inside `marl-sforge:0.1`; task definitions in `test-set-tasks/edgebench-tasks/`.
`provenance/edgebench-local-images.txt` lists the work and judge image IDs built on sf for the nine test tasks. Whether
the public `seededge` images are byte-identical to these was not checked; compare the IDs or digests before relying on
them.

**Relay snapshot and `EVALS.sha256`.** The root `EVALS.sha256` was written on 2026-11-10 for the snapshot of that day.
The eight runners it no longer matches (`chatgpt_bridge.py`, `cl_bench.py`, `cl_bench_system.py`, `context_bench.py`,
`context_bench_agent.py`, `edgebench_login.py`, `harbor_codex_loop.py`, `terminal_bench.py`) were edited in place
afterwards without regenerating it; each edit is dated in `COMMIT.note*`. The files committed at `096f7c7` are the
final state: the research picks' test cells and every lab cell ran them; the edits made after test-v1's baselines
started (11-24 to 11-26) only added the Claude Code/OpenCode fixes and the custom-strategy arm, as dated in
`COMMIT.note3`. `provenance/EVALS-final.sha256` has the final checksums.

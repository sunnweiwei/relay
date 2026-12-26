"""The folding plug-in's FoldGRPO process rewards (mid_plugins: _fold_info / _fold_tags / _fold_rewards), on real
trees: scripted folding trajectories through Relay (folding_overflow=end) and MILES' own session-tree code, as in
offline_test.py.

  MILES_ROOT=/path/to/miles python rl/tests/test_fold_process.py
"""

from __future__ import annotations

import os
import sys

import offline_test as ot  # noqa: E402  (sets up the paths and MILES' modules)
from scenarios import work  # noqa: E402

import mid_core as core  # noqa: E402
from mid_plugins import FOLD_PENALTY, _fold_info, plugin_for  # noqa: E402

FOLDING = plugin_for("folding")
BRANCH = ('echo "[branch] 2 :: look up Djedefre"', "branch")
RETURN = ('echo "[return] Djedefre succeeded Khufu"', "return")
NESTED = ('echo "[branch] 3 :: deeper"', "branch")
SUBMIT = ("cat <<'EOF'\nCOMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nDjedefre\nEOF", None)
FAILS: list[str] = []


def expect(ok: bool, what: str) -> None:
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        FAILS.append(what)


def trajectory(script: list, tag: str, limit: int, edit=None):
    """Run a script through Relay folding (end mode, no fallback within reach) and MILES' tree; its info and pieces."""
    os.environ["MID_FOLD_LIMIT"] = str(limit)
    t = ot.run("folding", script, FOLDING, tag, {"folding_overflow": "end", "compact_threshold": 1_000_000})
    if t.error:
        FAILS.append(f"{tag}: {t.error}")
    if edit:
        edit(t.harness_calls)
    meta = t.server.metadata({"harness_responses": t.harness_calls, "exit_status": "Submitted", "reward": 1.0})
    views = core.call_views(meta)
    pieces = core.postprocess(t.server.leaf_samples(), meta, tokenizer="offline", plugin=FOLDING)
    hs = [c.node.seq for c in t.calls if c.kind == "harness"]
    return t, _fold_info(views), pieces, hs


def threads(info, hs) -> str:
    return "".join("m" if info["thread"][n] == "main" else "b" for n in hs)


def main() -> int:
    script = work(3) + [BRANCH] + work(2) + [RETURN] + work(2) + [SUBMIT]
    print("=== a branch that returns, main within half the limit")
    t, info, pieces, hs = trajectory(script, "fa", 1_000_000)
    expect(threads(info, hs) == "mmmmbbbmmm", f"threads {threads(info, hs)} = mmmmbbbmmm (branch call main, its steps "
                                               "and the return in the branch, the fold back on main)")
    expect(info["branches"] == 1 and not info["no_branch"] and not info["too_long"], "one branch, not too long")
    expect(not info["p"], f"no process penalty ({info['p']})")
    b = info["branch_list"]
    expect(len(b) == 1 and b[0]["task"] == "2 :: look up Djedefre" and b[0]["message"] == "Djedefre succeeded Khufu"
           and b[0]["calls"] == hs[4:7], f"the branch: its task, its returned message, its calls ({b})")
    tags = {n: s.metadata.get("mid_tag") for s in pieces for n in s.metadata["mid_calls"]}
    expect([tags[n] for n in hs[4:7]] == ["fold:b0", "fold:b0", "fold:b0:end"] and
           all(tags[n] is None for n in hs[:4] + hs[7:]), f"tags: the branch's calls, its last one apart ({tags})")
    trained = sorted(n for s in pieces for n in s.metadata["mid_calls"])
    expect(trained == sorted(hs), "every harness call trained once")

    print("=== the same, main past half the limit")
    t, info, pieces, hs = trajectory(script, "fb", 20)   # (the emulator counts a message as one token: main grows by 13)
    want = {n for n, th in zip(hs, threads(info, hs)) if th == "m"} - {hs[3], hs[-1]}   # not the branch call, not submit
    expect(info["too_long"] and set(info["p"]) == want, f"p = -1 on the main turns but the branch call and the submit "
                                                        f"({sorted(info['p'])} vs {sorted(want)})")
    tagged = [s for s in pieces if s.metadata.get("mid_tag") == FOLD_PENALTY]
    expect(all(set(s.metadata["mid_calls"]) <= want for s in tagged) and
           {n for s in tagged for n in s.metadata["mid_calls"]} == want, "penalised calls are pieces of their own")
    expect(all(s.metadata["mid_fold"]["p"] == -1.0 for s in tagged) and
           all(s.metadata["mid_fold"]["p"] == 0.0 for s in pieces if s not in tagged), "mid_fold.p on every piece")

    print("=== no branch at all")
    t, info, pieces, hs = trajectory(work(4) + [SUBMIT], "fc", 1_000_000)
    expect(info["no_branch"] and set(info["p"]) == set(hs), "no branch: p = -1 on every (main) turn, the submit too")

    print("=== errors inside a branch: a branch in the branch, a turn with no command")
    def no_command(calls):
        calls[5]["commands"] = []          # the harness's record of a format error
    t, info, pieces, hs = trajectory(work(2) + [BRANCH] + work(1) + [NESTED] + work(1) + [RETURN] + work(1) + [SUBMIT],
                                     "fd", 1_000_000, edit=no_command)
    expect(threads(info, hs) == "mmmbbbbmm", f"threads {threads(info, hs)} = mmmbbbbmm")
    expect(set(info["p"]) == {hs[4], hs[5]}, f"p = -1 on the nested branch call and the no-command turn ({sorted(info['p'])})")

    print("=== FoldGRPO's advantage (three runs of one prompt: solved with a good branch / failed / solved, no branch)")
    _, _, solved, _ = trajectory(script, "fe", 20)            # solved, main too long: penalised pieces
    _, _, failed, _ = trajectory(script, "ff", 20)            # failed: the same pieces, no process reward
    _, _, lone, _ = trajectory(work(4) + [SUBMIT], "fg", 1_000_000)   # solved without a branch
    for run, (pieces, reward) in enumerate(((solved, 1.0), (failed, 0.0), (lone, 1.0))):
        for s in pieces:
            s.group_index, s.rollout_id, s.reward = 0, run, reward
    samples = [*solved, *failed, *lone]
    for s in [*solved, *failed]:
        s.metadata["mid_fold"]["scope"] = [1]          # the judge: the branch stayed in scope (<good>)

    class Args:
        advantage_estimator, grpo_std_normalization = "grpo", True
    raw, out = FOLDING.rewards(Args(), samples)
    mean, std = 2 / 3, (((1 / 3) ** 2 * 2 + (2 / 3) ** 2) / 2) ** 0.5
    def a(own):
        return (own - mean) / (std + 1e-6)
    a_solved, a_branch, a_failed = a(1.0), a(1.2), a(0.0)    # flat: the good branch's sequence scores 1.2
    gmax, gmin = max(a_branch, 1.0), min(a_failed, -1.0)
    def close(x, y):
        return abs(x - y) < 1e-6
    got = list(zip(samples, out))
    def want(s):
        tag = s.metadata.get("mid_tag")
        if tag == FOLD_PENALTY:
            return gmin
        if tag == "fold:b0":
            return 0.8 * a_branch + 0.2 * gmax                 # p = +0.2
        if tag == "fold:b0:end":
            return a_branch                                    # the branch's last turn: flat 1.2, p = 0
        return a_solved
    expect(all(close(o, want(s)) for s, o in got if s in solved),
           "solved run: penalised pieces -> group minimum; branch pieces 0.8 A(1.2) + 0.2 gmax; its last A(1.2); "
           "the rest A(1)")
    expect(all(close(o, a_failed) for s, o in got if s in failed), "failed run: no process reward, the run's advantage")
    expect(all(close(o, gmin) for s, o in got if s in lone),
           "solved without a branch: flat reward 0 and p = -1 everywhere -> the group minimum")
    expect(raw == [1.0] * len(solved) + [0.0] * len(failed) + [1.0] * len(lone), "raw rewards unchanged")

    print(f"\n{'FOLD PROCESS PASS' if not FAILS else f'{len(FAILS)} FAILURE(S)'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())

# Relay × MILES: reinforcement learning through Relay's context strategies

This directory connects Relay to the MILES RL framework, so that a model can be trained while one of Relay's
context-management strategies manages its context. One generic layer serves every strategy; a strategy gets a
plug-in only where its training needs something inference does not provide. MILES is not changed. Relay's
additions are all opt-in or observational (see [Relay changes](#relay-changes-in-this-branch)).

## Architecture

```
inference, per model call
  harness (mini-swe-agent, in a sandbox)
     │  its own history
     ▼
  Relay (the strategy rewrites the context; may ask the model questions of its own)
     │
     ▼
  notes keeper (clm, acm only)  ── puts back the per-request notices Relay dropped
     │
     ▼
  MILES session server  ── one tree node per call, attached where its messages continue an earlier call
     │
     ▼
  model (SGLang) ── reply with a response id, back the same way to the harness

training, per trajectory
  MILES tree ── one sample per leaf
     ▼
  mid_core.postprocess        who made each call (response ids); Relay's own requests masked by default;
                              every call trained once; plug-in rules (clm edit pieces, autocompact summaries)
     ▼
  mid_core.post_process_rewards   one trajectory reward on every piece, GRPO over valid rollouts;
                                  plug-in shaping (clm efficiency term)
```

**Where Relay runs.** Outside the sandbox: one Relay per training job. `adapter/agent.py` (MILES' agent function)
starts the harness for one rollout and points it at `<relay>/sessions/<sid>/v1` with the API key `rollout-<sid>`,
so Relay keeps every trajectory apart and forwards the path unchanged; MILES records every call under its session.
The harness runs in a namespace sandbox (`adapter/sandbox_ns.sh`) that may write only its rollout folder and Relay's
`clm_dir`. CLM's context file therefore has to live on storage both Relay and the sandbox see.

## From a trajectory to training samples

1. **MILES' tree.** The session server attaches each call under the deepest earlier call whose whole path (its
   request and its reply) is a prefix of the new request, under MILES' strict message matcher; a call that
   continues none starts a new root. A branch can start after any complete call, never inside one. Each leaf
   becomes a sample; a call shared by several leaves is trained in one of them only.
2. **Notes keeper** (`middle/keeper_tree.py`, `middle/keeper_server.py`). clm (and acm) add a notice at the end of
   each request — clm's context readout — and drop it from the next one, so consecutive calls would never join.
   The keeper remembers every request of a trajectory and the model's reply to it. For a new request it looks for
   the earlier request that, taken as it was (or without its trailing notice), followed by its reply, is the start
   of the new request; it then forwards the new request with that earlier request's notices back in place. It only
   ever adds notices back, never removes a message. A request Relay sends on its own (a should-I-compress probe, a
   summary) becomes a side branch: its reply never appears in a later request, so its prompt cannot leak into the
   main line.
3. **Who made each call.** `adapter/harness/run_mini.py` records the response id of every reply the harness
   receives (the agent metadata `harness_responses`). MILES stores the same id on every tree node. A node whose id
   the harness never received is a request Relay made on its own; it is masked out unless a plug-in trains it. A
   rollout without the record is dropped from training rather than scored 0.
4. **Rewards.** The trajectory reward goes on every piece; advantages are normalized over the valid rollouts of a
   prompt group.

## Strategy plug-ins (`middle/mid_plugins.py`)

| Strategy | Notes keeper | Samples | Rewards |
|---|---|---|---|
| clm | on (the paper keeps readouts in the history) | an edit call is a piece of its own | + the efficiency term on edit pieces (`CLM_W_EFF`) |
| acm | on (`MID_ACM_KEEPER=0` turns it off) | — | — |
| autocompact | — | the summary Relay asks for right after the model's lone `echo "[compact]"` is trained; a threshold compaction's summary is not | — |
| folding | — | the calls of each branch, its last call and every penalised call are pieces of their own | FoldGRPO's process rewards (below) |
| all others | — | — | — |

**CLM edits.** Relay places the model's notes (`[context role=notes] …`) right after the task, so an edit changes
the third message and the next call starts a new root (no earlier readout is carried over). A rollback ("CONTEXT
LIMIT HIT", `clm_overflow=demand`) drops the newest turns and branches off the last call it kept; the readouts
before it stay in place. An edit call is detected by the harness with the paper's free-turn rule (the context file
changed, the commands printed nothing and exited 0).

**Folding's process rewards** (FoldGRPO, as FoldAgent's code trains it: `process_reward='[flat,scope]'`;
`middle/mid_plugins.py`, `adapter/miles_hooks_fold.py`). Only on runs that solved the task: the main thread grew past
half the limit (`MID_FOLD_LIMIT`, Relay's) → p = −1 on its turns except the branch and submit turns; no branch at all →
p = −1 on every turn and the run's reward 0 (flat); a turn in a branch with no command or a branch inside the branch
→ p = −1; FoldAgent's scope judge (its prompt, verbatim, Apache-2.0; our training judge) on each returned branch:
good / fine / otherwise → p = +0.2 / 0 / −0.2 on its turns but the last, and its reward 1 ± 0.2 (flat). A piece's
value is (1 − |p|)·A + max(p, 0)·gmax + max(−p, 0)·gmin, A its normalized advantage, gmax / gmin the group's largest /
smallest (at least +1 / at most −1). Which thread a call is on comes from the tree: the first child path of a call
that opens a branch is the branch, a later one the main thread after the fold. Known gap: a branch rolled back on its
very first step counts as main from there. The outcome reward is the judge's 1 / 0 only
(`miles_hooks_fold.reward_func`), as in FoldAgent.

## Relay changes in this branch

1. `relay/strategies/clm.py`: setting `clm_overflow` — `guard` (default, unchanged behavior), `demand` (the CLM
   paper's harness: roll back the newest turns and ask the model to compact, at most `clm_overflow_retries` times
   (default 6), then one final turn, then end the run), or `off`.
2. `relay/core/engine.py`, `relay/transport/proxy.py`, `relay/core/ir.py`, `relay/cli.py`: a per-key count of
   what the strategy did (requests, requests it managed, edits applied or refused, overflow actions, Relay's own
   summary requests) at `GET /relay/v1/report/<sha256 of the key, first 16 hex digits>`, and an optional
   `request_log`. Observational: what Relay sends to the model does not change. `agent.py` uses it to drop
   rollouts where a request went unmanaged, for any strategy.
3. The papers' RL environments past the context limit, opt-in, defaults unchanged. Relay's fallbacks keep an
   inference run going; in the papers' RL a run that overflows (or, in MEM1, that does not carry its memory
   forward) scores 0, and that is what pushes the model to use the mechanism.
   - `folding_overflow=end` (`relay/strategies/folding.py`): FoldAgent's rollout. A branch past the limit loses its
     newest step and gets FoldAgent's message to finish and return; its next response closes it, as a return or,
     failing one, with that response's text ("The last message was: ..."). The main thread past the limit ends the
     run.
   - `mem1_keep=last` (`relay/strategies/mem1.py`): MEM1's rollout. Every turn keeps only the task, the latest
     response and its results, whether or not the response wrote `<IS>`.

   The limit is the one the fallback used (`compact_threshold`, or 90% of `context_window`). A run that ends is
   refused in OpenAI's words for a context overflow, so the harness stops at once (as `clm_overflow=demand` does at
   its end).

Tests: `tests/test_clm_demand.py`, `tests/test_strategy_overflow.py`.

## MILES

Unchanged; tested with MILES `5cacd73`. The connection layer uses MILES' extension points:

```
--custom-agent-function-path        agent.run
--session-message-matcher           mid_core.strict
--session-sample-postprocessor-path mid_core.postprocess
--custom-reward-post-process-path   mid_core.post_process_rewards
--custom-rm-path                    miles_hooks_clm.reward_func
--rollout-sample-filter-path        miles_hooks_clm.drop_unmanaged_rollouts
--dynamic-sampling-filter-path      miles_hooks_clm.dynamic_sampling_filter
--session-sample-picker-path        miles_hooks_clm.keep_all
```

Environment: `RELAY_STRATEGY` (the plug-ins), `MID_TOKENIZER` (the trained model's tokenizer, to cut samples),
`MID_DUMP` (optional: one JSON line per trajectory with its tree and training sequences). For clm and acm, run
`middle/keeper_server.py` between Relay and the session server (`KEEPER_PORT`, `KEEPER_UPSTREAM`,
`KEEPER_TRACE`) and point Relay's upstream at it.

## What has been verified

- Offline, every strategy, against MILES' own tree, matcher and postprocessor code (`tests/offline_test.py`):
  no Relay prompt reaches the main line, breaks happen only where Relay rewrites the history, notices are put back
  only with the keeper plug-in, every harness call is trained once, only clm's edit pieces get the efficiency term.
  The same checks hold with the keeper forced on for every strategy, and with the settings of Relay change 3
  (`folding_end`, `mem1_last`): a rolled-back branch step leaves a side branch, a branch closed
  without a return and every MEM1 turn start a new path, and the run ends at the limit.
- On a Slurm cluster (2026-12-25), one small training step per strategy (2 prompts × 8 rollouts, from a CLM-trained
  4B checkpoint): clm, selfcompact, autocompact, acm, compaction, ace, prolong and folding completed the step with
  every check passing (response ids matched on every call; Relay's own requests separated and not trained; every
  put-back notice came from a harness call; breaks matched Relay's own count of context rewrites). mem1 passed the
  layer's checks, then MILES stopped before the update: with few samples, all at the maximum sequence length, it
  could not split them evenly over two data-parallel groups.
- On the same cluster (2026-12-26), the papers' RL environments, one small training step each from the base 4B model
  (no checkpoint), outcome reward only (the judge's 1 / 0):
  - folding with `folding_overflow=end` and FoldGRPO (process rewards, scope judge, flat): Relay made no request of
    its own and never compacted; runs ended at the limit (16K: 4.5 turns on average; 32K: 6.3 turns, reward 0.59);
    every shaped reward was on a process-reward piece of a solved run. No run opened a branch, so every solved run
    was penalised as branchless.
  - folding with Relay's fallback still on (a run that used the default setting by mistake): the base model did
    open branches (up to three in a run), and the plug-in tagged and rewarded them per branch.
  - mem1 with `mem1_keep=last`: every call started a new path (1759 roots in 1791 calls), Relay kept the task, the
    latest response and its results (median 3 messages), the context stayed under 19K tokens; the step completed.

Not yet exercised in a real run: a branch that overflows under `folding_overflow=end` (rollback, notice, forced
close; the base model never branched in that mode), paths that need the model to use a strategy's own mechanism
(autocompact's `[compact]`, acm's signals, mem1's `<IS>`, ace's reflector and curator) and clm's efficiency term (no
group had two solved trajectories). jev and headroom need external services; rlm needs the RLM package.

## Next steps

- mem1: the paper uses PPO; every call here is a sample of its own (the paper: one sequence with a 2D attention
  mask), so the cost of a full step grows with the number of calls.
- AutoCompact's paper starts RL from an SFT checkpoint (without it, the model may never call `compact()`), so its
  RL environment is left for later.

## Layout

```
rl/adapter/   agent.py (MILES agent function), launchers.py, harness/run_mini.py (mini-swe-agent, response record,
              free-turn rule), sandbox_ns.sh, miles_hooks*.py and judge_llm.py (reward, LLM judge, filters;
              miles_hooks_fold.py: folding's outcome reward + scope judge),
              miles_args_check.py, models/
rl/middle/    keeper_tree.py, keeper_server.py, mid_core.py, mid_plugins.py,
              mid_smoke_report.py (checks one run's MID_DUMP), mid_imports_check.py
rl/tests/     offline_test.py, miles_emu.py, scenarios.py, interceptor.py, test_keeper_server.py, test_slot_a.py,
              test_fold_process.py, test_fold_scope.py
```

## Running the tests

From the repository root, in an environment with Relay's dependencies:

```
MILES_ROOT=/path/to/miles python rl/tests/offline_test.py               # every strategy
MILES_ROOT=/path/to/miles python rl/tests/offline_test.py --keeper-all  # the keeper on for every strategy
python rl/tests/test_keeper_server.py                                    # the keeper as an HTTP proxy
python rl/tests/test_slot_a.py                                           # the harness's response record
MILES_ROOT=/path/to/miles python rl/tests/test_fold_process.py           # folding's process rewards, on real trees
python rl/tests/test_fold_scope.py                                       # folding's scope judge (a fake judge)
python -m pytest tests/test_clm_demand.py                                # Relay's clm_overflow=demand
python -m pytest tests/test_strategy_overflow.py                         # Relay change 3
```

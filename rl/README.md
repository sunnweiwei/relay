# Relay × MILES: reinforcement learning through Relay's context strategies

This directory connects Relay to the MILES RL framework, so that a model can be trained while one of Relay's
context-management strategies manages its context. One generic layer serves every strategy; a strategy gets a
plug-in only where its training needs something inference does not provide. MILES is not changed. Relay gets two
additions, both opt-in or observational (see [Relay changes](#relay-changes-in-this-branch)).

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
| all others | — | — | — |

**CLM edits.** Relay places the model's notes (`[context role=notes] …`) right after the task, so an edit changes
the third message and the next call starts a new root (no earlier readout is carried over). A rollback ("CONTEXT
LIMIT HIT", `clm_overflow=demand`) drops the newest turns and branches off the last call it kept; the readouts
before it stay in place. An edit call is detected by the harness with the paper's free-turn rule (the context file
changed, the commands printed nothing and exited 0).

## Relay changes in this branch

1. `relay/strategies/clm.py`: setting `clm_overflow` — `guard` (default, unchanged behavior), `demand` (the CLM
   paper's harness: roll back the newest turns and ask the model to compact, at most `clm_overflow_retries` times
   (default 6), then one final turn, then end the run), or `off`.
2. `relay/core/engine.py`, `relay/transport/proxy.py`, `relay/core/ir.py`, `relay/cli.py`: a per-key count of
   what the strategy did (requests, requests it managed, edits applied or refused, overflow actions, Relay's own
   summary requests) at `GET /relay/v1/report/<sha256 of the key, first 16 hex digits>`, and an optional
   `request_log`. Observational: what Relay sends to the model does not change. `agent.py` uses it to drop
   rollouts where a request went unmanaged, for any strategy.

Tests: `tests/test_clm_demand.py`.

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
  The same checks hold with the keeper forced on for every strategy.
- On a Slurm cluster (2026-12-25), one small training step per strategy (2 prompts × 8 rollouts, from a CLM-trained
  4B checkpoint): clm, selfcompact, autocompact, acm, compaction, ace, prolong and folding completed the step with
  every check passing (response ids matched on every call; Relay's own requests separated and not trained; every
  put-back notice came from a harness call; breaks matched Relay's own count of context rewrites). mem1 passed the
  layer's checks, then MILES stopped before the update: with few samples, all at the maximum sequence length, it
  could not split them evenly over two data-parallel groups.

Not yet exercised in a real run: paths that need the model to use a strategy's own mechanism (autocompact's
`[compact]`, folding's `[branch]`/`[return]`, acm's signals, mem1's `<IS>`, ace's reflector and curator) and clm's
efficiency term (no group had two solved trajectories); the checkpoint used never emitted them. jev and headroom
need external services; rlm needs the RLM package.

## Next steps: each paper's RL environment

Relay's fallbacks keep an inference run going past the context limit. In the papers' RL, a run that overflows
(or, in MEM1, that does not carry its memory forward) scores 0, and that is what pushes the model to use the
mechanism. The next steps add opt-in strategy settings like `clm_overflow`, with defaults unchanged. The connection
layer stays as it is:

- autocompact, folding: turn off the fixed-threshold fallback, so the run ends at the limit.
- folding: FoldAgent's branch overflow. Roll back the branch's last turn, tell it to finish, and force a return.
- mem1: keep only the task, the previous response and its result on every turn, whether or not it wrote `<IS>`.
- folding: FoldGRPO's process rewards, as a plug-in next to clm's efficiency term.

AutoCompact's paper starts RL from an SFT checkpoint. Without it, the model may never call `compact()`.

## Layout

```
rl/adapter/   agent.py (MILES agent function), launchers.py, harness/run_mini.py (mini-swe-agent, response record,
              free-turn rule), sandbox_ns.sh, miles_hooks*.py and judge_llm.py (reward, LLM judge, filters),
              miles_args_check.py, models/
rl/middle/    keeper_tree.py, keeper_server.py, mid_core.py, mid_plugins.py,
              mid_smoke_report.py (checks one run's MID_DUMP), mid_imports_check.py
rl/tests/     offline_test.py, miles_emu.py, scenarios.py, interceptor.py, test_keeper_server.py, test_slot_a.py
```

## Running the tests

From the repository root, in an environment with Relay's dependencies:

```
MILES_ROOT=/path/to/miles python rl/tests/offline_test.py               # every strategy
MILES_ROOT=/path/to/miles python rl/tests/offline_test.py --keeper-all  # the keeper on for every strategy
python rl/tests/test_keeper_server.py                                    # the keeper as an HTTP proxy
python rl/tests/test_slot_a.py                                           # the harness's response record
python -m pytest tests/test_clm_demand.py                                # Relay's clm_overflow=demand
```

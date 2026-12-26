"""Run mini-swe-agent (2.4.6, tool-calling mode) on one deep-research question.

The model is reached through an OpenAI-compatible Chat Completions endpoint, normally Relay (which
applies the context-management strategy) in front of the RL framework's per-rollout URL. The API key
doubles as the rollout's identity for Relay (Relay tells conversations apart by key + content, so
rollouts of the same prompt must carry different keys).

  python run_mini.py --question "..." --base-url http://127.0.0.1:8787/v1 --api-key rollout-0 \
      --model qwen3.5-2b --sampling '{"temperature":0.7,"top_p":0.95,"max_tokens":4096}' \
      --search-url http://127.0.0.1:18950 --out result.json

Writes result.json: exit_status, submission, number of model calls, wall time, and the trajectory.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MSWEA_GLOBAL_CONFIG_DIR", tempfile.mkdtemp(prefix="mswea_cfg_"))  # never the user's config
os.environ.pop("OPENAI_BASE_URL", None)

import yaml  # noqa: E402
import minisweagent  # noqa: E402
from minisweagent.agents.default import DefaultAgent  # noqa: E402
from minisweagent.environments.local import LocalEnvironment  # noqa: E402
from minisweagent.models.litellm_model import LitellmModel  # noqa: E402


# Every model response the harness received, in order: its id and its commands. The connection layer tells the
# harness's calls from Relay's own requests by these ids (middle/core.py; MILES' tree node response_id). Recorded
# where litellm returns the response, so a call whose reply mini-swe-agent then rejects (a format error) is in too.
RESPONSES: list[dict] = []


def _commands_of(response) -> list[str]:
    out = []
    try:
        for tc in response.choices[0].message.tool_calls or []:
            try:
                out.append(str(json.loads(tc.function.arguments).get("command", "")))
            except Exception:  # noqa: BLE001
                out.append(str(tc.function.arguments))
    except Exception:  # noqa: BLE001
        pass
    return out


def record_responses() -> None:
    """Wrap litellm.completion (looked up at call time by mini-swe-agent's LitellmModel) to record each response."""
    import litellm
    import minisweagent.models.litellm_model as lm
    original = litellm.completion

    def completion(*args, **kwargs):
        response = original(*args, **kwargs)
        RESPONSES.append({"response_id": getattr(response, "id", None), "commands": _commands_of(response)})
        return response

    litellm.completion = completion
    if getattr(lm, "completion", None) is original:   # in case the module imported the name itself
        lm.completion = completion


SEARCH_CMDS = ("web_search", "get_document")
SUBMIT = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
# The CLM authors' harness (clm/clm_harness/clm_agent/harness.py, _finalize_nudge), verbatim, in the last
# FINALIZE_TURNS turns (their bcp.yaml: finalize_nudge_turns 3).
FINALIZE_TURNS = 3
FINALIZE_TAIL = ("Stop exploring now: make sure you have produced your final submission exactly as the task requires "
                 "(e.g. written the required output/answer/program to the location and format it specifies), then "
                 "issue the submit command.")
# How to submit, as the task (mini_deepresearch.yaml) says it; also in the format-error message (config()).
SUBMIT_HINT = ("To submit your final answer, issue exactly this command, your answer on the line right after "
               "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT (nothing after that line counts as no answer):\n"
               "cat <<'EOF'\nCOMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n<your final answer>\nEOF\n"
               "Do not combine it with any other command.")
# The authors' too_long_hint (clm_agent/prompts.yaml, observation), on one line: the observation is JSON here.
TOO_LONG_HINT = ("The output of your last command was too long. Try a command that produces less output "
                 "(head/tail/sed for fewer lines, a more selective grep/find, or redirect to a file and search it).")


def command_hash(cmd: str) -> str:
    """The id of a command for the efficiency channel (miles_hooks_clm.is_edit_sample hashes the command it parses
    from the model's response the same way): the full command, not a prefix (2000-character prefixes made long edits
    unrecognisable, 2026-12-08)."""
    import hashlib
    return hashlib.sha1(cmd.strip().encode("utf-8")).hexdigest()


def call_caps(turn_limit: int, retries: int) -> tuple[int, int]:
    """The authors' bounds on ALL model calls (editing turns are free, so they need one): the loop cap
    2*T + 8 + min(retries, T) (harness.py, max_total_iters: one extra call per allowed overflow retry) and the
    lm_call_cap 2*T + 24 that the finalize notice also counts down (harness.py, lm_call_cap / _finalize_nudge)."""
    return 2 * turn_limit + 8 + min(retries, turn_limit), 2 * turn_limit + 24


class TurnCountingAgent(DefaultAgent):
    """mini-swe-agent with the CLM paper's turn limit for RL, as the CLM authors' harness counts it: up to `turn_limit`
    model turns, NOT counting editing turns. A turn is an editing turn (free) exactly when the authors' harness frees
    it (harness.py, ctx_turn_is_free): the context mirror changed (Relay's clm mirrors the conversation to a file
    under AGENT_SHARED_CTX that the model edits with bash), the commands printed nothing and every one exited 0. In
    the last FINALIZE_TURNS turns a "[SYSTEM NOTICE] Only N turns remain ..." user message precedes each model call
    (the authors' finalize nudge). Records, per model call, whether it was an editing turn and its commands (hashed in
    full for the efficiency channel), plus executed tool calls and format errors (the reward penalties use them).
    step_limit is the authors' cap on all calls (call_caps)."""

    def __init__(self, *args, turn_limit: int, ctx_dir: str, lm_call_cap: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self.turn_limit, self.ctx_dir, self.lm_call_cap = turn_limit, ctx_dir.rstrip("/"), lm_call_cap
        self.counted_turns, self.tool_calls, self.format_errors, self.finalize_notices = 0, 0, 0, 0
        self.calls: list[dict] = []

    def finalize_notice(self) -> str | None:
        """The authors' _finalize_nudge: turns left = turn limit - counted turns, or the calls left under
        lm_call_cap when fewer; a notice when at most FINALIZE_TURNS are left."""
        if self.turn_limit <= 0:
            return None
        left = self.turn_limit - self.counted_turns
        if self.lm_call_cap:
            left = min(left, max(self.lm_call_cap - self.n_calls, 0))
        if left > FINALIZE_TURNS:
            return None
        head = ("FINAL TURN: this is your LAST action before the session ends." if left <= 1
                else f"Only {left} turns remain before this session ends.")
        return f"[SYSTEM NOTICE] {head} {FINALIZE_TAIL}"

    def query(self) -> dict:
        if 0 < self.turn_limit <= self.counted_turns:
            from minisweagent.exceptions import LimitsExceeded
            raise LimitsExceeded({"role": "exit", "content": "LimitsExceeded",
                                  "extra": {"exit_status": "LimitsExceeded", "submission": ""}})
        if notice := self.finalize_notice():
            self.add_messages(self.model.format_message(role="user", content=notice))
            self.finalize_notices += 1
        return super().query()

    def step(self) -> list[dict]:
        from minisweagent.exceptions import FormatError
        try:
            return super().step()
        except FormatError:
            self.format_errors += 1
            self.counted_turns += 1
            self.calls.append({"call": self.n_calls, "edit": False, "commands": [], "format_error": True})
            raise

    def _snapshot(self, commands: list[str]) -> dict[str, str | None]:
        import hashlib
        import re
        out = {}
        if not self.ctx_dir:
            return out
        for cmd in commands:
            for path in re.findall(re.escape(self.ctx_dir) + r"/[^\s'\"`;|&<>)]+", cmd):
                try:
                    out[path] = hashlib.sha1(Path(path).read_bytes()).hexdigest()
                except OSError:
                    out[path] = None
        return out

    def execute_actions(self, message: dict) -> list[dict]:
        # = DefaultAgent.execute_actions, with the raw outputs kept: the free-turn test needs output and exit code
        actions = message.get("extra", {}).get("actions", [])
        commands = [str(a.get("command", a) if isinstance(a, dict) else a) for a in actions]
        before = self._snapshot(commands)
        outputs = [self.env.execute(action) for action in actions]   # a submission raises out of here, unrecorded
        after = self._snapshot(commands)
        changed = any(after.get(k) != v for k, v in before.items())
        silent = all(not str(o.get("output") or "").strip() for o in outputs)
        exit0 = all(o.get("returncode") == 0 for o in outputs)
        edit = bool(commands) and changed and silent and exit0
        self.tool_calls += len(commands)
        self.counted_turns += 0 if edit else 1
        rid = (message.get("extra", {}).get("response") or {}).get("id")
        self.calls.append({"call": self.n_calls, "response_id": rid, "edit": edit, "commands": [c[:2000] for c in commands],
                           "hashes": [command_hash(c) for c in commands], "changed": changed, "silent": silent,
                           "exit0": exit0})
        return self.add_messages(*self.model.format_observation_messages(message, outputs, self.get_template_vars()))


def config() -> dict:
    base = yaml.safe_load((Path(minisweagent.__file__).parent / "config" / "mini.yaml").read_text())
    over = yaml.safe_load((HERE / "mini_deepresearch.yaml").read_text())
    agent = {**base["agent"], **over["agent"]}
    agent.pop("mode", None)  # interactive-only key
    obs = base["model"]["observation_template"]
    # The authors' truncation (context_env/env.py, truncate_observation; bcp.yaml observation_max_chars 60000; head and
    # tail 5000 each, prompts.yaml): output up to the limit arrives whole; above it, the first and last 5,000
    # characters and their too_long_hint. The package's template keeps its 5,000 / 5,000 split and its elided count;
    # only its threshold (10,000) and its warning change.
    limit = int(over.get("observation_max_chars", 10000))
    for old, new in (("output.output | length < 10000", f"output.output | length <= {limit}"),
                     ('"warning": "Output too long."', f'"warning": {json.dumps(TOO_LONG_HINT)}')):
        assert obs.count(old) == 1, f"mini-swe-agent's observation template changed: {old!r}"
        obs = obs.replace(old, new)
    # The package's format-error message ends with "If you want to end the task, please issue the following command:
    # `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` without any other command." -- a bare echo, which submits NOTHING
    # under our task's rule (the answer goes on the line after the marker). In one run, all 13 empty
    # submissions of 235 had seen this message and used the bare echo; none of the 222 others did. Replaced by our
    # task's own submission instruction (mini_deepresearch.yaml, "Submitting your answer").
    fmt = base["model"]["format_error_template"]
    bare = ("If you want to end the task, please issue the following command: `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`\n"
            "without any other command.")
    assert fmt.count(bare) == 1, "mini-swe-agent's format_error_template changed"
    fmt = fmt.replace(bare, SUBMIT_HINT)
    return {"agent": agent, "observation_template": obs, "format_error_template": fmt,
            "env": base.get("environment", {}).get("env", {})}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--question", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--api-key", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--sampling", default="{}")
    ap.add_argument("--search-url", required=True)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--step-limit", type=int, default=None, help="override the config's step_limit (smoke tests)")
    ap.add_argument("--turn-limit", type=int, default=None,
                    help="the CLM paper's limit: turns, editing turns excluded (all calls capped as the authors' "
                         "harness caps them, call_caps)")
    ap.add_argument("--overflow-retries", type=int, default=int(os.environ.get("CLM_OVERFLOW_RETRIES", "6")),
                    help="Relay's rollbacks before the final turn (clm_overflow_retries): the authors' call cap "
                         "grants one call per retry")
    a = ap.parse_args()

    cfg = config()
    record_responses()
    kwargs = {"api_base": a.base_url, "api_key": a.api_key, **json.loads(a.sampling)}
    model = LitellmModel(model_name=f"openai/{a.model}", model_kwargs=kwargs, cost_tracking="ignore_errors",
                         observation_template=cfg["observation_template"],
                         format_error_template=cfg["format_error_template"])
    # The search commands: adapter/search/bin (cluster layout) or search/bin next to adapter/ (local layout).
    candidates = [HERE.parent / "search" / "bin", HERE.parents[1] / "search" / "bin"]
    bin_dir = str(next((c for c in candidates if (c / "web_search").exists()), candidates[0]))
    if not (Path(bin_dir) / "web_search").exists():
        sys.exit(f"search commands not found in {[str(c) for c in candidates]}")
    # SEARCH_TIMEOUT (the search commands' wait) and MINI_CMD_TIMEOUT (mini-swe-agent's per-command limit) default to
    # 60 s and 120 s as before; a job sets them higher when its search can queue (in one run, 68 of 203 timed out)
    env = LocalEnvironment(cwd=a.workdir or tempfile.mkdtemp(prefix="mswea_work_"),
                           timeout=int(os.environ.get("MINI_CMD_TIMEOUT", "120")),
                           env={**cfg["env"], "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
                                "SEARCH_URL": a.search_url, "SEARCH_TIMEOUT": os.environ.get("SEARCH_TIMEOUT", "60")})
    if a.step_limit is not None:
        cfg["agent"]["step_limit"] = a.step_limit
    if a.turn_limit is not None:
        loop_cap, lm_cap = call_caps(a.turn_limit, a.overflow_retries)
        cfg["agent"]["step_limit"] = min(loop_cap, lm_cap)   # all calls; the turn limit counts non-editing turns
        agent = TurnCountingAgent(model, env, turn_limit=a.turn_limit, ctx_dir=os.environ.get("AGENT_SHARED_CTX", ""),
                                  lm_call_cap=lm_cap, **cfg["agent"])
    else:
        agent = DefaultAgent(model, env, **cfg["agent"])
    t0 = time.time()
    try:
        info = agent.run(a.question) or {}
    except Exception as e:  # noqa: BLE001  (report, do not hide)
        info = {"exit_status": f"error: {type(e).__name__}: {e}", "submission": ""}
    result = {"exit_status": info.get("exit_status"), "submission": info.get("submission", ""),
              "n_calls": getattr(agent, "n_calls", None), "seconds": round(time.time() - t0, 1),
              "messages": agent.messages}
    edits = {c.get("response_id") for c in getattr(agent, "calls", []) if c.get("edit")}
    n_calls = getattr(agent, "n_calls", None) or 0
    # None when nothing was recorded although calls were made: the rollout then has no provenance and is dropped
    result["harness_responses"] = ([{**r, "edit": r["response_id"] in edits} for r in RESPONSES]
                               if RESPONSES or not n_calls else None)
    if isinstance(agent, TurnCountingAgent):
        result["stats"] = {"counted_turns": agent.counted_turns, "tool_calls": agent.tool_calls,
                           "format_errors": agent.format_errors, "turn_limit": agent.turn_limit,
                           "edit_calls": [c["call"] for c in agent.calls if c["edit"]],
                           "edit_commands": [cmd for c in agent.calls if c["edit"] for cmd in c["commands"]],
                           "edit_hashes": [h for c in agent.calls if c["edit"] for h in c["hashes"]],
                           "finalize_notices": agent.finalize_notices, "step_limit": agent.config.step_limit,
                           "calls": agent.calls}
    Path(a.out).write_text(json.dumps(result, indent=1, ensure_ascii=False, default=str))
    print(json.dumps({k: v for k, v in result.items() if k != "messages"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

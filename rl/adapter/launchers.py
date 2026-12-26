"""Harness launchers: the only per-harness code in the interface layer.

A launcher knows three things about one harness, and nothing about RL, Relay or the strategy:
  - which wire protocol it speaks (`protocol`): decides whether a protocol bridge must sit
    between Relay and MILES (MILES's session server takes Chat Completions and Anthropic Messages);
  - how to start it headless on one task, given a model base URL, an API key and a model name
    (`command`): the agent function points the base URL at Relay and makes the key the rollout's
    identity, so a launcher never sees MILES;
  - how to read what it ended with (`result`): exit status, final answer, number of model calls.

Adding a harness = one subclass here, registered in LAUNCHERS. The shape follows the harness
bindings of MILES's Harbor example (examples/experimental/harbor/harbor_agent_function.py), so a
Harbor-backed launcher can be added the same way once a sandbox backend is available.
"""

from __future__ import annotations

import json
import os
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

HERE = Path(__file__).resolve().parent

# Sampling fields every OpenAI-compatible client accepts as is; others (SGLang's top_k, min_p, ...)
# ride in extra_body, which the server reads like top-level fields.
OPENAI_SAMPLING = {"temperature", "top_p", "max_tokens", "max_completion_tokens", "presence_penalty",
                   "frequency_penalty", "seed", "stop", "n"}


@dataclass(frozen=True)
class HarnessRun:
    exit_status: str        # "Submitted", "LimitsExceeded", "TimeLimitExceeded", "HarnessError: ...", ...
    answer: str             # the final answer as the harness submitted it ("" when none)
    n_calls: int | None     # model calls the harness made; None if it does not report them
    seconds: float | None
    stats: dict | None = None   # harness statistics when it reports them (turn counts, editing turns, ...)
    calls: list | None = None   # every response the harness received: response_id, commands, edit (provenance)


class Launcher(ABC):
    name: ClassVar[str]
    protocol: ClassVar[str]  # "chat" | "responses" | "anthropic"

    @abstractmethod
    def command(self, *, task: str, base_url: str, api_key: str, model: str, sampling: dict[str, Any],
                workdir: Path, tools: dict[str, str]) -> tuple[list[str], dict[str, str]]:
        """argv and extra environment to run the harness once on `task` in `workdir`."""

    @abstractmethod
    def result(self, workdir: Path, returncode: int | None) -> HarnessRun:
        """What the run ended with; never raises for a failed run (that is an exit status)."""


def split_sampling(sampling: dict[str, Any]) -> dict[str, Any]:
    standard = {k: v for k, v in sampling.items() if k in OPENAI_SAMPLING}
    extra = {k: v for k, v in sampling.items() if k not in OPENAI_SAMPLING}
    return {**standard, **({"extra_body": extra} if extra else {})}


class MiniSweAgent(Launcher):
    """mini-swe-agent 2.4.6 in tool-calling mode, through harness/run_mini.py (one bash tool; the
    task's tools are commands on PATH, e.g. web_search / get_document)."""

    name = "mini-swe-agent"
    protocol = "chat"

    def command(self, *, task, base_url, api_key, model, sampling, workdir, tools):
        python = os.environ.get("MINI_PYTHON", sys.executable)
        argv = [python, "-I", str(HERE / "harness" / "run_mini.py"), "--question", task,
                "--base-url", base_url, "--api-key", api_key, "--model", model,
                "--sampling", json.dumps(split_sampling(sampling)),
                "--search-url", tools.get("SEARCH_URL", ""),
                "--workdir", str(workdir / "work"), "--out", str(workdir / "result.json")]
        if step_limit := os.environ.get("MINI_STEP_LIMIT"):
            argv += ["--step-limit", step_limit]
        if turn_limit := os.environ.get("MINI_TURN_LIMIT"):
            argv += ["--turn-limit", turn_limit]
        (workdir / "work").mkdir(parents=True, exist_ok=True)
        return argv, {"MSWEA_GLOBAL_CONFIG_DIR": str(workdir / "mswea")}  # inside the rollout: writable

    def result(self, workdir, returncode):
        path = workdir / "result.json"
        if not path.exists():
            return HarnessRun(f"HarnessError: no result.json (exit code {returncode})", "", None, None)
        res = json.loads(path.read_text(encoding="utf-8"))
        return HarnessRun(str(res.get("exit_status")), str(res.get("submission") or ""), res.get("n_calls"),
                          res.get("seconds"), res.get("stats"), res.get("harness_responses"))


LAUNCHERS: dict[str, Launcher] = {launcher.name: launcher for launcher in (MiniSweAgent(),)}

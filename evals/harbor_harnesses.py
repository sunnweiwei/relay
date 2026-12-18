"""Harbor's OpenCode and Claude Code agents as the Codex arms run (harbor_codex_timed): the harness's binary bound
into the task (nothing installed or fetched, offline tasks too), its model on the ChatGPT login (through Relay, or
directly for `native`), each call stopped inside the container at its time.

OpenCode signs in with its built-in ChatGPT login (its auth.json made from the voided Codex login, uploaded to a
directory outside /logs); HARNESS_BASE_URL is Relay's `/backend-api/codex`, unset for native. Claude Code speaks
Anthropic Messages to HARNESS_BASE_URL (Relay, whose anthropic_base_url is the cell's gateway, or the gateway itself
for native): LiteLLM to the ChatGPT bridge. Relay arms turn the harness's own compaction off; native keeps it at
HARNESS_WINDOW tokens. HARNESS_EFFORT is the reasoning effort.
"""

from __future__ import annotations

import json
import os
import re
import shlex
from typing import Any

from harbor.agents.installed.claude_code import ClaudeCode
from harbor.agents.installed.opencode import OpenCode

MARGIN = 30  # seconds before Harbor's limit, as harbor_codex_timed
DATA = "/tmp/.harness-data"  # (the harness's login and state: not under /logs, which goes back to the host)


def timed(command: str, start: str, seconds: int, step: int = 0) -> str:
    """`command` with the call starting at `start` cut off at the agent's time (as harbor_codex_timed.timed; the
    time is worked out first, as the call may sit inside a pipeline)."""

    cap = f"[ $T -gt {step - MARGIN} ] && T={step - MARGIN}; " if step else ""
    return f"""D=/tmp/.harness-deadline; [ -s $D ] || echo $(( $(date +%s) + {seconds - MARGIN} )) > $D
T=$(( $(cat $D) - $(date +%s) )); {cap}if [ $T -lt 30 ]; then echo "[agent stopped at its time]"; exit 0; fi
{command.replace(start, f"timeout -k 20 $T {start}", 1)}"""


def _limits() -> tuple[int, int]:
    return int(os.environ["CODEX_SECONDS"]), int(os.environ.get("CODEX_STEP_SECONDS") or 0)


class OpenCodeRelay(OpenCode):
    async def install(self, environment: Any) -> None:
        await self.exec_as_agent(environment, command="opencode --version")

    def _build_register_config_command(self) -> str | None:
        model = self.model_name.split("/", 1)[1]
        window, relay = int(os.environ["HARNESS_WINDOW"]), bool(os.environ.get("HARNESS_BASE_URL"))
        entry: dict[str, Any] = {"name": model, "options": {"reasoningEffort": os.environ.get("HARNESS_EFFORT", "medium")}}
        if not relay:  # (its own compaction at the evaluation's window)
            entry["limit"] = {"context": window, "output": 32_000}
        provider: dict[str, Any] = {"models": {model: entry}}
        if relay:
            provider["options"] = {"baseURL": os.environ["HARNESS_BASE_URL"]}
        config = {"$schema": "https://opencode.ai/config.json", "provider": {"openai": provider}, "autoupdate": False,
                  "share": "disabled", **({"compaction": {"auto": False, "prune": False}} if relay else {})}
        return f"mkdir -p ~/.config/opencode && echo {shlex.quote(json.dumps(config))} > ~/.config/opencode/opencode.json"

    async def run(self, instruction: str, environment: Any, context: Any) -> None:
        await self.exec_as_agent(environment, command=f"mkdir -p {DATA}/opencode && chmod 700 {DATA}")
        await environment.upload_file(os.environ["OPENCODE_AUTH_PATH"], f"{DATA}/opencode/auth.json")
        await self.exec_as_root(environment, command=f"chown -R --reference={DATA} {DATA}/opencode && "  # (uploaded as root:
                                f"chmod 600 {DATA}/opencode/auth.json")  # a task whose agent is another user, ProgramBench's, could not read it)
        try:
            await super().run(instruction, environment, context)
        finally:  # (its sessions for the record, the login left behind)
            await self.exec_as_agent(environment, command=f"mkdir -p /logs/agent/opencode && cp -r {DATA}/opencode/storage "
                                     f"{DATA}/opencode/*.db* /logs/agent/opencode/ 2>/dev/null; "  # (1.19 keeps its sessions in
                                     f"rm -f {DATA}/opencode/auth.json; true")  # a SQLite database, not storage/; 11-25)

    async def exec_as_agent(self, environment: Any, command: str, env: dict[str, str] | None = None, **options: Any) -> Any:
        if env is not None:
            env = {**env, "XDG_DATA_HOME": DATA, "OPENCODE_DISABLE_MODELS_FETCH": "1", "OPENCODE_DISABLE_AUTOUPDATE": "1",
                   "OPENCODE_DISABLE_LSP_DOWNLOAD": "true"}
        if "opencode --model=" in command:  # (its exit code is not the trial's: OpenCode can end with EPIPE on its way out after
            # a final answer, 2026-11-24; the errors that matter are its JSON error events, which Harbor's OpenCode reads)
            command = timed(command, "opencode --model=", *_limits()).replace(  # (appended: LHTB resumes it, and each step's
                "tee /logs/agent/opencode.txt", "tee -a /logs/agent/opencode.txt") + "\ntrue"  # log overwrote the last, 11-25)
        return await super().exec_as_agent(environment, command=command, env=env, **options)


class ClaudeCodeRelay(ClaudeCode):
    async def install(self, environment: Any) -> None:
        await self.exec_as_agent(environment, command="claude --version")

    def _resolve_auth_env(self) -> dict[str, str]:
        env = {"ANTHROPIC_API_KEY": "sk-relay-eval", "ANTHROPIC_BASE_URL": os.environ["HARNESS_BASE_URL"],
               "DISABLE_AUTOUPDATER": "1", "DISABLE_TELEMETRY": "1", "DISABLE_ERROR_REPORTING": "1",
               "CLAUDE_CODE_MAX_RETRIES": "20", "API_TIMEOUT_MS": "1800000"}  # (the gateway retries too; 11-25)
        if os.environ.get("HARNESS_RELAY"):
            env["DISABLE_AUTO_COMPACT"] = "1"  # (as `relay install` sets it; Relay holds the window)
        else:
            env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] = os.environ["HARNESS_WINDOW"]
        return env

    async def exec_as_agent(self, environment: Any, command: str, env: dict[str, str] | None = None, **options: Any) -> Any:
        if "claude --verbose --output-format=stream-json" in command:  # (as OpenCode: stopped at its time is a finished
            # run, not a failed one; Claude Code's API errors show in its own stream, which Harbor's agent reads)
            command = re.sub(r"\| tee (\S+claude-code\.txt)", r"| tee -a \1", timed(command, "claude --verbose", *_limits())) + "\ntrue"
        return await super().exec_as_agent(environment, command=command, env=env, **options)

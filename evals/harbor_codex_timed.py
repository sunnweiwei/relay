"""Harbor's Codex agent, its `codex exec` stopped inside the container at its time.

Harbor's timeout ends only the host's `docker compose exec`: the Codex it started goes on in the container,
into the verifier's run (and under LHTB's checkpoints beside the resumed session, which its freeze, for tmux
alone, does not stop). Each call here is cut short inside the container just before Harbor's own limit:
CODEX_SECONDS of the agent's time from its first call, each call at most CODEX_STEP_SECONDS (LHTB's checkpoint
interval; unset, the whole time). A call stopped so ends as one that finished, as Harbor's cut-off would; one
asked for with under 30 seconds left is not started.
"""

from __future__ import annotations

import os
from typing import Any

from harbor.agents.installed.codex import Codex

MARGIN = 30  # seconds before Harbor's limit (its clock starts a moment before the first call)


class CodexTimed(Codex):
    async def exec_as_agent(self, environment: Any, command: str, env: dict[str, str] | None = None, **options: Any) -> Any:
        if "codex exec " in command and "--dangerously-bypass-approvals-and-sandbox" in command:
            command = timed(command, int(os.environ["CODEX_SECONDS"]), int(os.environ.get("CODEX_STEP_SECONDS") or 0))
        return await super().exec_as_agent(environment, command=command, env=env, **options)


def timed(command: str, seconds: int, step: int = 0) -> str:
    prefix, rest = command.split("codex exec ", 1)
    cap = f"[ $T -gt {step - MARGIN} ] && T={step - MARGIN}; " if step else ""
    return f"""{prefix}
D=/tmp/.codex-deadline; [ -s $D ] || echo $(( $(date +%s) + {seconds - MARGIN} )) > $D
T=$(( $(cat $D) - $(date +%s) )); {cap}if [ $T -lt 30 ]; then echo "[codex stopped at its time]"; exit 0; fi
timeout -k 20 $T codex exec {rest}
S=$?; if [ $S -eq 124 ] || [ $S -eq 137 ] || [ $S -eq 143 ]; then echo "[codex stopped at its time]"; exit 0; fi; exit $S"""

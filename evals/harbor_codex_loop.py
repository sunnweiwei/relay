"""Harbor's Codex agent, kept working in one conversation until its time is up.

`codex exec` ends when the model thinks it is done, often after a few minutes, long before a context
fills. Day-scale harnesses (EdgeBench's stop hook, LHTB's continue-until-timeout) keep the agent going;
this does it for Codex in the same session, which LHTB's own loop (a new session each time) does not.
CODEX_LOOP_SECONDS is the agent's time; every arm gets the same words to go on.
"""

from __future__ import annotations

import os
import shlex
from typing import Any

from harbor.agents.installed.codex import Codex

CONTINUE = os.environ.get("CODEX_LOOP_CONTINUE") or (  # (a run may set its own words, e.g. auto-research's)
    "Continue working on the task. Check your work against every requirement, fix what is wrong or missing, "
    "and improve the result. Do not ask for confirmation.")


class CodexLoop(Codex):
    async def exec_as_agent(self, environment: Any, command: str, env: dict[str, str] | None = None, **options: Any) -> Any:
        if " exec --dangerously-bypass-approvals-and-sandbox" in command or "codex exec --dangerously" in command:
            command = _looped(command, int(os.environ["CODEX_LOOP_SECONDS"]))
        return await super().exec_as_agent(environment, command=command, env=env, **options)


def _looped(command: str, seconds: int) -> str:
    prefix, rest = command.split("codex exec ", 1)
    flags, tail = rest.split(" -- ", 1)
    output = tail.rsplit("| tee ", 1)[1].strip()
    return f"""{prefix}
END=$(( $(date +%s) + {seconds} ))
timeout {seconds} codex exec {rest}
N=0
while [ $(( END - $(date +%s) )) -gt 30 ] && [ $N -lt 1000 ]; do
  N=$((N + 1)); LEFT=$(( END - $(date +%s) )); START=$(date +%s)
  timeout $LEFT codex exec resume --last {flags} -- {shlex.quote(CONTINUE)} 2>&1 </dev/null | tee -a {output}
  [ $(( $(date +%s) - START )) -lt 5 ] && sleep 20
done
true"""

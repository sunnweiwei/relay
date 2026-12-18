"""CL-Bench's Codex system for `cl_bench.py`: importable by name, as CL-Bench's worker processes unpickle it.

CL_RELAY_OUT is the cell's directory; CL_RELAY_LIVE, where set, the directory a strategy shares with the model.
`claude_relay`: CL-Bench's Claude Code system on the ChatGPT login, its release bound in (CL_HARNESS_MOUNTS), Anthropic
Messages to CL_ANTHROPIC_BASE_URL (the cell's Relay, or for native its gateway), CL_HARNESS_ENV further environment.
`opencode_relay`: the same system with OpenCode in Claude Code's place (`opencode run`, its session continued), signed
in with its own ChatGPT login (CL_OPENCODE_AUTH), configured by CL_OPENCODE_CONFIG; its events are read as Claude
Code's (session, text, usage per step), so CL-Bench's turn, repair and record keeping stay as they are.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import src.systems.claude.system as claude
import src.systems.codex.system as codex
from src.registry import register_system
from src.systems.common import CONTAINER_WORKSPACE


def started(*, name_prefix, host_workspace, docker_image, env, logger, container_workspace=CONTAINER_WORKSPACE):  # noqa: ANN001, ANN201
    name = f"{name_prefix}_{Path(host_workspace).name}"
    command = ["docker", "run", "-d", "--name", name, "-v", f"{host_workspace}:{container_workspace}", "-w", container_workspace]
    if live := os.environ.get("CL_RELAY_LIVE"):
        command += ["-v", f"{live}:{live}"]
    for mount in json.loads(os.environ.get("CL_HARNESS_MOUNTS") or "[]"):
        command += ["-v", f"{mount['source']}:{mount['target']}:ro"]
    if auth := os.environ.get("CL_OPENCODE_AUTH"):
        command += ["-v", f"{auth}:/run/opencode-auth.json:ro"]
    for key, value in env.items():
        command += ["-e", f"{key}={value}"]
    return subprocess.run([*command, docker_image, "sleep", "infinity"], check=True, capture_output=True, text=True).stdout.strip()


codex.start_docker_container = started
claude.start_docker_container = started


@register_system("codex_relay")
class CodexRelay(codex.CodexSystem):
    supports_baseline = False  # (the `stateless` arm is that, once for all arms)

    def _start_container(self) -> None:
        (Path(self._tmp_dir) / "config.toml").write_text((Path(os.environ["CL_RELAY_OUT"]) / "config.toml").read_text())
        super()._start_container()
        self._docker_exec(f"cat {CONTAINER_WORKSPACE}/config.toml > {codex._CONTAINER_HOME}/config.toml && "  # (CL-Bench writes none)
                          f"rm {CONTAINER_WORKSPACE}/config.toml", timeout=10)


@register_system("claude_relay")
class ClaudeRelay(claude.ClaudeCodeSystem):
    supports_baseline = False

    def _start_container(self) -> None:  # (CL-Bench's, but the release bound in, not installed)
        env = {"ANTHROPIC_API_KEY": self._api_key, "ANTHROPIC_BASE_URL": os.environ["CL_ANTHROPIC_BASE_URL"],
               "CLAUDE_CONFIG_DIR": claude._CONTAINER_CLAUDE_CONFIG, "IS_SANDBOX": "1", "DISABLE_AUTOUPDATER": "1",
               "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "DISABLE_TELEMETRY": "1",
               "CLAUDE_CODE_MAX_RETRIES": "20", "API_TIMEOUT_MS": "1800000",
               **json.loads(os.environ.get("CL_HARNESS_ENV") or "{}")}
        self._container_id = claude.start_docker_container(name_prefix="claude_bench", host_workspace=self._tmp_dir,
                                                           docker_image=self._docker_image, env=env, logger=claude.logger)
        verify = self._docker_exec("claude --version", timeout=60)
        claude.logger.info("Verified: %s", verify.stdout.strip() or verify.stderr.strip())


def opencode_events(stdout: str) -> list[dict]:
    """OpenCode's `run --format json` events as Claude Code's stream-json: its session (system/init), its text
    (assistant), each step's tokens (result: fresh input, cache reads, output with reasoning)."""

    events: list[dict] = []
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        part = event.get("part") or {}
        if (session := event.get("sessionID")) and not events:
            events.append({"type": "system", "subtype": "init", "session_id": session})
        if event.get("type") == "text" and part.get("text"):
            events.append({"type": "assistant", "message": {"content": [{"type": "text", "text": part["text"]}]}})
        elif event.get("type") == "step_finish":
            tokens = part.get("tokens") or {}
            cache = tokens.get("cache") or {}
            events.append({"type": "result", "opencode_tokens": tokens, "usage": {
                "input_tokens": tokens.get("input", 0), "cache_read_input_tokens": cache.get("read", 0),
                "cache_creation_input_tokens": cache.get("write", 0),
                "output_tokens": tokens.get("output", 0) + tokens.get("reasoning", 0)}})
        elif event.get("type") == "error":
            events.append({"type": "opencode_error", "error": event.get("error")})
    return events


@register_system("opencode_relay")
class OpenCodeRelay(claude.ClaudeCodeSystem):
    supports_baseline = False

    def _start_container(self) -> None:
        env = {"XDG_DATA_HOME": "/root/.harness-data", "OPENCODE_CONFIG_CONTENT": os.environ["CL_OPENCODE_CONFIG"],
               "OPENCODE_DISABLE_MODELS_FETCH": "1", "OPENCODE_DISABLE_AUTOUPDATE": "1", "OPENCODE_DISABLE_LSP_DOWNLOAD": "true"}
        self._container_id = claude.start_docker_container(name_prefix="opencode_bench", host_workspace=self._tmp_dir,
                                                           docker_image=self._docker_image, env=env, logger=claude.logger)
        self._docker_exec("mkdir -p /root/.harness-data/opencode && cp /run/opencode-auth.json /root/.harness-data/opencode/auth.json "
                          "&& chmod 600 /root/.harness-data/opencode/auth.json", timeout=30)
        verify = self._docker_exec("opencode --version", timeout=60)
        claude.logger.info("Verified: opencode %s", verify.stdout.strip() or verify.stderr.strip())

    def _run_claude(self, prompt: str, resume_mode: str) -> list[dict]:
        args = ["opencode", "run", "--format", "json", "--model", f"openai/{self._model}", "--dangerously-skip-permissions"]
        if resume_mode == "resume-sid":
            args += ["--session", self._conversation_id]
        command = " ".join([*args, "--", claude.shlex.quote(prompt), "</dev/null"])
        claude.logger.info("Calling opencode (mode=%s, interaction=%d, prompt=%d chars)", resume_mode,
                           self._interaction_count + 1, len(prompt))
        try:
            result = self._docker_exec(command, timeout=self._timeout)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"LLM call failed: OpenCode timed out after {exc.timeout} seconds") from exc
        events = opencode_events(result.stdout)
        if result.returncode != 0 or any(e["type"] == "opencode_error" for e in events):
            raise RuntimeError(f"OpenCode exited with code {result.returncode}: {(result.stderr or result.stdout)[-600:]}")
        self._jsonl_log.extend(events)
        sessions = claude._extract_session_ids(events)
        self._claude_conversation_session_ids.update(sessions)
        if sessions:
            self._conversation_id = sessions[0]
        return events

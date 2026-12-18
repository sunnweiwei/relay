r"""CL-Bench (github.com/pgasawa/continual-learning-bench) through Relay: Codex in one conversation over a task's stream.

CL-Bench's `codex` system runs Codex in a container of its own and resumes one conversation (`single_conversation`)
from instance to instance, so what it carries over is the context a strategy keeps. This runs that system on a
login (its refresh token voided), through a Relay of its own on the Docker bridge, as `terminal_bench.py` does.
Codex's own compaction is out of reach under Relay; `native` keeps it at --window and `native_default` at the
catalog's window. `stateless` starts every instance afresh, the baseline CL-Bench's gain is measured against.

CL-Bench itself runs in a container (`--image`, with the repository synced at /src/CL and the Docker CLI) that
drives the host's Docker, so its paths must be the same on both sides: OUT is mounted as it is. A cell::

    python evals/cl_bench.py --out runs/cl/clm/sales_prediction --task sales_prediction --arm clm --port 9950
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

IMAGE = "relay-cl:1"
BRIDGE = "172.17.0.1"  # (the host, from a work container: terminal_bench.HOST)


def cell(options: argparse.Namespace) -> int:
    from evals.terminal_bench import CAP, NEVER, PURE_CODEX, Gateway, codex_toml, harness_mounts, login, opencode_login, relay

    out = options.out.resolve()
    home = out / "relay"
    home.mkdir(parents=True, exist_ok=True)
    for path in (out / "home" / ".codex", out / "results", out / "final_results", options.hf):
        path.mkdir(parents=True, exist_ok=True)
    login(out / "home" / ".codex", options.auth)
    native = options.arm in ("native", "native_default", "stateless")
    gateway, extra = None, {}
    if options.harness == "claude_code":  # (Claude Code on the login: a gateway on the bridge, Relay's upstream)
        gateway = Gateway.start(options.port, out / "gateway", out / "home" / ".codex" / "auth.json", options.model, options.effort)
        extra = {"harness": "claude_code", "anthropic_base_url": gateway.url, **{key: None for key in (*CAP, "input_budget_limit")}}
    if options.harness == "opencode":
        extra = {"harness": "opencode"}
    # (custom: the strategy's Relay in a sandbox container of its own, reached at its address on the cell's network)
    server = None if native else relay(options.arm, options.port, home, options.window, **extra,
                                       **({"image": os.environ.get("RELAY_IMAGE", "relay-cb:1")} if options.arm == "custom" else {}))
    base = f"http://{BRIDGE}:{options.port}/backend-api/codex"  # (a contained Relay is published there: RELAY_PUBLISH)
    settings = {} if options.arm == "native_default" else {"model_context_window": options.window} if native else {
        "model_context_window": NEVER, "model_auto_compact_token_limit": NEVER, "openai_base_url": base}
    # (Codex's `sleep` tool: between CL-Bench's turns a model may wait on it until the turn times out.) Pure Codex,
    # memories too (CL-Bench's own default turns Codex's memories on: off here, --system.disable-native-memories)
    (out / "config.toml").write_text(codex_toml(settings, {"features": {"sleep_tool": False}}, PURE_CODEX))
    socket = os.stat("/var/run/docker.sock").st_gid
    name = f"clbench-{options.task}-{os.environ.get('CB_CUSTOM_LABEL') or options.arm}-{options.harness}-{options.model}".replace(".", "")
    if len(name) > 63:  # (cut, two cells' names could meet: the end becomes a hash of the whole)
        name = name[:54] + "-" + hashlib.sha1(name.encode()).hexdigest()[:8]
    command = ["docker", "run", "--rm", "--name", name, "--network", "host",
               "--user", f"{os.getuid()}:{os.getgid()}", "--group-add", str(socket), "-e", f"HOME={out / 'home'}", "-e", "DOCKER_CONFIG=/tmp/docker",
               "-e", "UV_CACHE_DIR=/tmp/uv", "-e", "HF_HOME=" + str(options.hf), "-v", "/var/run/docker.sock:/var/run/docker.sock", "-v", f"{REPO}:/relay:ro",
               "-v", f"{out}:{out}", "-v", f"{options.hf}:{options.hf}", "-v", f"{out / 'results'}:/src/CL/results",
               "-v", f"{out / 'final_results'}:/src/CL/final_results", "-w", "/src/CL", options.image,
               "/src/CL/.venv/bin/python", "/relay/evals/cl_bench.py", "--inside", "--out", str(out), "--task", options.task, "--arm", options.arm,
               "--model", options.model, "--effort", options.effort, "--codex", options.codex, "--timeout", str(options.timeout), "--schedule", options.schedule,
               "--harness", options.harness]
    harness: list[str] = []  # (the other harnesses: CL-Bench's Claude Code system, or its OpenCode variant)
    if options.harness != "codex":
        harness = ["-e", f"CL_HARNESS_MOUNTS={json.dumps(harness_mounts(options.harness))}"]
    if gateway:
        harness_env = {"DISABLE_AUTO_COMPACT": "1"} if not native else {} if options.arm == "native_default" else {
            "CLAUDE_CODE_AUTO_COMPACT_WINDOW": str(options.window)}
        harness += ["-e", f"CL_ANTHROPIC_BASE_URL={gateway.url if native else base.removesuffix('/backend-api/codex')}",
                    "-e", f"CL_HARNESS_ENV={json.dumps(harness_env)}", "-e", "ANTHROPIC_API_KEY=sk-relay-eval"]
    if options.harness == "opencode":
        entry: dict = {"options": {"reasoningEffort": options.effort}}
        provider: dict = {"models": {options.model: entry}}
        if native:
            entry["limit"] = {"context": options.window, "output": 32_000}
        else:
            provider["options"] = {"baseURL": base}
        config = {"model": f"openai/{options.model}", "small_model": f"openai/{options.model}", "provider": {"openai": provider},
                  "permission": {"edit": "allow", "bash": "allow", "webfetch": "deny", "websearch": "deny"},
                  **({} if native else {"compaction": {"auto": False, "prune": False}})}
        harness += ["-e", f"CL_OPENCODE_CONFIG={json.dumps(config)}",
                    "-e", f"CL_OPENCODE_AUTH={opencode_login(out, out / 'home' / '.codex' / 'auth.json')}", "-e", "ANTHROPIC_API_KEY=unused"]
    command[command.index(options.image):command.index(options.image)] = harness
    try:
        return subprocess.run(command).returncode
    finally:
        if server:
            server.terminate()
        if gateway:
            gateway.terminate()


def inside(options: argparse.Namespace) -> int:
    """In CL-Bench's image: its Codex system, with the cell's config, and what the strategy shares mounted."""

    sys.path[:0] = ["/src/CL", str(REPO / "evals")]
    os.environ |= {"PYTHONPATH": os.pathsep.join(sys.path[:2]), "CL_RELAY_OUT": str(options.out)}
    if options.arm in ("clm", "prolong", "custom"):
        os.environ["CL_RELAY_LIVE"] = str(options.out / "relay" / "live_ctx")
    os.environ.setdefault("OPENAI_API_KEY", "")
    import cl_bench_system  # noqa: F401 (registers the system)
    from src.cli import main

    if options.harness != "codex":  # (pure Claude Code / OpenCode, as Codex runs: no memory instruction of CL-Bench's)
        system = {"claude_code": "claude_relay", "opencode": "opencode_relay"}[options.harness]
        sys.argv = ["clbench", "run", options.task, "--task.schedule", options.schedule, "--system", system,
                    "--system.model", options.model, "--system.single-conversation", "false" if options.arm == "stateless" else "true",
                    "--system.memory-instruction", "", "--system.reasoning-effort", options.effort,
                    "--system.timeout", str(options.timeout), "-k", "1", "--max-workers", "1"]
        return main() or 0

    sys.argv = ["clbench", "run", options.task, "--task.schedule", options.schedule, "--system", "codex_relay", "--system.model", options.model,
                "--system.use-oauth", "true", "--system.version", options.codex, "--system.single-conversation", "false" if options.arm == "stateless" else "true",
                "--system.disable-native-memories", "true", "--system.reasoning-effort", options.effort, "--system.timeout", str(options.timeout),
                "-k", "1", "--max-workers", "1"]
    return main() or 0


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--arm", default="compaction")
    parser.add_argument("--schedule", default="default")
    parser.add_argument("--port", type=int, default=9950, help="this cell's Relay")
    parser.add_argument("--window", type=int, default=128_000)
    parser.add_argument("--timeout", type=int, default=300, help="seconds for one Codex turn (CL-Bench's own)")
    parser.add_argument("--model", default="gpt-6-luna")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--codex", default="0.167.0")
    parser.add_argument("--auth", type=Path, default=Path("~/.codex/auth.json"), help="the login, whose refresh token is voided")
    parser.add_argument("--hf", type=Path, default=Path("/tmp/hf"), help="datasets, kept between cells")
    parser.add_argument("--image", default=IMAGE)
    parser.add_argument("--harness", choices=("codex", "opencode", "claude_code"), default="codex")
    return parser.parse_args()


if __name__ == "__main__":
    options = arguments()
    sys.exit(inside(options) if options.inside else cell(options))

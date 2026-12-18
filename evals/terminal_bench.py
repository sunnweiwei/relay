"""Terminal-Bench through Relay: Codex, signed in with ChatGPT, under each strategy.

    python evals/terminal_bench.py --dataset DIR --out DIR [--arms native compaction clm folding]
                                   [--tasks name ...] [--window 128000] [-n 2]
    python evals/terminal_bench.py --report OUT [--window 128000]

DIR is a downloaded Terminal-Bench (`harbor download terminal-bench/terminal-bench@4.0.0`). Every
arm is one Harbor job of the same tasks, run side by side: `native` is Codex compacting itself,
the others go through a Relay of their own on this machine with Codex's compaction off. Every arm
sees the same context window (`--window`: Codex's for `native`, Relay's for the others).

The host's Codex login is copied with its refresh token voided (the trials cannot rotate the token
the host holds); its access token must outlast the run. Relay listens on the Docker bridge only,
where the task containers reach it. CLM's context files live in a host directory mounted at the
same path in every task container. Per arm, OUT/<arm> holds Harbor's job and Relay's settings,
events and log.

The report reads every trial's result and Codex's own session log: the reward, the tests passed
(partial credit: the verifier's own test report, `ctrf.json`, or its per-test lines),
the time it took,
its model requests, the largest context the model saw (and how many requests saw more than the
window), the times the context shrank by a third or more (a compaction, a CLM edit, a fold), and
the compactions Codex recorded itself.
"""

from __future__ import annotations

import argparse, base64, shutil
import json
import os
import re
import shlex
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

REPO = Path(__file__).resolve().parents[1]
MODEL, CODEX = "openai/gpt-6-luna", "0.167.0"
HOST, PORT = "172.17.0.1", 8900  # the Docker bridge; one port per arm from here
NEVER = 10**9  # as `relay install` sets Codex's own compaction out of reach
# The ten longest TB 4.0 tasks GPT-6.1 Sol / Codex (max effort) solves some but not all of the
# time on the leaderboard, without a GPU or a closed network.
TASKS = ["cumulative-layout-shift", "live-database-cutover", "ctr-optimization", "kv-live-surgery",
         "vba-userform-port", "retro-console-soc", "ks-solver-cpp", "biped-contact-dynamics",
         "vf2-speedup-networkx", "distributed-dedup"]
ARMS = ("native", "native_default", "compaction", "clm", "folding", "jev", "headroom", "selfcompact", "autocompact",
        "prolong", "acm", "mem1", "custom")  # native: Codex at --window; native_default: at the window of its own catalog
JEV = {"jev_url": "https://openrouter.ai/api/alpha/decisions", "jev_model": "~typesafe/jev-latest"}  # (key: TYPESAFE_API_KEY)


def login(out: Path, source: Path) -> Path:
    """A Codex login (by default the host's), its refresh token voided."""

    auth = json.loads(source.expanduser().read_text())
    auth["tokens"]["refresh_token"] = "voided-by-relay-evals"
    path = out / "auth.json"
    path.write_text(json.dumps(auth))
    path.chmod(0o600)
    return path


class Contained:
    """Relay in a container on a network of its own, which the task's containers join (HARBOR_EXTERNAL_NET in
    `bin/docker`): for a host whose firewall keeps containers from reaching it. RELAY_IMAGE holds Relay's dependencies."""

    def __init__(self, name: str) -> None:
        self.name = name

    @classmethod
    def start(cls, image: str, port: int, home: Path, keys: bool = True) -> Contained:
        name, shared = cell_network(port), os.environ.get("RELAY_NETWORK")  # (RELAY_NETWORK: one network for all cells)
        if not shared:
            subprocess.run(["docker", "network", "create", "--subnet", f"10.214.{port >> 4 & 255}.{(port & 15) << 4}/28", name],
                           check=True, capture_output=True)
        publish = ("-p", f"{HOST}:{port}:{port}") if os.environ.get("RELAY_PUBLISH") else ()  # (for clients that reach Relay
        # at the Docker bridge, as CL-Bench's nested containers do, rather than on the cell's network)
        subprocess.run(["docker", "run", "-d", "--name", name, "--network", shared or name, "--user", f"{os.getuid()}:{os.getgid()}", *publish,
                        "-e", f"RELAY_HOME={home}", "-e", "HOME=/tmp", *(("-e", "TYPESAFE_API_KEY") if keys else ()),
                        "-v", f"{os.environ.get('RELAY_REPO_HOST', REPO)}:{REPO}:ro", "-v", f"{home}:{home}",  # (RELAY_REPO_HOST: the
                        # code's path on the host, where the daemon resolves mounts, when this runs in a container)
                        *((("-e", f"TIKTOKEN_CACHE_DIR={cache}", "-v", f"{cache}:{cache}:ro")) if (cache := os.environ.get("TIKTOKEN_CACHE_DIR")) else ()),
                        "-w", str(REPO), image, "sh", "-c", f"exec python -m relay.cli serve >> {home}/relay.log 2>&1"],
                       check=True, capture_output=True)
        status = f"import urllib.request as u; u.urlopen('http://127.0.0.1:{port}/relay/v1/status', timeout=2)"
        for _ in range(100):
            if subprocess.run(["docker", "exec", name, "python", "-c", status], capture_output=True).returncode == 0:
                return cls(name)
            time.sleep(0.5)
        raise RuntimeError(f"Relay did not start: see {home / 'relay.log'}")

    def terminate(self) -> None:
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)
        if not os.environ.get("RELAY_NETWORK"):
            subprocess.run(["docker", "network", "rm", self.name], capture_output=True)


# Other harnesses (--harness): their releases, bound into the tasks as Codex's package is; Claude Code's model on the
# ChatGPT login through a gateway of the cell's (LiteLLM, Anthropic Messages to Chat Completions, then the bridge).
OPENCODE_BIN = Path("/usr0/home/weiweis/marl-root/relay-evals-2026-11/harness-bin/opencode-1.19.5")
CLAUDE_BIN = Path(os.environ.get("CLAUDE_BIN", "/usr1/data/weiweis/claude-code-install/versions/2.1.325"))
GATEWAY_IMAGE = os.environ.get("GATEWAY_IMAGE", "relay-harness-test:latest")  # (LiteLLM in /opt/litellm, the bridge's deps)


class Gateway:
    """Anthropic Messages on the ChatGPT login, for Claude Code: LiteLLM (every model name to the bridge's Chat
    Completions) and evals/chatgpt_bridge.py (--cache-key) behind it, in a container: on `network` (a cell's; `own`:
    made here, for a native arm), else on the Docker bridge, published at HOST (a Relay on the host reaches it)."""

    def __init__(self, name: str, url: str, network: str | None) -> None:
        self.name, self.url, self.network = name, url, network

    @classmethod
    def start(cls, port: int, home: Path, auth: Path, model: str, effort: str, network: str | None = None,
              own: bool = False) -> Gateway:
        name = f"relay-gw-{port}"
        if own:
            subprocess.run(["docker", "network", "create", "--subnet", f"10.214.{port >> 4 & 255}.{(port & 15) << 4}/28",
                            network], check=True, capture_output=True)
        home.mkdir(parents=True, exist_ok=True)
        params = '{model: "hosted_vllm/%s", api_base: "http://127.0.0.1:8899/v1", api_key: local, timeout: 1800}' % model
        (home / "config.yaml").write_text(f"model_list:\n  - model_name: {json.dumps(model)}\n    litellm_params: {params}\n"
                                          f"  - model_name: \"*\"\n    litellm_params: {params}\n"
                                          # (a ping every 5 s from the start, the bridge's stream open at once: Harbor's
                                          # egress control, offline tasks, drops a request with no response in 15 s, 11-25)
                                          "litellm_settings:\n  anthropic_sse_ping_interval_seconds: 5\n")
        script = (f"cd /tmp && python3 {REPO}/evals/chatgpt_bridge.py --auth /secrets/auth.json --host 127.0.0.1 --port 8899 "
                  f"--effort {effort} --cache-key --retries 8 >> {home}/bridge.log 2>&1 & "  # (retries: 11-25, after Claude
                  # Code gave up on dropped connections and 429s, ending cells early)
                  f"cd /tmp && exec litellm --config {home}/config.yaml --host 0.0.0.0 --port 4000 >> {home}/litellm.log 2>&1")
        place = ["--network", network] if network else ["-p", f"{HOST}:{port + 10000}:4000"]
        subprocess.run(["docker", "run", "-d", "--name", name, *place, "--user", f"{os.getuid()}:{os.getgid()}",
                        "-e", "HOME=/tmp", "-e", "LITELLM_MASTER_KEY=sk-relay-eval", "--entrypoint", "sh",
                        "-v", f"{os.environ.get('RELAY_REPO_HOST', REPO)}:{REPO}:ro", "-v", f"{home}:{home}",
                        "-v", f"{auth}:/secrets/auth.json:ro", GATEWAY_IMAGE, "-c", script], check=True, capture_output=True)
        live = "import urllib.request as u; u.urlopen('http://127.0.0.1:4000/health/liveliness', timeout=2)"
        for _ in range(240):
            if subprocess.run(["docker", "exec", name, "python3", "-c", live], capture_output=True).returncode == 0:
                if not network:
                    return cls(name, f"http://{HOST}:{port + 10000}", None)
                ip = subprocess.run(["docker", "inspect", "-f", f'{{{{(index .NetworkSettings.Networks "{network}").IPAddress}}}}',
                                     name], check=True, capture_output=True, text=True).stdout.strip()
                return cls(name, f"http://{ip}:4000", network if own else None)
            time.sleep(0.5)
        raise RuntimeError(f"the gateway did not start: see {home}")

    def terminate(self) -> None:
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)
        if self.network:  # (its own)
            subprocess.run(["docker", "network", "rm", self.network], capture_output=True)


def harness_mounts(harness: str) -> list[dict[str, Any]]:
    binary = {"opencode": OPENCODE_BIN, "claude_code": CLAUDE_BIN}[harness]
    target = {"opencode": "opencode", "claude_code": "claude"}[harness]
    return [{"type": "bind", "source": str(binary), "target": f"/usr/local/bin/{target}", "read_only": True},
            {"type": "bind", "source": str(CODEX_PACKAGE / "codex-path" / "rg"), "target": "/usr/local/bin/rg", "read_only": True},
            {"type": "bind", "source": CA_SOURCE, "target": CA_BUNDLE, "read_only": True}]


def opencode_login(out: Path, auth: Path) -> Path:
    """OpenCode's own ChatGPT sign-in, made from the (voided) Codex login."""

    tokens = json.loads(auth.read_text())["tokens"]
    claims = json.loads(base64.urlsafe_b64decode(tokens["access_token"].split(".")[1] + "=="))
    account = (claims.get("https://api.openai.com/auth") or {}).get("chatgpt_account_id") or tokens.get("account_id")
    path = out / "opencode-auth.json"
    path.write_text(json.dumps({"openai": {"type": "oauth", "access": tokens["access_token"], "refresh": "voided-by-relay-evals",
                                           "expires": int(claims["exp"]) * 1000 - 60_000, "accountId": account}}))
    path.chmod(0o600)
    return path


def cell_network(port: int) -> str:
    return f"relay-cell-{port}"


# Codex as it ships, with no way past the task (owner, 2026-11-09): no skills, plugins, apps or connectors,
# memories, goals, web search, browser or computer use, image generation; for every arm, native ones too.
PURE_CODEX: dict[str, Any] = {
    "web_search": "disabled",
    "features": {"plugins": False, "remote_plugin": False, "plugin_discovery_prefetch": False, "apps": False,
                 "goals": False, "memories": False, "browser_use": False, "computer_use": False,
                 "image_generation": False},
    "skills": {"include_instructions": False, "bundled": {"enabled": False}},
}


def _merged(*configs: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for config in configs:
        for key, value in config.items():
            out[key] = _merged(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def _value(value: Any) -> str:
    return ("true" if value else "false") if isinstance(value, bool) else str(value) if isinstance(value, int) else json.dumps(value)


def codex_toml(*configs: dict[str, Any]) -> str:
    """A Codex config.toml of `configs`, merged in order (a table key by key): top-level keys, then tables."""

    def render(config: dict[str, Any], prefix: str) -> list[str]:
        lines = [f"{key} = {_value(value)}" for key, value in config.items() if not isinstance(value, dict)]
        for key, value in config.items():
            if isinstance(value, dict):
                lines += ["", f"[{prefix}{key}]", *render(value, f"{prefix}{key}.")]
        return lines

    return "\n".join(render(_merged(*configs), "")).lstrip("\n") + "\n"


def codex_overrides(*configs: dict[str, Any]) -> list[str]:
    """The same as Codex's `-c key=value` overrides, dotted keys."""

    def flat(config: dict[str, Any], prefix: str) -> list[str]:
        return [item for key, value in config.items()
                for item in (flat(value, f"{prefix}{key}.") if isinstance(value, dict) else [f"{prefix}{key}={_value(value)}"])]

    return flat(_merged(*configs), "")


# The evaluation's window, held for every Relay arm as a model with that window holds it: a request past it
# is the strategy's to bring under (forced), else Relay's truncation fallback cuts the oldest groups.
CAP = {"input_budget_counter": "o200k_fields_reasoning_usage_framing8_gpt6_luna_png_jpeg_empirical_v1",
       "overflow_fallback": "truncate", "budget_unknown_opaque": "estimate", "budget_unknown_media": "estimate"}
# (JPEG counted as PNG is; an image the convention does not cover counted as an upper bound, not refused: a refusal
# is a 500 to the harness. Before 2026-11-10 09:20 UTC the counter took PNG alone and refused the rest.)


UPSTREAM_429_WAIT = int(os.environ.get("RELAY_429_WAIT", "300"))  # seconds Relay waits out an upstream rate limit (Codex
# waits 7 minutes for an answer, tested); RELAY_429_WAIT for a rerun after a conversation's own turn limit (CLE, 2026-11-10)
# Headroom 0.42.0 as its README installs it, headroom-ai[all] (relay-evals-2026-11/headroom-image), and what it fetches
# on first use, fetched once (its models at the revisions it pins, tiktoken's vocabularies): huggingface/, tiktoken/.
HEADROOM_IMAGE = os.environ.get("HEADROOM_IMAGE", "headroom-all:0.42.0")
HEADROOM_MODELS = Path("/usr0/home/weiweis/marl-root/relay-evals-2026-11/headroom-home-all/.cache")


def headroom(name: str, home: Path, beside: str | None = None, port: int = 8790, user: str | None = None,
             codex: bool = True, args: tuple[str, ...] = ()) -> str:
    """Headroom's proxy for one run, as `headroom wrap codex` starts it (one worker, told the agent is Codex), on
    loopback alone: in the network namespace of the Relay container `beside`, else on the host's (Relay a host
    process). A fresh home (its learned state is the run's own), the models it compresses with (and tiktoken's
    vocabularies) from a shared read-only cache. `--no-ccr`: Headroom's setting for a client without its retrieval
    tool (wrap's MCP server, not run: no tool beyond Codex's own). Its URL, Relay's upstream for Codex's requests.
    `codex=False`: another client, as `headroom proxy` serves any (not told the agent is Codex); `args`: further
    proxy options."""

    home.mkdir(parents=True, exist_ok=True)
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)
    subprocess.run(["docker", "run", "-d", "--name", name, "--network", f"container:{beside}" if beside else "host",
                    "--user", user or f"{os.getuid()}:{os.getgid()}", "-e", f"HOME={home}",
                    "-e", "HF_HOME=/cache/huggingface", "-e", "TIKTOKEN_CACHE_DIR=/cache/tiktoken",
                    "-e", "HF_HUB_OFFLINE=1", "-e", "DO_NOT_TRACK=1", "-e", "LITELLM_LOCAL_MODEL_COST_MAP=True",  # (its prices, bundled)
                    *(["-e", "HEADROOM_AGENT_TYPE=codex", "-e", "HEADROOM_STACK=wrap_codex"] if codex else []),
                    "-e", "PYTHONIOENCODING=utf-8", "-v", f"{home}:{home}",
                    "-v", f"{HEADROOM_MODELS}:/cache:ro", "--entrypoint", "sh", HEADROOM_IMAGE, "-c",
                    f"exec headroom proxy --host 127.0.0.1 --port {port} --workers 1 --no-ccr {shlex.join(args)}".rstrip()
                    + f" >> {home}/proxy.log 2>&1"],
                   check=True, capture_output=True)
    ready = f"import urllib.request as u; u.urlopen('http://127.0.0.1:{port}/health', timeout=2)"
    for _ in range(200):
        if subprocess.run(["docker", "exec", name, "python3", "-c", ready], capture_output=True).returncode == 0:
            return f"http://127.0.0.1:{port}/v1"
        time.sleep(1)
    raise RuntimeError(f"Headroom {name} did not start: see {home / 'proxy.log'}")


class Beside:
    """A Relay with its Headroom: stopped together."""

    def __init__(self, relay: subprocess.Popen | Contained, name: str) -> None:
        self.relay, self.name = relay, name

    def terminate(self) -> None:
        self.relay.terminate()
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)


def relay(arm: str, port: int, home: Path, window: int, headroom_openai: str | None = None, image: str | None = None,
          keys: bool = True, **extra: object) -> subprocess.Popen | Contained | Beside:
    """Relay for `arm`, the evaluation's window held as a model's (CAP). The headroom arm is Codex's compaction in
    front of Headroom's own proxy, as `headroom wrap codex` runs: the window held as Codex holds it, on the size
    the upstream reports after Headroom's compression. `headroom_openai`: the headroom arm for an OpenAI-compatible
    client, not Codex (OSWorld's agent): Relay sends its Chat Completions to Headroom, which forwards them there."""

    behind = f"http://127.0.0.1:{8790 if os.environ.get('RELAY_IMAGE') else port + 20000}/v1" if arm == "headroom" else None
    settings = {"host": HOST, "allow_network": "true", "port": port, "strategy": "compaction" if behind else arm,
                "context_window": window, "upstream_429_wait": UPSTREAM_429_WAIT,
                "event_log": str(home / "events.jsonl"), "cache_path": str(home / "store.json"),
                **({**CAP, "input_budget_limit": window} if window < NEVER and not behind else {}),
                **({"openai_base_url" if headroom_openai else "chatgpt_base_url": behind} if behind else {}),
                **({"trace": str(home / "trace.jsonl")} if os.environ.get("RELAY_TRACE") else {}), **extra}  # (smoke runs)
    if arm == "custom":  # (auto-research: a strategy class from the file in $CB_CUSTOM_STRATEGY, sandboxed: no keys)
        shutil.copy(os.environ["CB_CUSTOM_STRATEGY"], home / "custom_strategy.py")
        (home / "live_ctx").mkdir(mode=0o777, exist_ok=True)
        (home / "live_ctx").chmod(0o1777)
        settings |= {"custom_strategy": str(home / "custom_strategy.py"), "shared_dir": str(home / "live_ctx"),
                     "clm_dir": str(home / "live_ctx")}
        keys = False
    if arm == "clm":
        (home / "live_ctx").mkdir(mode=0o777, exist_ok=True)
        (home / "live_ctx").chmod(0o1777)  # (the task's user writes the model's edits there)
        settings["clm_dir"] = str(home / "live_ctx")
    if arm == "prolong":
        (home / "live_ctx").mkdir(mode=0o777, exist_ok=True)
        (home / "live_ctx").chmod(0o1777)  # (the task's tools read the log there)
        settings["prolong_log"] = str(home / "live_ctx" / "log.jsonl")
    if arm == "acm":
        settings["acm_dir"] = str(home / "acm")
    if arm == "jev":
        settings |= JEV
    image = image or os.environ.get("RELAY_IMAGE")  # (image: this cell's Relay in a container of its own)
    client = {"codex": False, "args": ("--openai-api-url", headroom_openai)} if headroom_openai else {}
    if image:
        settings["host"] = "0.0.0.0"
    (home / "settings.json").write_text(json.dumps(settings, indent=2))
    if image:
        contained = Contained.start(image, port, home, keys=keys)
        if behind:
            headroom(f"{contained.name}-headroom", home / "headroom", beside=contained.name, **client)
            return Beside(contained, f"{contained.name}-headroom")
        return contained
    log = open(home / "relay.log", "a")
    process = subprocess.Popen([sys.executable, "-m", "relay.cli", "serve"], cwd=REPO, stdout=log, stderr=log,
                               env={**os.environ, "RELAY_HOME": str(home), "TIKTOKEN_CACHE_DIR": os.environ.get("TIKTOKEN_CACHE_DIR") or str(home / "tiktoken")})
    for _ in range(100):
        try:
            subprocess.run(["curl", "-sf", f"http://{HOST}:{port}/relay/v1/status"], check=True, capture_output=True)
            if behind:
                headroom(f"relay-headroom-{port}", home / "headroom", port=port + 20000, **client)
                return Beside(process, f"relay-headroom-{port}")
            return process
        except subprocess.CalledProcessError:
            time.sleep(0.2)
    raise RuntimeError(f"Relay for {arm} did not start: see {home / 'relay.log'}")


CODEX_PACKAGE = Path("/usr0/home/weiweis/marl-root/relay-evals-2026-11/codex-0.167.0")


CA_BUNDLE = "/etc/ssl/certs/ca-certificates.crt"
CA_SOURCE = "/usr0/home/weiweis/marl-root/relay-evals-2026-11/ca-bundle-v4.crt"  # (one bundle on every host: sf's, 2026-11-07)


def codex_mounts(package: Path) -> list[dict[str, Any]]:
    """Codex's static package (the release's codex-package-x86_64-unknown-linux-musl) bound read-only where Harbor
    looks for Codex: its version is the pinned one, so Harbor installs and fetches nothing, offline tasks too. With it
    the system's CA bundle, as Harbor's own install leaves one (its curl/nodejs packages bring ca-certificates): an
    image without it (ks-solver-cpp's ubuntu:24.04) has Codex fail its account check at chatgpt.com."""

    pairs = {**{f"bin/{e.name}": f"bin/{e.name}" for e in sorted((package / "bin").iterdir())},
             "codex-resources": "codex-resources", "codex-path": "codex-path", "codex-path/rg": "bin/rg"}
    return [*({"type": "bind", "source": str(package / s), "target": f"/usr/local/{t}", "read_only": True} for s, t in pairs.items()),
            {"type": "bind", "source": CA_SOURCE, "target": CA_BUNDLE, "read_only": True}]


def offline(task: dict[str, Any]) -> bool:
    """The task keeps its agent off the network (Harbor's no-network; LHTB's older allow_internet = false)."""

    agent, environment = task.get("agent", {}), task.get("environment", {})
    return "no-network" in (agent.get("network_mode"), environment.get("network_mode")) or environment.get("allow_internet") is False


def relay_url(process: subprocess.Popen | Contained | Beside, port: int) -> str:
    """Where the task's Codex reaches its Relay: the container's address on the cell's network (what an offline
    task's allowlist names), else the bridge's."""

    process = process.relay if isinstance(process, Beside) else process
    host = HOST
    if isinstance(process, Contained):
        network = os.environ.get("RELAY_NETWORK") or cell_network(port)
        host = subprocess.run(["docker", "inspect", "-f", f'{{{{(index .NetworkSettings.Networks "{network}").IPAddress}}}}',
                               process.name], check=True, capture_output=True, text=True).stdout.strip()
    return f"http://{host}:{port}/backend-api/codex"


def harbor(arm: str, out: Path, dataset: Path, tasks: list[str], auth: Path, window: int, url: str | None,
           concurrent: int, model: str, codex: str, effort: str, seconds: int, official: int = 0,
           package: Path = CODEX_PACKAGE, harbor_bin: str = "harbor", step: int = 0, harness: str = "codex",
           gateway: str | None = None, network: str | None = None) -> subprocess.Popen:
    """One Harbor job of `tasks` for `arm`: one `codex exec` per task, as Harbor's Codex agent runs it, cut off
    inside the container at its time (harbor_codex_timed). The agent's time is the official budget (`official`,
    else the task's own), at most `seconds`. Under LHTB's harness (`harbor_bin` with its drop-in, `step` its
    checkpoint interval) the time goes in calls of at most `step` seconds, a verifier pass between them. `harness`:
    Codex, or OpenCode / Claude Code (harbor_harnesses), Claude Code's model behind `gateway` (Relay's, or its own)."""

    config = out / "codex.toml"
    native = {} if arm == "native_default" else {"model_context_window": window} if url is None else {
        "model_context_window": NEVER, "model_auto_compact_token_limit": NEVER}
    config.write_text(codex_toml(native, PURE_CODEX))
    found = [tomllib.loads((dataset / task / "task.toml").read_text()) for task in tasks]
    budgets = {float(task["agent"]["timeout_sec"]) for task in found}
    if len(budgets) != 1:
        raise ValueError("tasks with different agent timeouts go in separate jobs (the multiplier is per job)")
    budget = budgets.pop()
    given = min(official or budget, seconds) if seconds else official or budget
    agent = {"codex": ["--agent-import-path", "harbor_codex_timed:CodexTimed", "-m", model, "--ak", f"version={codex}",
                       "--ak", f"reasoning_effort={effort}", "--ak", "web_search=disabled", "--ak", f"config={config}"],
             "opencode": ["--agent-import-path", "harbor_harnesses:OpenCodeRelay", "-m", model],
             "claude_code": ["--agent-import-path", "harbor_harnesses:ClaudeCodeRelay", "-m", model.split("/")[-1]]}[harness]
    command = [harbor_bin, "run", "-p", str(dataset), *(x for t in tasks for x in ("-i", t)), *agent,
               "-o", str(out / "jobs"), "--job-name", arm, "-n", str(concurrent), "-y",
               "--agent-timeout-multiplier", str(given / budget)]
    mounts = codex_mounts(package) if harness == "codex" else harness_mounts(harness)
    if arm in ("clm", "prolong", "custom"):
        live = out / "relay" / "live_ctx"
        mounts.append({"type": "bind", "source": str(live), "target": str(live)})
    command += ["--mounts", json.dumps(mounts)]
    if any(offline(task) for task in found):  # (its model alone: its Relay and ChatGPT, where Codex on a ChatGPT login
        # checks the account before a session's first request, whatever endpoint the model is at)
        command += [x for host in (*([urlparse(url).hostname] if url else []), *([urlparse(gateway).hostname] if gateway else []),
                                   "chatgpt.com") for x in ("--allow-agent-host", host)]
    env = {**os.environ, "CODEX_AUTH_JSON_PATH": str(auth), "PYTHONPATH": str(REPO / "evals"), "CODEX_SECONDS": str(int(given))}
    if step:
        env |= {"CODEX_STEP_SECONDS": str(step), "LHTB_CHECKPOINT_INTERVAL_SEC": str(step)}
    if setup := os.environ.get("AGENT_SETUP_TIMEOUT_MULTIPLIER"):  # (a host busy with images)
        command += ["--agent-setup-timeout-multiplier", setup]
    if harness != "codex":
        env |= {"HARNESS_WINDOW": str(window), "HARNESS_EFFORT": effort, "HARNESS_RELAY": "1" if url else ""}
        env["HARNESS_BASE_URL"] = (url.removesuffix("/backend-api/codex") if url else gateway) if harness == "claude_code" else url or ""
        if harness == "opencode":
            env["OPENCODE_AUTH_PATH"] = str(opencode_login(out, auth))
        if network:  # (native Claude Code: its gateway's network)
            env["HARBOR_EXTERNAL_NET"] = network
    if url is not None:
        if harness == "codex":
            env["OPENAI_BASE_URL"] = url
        if os.environ.get("RELAY_IMAGE"):
            env["HARBOR_EXTERNAL_NET"] = os.environ.get("RELAY_NETWORK") or cell_network(int(urlparse(url).port))
    (out / "agent.json").write_text(json.dumps({"harness": harness, "seconds": given, "official": official or budget, "step": step,
                                                "codex": codex, "effort": effort, "model": model, "harbor": harbor_bin,
                                                "url": url, "gateway": gateway, "config": config.read_text()}, indent=1))
    log = open(out / "harbor.log", "a")
    return subprocess.Popen(command, stdout=log, stderr=log, env=env)


def tests(verifier: Path) -> tuple[int, int] | None:
    """Partial credit, as the verifier reported it: its own overall score (`Overall score: N/M`),
    else the tests passed and run, from its CTRF report or its output's per-test lines (Playwright's
    ✓/✘, `[PASS]`/`[FAIL]`) or pytest's summary."""

    output = (verifier / "test-stdout.txt").read_text(errors="replace") if (verifier / "test-stdout.txt").exists() else ""
    if score := re.search(r"Overall score: (\d+)/(\d+)", output):
        return int(score.group(1)), int(score.group(2))
    if (report := verifier / "ctrf.json").exists():
        summary = json.loads(report.read_text())["results"]["summary"]
        return summary["passed"], summary["tests"]
    for passed, failed in ((r"^\s*✓\s+\d+ ", r"^\s*[✘×]\s+\d+ "), (r"^\[PASS\] ", r"^\[FAIL\] ")):
        good, bad = len(re.findall(passed, output, re.M)), len(re.findall(failed, output, re.M))
        if good + bad:
            return good, good + bad
    if counts := re.findall(r"(\d+) (passed|failed)", output.split("\n=")[-1] if output else ""):
        found = {kind: int(n) for n, kind in counts}
        return found.get("passed", 0), found.get("passed", 0) + found.get("failed", 0)
    return None


def trial(path: Path, window: int) -> dict:
    result = json.loads((path / "result.json").read_text())
    reward = ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    sizes, compacted = [], 0
    for rollout in sorted(path.glob("agent/sessions/**/rollout-*.jsonl")):
        for line in rollout.read_text().splitlines():
            event = json.loads(line)
            payload = event.get("payload") or {}
            compacted += event.get("type") == "compacted"
            if payload.get("type") == "token_count" and payload.get("info"):
                sizes.append((payload["info"].get("last_token_usage") or {}).get("input_tokens", 0))
    start, end = (result.get(k) for k in ("started_at", "finished_at"))
    minutes = (_time(end) - _time(start)) / 60 if start and end else None
    error = (result.get("exception_info") or {}).get("exception_type")
    return {"task": path.name.split("__")[0], "reward": reward, "tests": tests(path / "verifier"),
            "minutes": minutes, "requests": len(sizes),
            "max": max(sizes, default=0), "over": sum(s > window for s in sizes),
            "shrank": sum(b < 2 / 3 * a for a, b in zip(sizes, sizes[1:])), "codex_compacted": compacted,
            "error": error}


def _time(stamp: str) -> float:
    from datetime import datetime
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()


def cell(r: dict | None) -> str:
    if r is None:
        return "—"
    notes = [f"{r['minutes']:.0f}m", f"{r['requests']} req", f"max {r['max'] // 1000}k"]
    notes += [f"{r['over']} over"] if r["over"] else []
    notes += [f"shrank {r['shrank']}"]
    notes += [f"codex compacted {r['codex_compacted']}"] if r["codex_compacted"] else []
    notes += [r["error"]] if r["error"] else []
    passed = f" [{r['tests'][0]}/{r['tests'][1]}]" if r["tests"] else ""
    return f"{r['reward']}{passed} ({', '.join(notes)})"


def report(out: Path, window: int) -> None:
    rows = {arm: [trial(p, window) for p in sorted((out / arm / "jobs" / arm).glob("*__*")) if (p / "result.json").exists()]
            for arm in ARMS if (out / arm).exists()}
    tasks = sorted({r["task"] for arm in rows.values() for r in arm})
    print("| task | " + " | ".join(rows) + " |\n|---|" + "---|" * len(rows))
    for task in tasks:
        cells = []
        for arm in rows.values():
            r = next((r for r in arm if r["task"] == task), None)
            cells.append(cell(r))
        print(f"| {task} | " + " | ".join(cells) + " |")
    print("| **score** | " + " | ".join(f"{sum(r['reward'] or 0 for r in arm)}/{len(arm)}" for arm in rows.values()) + " |")
    print("| **partial credit (mean share)** | " + " | ".join(
        f"{sum(r['tests'][0] / r['tests'][1] for r in arm if r['tests']) / max(1, sum(1 for r in arm if r['tests'])):.2f}"
        for arm in rows.values()) + " |")
    for arm in rows:
        events = out / arm / "relay" / "events.jsonl"
        if events.exists():
            print(f"{arm}: Relay changed the context {sum(1 for _ in events.open())} times")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--report", type=Path, help="report on a run's OUT instead")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--tasks", nargs="+", default=TASKS)
    parser.add_argument("--window", type=int, default=128_000)
    parser.add_argument("-n", "--concurrent", type=int, default=2, help="trials at once, per arm")
    parser.add_argument("--port", type=int, default=PORT, help="the first arm's Relay port (one per arm from there)")
    parser.add_argument("--auth", type=Path, default=Path("~/.codex/auth.json"), help="the Codex login to copy")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--codex", default=CODEX, help="Codex's version in the task containers")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--seconds", type=int, default=0, help="at most this agent time on a task (default: the official)")
    parser.add_argument("--official", type=int, default=0, help="the official agent budget, where it is not the task's own")
    parser.add_argument("--package", type=Path, default=CODEX_PACKAGE, help="Codex's static package, bound into the tasks")
    parser.add_argument("--harbor", default="harbor", help="Harbor's executable (LHTB: the one with its drop-in)")
    parser.add_argument("--step", type=int, default=0, help="LHTB's checkpoint interval (with its Harbor)")
    parser.add_argument("--harness", choices=("codex", "opencode", "claude_code"), default="codex",
                        help="the agent: Codex, or OpenCode / Claude Code (harbor_harnesses) on the same login")
    options = parser.parse_args()
    if options.report:
        report(options.report, options.window)
        return 0
    if not (options.dataset and options.out):
        parser.error("--dataset and --out are required to run")
    options.out.mkdir(parents=True, exist_ok=True)
    auth = login(options.out, options.auth)
    relays, jobs = [], []
    try:
        for n, arm in enumerate(options.arms):
            out = options.out / arm
            (out / "relay").mkdir(parents=True, exist_ok=True)
            port, url, gateway, network = options.port + n, None, None, None
            extra: dict[str, Any] = {} if options.harness == "codex" else {"harness": options.harness}
            contained, native = bool(os.environ.get("RELAY_IMAGE")), arm.startswith("native")
            if options.harness == "claude_code":
                # (the strict input counter takes Responses and Chat Completions alone: Anthropic Messages are held at
                # the window by Relay's own estimate)
                extra |= {key: None for key in (*CAP, "input_budget_limit")}
                if not contained:  # (Relay on the host: the gateway published on the bridge, started first)
                    relays.append(Gateway.start(port, out / "gateway", auth, options.model.split("/")[-1], options.effort))
                    gateway = relays[-1].url
                extra["anthropic_base_url"] = gateway or f"http://relay-gw-{port}:4000"  # (else its name on the cell's network)
            if not native:
                relays.append(relay(arm, port, out / "relay", options.window, **extra))
                url = relay_url(relays[-1], port)
            if options.harness == "claude_code" and contained:
                network = os.environ.get("RELAY_NETWORK") or cell_network(port)
                own = native and not os.environ.get("RELAY_NETWORK")
                relays.append(Gateway.start(port, out / "gateway", auth, options.model.split("/")[-1], options.effort,
                                            network, own=own))
                gateway = relays[-1].url
                network = network if native else None  # (a native arm's tasks join it; a Relay arm's join Relay's anyway)
            jobs.append(harbor(arm, out, options.dataset, options.tasks, auth, options.window, url, options.concurrent,
                               options.model, options.codex, options.effort, options.seconds, options.official,
                               options.package, options.harbor, options.step, options.harness, gateway, network))
        return max(job.wait() for job in jobs)
    finally:
        for process in reversed(relays):  # (a gateway before the Relay whose network it is on)
            process.terminate()


if __name__ == "__main__":
    sys.exit(main())

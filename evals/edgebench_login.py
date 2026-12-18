r"""EdgeBench with Codex on a ChatGPT login: one task under one arm, Relay on the host.

`edgebench.py` runs Relay inside the work container, with an API key and SForge's pinned Codex 0.130. This
runs what `terminal_bench.py` runs: any Codex, a login with its refresh token voided, every arm, and a Relay
of its own for each cell on the Docker bridge. A strategy's key and Headroom stay on the host, out of the
agent's reach; a cell's `live_ctx` is mounted into the work container, for the strategies that share files
with the model.

SForge itself runs in a container (`--image`, with SForge installed and the Docker CLI) that drives the
host's Docker. Its judge is started once, and every cell submits to it::

    python evals/edgebench_login.py --judge --work WORK
    python evals/edgebench_login.py --work WORK --out runs/eb/clm/borden_source_inversion --task borden_source_inversion \
        --arm clm --tag v4 --port 9900 [--dry-run]

WORK holds tasks/ (`sforge fetch-tasks`) and logs/, and the task's images are loaded. SForge keeps the agent
going (its stop hook, then `codex exec resume`) and has the judge score the working copy every 30 minutes; the
score is the best of those and of the agent's own submissions (WORK/logs/runs/<run-id>/<task>/final_result.json).

The setting is EdgeBench's own (examples/all-tasks-k8s/experiment-codex.yaml: OFFICIAL, OVERRIDES), but for the
time (--seconds, 2 hours against its 12). Codex is as it ships, with nothing past the task (PURE_CODEX), in every
arm. The tasks here are all offline (`"internet": false`), and SForge keeps them so: the prompt says it, Codex's
web search is off, and the work container reaches its judge and its model's endpoint (SFORGE_AGENT_API_BASE_URL:
the cell's own Relay, or ChatGPT's for the native arms), a Relay arm ChatGPT's too, and nothing else. Codex on a
ChatGPT login checks the account at chatgpt.com (backend-api/wham/accounts/check) before a session's first request,
wherever its model's endpoint is, and fails every turn without it; its model requests still go to the Relay
(--relay-only leaves ChatGPT out, to see that). SForge sets its allowlist as iptables rules on the host, through
sudo; here the same rules are nftables in the work container's own network namespace, set by a helper container
that has NET_ADMIN and nothing else (`nft`), and checked before the agent starts.

A cell's run id is --tag and its arm, and a cell refuses a run id the judge has seen on its task: one run's
history never takes in another's. Every cell starts in a new --out.

Where a firewall keeps containers from reaching the host, --network puts everything on one Docker network, with
RELAY_IMAGE and RELAY_NETWORK set so that each cell's Relay runs in a container there (`terminal_bench.Contained`).

--harness opencode / claude_code: SForge's own agent for it (its OpenCode, kept going by resumes; its Claude Code,
by its stop hook too), the release bound into the work container (terminal_bench's), on the same login: OpenCode
signed in with its own ChatGPT login, Claude Code through the cell's gateway (terminal_bench.Gateway), Relay's
upstream or, native, its endpoint. Relay arms turn the harness's compaction off; native keeps it at --window.

Results: WORK/logs/runs/<run-id>/<task>/ (the judge's), and OUT/relay (Relay's events), OUT/<task>/final (Codex's
rollouts, for the tokens spent).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shlex
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

IMAGE = "marl-sforge:0.1"
JUDGE = "relay-edgebench-judge"
BRIDGE = "172.17.0.1"  # (the host, from a work container: terminal_bench.HOST)
LOGIN_DIR = "/run/codex-login"
CHATGPT = "https://chatgpt.com/backend-api/codex"  # Codex's endpoint on a login (CHATGPT_CODEX_BASE_URL)
NATIVE = ("native", "native_default")
NFT = "harbor-prebuilt:harbor-docker-egress-control-sidecar--"  # nftables, nothing else to run; the tag differs by host
OUTSIDE = ("1.1.1.1", 443)  # an address no cell may reach, tried before the agent starts
# EdgeBench's setting (examples/all-tasks-k8s/experiment-codex.yaml), its 12-hour timeout aside: the defaults,
# and the tasks that change them.
OFFICIAL = {"eval_interval": 1800, "cooldown": 120, "work_cpu": 4, "work_mem": "16g", "judge_cpu": 4, "judge_mem": "8g"}
LEAN = {"work_cpu": 8, "work_mem": "16g", "judge_cpu": 8, "judge_mem": "16g"}
OVERRIDES = {
    "graph_node_classification": {"judge_mem": "16g"}, "dabic_gravity_inversion": {"cooldown": 2160},
    **dict.fromkeys(["schemathesis_config_modernization", "schemathesis_datagen_pipeline",
                     "schemathesis_reporting_observability"], {"cooldown": 216}),
    "smt_solver": {"work_cpu": 16, "work_mem": "16g", "judge_cpu": 16, "judge_mem": "16g"},
    **dict.fromkeys(["carleson_formalization", "combinatorial_games_formalization", "flt_regular_formalization",
                     "lean_analysis_proofs", "new_foundations_consistency", "pfr_formalization",
                     "sphere_eversion_formalization"], LEAN),
    **dict.fromkeys(["anchorhead_text_adventure", "trinity_text_adventure", "tryst_text_adventure"], {"cooldown": 0}),
}


def official(task: str) -> dict:
    return {**OFFICIAL, **OVERRIDES.get(task, {})}


def nft_image() -> str:
    """This host's egress-control helper image, the newest if there are several (EB_NFT_IMAGE: another)."""

    if image := os.environ.get("EB_NFT_IMAGE"):
        return image
    listed = subprocess.run(["docker", "image", "ls", "--format", "{{.CreatedAt}}\t{{.Repository}}:{{.Tag}}"],
                            capture_output=True, text=True, check=True).stdout.splitlines()
    found = sorted(line.split("\t") for line in listed if line.split("\t")[-1].startswith(NFT))
    if not found:
        raise SystemExit(f"no {NFT}* image here: network isolation needs it")
    return found[-1][1]


def nft_rules(allow: list[tuple[str, int]]) -> str:
    """SForge's allowlist (network_isolation.NetworkIsolation) as one nftables transaction for the container's own
    network namespace: loopback, replies, TCP to each (ip, port); the rest dropped, IPv6, DNS and ICMP with it. Docker's
    resolver on a user network (127.0.0.11) is dropped too: it answers for outside names from outside the namespace."""

    return "\n".join(["add table inet sforge_egress", "delete table inet sforge_egress", "table inet sforge_egress {",
                      "  chain output {", "    type filter hook output priority filter; policy drop;",
                      "    ip daddr 127.0.0.11 drop", '    oifname "lo" accept', "    ct state established,related accept",
                      *(f"    ip daddr {ip} tcp dport {port} accept" for ip, port in allow), "    counter drop", "  }", "}", ""])


def nft(image: str, container: str, *args: str, rules: str = "") -> str:
    """`nft` in `container`'s network namespace, from a helper that has NET_ADMIN alone."""

    run = subprocess.run(["docker", "run", "--rm", "-i", "--pull", "never", "--network", f"container:{container}",
                          "--cap-drop", "ALL", "--cap-add", "NET_ADMIN", "--entrypoint", "nft", image, *args],
                         input=rules, capture_output=True, text=True, timeout=120)
    if run.returncode:
        raise RuntimeError(f"nft {' '.join(args)} in {container[:12]}: {run.stderr.strip()}")
    return run.stdout


def allowed(endpoints: list, pinned: list[str] | None) -> list[tuple[str, int]]:
    """SForge's endpoints as (ip, port), and for a hostname the address SForge pinned in /etc/hosts (`pinned`, as
    Docker's ExtraHosts), should it have resolved to others since."""

    hosts = dict(entry.partition(":")[::2] for entry in pinned or [])
    allow = {(e.ip, e.port) for e in endpoints} | {(hosts[e.hostname], e.port) for e in endpoints if e.hostname in hosts}
    if not allow or any(not ip for ip, _ in allow):
        raise RuntimeError(f"network isolation needs every endpoint's address: {endpoints}")
    return sorted(allow)


def isolation_class(image: str) -> type:
    """SForge's network isolation (its NetworkIsolationStrategy), the rules in the work container's namespace, where
    they go with it, instead of the host's; `image` the nft helper's."""

    from sforge.harness.backend.base import NetworkIsolationStrategy

    class Nft(NetworkIsolationStrategy):
        def __init__(self, container, endpoints: list, logger) -> None:  # noqa: ANN001 (as SForge passes them)
            container.reload()
            self.container, self.logger = container, logger
            self.allow = allowed(endpoints, container.attrs["HostConfig"].get("ExtraHosts"))

        def apply(self) -> None:  # (an exception here ends the cell before the agent starts)
            nft(image, self.container.id, "-f", "-", rules=nft_rules(self.allow))

            def reach(ip: str, port: int) -> bool:
                return self.container.exec_run(["timeout", "5", "bash", "-c", f"exec 3<>/dev/tcp/{ip}/{port}"]).exit_code == 0

            if reach(*OUTSIDE) or not all(reach(*endpoint) for endpoint in self.allow):
                raise RuntimeError(f"network isolation does not hold: {OUTSIDE} reachable, or one of {self.allow} not")
            self.logger.info("Network isolation applied (nft; %s reachable, %s not):\n%s", self.allow, OUTSIDE,
                             nft(image, self.container.id, "list", "table", "inet", "sforge_egress"))

        def cleanup(self) -> None:  # (nothing on the host; the drops, while the container still runs: a game's)
            try:
                self.logger.info("nft at the end:\n%s", nft(image, self.container.id, "list", "table", "inet", "sforge_egress"))
            except (RuntimeError, subprocess.TimeoutExpired) as exc:
                self.logger.info("nft at the end: %s", exc)

    return Nft


def sforge(options: argparse.Namespace, name: str, *command: str, detach: bool = False, mounts: tuple[str, ...] = (),
           env: tuple[str, ...] = ()) -> subprocess.Popen:
    socket = os.stat("/var/run/docker.sock").st_gid
    run = ["docker", "run", "--name", name, "--network", options.network or "host", "--user", f"{os.getuid()}:{os.getgid()}",
           "--group-add", str(socket), "-e", "HOME=/sforge", "-v", "/var/run/docker.sock:/var/run/docker.sock",
           "-v", f"{options.work}:/sforge", "-w", "/sforge", *("-d" if detach else "--rm",)]
    for mount in mounts:
        run += ["-v", mount]
    for pair in env:
        run += ["-e", pair]
    return subprocess.Popen([*run, options.image, *command])


def judge(options: argparse.Namespace) -> int:
    (options.work / "logs").mkdir(exist_ok=True)
    return sforge(options, JUDGE, "sforge", "--tasks-dir", "/sforge/tasks", "--log-dir", "/sforge/logs", "serve",
                  "--host", "0.0.0.0" if options.network else BRIDGE, "--port", str(options.judge_port), detach=True).wait()


def judge_host(options: argparse.Namespace) -> str:
    """The judge's address for a work container: the bridge's, or on --network the judge container's own there (a
    name would need Docker's resolver, which the isolation drops)."""

    if not options.network:
        return BRIDGE
    return subprocess.run(["docker", "inspect", "-f", f'{{{{(index .NetworkSettings.Networks "{options.network}").IPAddress}}}}', JUDGE],
                          capture_output=True, text=True, check=True).stdout.strip()


def container_name(name: str) -> str:
    """Docker's 63 characters: a longer name keeps its head and a digest of the whole (cut short, two cells of a long task
    name lost the run id that tells them apart and collided, 11-24)."""

    import hashlib
    return name if len(name) <= 63 else f"{name[:54]}-{hashlib.sha1(name.encode()).hexdigest()[:8]}"


def cell(options: argparse.Namespace) -> int:
    from evals.terminal_bench import (CAP, NEVER, PURE_CODEX, Gateway, cell_network, codex_toml, login, opencode_login,
                                      relay, relay_url)

    out = options.out.resolve()
    run_id = f"{options.tag}-{options.arm}"
    seen = options.work / "logs" / "runs" / run_id / options.task
    if seen.exists():
        raise SystemExit(f"{seen} exists: the judge has seen {run_id} on {options.task}; take a new --tag")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: every cell starts in a new directory")
    native = options.arm in NATIVE
    image = nft_image()
    if not options.dry_run:
        (out / "relay").mkdir(parents=True, exist_ok=True)
        (out / "login").mkdir(exist_ok=True)
    harness, gateway, extra = options.harness, None, {}
    if harness != "codex":
        extra["harness"] = harness
    if not options.dry_run:
        login(out / "login", options.auth)
    if harness == "claude_code" and not options.dry_run:  # (as terminal_bench: the gateway first, Relay's upstream)
        network = options.network or (os.environ.get("RELAY_NETWORK") if os.environ.get("RELAY_IMAGE") else None)
        gateway = Gateway.start(options.port, out / "gateway", out / "login" / "auth.json", options.model, options.effort, network)
        extra |= {"anthropic_base_url": gateway.url, **{key: None for key in (*CAP, "input_budget_limit")}}
    server = None if native or options.dry_run else relay(options.arm, options.port, out / "relay", options.window, **extra)
    try:
        url = (CHATGPT if native else  # (RELAY_PUBLISH: a contained Relay, e.g. a custom strategy's sandbox, published on
               # the bridge, reached where a host Relay would be)
               f"http://{BRIDGE}:{options.port}/backend-api/codex" if server and os.environ.get("RELAY_PUBLISH") else
               relay_url(server, options.port) if server else  # (a dry run: where it would be)
               f"http://{cell_network(options.port) if options.network else BRIDGE}:{options.port}/backend-api/codex")
        if harness == "claude_code":
            url = gateway.url if native else url.removesuffix("/backend-api/codex")
        if harness == "opencode" and not options.dry_run:
            opencode_login(out / "login", out / "login" / "auth.json")
        config = codex_toml(PURE_CODEX, {"model": options.model, "cli_auth_credentials_store": "file", **(
            {} if options.arm == "native_default" else {"model_context_window": options.window} if native else
            {"model_context_window": NEVER, "model_auto_compact_token_limit": NEVER, "openai_base_url": url})})
        command = ["python", "/relay/evals/edgebench_login.py", "--inside", "--work", "/sforge", "--out", str(out),
                   "--task", options.task, "--arm", options.arm, "--tag", options.tag, "--seconds", str(options.seconds),
                   "--model", options.model, "--effort", options.effort, "--codex", options.codex, "--judge-port",
                   str(options.judge_port), "--judge-host", judge_host(options), "--nft-image", image,
                   *(["--network", options.network] if options.network else []), *(["--relay-only"] if options.relay_only else []),
                   "--harness", harness, "--window", str(options.window)]
        env = (f"SFORGE_AGENT_API_KEY={'sk-relay-eval' if harness == 'claude_code' else 'unused'}", f"SFORGE_AGENT_API_BASE_URL={url}")
        if options.dry_run:
            print(f"run id {run_id}\nendpoint {url}\nnft image {image}\nEdgeBench's setting {official(options.task)}, "
                  f"{options.seconds} s\n--- config.toml\n{config}---\nenv {' '.join(env)}\ncommand {shlex.join(command)}", flush=True)
            return sforge(options, f"sforge-dry-{options.task}-{run_id}"[:63], *command, "--dry-run",
                          mounts=(f"{REPO}:/relay:ro",), env=env).wait()
        (out / "login" / "config.toml").write_text(config)
        return sforge(options, container_name(f"sforge-cell-{options.task}-{run_id}"), *command, mounts=(f"{REPO}:/relay:ro", f"{out}:{out}"),
                      env=env).wait()
    finally:
        if server:
            server.terminate()
        if gateway:
            gateway.terminate()


def inside(options: argparse.Namespace) -> int:
    """In SForge's image: its agent, on a login, with what the cell shares mounted into the work container, and its
    network isolation as nftables."""

    from docker.models.containers import ContainerCollection
    from sforge.cli import main
    from sforge.harness import network_isolation as isolation
    from sforge.harness.agent import factory
    from sforge.harness.agent.codex import CodexAgent
    from sforge.harness.backend.docker_backend import DockerBackend

    from evals.edgebench import collect_before_cleanup

    out = options.out
    live = out / "relay" / "live_ctx"
    volumes = {str(out / "login"): {"bind": LOGIN_DIR, "mode": "ro"}}
    if options.arm in ("clm", "prolong", "custom"):
        volumes[str(live)] = {"bind": str(live), "mode": "rw"}

    class CodexLogin(CodexAgent):
        name = "codex-login"
        install_cmds = [CodexAgent.install_cmds[0], f"sudo -E npm install -g @openai/codex@{options.codex}",
                        f"mkdir -p ~/.codex && sudo cp {LOGIN_DIR}/auth.json {LOGIN_DIR}/config.toml ~/.codex/ && "
                        'sudo chown -R "$(id -u):$(id -g)" ~/.codex && chmod 600 ~/.codex/auth.json']

        def augment_env(self, env: dict[str, str], model: str | None) -> None:
            env.pop("OPENAI_API_KEY", None)  # (the login it is)

    from evals.terminal_bench import harness_mounts

    for mount in [] if options.harness == "codex" else harness_mounts(options.harness):
        volumes[mount["source"]] = {"bind": mount["target"], "mode": "ro"}
    relayed = options.arm not in NATIVE

    from sforge.harness.agent.claude_code import ClaudeCodeAgent
    from sforge.harness.agent.opencode import OpenCodeAgent

    class OpenCodeLogin(OpenCodeAgent):  # (SForge's, its release bound in, signed in with OpenCode's own ChatGPT login)
        name = "opencode-login"
        install_cmds = ["mkdir -p ~/.local/share/opencode && sudo cp /run/codex-login/opencode-auth.json "
                        "~/.local/share/opencode/auth.json && sudo chown -R \"$(id -u):$(id -g)\" ~/.local/share/opencode && "
                        "chmod 600 ~/.local/share/opencode/auth.json && opencode --version"]

        def augment_env(self, env: dict[str, str], model: str | None) -> None:
            super().augment_env(env, model)
            qualified = f"openai/{options.model}"  # (SForge's config, for this model on OpenCode's ChatGPT login)
            config = {**json.loads(env["OPENCODE_CONFIG_CONTENT"]), "model": qualified, "small_model": qualified}
            entry = {"options": {"reasoningEffort": options.effort}}
            provider: dict = {"models": {options.model: entry}}
            if relayed:  # (Relay's Responses endpoint as it is, no /v1)
                provider["options"] = {"baseURL": self._config.agent_api_base_url}
                config["compaction"] = {"auto": False, "prune": False}
            else:
                entry["limit"] = {"context": options.window, "output": 32_000}
            config["provider"] = {"openai": provider}
            env["OPENCODE_CONFIG_CONTENT"] = json.dumps(config)
            env["OPENCODE_DISABLE_MODELS_FETCH"] = "1"
            env.pop("ANTHROPIC_API_KEY", None)

    class ClaudeCodeLogin(ClaudeCodeAgent):  # (SForge's, its release bound in, through the cell's gateway)
        name = "claude-code-login"
        install_cmds = ["claude --version"]

        def augment_env(self, env: dict[str, str], model: str | None) -> None:
            super().augment_env(env, model)
            env |= {"DISABLE_AUTOUPDATER": "1", "DISABLE_TELEMETRY": "1", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                    "CLAUDE_CODE_MAX_RETRIES": "20", "API_TIMEOUT_MS": "1800000"}
            if relayed:
                env["DISABLE_AUTO_COMPACT"] = "1"  # (as `relay install` sets it)
            else:
                env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] = str(options.window)

    Nft = isolation_class(options.nft_image)
    also = [] if options.relay_only or options.arm in NATIVE or options.harness != "codex" else [CHATGPT]  # (Codex's account
    # check on a login)
    pins = {host: isolation.resolve_hostname(host, logging.getLogger("edgebench"))[0] for host in (urlparse(u).hostname for u in also)}

    def isolate(self, handle, endpoints, logger):  # noqa: ANN001, ANN202 (as SForge passes them)
        gateway = self.get_container_gateway_ip(handle) or ""
        return Nft(self._raw(handle), [*endpoints, *(e for u in also for e in isolation.build_allowed_endpoints(u, None, gateway, logger))], logger)

    DockerBackend.create_network_isolation = isolate
    isolation.check_iptables_permission = lambda: True  # (SForge's preflight, for its sudo iptables)
    isolation.cleanup_stale_chains = lambda logger: None  # (its iptables chains, which these runs never make)
    create = ContainerCollection.create

    def mounted(self, image, command=None, **kwargs):  # noqa: ANN001, ANN202 (as docker-py takes them)
        if str(kwargs.get("name", "")).startswith("sforge.run."):
            kwargs["volumes"] = volumes
            kwargs["extra_hosts"] = {**(kwargs.get("extra_hosts") or {}), **pins}  # (as SForge pins the API's host)
            if options.network:
                kwargs["network"] = options.network
        return create(self, image, command, **kwargs)

    ContainerCollection.create = mounted
    factory._REGISTRY |= {"codex-login": CodexLogin, "opencode-login": OpenCodeLogin, "claude-code-login": ClaudeCodeLogin}
    agent = {"codex": "codex-login", "opencode": "opencode-login", "claude_code": "claude-code-login"}[options.harness]
    model = f"openai/{options.model}" if options.harness == "opencode" else options.model
    run_id = f"{options.tag}-{options.arm}"
    knobs = official(options.task)
    judge_url = f"http://{options.judge_host}:{options.judge_port}"
    sys.argv = ["sforge", "--tasks-dir", "/sforge/tasks", "--log-dir", "/sforge/logs", "run", "--backend", "docker",
                "--agent", agent, "--model", model, "--effort", options.effort, "--timeout", str(options.seconds),
                "--eval-interval", str(knobs["eval_interval"]), "--submission-cooldown", str(knobs["cooldown"]),
                "--work-cpu-limit", str(knobs["work_cpu"]), "--work-mem-limit", knobs["work_mem"],
                "--judge-cpu-limit", str(knobs["judge_cpu"]), "--judge-mem-limit", knobs["judge_mem"],
                "--run-id", run_id, "--task", options.task, "--judge-url", judge_url, "--stagger", "0"]
    if options.dry_run:
        return dry(options, factory._REGISTRY[agent], judge_url, also)
    collect_before_cleanup(run_id, out)
    return main()


def dry(options: argparse.Namespace, agent_class: type, judge_url: str, also: list[str]) -> int:
    """What SForge makes of this cell, without running it."""

    from sforge.harness.benchmark import load_benchmark
    from sforge.harness.config import load_config
    from sforge.harness.evolve_scripts import generate_evolve_prompt, generate_game_prompt
    from sforge.harness.network_isolation import build_allowed_endpoints
    from sforge.harness.run_agent import _build_agent_env
    from sforge.harness.task_spec import make_task_spec

    spec = make_task_spec(Path(f"/sforge/tasks/{options.task}.json"), load_benchmark(Path("/sforge/tasks")))
    config = load_config()
    config.agent_effort = options.effort
    agent = agent_class(config)
    prompt = (generate_game_prompt(spec.work.agent_query, internet=spec.internet) if spec.game_mode else
              generate_evolve_prompt(spec.work.agent_query, submit_paths=spec.submit_paths, internet=spec.internet,
                                     submission_cooldown=official(options.task)["cooldown"]))
    print(f"sforge {shlex.join(sys.argv[1:])}\ntask internet {spec.internet}, game {spec.game_mode}\n"
          f"API base (allowlisted) {config.agent_api_base_url}\nagent env {_build_agent_env(agent, options.model)}\n"
          f"run {agent.format_run_cmd('/tmp/agent_prompt.md', internet=spec.internet)}\n"
          f"resume {agent.format_run_cmd('/tmp/agent_prompt.md', internet=spec.internet, resume=True)}\n"
          f"prompt says offline: {'NO internet access' in prompt}; cooldown line: "
          f"{next((line for line in prompt.splitlines() if 'minimum interval' in line), None)}")
    try:
        endpoints = [*build_allowed_endpoints(judge_url, config.agent_api_base_url, "<gateway>", logging.getLogger("dry")),
                     *(e for u in also for e in build_allowed_endpoints(u, None, "<gateway>", logging.getLogger("dry")))]
        print(f"nft rules for this host's resolution (the cell adds the address SForge pins):\n{nft_rules(allowed(endpoints, []))}")
    except RuntimeError as exc:
        print(f"endpoints not resolvable before the cell starts its Relay: {exc}")
    return 0


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", type=Path, required=True, help="SForge's directory: tasks/ and logs/")
    parser.add_argument("--judge", action="store_true", help="start the judge and stop")
    parser.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--nft-image", help=argparse.SUPPRESS)
    parser.add_argument("--judge-host", help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--task")
    parser.add_argument("--arm", default="compaction")
    parser.add_argument("--tag", help="the run id's prefix, one the judge has not seen")
    parser.add_argument("--port", type=int, default=9900, help="this cell's Relay")
    parser.add_argument("--judge-port", type=int, default=8095)
    parser.add_argument("--window", type=int, default=128_000)
    parser.add_argument("--seconds", type=int, default=7200, help="the agent's time")
    parser.add_argument("--model", default="gpt-6-luna")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--codex", default="0.167.0")
    parser.add_argument("--auth", type=Path, default=Path("~/.codex/auth.json"), help="the login, whose refresh token is voided")
    parser.add_argument("--image", default=IMAGE)
    parser.add_argument("--network", help="one Docker network for everything, where containers cannot reach the host")
    parser.add_argument("--relay-only", action="store_true",
                        help="a Relay arm's agent reaches its Relay alone, not ChatGPT's endpoint: Codex on a login then fails "
                             "its account check (backend-api/wham/accounts/check), every turn; for showing that only")
    parser.add_argument("--harness", choices=("codex", "opencode", "claude_code"), default="codex")
    parser.add_argument("--dry-run", action="store_true", help="print what the cell would run, and what SForge makes of it")
    options = parser.parse_args()
    if not options.judge and not (options.out and options.task and options.tag):
        parser.error("a cell takes --out, --task and --tag")
    return options


if __name__ == "__main__":
    options = arguments()
    options.work = options.work.resolve()
    sys.exit(judge(options) if options.judge else inside(options) if options.inside else cell(options))

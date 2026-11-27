"""Relay inside the solver container of CLE-Lite, and the Codex configuration that reaches it.

    codex -> relay 127.0.0.1:8787/v1 -> CONNECT proxy -> the inference gateway

This module is the documented reference for that integration, not the copy that executes: the code
that actually runs is CLE-Lite's own runtime/cle_relay.py, which is this file's body, plus the four
harness edits given under "Wiring it into the harness" below. Everything here is importable and
correct, but importing it from the Relay repository runs nothing by itself. The default upstream in
RELAY_BASE_URL is deliberately a specific private gateway rather than a placeholder, because it is
the one host CLE-Lite's CONNECT proxy allows; override it with CLE_RELAY_BASE_URL elsewhere.

CLE-Lite (Continual Learning Exam Lite) is a private benchmark of twenty role-play office tasks
run back to back as one stream. Each task has five levels, t1..t5; a level is cleared only when
every rubric check on it passes, and the first failed level ends that task, so the levels above it
are never reached. Under trial 2 a failed submission is returned to the solver with the names of
the rubric categories it failed and it gets exactly one resubmission. The solver is a Codex CLI
0.160 running inside the task's own Harbor 0.22 container; a separate judge model grades the frozen
submission and is no concern of Relay's. What makes the exam continual is that the solver's Codex
thread and its /app/cle-memory directory are carried from one task to the next, so whatever the
agent learned in task 3 is available in task 17 — and that is also why anything Relay accumulates
has to survive the same way.

Relay runs inside the solver container, not on the host. Two reasons, both hard. The clm and
prolong strategies keep a live context directory that the model edits through the agent's own shell
tools, so Relay and the agent must share one filesystem and one user; a host-side Relay would be
editing files the agent cannot see. And the task container sits on an internal network whose only
exit is a CONNECT-only proxy to a single inference host, so a container cannot reach a Relay on the
host anyway. Relay listens on 127.0.0.1:8787 and forwards upstream through the same proxy the
solver would otherwise have used directly.

Relay gets into that container without a package index. Build the Relay wheel from this checkout
and collect its dependencies for the task image's Linux platform and CPython 3.12, as shown in
`evals/cle.py`. Harbor's `upload_dir` copies the wheel directory through Docker. The adapter
requires exactly one Relay wheel and installs it by its path with `--no-index` and
`--force-reinstall`, so an existing install cannot take precedence.

Each of the twenty tasks gets a fresh container, so Relay's state is moved by hand. When a task
ends, `export()` waits for graceful shutdown, hashes the files in the container, and downloads and
verifies them before publishing the snapshot. It returns {relative path: sha256}. The stream
writes that into final_state['relay'] = {dir, strategy, files}; the next task re-hashes the
directory before `restore()` uploads it. The prefix store keeps its contents in JSON and uses a
secret to derive the keys. Carry the generated store.json.secret with store.json, or configure the
same cache_secret for both tasks. If Relay has recorded no context yet, there may be no store.json.
cache_ttl_seconds is raised to 30 days because a stream runs for days and Relay's 6 h default would
silently drop a context stored by an earlier task. compact_min_gain is 0 because the `freed` figure
counts an item's text and not its opaque part, so a context dominated by encrypted reasoning can sit
above any positive threshold and never compact at all.

Pointing Codex at Relay takes a second provider rather than a setting. Codex 0.160's built-in
"openai" provider cannot be overridden from config, so `solver_codex_config()` declares a provider
of its own (id "openai-relay") and selects it with model_provider. Each field is there for a
reason. wire_api is "responses" because the "chat" wire API was removed in 0.160.
supports_websockets must be false: the upstream gateway in front of these models answers a
websocket upgrade with a plain HTTP 200 instead of refusing it, and Codex reads that as a retryable
failure and retries the upgrade forever, hanging the run. (Relay's own proxy does refuse upgrades,
and relay/harnesses/codex.py already writes this same field when it installs itself into Codex; the
field is set here because this config is built by hand rather than by `relay install`.)
requires_openai_auth is true and the key comes from auth.json. The features block turns off
plugins, apps, multi_agent, js_repl, shell_snapshot, hooks,
the browser and computer-use entries and in_app_browser, and sets skip_host_skill_discovery,
because Codex 0.160 otherwise probes chatgpt.com for plugin and skill catalogs at startup and stalls
on a network that cannot reach it.

The model catalog exists to stop Codex compacting itself. Codex compacts at 90% of the context
window it believes in; for a model slug it does not know it assumes 272k and clamps configured
values to that, so its own compaction fires at 244,800 tokens and any Relay strategy with a higher
threshold would never be the thing under test. Handing Codex `-c model_catalog_json=PATH` with an
entry whose context_window and max_context_window are enormous (1e8) puts 90% out of reach, and
Relay becomes the only thing that compacts. CLE-Lite's codex_model_catalog.json is exactly the
gpt-6-luna entry extracted from the Codex 0.160 binary's compiled-in catalog with those two fields
overwritten.

    WARNING: that catalog holds one slug. Running a relay arm with a different solver model
    (CLE_SOLVER_MODEL=gpt-6-sol, say) hands Codex a catalog that does not contain the model being
    run; Codex falls back to 272k and its own compaction fires at 244,800 again, so the run measures
    Relay and Codex compaction together and is not a clean arm. Rebuild the catalog for whichever
    slug you are running — the binary's catalog is at
    .cle-tools/lib/node_modules/@openai/codex/node_modules/@openai/codex-linux-x64/vendor/
    x86_64-unknown-linux-musl/bin/codex, and each entry is a 49-field JSON object found by
    brace-balancing out from its "slug" key.

Environment variables, all optional; with CLE_RELAY_STRATEGY unset nothing here happens at all and
the solver talks to the gateway directly:

    CLE_RELAY_STRATEGY     the Relay strategy to run (compaction, clm, folding, prolong, acm, ace,
                           selfcompact, autocompact, mem1, rlm, rlm_persistent); unset = no Relay
    CLE_RELAY_SETTINGS     JSON merged last into Relay's settings.json. This is where a strategy's
                           own knobs go, e.g. '{"compact_threshold":30000}' for compaction or
                           '{"clm_budget":30000}' for clm; the directory settings each strategy
                           needs (clm_dir, acm_dir, prolong_log, ace_playbook) are already set below
    CLE_RELAY_WINDOW       context_window Relay budgets against. run_stream.sh passes 272000, the
                           real window of these models; unset, Relay falls back to its own provider
                           table for the model
    CLE_RELAY_CATALOG      host path of the Codex model catalog to upload. run_stream.sh defaults it
                           to CLE-Lite/codex_model_catalog.json whenever a strategy is given, so a
                           stream arm normally has one; unset means no catalog, and Codex keeps its
                           own compaction at 244,800
    CLE_RELAY_WHEELS       host directory of the offline wheels. The default is the `relay-wheels`
                           sibling of this file's parent directory, which resolves to
                           CLE-Lite/relay-wheels for the copy that lives in CLE-Lite/runtime/; set
                           it explicitly anywhere else
    CLE_RELAY_BASE_URL     the upstream Relay forwards to; must be the host the container's CONNECT
                           proxy allows
    CLE_RELAY_PROVIDER_ID  the id of the Codex provider declared below

All of these are read when this module is imported, except CLE_RELAY_STRATEGY; set them before the
harness imports it.

Entry points on the CLE-Lite side: `./run_stream.sh <trial> <task-list.json> [strategy
[settings-json]]` for the whole stream (no strategy argument = plain Codex with its own compaction
and no Relay at all), writing to /ram/tmp/cle-results/<name>/; and `./run_008_relay.sh <strategy>
[settings-json]` for a single smoke run of task 008 alone, writing to
CLE-Lite/results/008-<strategy>-<MMDD-HHMM>/. The task list is a JSON object with a "tasks" array,
one {"bundle": ..., "env": ...} per task, in the order they are to be run. make_curves.py turns
either kind of results directory into completion and soft-score curves.

What has actually been run, honestly: no Relay strategy has yet completed the twenty-task stream.
On 2026-11-05 clm ran a two-task stream (008 then 019) at trial 2 to completion and cleared no level
at all (completion 0/10). The same day, single-task smoke runs on task 008 exercised compaction, clm
and folding; only the folding one got through all five levels, failing every one, while the other
two ended in harness errors. On 2026-11-06 a compaction arm on gpt-6-luna reached 7 of 20 tasks on
the full list before being stopped. Both the two-task clm stream and that compaction arm kept their
results on tmpfs and lost them to a reboot, so only hand-noted scores survive. A clm arm on gpt-6-sol
was started on 2026-11-27 and stopped within minutes, before any task produced a result — and it
would in any case have hit the catalog-slug warning above. prolong and the remaining strategies are
wired through the same switch and have never been run here at all. The only twenty-task streams that
have ever completed are plain arms with no Relay in the path: gpt-6-sol ran the full twenty, and a
gpt-6-luna arm was stopped at 9 of 20. Read any strategy-versus-plain comparison with that in mind.

CLE-Lite carries its own copy of this logic as runtime/cle_relay.py, together with four hook sites
in runtime/cle_harbor.py, all four given in full under "Wiring it into the harness" below. This file
is the documented reference for that code: it is the same adapter, and it is the thing to read when
wiring Relay into a harness of this shape.

Wiring it into the harness
--------------------------
The adapter is inert on its own. Four edits in the harness drive it, and they are the whole
integration; CLE-Lite makes them in runtime/cle_harbor.py. `environment` below is Harbor's per-task
environment object, `results` the host directory for this task's artifacts, and `initial_state` the
record the previous task returned.

1. Import it, beside the harness's other runtime imports:

       import cle_relay

2. Wrap the harness's own Codex config before the executor is built. CLE-Lite's Harbor trial
   config carries the config dict as agent.kwargs.config, which Harbor renders into the
   container's Codex config; the sealed baseline it starts from is the task's own CODEX_CONFIG:

       config = {..., 'agent': {'name': 'codex', 'model_name': args.model,
                                'kwargs': {'web_search': 'disabled',
                                           'config': solver_codex_config(codex_config.CODEX_CONFIG)},
                                'env': {'CODEX_AUTH_JSON_PATH': str(args.codex_auth.resolve())}}, ...}

   so `base` in solver_codex_config() is that sealed dict and the merged result reaches Codex as
   its config, model_catalog_json included — there is no separate `-c` argument to pass.

3. Start Relay in the fresh container, after any carried state has been checked and before the
   solver runs; collect its logs when the task's levels are done:

       if cle_relay.strategy():
           carried = None
           if initial_state and initial_state.get('relay'):
               carried = Path(initial_state['relay']['dir'])
               actual = {p.relative_to(carried).as_posix(): sha256(p)
                         for p in carried.rglob('*') if p.is_file()}
               if actual != initial_state['relay']['files']:
                   raise RuntimeError('Previous task Relay state changed')
           state['relay'] = {'strategy': cle_relay.strategy(), 'restored': bool(carried),
                             'status': await cle_relay.start(environment, RELAY_BASE_URL,
                                                             results, carried,
                                                             model=args.model)}
       ...                      # the solver runs and every level is graded
       if cle_relay.strategy():
           await cle_relay.collect(environment, results)

   The hash comparison lives here, in the caller, not in restore(): the harness is what holds the
   previous task's record, and refusing early is the point. restore() itself only uploads.

4. Export Relay's state while the container is still alive, as part of whatever the harness hands
   to the next task. export() handles graceful shutdown before copying the state:

       relay_state = None
       if cle_relay.strategy():
           relay_dir = saved / 'relay-state'
           relay_state = {'dir': str(relay_dir), 'strategy': cle_relay.strategy(),
                          'files': await cle_relay.export(environment, relay_dir)}
       return {..., 'relay': relay_state, ...}

The lifecycle, in order: create the container, start(..., carried, model), run and grade the
solver, collect(), export(), tear the container down. Skip those Relay calls when
CLE_RELAY_STRATEGY is unset. collect() saves diagnostic copies. export() confirms the server has
shut down and verifies the carried snapshot against hashes from the container. A shutdown or
transfer failure aborts the handoff before the next task can use the snapshot.

What the environment object must provide
----------------------------------------
The adapter uses these five environment methods and Linux process information inside the task
container:

    await environment.exec(command, timeout_sec=...)   -> result with .return_code, .stdout, .stderr
    await environment.upload_file(host_path, container_path)
    await environment.upload_dir(host_dir, container_dir)     # contents of host_dir land IN
    await environment.download_file(container_path, host_path) # container_dir, not as a subdirectory
    await environment.download_dir(container_dir, host_dir)

Egress and credentials, neither of which this module configures
---------------------------------------------------------------
Both come from the task's own container, already set up before Relay starts. The task's
docker-compose gives the solver service HTTP_PROXY, HTTPS_PROXY and ALL_PROXY pointing at its
CONNECT-only sidecar (`http://inference_proxy:3128`), and NO_PROXY of
`localhost,127.0.0.1,inference_proxy` — which is exactly why Codex's call to Relay on 127.0.0.1 is
not itself proxied, while Relay's own call upstream is. Relay is launched with plain nohup and
inherits all of it; there is no proxy setting in settings.json and none is wanted. The sidecar
allows CONNECT to one host, named in its CLE_INFERENCE_HOSTS build argument, which CLE-Lite rewrites
to its own gateway (see runtime/cle_variant.py) — so CLE_RELAY_BASE_URL must name that same host or
the proxy refuses the tunnel. For credentials, Relay holds none: Harbor provisions Codex's
auth.json in the container from CODEX_AUTH_JSON_PATH, Codex sends that key as its Authorization
header, and Relay forwards the header upstream unchanged (it also keys its prefix store by it).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import shlex
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

PORT = 8787
DEFAULT_MODEL = "gpt-6-luna"
HOME = "/root/.relay"  # the container runs as root, so Relay's home and the strategy dirs are under /root
PID_FILE = f"{HOME}/serve.pid"
SERVE_LOG = f"{HOME}/serve.log"
# The `relay-wheels` sibling of this file's parent directory: CLE-Lite/relay-wheels for the copy
# that runs, which lives in CLE-Lite/runtime/. Read from anywhere else, set CLE_RELAY_WHEELS.
WHEELS = Path(os.environ.get("CLE_RELAY_WHEELS", Path(__file__).resolve().parent.parent / "relay-wheels"))
CATALOG = Path(os.environ["CLE_RELAY_CATALOG"]) if os.environ.get("CLE_RELAY_CATALOG") else None
CATALOG_IN_CONTAINER = "/root/codex_model_catalog.json"

# The upstream the container reaches through its CONNECT-only proxy, and the id of the provider
# declared for Codex. The built-in "openai" provider cannot be overridden, hence a second one.
RELAY_BASE_URL = os.environ.get("CLE_RELAY_BASE_URL", "https://llm-center.modelbest.cn/llm/v1")
RELAY_PROVIDER_ID = os.environ.get("CLE_RELAY_PROVIDER_ID", "openai-relay")


def strategy() -> str | None:
    """The Relay strategy for this run, or None for a plain Codex arm."""

    return os.environ.get("CLE_RELAY_STRATEGY") or None


def local_base_url() -> str:
    return f"http://127.0.0.1:{layout()['port']}/v1"


def settings(upstream: str) -> dict:
    """settings.json for Relay: CLE_RELAY_SETTINGS (JSON) is merged last."""

    merged = {
        "port": PORT, "strategy": strategy(), "openai_base_url": upstream,
        "cache_path": f"{HOME}/store.json", "event_log": f"{HOME}/events.jsonl",
        # a stream spans many hours and tasks; the default 6 h TTL would drop the stored contexts
        "cache_ttl_seconds": 30 * 24 * 3600, "cache_max_entries": 100000,
        # `freed` counts item text only; 0 avoids a silent no-op when encrypted reasoning dominates.
        "compact_min_gain": 0,
        "clm_dir": "/root/.live_ctx", "acm_dir": "/root/.acm",
        "prolong_log": "/root/.prolong/log.jsonl", "ace_playbook": f"{HOME}/ace_playbook.md"}
    if os.environ.get("CLE_RELAY_WINDOW"):
        # The window Relay budgets against. It is not the catalog's 1e8: the catalog only lifts
        # Codex's own compaction out of reach, Relay still has to budget against the real model.
        merged["context_window"] = int(os.environ["CLE_RELAY_WINDOW"])
    if os.environ.get("CLE_RELAY_SETTINGS"):
        merged.update(json.loads(os.environ["CLE_RELAY_SETTINGS"]))
    return merged


def solver_codex_config(base: dict) -> dict:
    """Extend the harness's sealed Codex config with the relay provider and the offline features.

    Codex 0.160 probes chatgpt.com for plugin and skill catalogs unless the features below are
    disabled, which stalls on a network that cannot reach it. The websocket field is not cosmetic:
    the upstream gateway answers a wss upgrade with a plain 200 instead of refusing it, and Codex
    then retries the upgrade forever. (Relay itself refuses upgrades properly, with a 426; it is
    the gateway behind it that does not, and Codex reaches that gateway on the plain arm.)
    """

    # With a Relay strategy selected, Codex talks to the in-container Relay, which forwards upstream.
    base_url = local_base_url() if strategy() else RELAY_BASE_URL
    # Only worth passing when Relay is in the loop: it is what keeps Codex from compacting first.
    extra = {"model_catalog_json": CATALOG_IN_CONTAINER} if strategy() and CATALOG else {}
    return {**base, **extra,
            "model_provider": RELAY_PROVIDER_ID,
            "model_providers": {RELAY_PROVIDER_ID: {
                "name": "inference relay", "base_url": base_url,
                "wire_api": "responses",  # "chat" was removed in Codex 0.160
                "requires_openai_auth": True,  # the key comes from auth.json
                "supports_websockets": False}},
            "features": {**base.get("features", {}),
                         "plugins": False, "apps": False, "multi_agent": False,
                         "js_repl": False, "shell_snapshot": False, "hooks": False,
                         "browser_use": False, "browser_use_external": False,
                         "computer_use": False, "in_app_browser": False,
                         "skip_host_skill_discovery": True}}


def _setting_text(merged: dict, name: str, default: str = "") -> str:
    value = merged.get(name)
    if value is None:
        return default
    return json.dumps(value) if isinstance(value, (dict, list, bool)) else str(value)


def layout(merged: dict | None = None) -> dict:
    """Map names in the exported directory to the effective paths inside the container."""

    merged = settings("") if merged is None else merged
    port = int(_setting_text(merged, "port", str(PORT)))
    root = PurePosixPath("/root")
    cache = _setting_text(merged, "cache_path", f"{HOME}/store-{port}.json")
    playbook = _setting_text(merged, "ace_playbook") or f"{HOME}/ace_playbook.md"
    files = {"ace_playbook.md": str(root / playbook)}
    if cache.strip().lower() not in {"", "off", "none", "memory"}:
        files["store.json"] = str(root / cache)
        if not _setting_text(merged, "cache_secret"):
            files["store.json.secret"] = files["store.json"] + ".secret"
    prolong = root / _setting_text(merged, "prolong_log", "/tmp/.prolong/log.jsonl")
    files[f"prolong/{prolong.name}"] = str(prolong)
    return {
        "port": port,
        "files": files,
        "dirs": {"live_ctx": str(root / _setting_text(merged, "clm_dir", "/tmp/.live_ctx")),
                 "acm": str(root / _setting_text(merged, "acm_dir", "/tmp/.acm")),
                 "prolong/images": str(prolong.parent / "images")},
    }


def sha256(path) -> str:
    """CLE-Lite imports this from its cle_protocol; it is here so the module stands alone."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


async def restore(environment, carried) -> None:
    """Put a previous task's Relay state into this container before Relay starts."""

    carried, merged = Path(carried), settings("")
    places = layout(merged)
    _validate_store(carried, merged, places)
    for name, target in places["files"].items():
        if (carried / name).is_file():
            await _run(environment, shlex.join(["mkdir", "-p", "--", str(PurePosixPath(target).parent)]))
            await environment.upload_file(carried / name, target)
    for name, target in places["dirs"].items():
        if (carried / name).is_dir():
            await _run(environment, shlex.join(["mkdir", "-p", "--", target]))
            await environment.upload_dir(carried / name, target)


async def _run(environment, command: str, timeout_sec: int = 60) -> str:
    result = await environment.exec(command, timeout_sec=timeout_sec)
    if result.return_code:
        detail = "\n".join(text for text in (result.stdout, result.stderr) if text)
        raise RuntimeError(f"Relay container command failed ({result.return_code}): {detail[-2000:]}")
    return result.stdout or ""


_STOP_RELAY = """\
import os
from pathlib import Path
import signal
import sys
import time

pid = int(Path(sys.argv[1]).read_text())
if pid <= 1:
    raise SystemExit(f"Invalid Relay PID: {pid}")

def command():
    try:
        return (Path("/proc") / str(pid) / "cmdline").read_bytes().rstrip(b"\\0").split(b"\\0")
    except FileNotFoundError:
        return [b""]

expected = command()
if expected != [b""]:
    if expected[1:] != [b"-m", b"relay.cli", b"serve"]:
        raise SystemExit(f"PID {pid} no longer belongs to Relay")
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + 35
    while command() == expected:
        if time.monotonic() >= deadline:
            raise SystemExit(f"Relay PID {pid} did not exit after SIGTERM")
        time.sleep(0.2)

log = Path(sys.argv[2]).read_text(errors="replace")
_, shutdown, tail = log.rpartition("Shutting down")
if not shutdown or "Application shutdown complete." not in tail:
    raise SystemExit("Relay did not finish graceful shutdown")
if "could not write the prefix store" in tail:
    raise SystemExit("Relay could not flush its prefix store during shutdown")
"""


async def stop(environment) -> None:
    """Wait for the Relay process started in this container to flush and exit."""

    await _run(environment, shlex.join(["python", "-c", _STOP_RELAY, PID_FILE, SERVE_LOG]))


_SOURCE_MANIFEST = """\
import hashlib
import json
from pathlib import Path
import sys

places = json.loads(sys.argv[1])
manifest = {"files": {}, "dirs": [], "hashes": {}}

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

for name, source in places["files"].items():
    path = Path(source)
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise SystemExit(f"Invalid Relay state file: {path}")
    if path.is_file():
        manifest["files"][name] = source
        manifest["hashes"][name] = digest(path)
for name, source in places["dirs"].items():
    path = Path(source)
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise SystemExit(f"Invalid Relay state directory: {path}")
    if path.is_dir():
        manifest["dirs"].append(name)
        for item in path.rglob("*"):
            if item.is_symlink() or not (item.is_file() or item.is_dir()):
                raise SystemExit(f"Invalid Relay state entry: {item}")
            if item.is_file():
                manifest["hashes"][f"{name}/{item.relative_to(path).as_posix()}"] = digest(item)
print(json.dumps(manifest))
"""


def _validate_store(directory: Path, merged: dict, places: dict) -> None:
    store, secret_file = directory / "store.json", directory / "store.json.secret"
    if "store.json" not in places["files"]:
        return  # Cache persistence was deliberately disabled.
    secret = _setting_text(merged, "cache_secret")
    try:
        if secret:
            secret_bytes = secret.encode()
        else:
            secret_bytes = secret_file.read_bytes()
            if len(secret_bytes) < 16:
                raise ValueError("store.json.secret is incomplete")
        if not store.exists():
            return  # Relay has not recorded any context yet.
        snapshot = json.loads(store.read_bytes())
        if (snapshot["format"] != 2 or not isinstance(snapshot["entries"], list)
                or not isinstance(snapshot["nodes"], list)):
            raise ValueError("unsupported prefix store format")
        key = len(b"check").to_bytes(8, "big") + b"check"
        if not hmac.compare_digest(snapshot["check"], hmac.digest(secret_bytes, key, "sha256").hex()):
            raise ValueError("the store and its secret do not match")
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise RuntimeError(f"Invalid Relay prefix store at {directory}: {error}") from error


async def export(environment, destination) -> dict:
    """Stop Relay and publish a verified snapshot for the next task."""

    destination, merged = Path(destination), settings("")
    if destination.exists() and any(destination.iterdir()):
        raise RuntimeError(f"Relay export destination already has state: {destination}")
    places = layout(merged)
    await stop(environment)
    remote = json.loads(await _run(environment, shlex.join(
        ["python", "-c", _SOURCE_MANIFEST, json.dumps(places)]), timeout_sec=120))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".relay-state-") as temporary:
        stage = Path(temporary) / "snapshot"
        stage.mkdir(mode=0o700)
        for name, source in remote["files"].items():
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            await environment.download_file(source, path)
        for name in remote["dirs"]:
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            await environment.download_dir(places["dirs"][name], path)
        paths = list(stage.rglob("*"))
        if any(path.is_symlink() for path in paths):
            raise RuntimeError("Relay state transfer contains a symbolic link")
        local = {p.relative_to(stage).as_posix(): sha256(p) for p in paths if p.is_file()}
        if local != remote["hashes"] or any(not (stage / name).is_dir() for name in remote["dirs"]):
            raise RuntimeError("Relay state transfer differs from the container snapshot")
        _validate_store(stage, merged, places)
        stage.replace(destination)
    return local


def check_catalog(model: str) -> None:
    """Refuse a catalog that does not contain the model this arm runs.

    Codex compacts at 90% of the window it believes in, and it only believes the catalog for a
    slug the catalog actually holds. Hand it one built for another model and it falls back to
    272k and compacts at 244,800 behind Relay — the arm then measures Relay and Codex together
    and looks like a normal result. That failure is silent at run time and expensive to find
    afterwards, so it is caught here instead.
    """

    if not CATALOG:
        return
    try:
        entries = json.loads(CATALOG.read_text())["models"]
        if not isinstance(entries, list) or any(not isinstance(entry, dict) for entry in entries):
            raise ValueError("expected a list of model objects")
        slugs = [entry.get("slug") for entry in entries]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise RuntimeError(f"Cannot read the Codex model catalog {CATALOG}: {error}") from None
    if model not in slugs:
        raise RuntimeError(
            f"The Codex model catalog {CATALOG} holds {slugs} and this arm runs {model!r}. Codex "
            f"would ignore it, fall back to a 272k window and compact at 244,800 behind Relay, so "
            f"the arm would not measure Relay alone. Rebuild it: "
            f"python evals/cle.py --catalog DIR --slug {model} --codex-binary PATH")


async def start(environment, upstream: str, results, carried=None, model: str | None = None) -> str:
    """Install Relay from local wheels, start it, and wait until it answers.

    `model` is the solver model this arm runs, used only to check the catalog matches it; it
    falls back to the stream entry point's CLE_SOLVER_MODEL value or its default model.
    """

    check_catalog(model or os.environ.get("CLE_SOLVER_MODEL") or DEFAULT_MODEL)
    wheels = sorted(path.name for path in WHEELS.glob("relay-*.whl") if path.is_file())
    if len(wheels) != 1:
        raise RuntimeError(f"Expected one locally built Relay wheel in {WHEELS}, found {wheels}. "
                           "Set CLE_RELAY_WHEELS to a directory with that wheel and its dependencies.")
    await _run(environment, "rm -rf /tmp/relay-wheels && mkdir -p /tmp/relay-wheels " + HOME)
    await environment.upload_dir(WHEELS, "/tmp/relay-wheels")  # through the Docker daemon, not the network
    if CATALOG:
        await environment.upload_file(CATALOG, CATALOG_IN_CONTAINER)
    installed = await environment.exec(
        "python -m pip install -q --no-index --find-links /tmp/relay-wheels "
        "--force-reinstall --root-user-action=ignore "
        + shlex.quote(f"/tmp/relay-wheels/{wheels[0]}"), timeout_sec=300)
    if installed.return_code:
        raise RuntimeError("relay install failed: " + (installed.stdout or "")[-2000:]
                           + (installed.stderr or "")[-2000:])
    if carried:
        # Before Relay starts, so it reads the previous task's store instead of creating a new one.
        await restore(environment, carried)
    merged = settings(upstream)
    body = json.dumps(merged)
    await _run(environment, f"umask 077; cat > {HOME}/settings.json <<'EOF'\n{body}\nEOF")
    await _run(environment, f"cd /root || exit 1\n"
               f"RELAY_HOME={HOME} nohup python -m relay.cli serve </dev/null >{SERVE_LOG} 2>&1 &\n"
               f"echo \"$!\" > {PID_FILE}")
    # Poll Relay's status endpoint rather than sleeping: the solver must not send its first request
    # before the port is listening, and a failed start has to surface here with its log, not as a
    # connection refused in the middle of task 1. The port comes from the settings just written,
    # not from the constant, so an overridden port is probed where Relay is actually listening.
    port = layout(merged)["port"]
    probe = f"""\
import json
from pathlib import Path
from urllib.request import urlopen

with urlopen('http://127.0.0.1:{port}/relay/v1/status', timeout=2) as response:
    status = json.load(response)
pid = int(Path({PID_FILE!r}).read_text())
if status.get('relay') != 'ok' or status.get('pid') != pid:
    raise SystemExit("The status endpoint did not report the Relay process just started")
print(json.dumps(status))
"""
    ready = await environment.exec(
        f"for i in $(seq 1 60); do python -c {shlex.quote(probe)} 2>/dev/null && exit 0; sleep 1; done; "
        f"tail -40 {SERVE_LOG}; exit 1", timeout_sec=120)
    if ready.return_code:
        raise RuntimeError("relay did not become ready: " + (ready.stdout or ""))
    recorded = {key: value for key, value in merged.items() if key != "cache_secret"}
    (Path(results) / "relay-settings.json").write_text(json.dumps(recorded))
    return ready.stdout


async def collect(environment, results) -> None:
    """Copy Relay's event log and server log out before the container goes away.

    This is for reading afterwards, not for carrying: export() is what the next task restores.
    """

    out, merged = Path(results) / "relay", settings("")
    files = [("serve.log", SERVE_LOG)]
    if event_log := _setting_text(merged, "event_log"):
        files.append(("events.jsonl", str(PurePosixPath("/root") / event_log)))
    if store := layout(merged)["files"].get("store.json"):
        files.append(("store.json", store))
    out.mkdir(exist_ok=True)
    for name, source in files:
        try:
            await environment.download_file(source, out / name)
        except Exception:
            pass

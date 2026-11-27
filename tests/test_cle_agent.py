from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from evals import cle_agent
from relay.core.store import PrefixStore


class Container:
    def __init__(self, *, corrupt_download: bool = False) -> None:
        self.stopped = False
        self.corrupt_download = corrupt_download

    async def exec(self, command: str, *, timeout_sec: int):
        if command.startswith("mkdir "):
            *_, directory = shlex.split(command)
            Path(directory).mkdir(parents=True, exist_ok=True)
            return SimpleNamespace(return_code=0, stdout="", stderr="")
        _, _, script, *args = shlex.split(command)
        if script == cle_agent._STOP_RELAY:
            self.stopped = True
            return SimpleNamespace(return_code=0, stdout="", stderr="")
        assert script == cle_agent._SOURCE_MANIFEST and self.stopped
        result = subprocess.run([sys.executable, "-c", script, *args], capture_output=True,
                                text=True, timeout=timeout_sec, check=False)
        return SimpleNamespace(return_code=result.returncode, stdout=result.stdout, stderr=result.stderr)

    async def download_file(self, source: str, destination: Path) -> None:
        if self.corrupt_download and destination.name == "store.json":
            destination.write_text('{"truncated":')
        else:
            shutil.copyfile(source, destination)

    async def download_dir(self, source: str, destination: Path) -> None:
        shutil.copytree(source, destination)

    async def upload_file(self, source: Path, destination: str) -> None:
        shutil.copyfile(source, destination)

    async def upload_dir(self, source: Path, destination: str) -> None:
        shutil.copytree(source, destination, dirs_exist_ok=True)


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    container = tmp_path / "container"
    container.mkdir()
    settings = {
        "cache_path": str(container / "custom store.json"),
        "ace_playbook": str(container / "playbook.md"),
        "clm_dir": str(container / "live_ctx"),
        "acm_dir": str(container / "acm"),
        "prolong_log": str(container / "prolong" / "log.jsonl"),
    }
    monkeypatch.setenv("CLE_RELAY_SETTINGS", json.dumps(settings))
    return container, settings


def write_store(path: str, secret: bytes) -> None:
    store = PrefixStore(path=path, secret=secret, save_interval=0)
    store.put(store.partition("test"), [b"turn"], {"covered": 1})


@pytest.mark.parametrize("configured_secret", [False, True])
def test_export_carries_a_readable_prefix_store(tmp_path, snapshot, monkeypatch, configured_secret):
    container, settings = snapshot
    secret = b"fixed-test-secret-for-cle"
    if configured_secret:
        settings["cache_secret"] = secret.decode()
        monkeypatch.setenv("CLE_RELAY_SETTINGS", json.dumps(settings))
    else:
        Path(settings["cache_path"] + ".secret").write_bytes(secret)
    write_store(settings["cache_path"], secret)
    (container / "live_ctx").mkdir()
    (container / "live_ctx" / "task.md").write_text("kept context")
    prolong = Path(settings["prolong_log"])
    (prolong.parent / "images").mkdir(parents=True)
    (prolong.parent / "images" / "shot.png").write_bytes(b"stored image")
    prolong.write_text("log entry")
    (prolong.parent / "unrelated.txt").write_text("outside PRO-LONG state")

    destination = tmp_path / "export"
    exported = asyncio.run(cle_agent.export(Container(), destination))

    assert "live_ctx/task.md" in exported
    assert {"prolong/images/shot.png", "prolong/log.jsonl"} <= exported.keys()
    assert "prolong/unrelated.txt" not in exported
    assert ("store.json.secret" in exported) is not configured_secret
    fresh = tmp_path / "fresh"
    settings["cache_path"] = str(fresh / "new store.json")
    settings["clm_dir"] = str(fresh / "live_ctx")
    settings["prolong_log"] = str(fresh / "prolong" / "log.jsonl")
    monkeypatch.setenv("CLE_RELAY_SETTINGS", json.dumps(settings))
    asyncio.run(cle_agent.restore(Container(), destination))
    restored = PrefixStore(path=settings["cache_path"], secret=secret, save_interval=0)
    assert restored.match(restored.partition("test"), [b"turn"]) == (1, {"covered": 1})
    assert (fresh / "live_ctx" / "task.md").read_text() == "kept context"
    assert (fresh / "prolong" / "images" / "shot.png").read_bytes() == b"stored image"


@pytest.mark.parametrize("failure", ["corrupt_download", "corrupt_source", "missing_secret",
                                     "wrong_secret", "missing_pair"])
def test_failed_export_never_publishes_a_manifest(tmp_path, snapshot, failure):
    _, settings = snapshot
    secret = b"fixed-test-secret-for-cle"
    if failure not in {"missing_secret", "missing_pair"}:
        Path(settings["cache_path"] + ".secret").write_bytes(
            secret if failure != "wrong_secret" else b"a-different-secret")
    if failure == "corrupt_source":
        Path(settings["cache_path"]).write_text('{"truncated":')
    elif failure != "missing_pair":
        write_store(settings["cache_path"], secret)
    destination = tmp_path / "export"

    with pytest.raises(RuntimeError, match="differs from the container snapshot|Invalid Relay prefix store"):
        asyncio.run(cle_agent.export(Container(corrupt_download=failure == "corrupt_download"), destination))

    assert not destination.exists()


def test_export_without_persisted_cache(tmp_path, monkeypatch, snapshot):
    _, settings = snapshot
    settings["cache_path"] = "off"
    monkeypatch.setenv("CLE_RELAY_SETTINGS", json.dumps(settings))
    assert asyncio.run(cle_agent.export(Container(), tmp_path / "export")) == {}


def test_export_accepts_a_store_that_has_not_recorded_context(tmp_path, snapshot):
    _, settings = snapshot
    Path(settings["cache_path"] + ".secret").write_bytes(b"fixed-test-secret-for-cle")
    exported = asyncio.run(cle_agent.export(Container(), tmp_path / "export"))
    assert set(exported) == {"store.json.secret"}


@pytest.mark.parametrize("failure", ["alive", "flush", "unrelated", None])
def test_shutdown_requires_relay_exit_and_lifespan_completion(tmp_path, monkeypatch, failure):
    pid, log = tmp_path / "serve.pid", tmp_path / "serve.log"
    pid.write_text("123")
    log.write_text("INFO: Shutting down\nINFO: Application shutdown complete.\n"
                   + ("could not write the prefix store\n" if failure == "flush" else ""))
    monkeypatch.setattr(sys, "argv", ["stop", str(pid), str(log)])
    read_bytes = Path.read_bytes
    command = b"python\0-m\0relay.cli\0serve\0"
    process = iter([b"other\0" if failure == "unrelated" else command]
                   + ([command] if failure == "alive" else [b""]))
    signals = []
    monkeypatch.setattr(Path, "read_bytes", lambda path: next(process)
                        if path == Path("/proc/123/cmdline") else read_bytes(path))
    monkeypatch.setattr(os, "kill", lambda pid, sig: signals.append((pid, sig)))
    clock = iter([0, 36])
    monkeypatch.setattr(time, "monotonic", lambda: next(clock))

    if failure:
        with pytest.raises(SystemExit):
            exec(cle_agent._STOP_RELAY, {})
    else:
        exec(cle_agent._STOP_RELAY, {})

    assert signals == ([] if failure == "unrelated" else [(123, signal.SIGTERM)])


def test_start_validates_default_model_and_installs_the_local_wheel(tmp_path, monkeypatch):
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({"models": [{"slug": "gpt-6-sol"}]}))
    monkeypatch.delenv("CLE_SOLVER_MODEL", raising=False)
    monkeypatch.setattr(cle_agent, "CATALOG", catalog)
    monkeypatch.setattr(cle_agent, "WHEELS", tmp_path)
    monkeypatch.setenv("CLE_RELAY_SETTINGS", '{"port":9999}')
    wheel = tmp_path / "relay-0.1.0-py3-none-any.whl"
    wheel.touch()
    commands = []

    class Startup:
        async def exec(self, command, *, timeout_sec):
            commands.append(command)
            return SimpleNamespace(return_code=0, stdout="", stderr="")

        async def upload_file(self, from_path, to):
            assert from_path == catalog

        async def upload_dir(self, from_path, to):
            assert from_path == tmp_path

    with pytest.raises(RuntimeError, match="gpt-6-luna"):
        asyncio.run(cle_agent.start(Startup(), "https://example.test", tmp_path))
    assert not commands

    asyncio.run(cle_agent.start(Startup(), "https://example.test", tmp_path, model="gpt-6-sol"))

    assert any("--force-reinstall" in line and f"/tmp/relay-wheels/{wheel.name}" in line for line in commands)
    assert any("127.0.0.1:9999/relay/v1/status" in line and "status.get" in line for line in commands)

"""The test set's cells at a pace: the v4 suite (its tasks, settings and runners, snapshot relay-arval9) for one harness
and one model.

    testq.py --harness opencode --model gpt-6-luna --arms native compaction clm folding --slices tb science ... \
             --auth ~/auth3.json --login auth3 [--limit 12] [--port 24600] [--dry-run]

A cell is (slice, arm, task); its directory is test-v1/<harness>-<model>/<slice>/<arm>/<task>, and one that exists is
skipped, never resumed. Slices: tb science pb lhtb (Harbor, terminal_bench.py), edgebench (edgebench_login.py), cl
(cl_bench.py), cb and cbns (ContextBench with and without the paper's skills, context_bench.py), as v4 ran them: 2 h
agent time (LHTB 3 h, 30-min checkpoints), CL-Bench's turns at 1800 s, effort medium, 128K window (ContextBench 32K).
ContextBench names the arms its own way: native is `base` (Relay passes everything), compaction `summary`, folding
`context_folding`. No cap on cells (owner, 2026-11-24: fill the CPU and the accounts): a cell starts while the host has
--gate % idle CPU, the login's requests over every queue on it (Relay's logs, last 5 minutes, plus the cells just
started) stay under --rate a minute, at most a fifth of its requests in that time drew a 429, and PAUSE-test-<login> (the quota monitor's) is absent.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

B = Path("/usr0/home/weiweis/marl-root/relay-evals-2026-11")
SF = socket.gethostname().startswith("sf")  # (elsewhere (sa, sd) a firewall keeps containers from the host: Relay in a
# container on the cell's network, EdgeBench on one network for all, as v4 ran there; CL-Bench's nested containers reach
# Relay only through the host, so it runs on sf alone)
REPO = B / "relay-arval9"
ROOT = B / "test-v1"
TASKS = json.loads((ROOT / "v4-tasks.json").read_text())  # (the v4 suite: audit4's cells, per slice)
SLICE_TASKS = {"tb": "tb", "science": "science", "pb": "pb", "lhtb": "lhtb", "edgebench": "edgebench", "cl": "cl",
               "cb": "contextbench", "cbns": "contextbench-noskill"}
DATASETS = {"tb": B / "datasets-v4/tb", "science": B / "datasets-v4/science", "pb": B / "datasets-v4/pb", "lhtb": B / "LHTB/tasks"}
CB_ARMS = {"native": "base", "compaction": "summary", "folding": "context_folding", "clm": "clm"}
BASE_ENV = {"PATH": f"{B}/bin:" + os.path.expanduser("~/.local/bin:") + os.environ["PATH"],
            "TMPDIR": "/usr0/home/weiweis/marl-root/tmp", "TIKTOKEN_CACHE_DIR": f"{B}/tiktoken-cache",
            # (terminal_bench.py's default Claude Code binary is under /usr1, which sa lacks: Docker mounted an empty
            # directory in its place and every Harbor cell failed on `claude --version`, 12-03)
            **({} if Path("/usr1/data/weiweis/claude-code-install/versions/2.1.325").is_file()
               else {"CLAUDE_BIN": f"{B}/harness-bin/claude-2.1.325"})}


def command(slice_: str, arm: str, task: str, out: Path, port: int, o: argparse.Namespace) -> tuple[list[str], dict[str, str]]:
    env = {**os.environ, **BASE_ENV}
    label = arm
    if arm in o.custom:  # (a custom strategy, --arms LABEL=FILE: the runners' `custom` arm, its Relay sandboxed in a
        # container with no keys; LABEL names its cells)
        env |= {"CB_CUSTOM_STRATEGY": o.custom[arm], "CB_CUSTOM_LABEL": arm}
        arm = "custom"
    if slice_ in DATASETS:
        env["RELAY_IMAGE"] = "relay-cb:1"
        extra = (["--harbor", f"{B}/harbor-lhtb/bin/harbor", "--official", "10800", "--step", "1800"] if slice_ == "lhtb"
                 else ["--harbor", f"{B}/harbor-std/bin/harbor"])
        return ([".venv/bin/python", "evals/terminal_bench.py", "--dataset", str(DATASETS[slice_]), "--out", str(out),
                 "--auth", o.auth, "--model", f"openai/{o.model}", "--codex", "0.167.0", "--effort", "medium",
                 "--window", "128000", "--port", str(port), "-n", "1", "--tasks", task, "--arms", arm,
                 "--seconds", "7200", "--harness", o.harness, *extra], env)
    if slice_ == "edgebench":
        if not SF:
            env |= {"RELAY_IMAGE": "relay-cb:1", "RELAY_NETWORK": "relay-edge"}
            # (its judge, if stopped: it was stopped with the 11-30 rerun and every cell then failed on its address
            # before the agent started, 12-03; a running one is left as it is)
            subprocess.run(["docker", "start", "relay-edgebench-judge"], capture_output=True)
        elif arm == "custom":  # (on sf too the custom strategy's Relay is sandboxed: published on the bridge)
            env |= {"RELAY_IMAGE": "relay-cb:1", "RELAY_PUBLISH": "1"}
        tag = f"t1-{o.harness}-{o.model}{'-' + label if arm == 'custom' else ''}".replace(".", "")
        runs = B / "edgebench-work/logs/runs"
        retry = 0  # (a run id the judge has seen on this task is refused: a cell run again takes the next one)
        while (runs / f"{tag}{f'-r{retry}' if retry else ''}-{arm}" / task).exists():
            retry += 1
        tag = f"{tag}{f'-r{retry}' if retry else ''}"
        return ([".venv/bin/python", "evals/edgebench_login.py", "--work", f"{B}/edgebench-work", "--out", str(out),
                 "--task", task, "--arm", arm, "--tag", tag, "--port", str(port), "--auth", o.auth, "--model", o.model,
                 "--harness", o.harness, *([] if SF else ["--network", "relay-edge"])], env)
    if slice_ == "cl":
        if not SF:
            raise SystemExit("CL-Bench runs on sf alone (its nested containers reach Relay through the host)")
        env |= {"RELAY_IMAGE": "relay-cb:1", "RELAY_PUBLISH": "1"}
        return ([".venv/bin/python", "evals/cl_bench.py", "--out", str(out), "--task", task, "--arm", arm, "--port", str(port),
                 "--hf", f"{B}/cl-hf", "--auth", o.auth, "--image", "relay-cl:2", "--timeout", "1800", "--codex", "0.167.0",
                 "--effort", "medium", "--model", o.model, "--harness", o.harness], env)
    # ContextBench: its driver in Relay's image, one trial (context_bench.py writes OUT/<arm>/<task>)
    name = f"relay-t1-{port}"
    return (["docker", "run", "--rm", "--name", name, "--network", "host", "--user", f"{os.getuid()}:{os.getgid()}",
             "--group-add", str(os.stat("/var/run/docker.sock").st_gid), "-e", "HOME=/tmp", "-e", "TMPDIR=/tmp",
             "-e", "CB_EFFORT=medium", "-e", f"CB_HARNESS={o.harness}", "-e", f"PATH={B}/bin:/usr/local/bin:/usr/bin:/bin",
             "-e", f"RELAY_REPO_HOST={REPO}", "-e", f"TIKTOKEN_CACHE_DIR={B}/tiktoken-cache",
             *([] if SF else ["-e", "RELAY_IMAGE=relay-cb:1"]),
             *(["-e", f"CB_CUSTOM_STRATEGY={env['CB_CUSTOM_STRATEGY']}", "-e", f"CB_CUSTOM_LABEL={label}"] if arm == "custom" else []),
             *(["-e", f"CLAUDE_BIN={env['CLAUDE_BIN']}"] if "CLAUDE_BIN" in env else []),  # (sa: BASE_ENV's, 12-03)
             "-v", "/var/run/docker.sock:/var/run/docker.sock", "-v", f"{REPO}:/relay:ro", "-v", f"{B}:{B}",
             "-v", f"{os.path.expanduser(o.auth)}:/auth/login.json:ro", "-w", "/relay", "relay-cb:1",
             "python", "/relay/evals/context_bench.py", "--tasks-dir", f"{B}/CB/tasks", "--model", o.model,
             "--auth", "/auth/login.json", "--codex", f"{B}/codex-0.167.0", "--out", str(out.parent.parent),
             "--arms", label if arm == "custom" else CB_ARMS[arm], "--tasks", task, "--parallel", "1", "--port", str(port),
             *(["--no-skills"] if slice_ == "cbns" else [])], env)


# One turn of the 4096 cell subnets, below the kernel's ephemeral ports (32768-60999: a client socket can hold one
# there, 2026-11-24); a cell takes p and p+1, its gateway p+10000.
PORTS = range(16384, 20480, 2)


def pick_port() -> int:
    """The next pair of ports for a cell, shared by every queue (ROOT/ports.next under a lock), skipping any whose cell
    subnet (terminal_bench: 10.214.(p>>4 & 255).((p & 15) << 4)/28) a network still holds."""

    import fcntl
    with open(ROOT / "ports.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        names = subprocess.run(["docker", "network", "ls", "--format", "{{.Name}}"], capture_output=True, text=True).stdout.split()
        listening = {int(a.rsplit(":", 1)[1]) for a in subprocess.run(["ss", "-ltnH"], capture_output=True, text=True).stdout.split()
                     if ":" in a and a.rsplit(":", 1)[1].isdigit()}
        taken = {int(n.rsplit("-", 1)[1]) % 4096 for n in names if n.startswith("relay-cell-") and n.rsplit("-", 1)[1].isdigit()}
        path = ROOT / "ports.next"
        port = int(path.read_text()) if path.exists() else PORTS.start
        for _ in range(len(PORTS)):
            port = port if port in PORTS else PORTS.start
            if port % 4096 not in taken and (port + 1) % 4096 not in taken and not {port, port + 1, port + 10000} & listening:
                break
            port += 2
        path.write_text(str(port + 2))
        return port


def live(root: Path) -> int:
    """This queue's cells still running, whoever started them (a restarted queue counts its predecessor's too): the
    runner processes whose command line names the queue's directory."""

    found = subprocess.run(["pgrep", "-af", "--", f"--out {root}/"], capture_output=True, text=True).stdout.splitlines()
    return len({line.split("--port ", 1)[1].split()[0] for line in found if "--port " in line})  # (one port a cell)


def pressure(login: str, slices: list[str] | None = None, root: Path | None = None) -> tuple[float, int]:
    """The login's upstream requests a minute and its 429 answers over the last 5 minutes, every queue on it counted
    (ROOT/queues/<queue>.login names each queue's login): from the Relay logs written to in that time. With `slices`,
    only those slices' cells (--own-slices: another queue of the same harness and model on another login, 12-03). With
    `root`, only that queue's (--own-root: ChatGPT limits gpt-5.6-luna per model, and its 429s, counted for every queue on
    its logins, held sa's other queues for 1.7 h, 12-03)."""

    roots = [ROOT / q.stem for q in (ROOT / "queues").glob("*.login") if login in q.read_text().strip().split(",")]
    if root:
        roots = [root]
    if slices:
        roots = [root / s for root in roots for s in slices]
    since, requests, refused = time.time() - 300, 0, 0
    for root in roots:
        logs = subprocess.run(["find", str(root), "-name", "relay.log", "-mmin", "-5"], capture_output=True, text=True).stdout.split()
        for log in logs:
            try:
                with open(log, "rb") as stream:
                    stream.seek(max(0, os.path.getsize(log) - 300_000))
                    tail = stream.read().decode(errors="replace")
            except OSError:
                continue
            for line in tail.splitlines():
                if "httpx HTTP Request: POST" not in line:
                    continue
                try:
                    stamp = time.mktime(time.strptime(line[:19], "%Y-%m-%d %H:%M:%S"))
                except ValueError:
                    continue
                if stamp >= since:
                    requests += 1
                    refused += '" 429' in line or "HTTP/1.1 429" in line
    return requests / 5, refused


# CPUs a cell takes, measured (sa, 11-24 20:54: an EdgeBench cell's work and judge containers 1.5 CPUs on average,
# ~3 while its judge evaluates; a Harbor task under 1): the cells of every queue on a host fit its cores (35 EdgeBench
# cells on sa's 80 cores had taken it to load 147, the load gate having let them in before they loaded the host).
CPUS = {"edgebench": 3, "lhtb": 1, "tb": 1, "science": 1, "pb": 1, "cl": 1, "cb": 1, "cbns": 1}


def reserved() -> int:
    """CPUs the running cells of every queue on this host take (the runners' --out names queue, slice, arm, task)."""

    found = subprocess.run(["pgrep", "-af", "--", f"--out {ROOT}/"], capture_output=True, text=True).stdout.splitlines()
    cells = {}
    for line in found:
        if "--port " not in line:
            continue
        rest = line.split(f"--out {ROOT}/", 1)[1].split()[0].split("/")
        cells[line.split("--port ", 1)[1].split()[0]] = rest[1] if len(rest) > 1 else ""
    return sum(CPUS.get(slice_, 1) for slice_ in cells.values())


def idle() -> float:
    def sample() -> tuple[int, int]:
        v = list(map(int, open("/proc/stat").readline().split()[1:]))
        return sum(v), v[3] + v[4]
    a = sample(); time.sleep(5); b = sample()
    return 100 * (b[1] - a[1]) / max(1, b[0] - a[0])


def cpu_load() -> float:
    """The 1-minute load less the processes waiting on a disk now (state D): another job's I/O on another volume
    (sf, 11-29: 50 solver processes blocked on /usr1 put the load at 80 with the CPUs 70% idle) says nothing of CPU."""

    blocked = 0
    for stat in glob.glob("/proc/[0-9]*/stat"):
        try:
            blocked += open(stat).read().rsplit(")", 1)[1].split()[0] == "D"
        except (OSError, IndexError):
            pass
    return max(0.0, os.getloadavg()[0] - blocked)


INFRA = ("Docker compose command failed", "did not start: see", "address already in use", "error while attempting to bind",
         "is already in use by container",  # (CL-Bench's container name lacked the model before 11-24 16:50)
         "Too many open files (os error 24)",  # (TB cumulative-layout-shift's Next.js, in its sidecar or verifier: inotify)
         "Verifier execution timed out",  # (sa at load 165 on 80 cores, 11-24 14:30, starved a verifier)
         "failed to connect to Responses WebSocket")  # (Codex exited on it in a CL cell, sf at load 80, 11-27)
# ("did not start: see": Relay's, the gateway's or Headroom's own message, not a task's server that the agent broke, as
# cumulative-layout-shift's verifier reports it; 11-25)


def set_aside_infra(root: Path, slices: list[str], arms: list[str]) -> int:
    """Cells that failed for the host's reasons, not the agent's (INFRA in their exception or log), moved aside as
    <cell>.failed-infra-N so that the next pass (after every other cell of the queue has started) runs them again;
    three times at most. (TB's cumulative-layout-shift: its Next.js sidecar needs inotify instances, of which the host
    gives root 128 for every container; with many cells running it cannot start.) Only this run's slices and arms:
    another's finished cells are left as they are (11-25)."""

    moved = 0
    for log in (log for s in slices for a in {CB_ARMS.get(a, a) if s in ("cb", "cbns") else a for a in arms}
                for log in (root / s / a).glob("*.log")):
        cell = log.with_suffix("")
        if ".failed-" in cell.name or not cell.is_dir():
            continue
        texts = [r.read_text(errors="replace") for r in [*cell.glob("**/jobs/*/*/result.json"),
                                                          *cell.glob("**/jobs/*/*/verifier/test-stdout.txt")]]
        if not texts:  # (a runner that died before Harbor wrote a result: its own log)
            texts = [log.read_text(errors="replace")[-6000:]]  # (a running cell is skipped below)
        if not any(marker in text for text in texts for marker in INFRA):
            continue
        if subprocess.run(["pgrep", "-f", "--", f"--out {cell}"], capture_output=True).returncode == 0:
            continue  # (still running)
        tries = len([p for p in cell.parent.glob(f"{cell.name}.failed-infra-*") if p.is_dir()])
        if tries >= 3:
            continue
        cell.rename(cell.with_name(f"{cell.name}.failed-infra-{tries}"))
        log.rename(log.with_name(f"{cell.name}.failed-infra-{tries}.log"))
        moved += 1
    return moved


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--harness", choices=("codex", "opencode", "claude_code"), required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--arms", nargs="+", required=True, help="arms; a custom strategy as LABEL=FILE (FILE under the "
                   "relay-evals directory, which the runners' containers see)")
    p.add_argument("--slices", nargs="+", choices=list(SLICE_TASKS), required=True)
    p.add_argument("--auth", required=True, help="the login (copied with its refresh token voided by the runners)")
    p.add_argument("--login", required=True, help="its name, for PAUSE-test-<login>")
    p.add_argument("--fallback-auth", help="a login to use while --login is paused (its quota line reached)")
    p.add_argument("--fallback-login", help="its name")
    p.add_argument("--rate", type=float, default=190.0,
                   help="the login's requests a minute to stay under (it answers 429 past about 200)")
    p.add_argument("--gate", type=float, default=15.0, help="%% idle CPU a new cell needs (the host is shared)")
    p.add_argument("--gap", type=int, default=20, help="seconds between starts")
    p.add_argument("--min-free", type=float, default=30.0, help="GB free on the test-set disk a new cell needs")
    p.add_argument("--own-slices", action="store_true", help="count only this queue's slices' requests and 429s (the same "
                   "harness and model run on another login for other slices)")
    p.add_argument("--own-root", action="store_true", help="count only this harness and model's requests and 429s")
    p.add_argument("--peer", help="another host running the same queue on its own copy of test-v1: a cell it has started "
                   "is skipped here (checked again just before each start)")
    p.add_argument("--reverse", action="store_true", help="take the cells in reverse order (the peer's queue: the two "
                   "meet only at the end)")
    p.add_argument("--tasks", nargs="+", help="only these tasks (e.g. the cells an earlier run left without a result)")
    p.add_argument("--dry-run", action="store_true")
    o = p.parse_args()
    o.auth = os.path.expanduser(o.auth)
    o.custom = {}
    for i, a in enumerate(o.arms):
        if "=" in a:
            label, path = a.split("=", 1)
            if not Path(path).resolve().is_relative_to(B):
                raise SystemExit(f"{path}: a custom strategy file must be under {B} (the runners' containers see it there)")
            o.custom[label] = str(Path(path).resolve())
            o.arms[i] = label
    root = ROOT / f"{o.harness}-{o.model}"
    (ROOT / "queues").mkdir(exist_ok=True)
    (ROOT / "queues" / f"{root.name}.login").write_text(",".join(filter(None, [o.login, o.fallback_login])))
    if o.fallback_auth:
        o.fallback_auth = os.path.expanduser(o.fallback_auth)
    def peer_has(paths: list[Path]) -> set[str]:  # (cells the --peer host has started: one pool, two hosts)
        if not o.peer or not paths:
            return set()
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", o.peer, "for p in " + " ".join(map(str, paths)) +
                            '; do [ -e "$p" ] && echo "$p"; done'], stdin=subprocess.DEVNULL, capture_output=True, text=True)
        if r.returncode not in (0, 1):
            raise RuntimeError(f"peer {o.peer} unreachable: {r.stderr[-300:]}")
        return set(r.stdout.split())

    def remaining() -> list[tuple[str, str, str]]:  # (cells the host failed before last, behind all the others)
        cells = [(s, a, t) for s in o.slices for a in o.arms for t in TASKS[SLICE_TASKS[s]]
                 if (not o.tasks or t in o.tasks) and not (root / s / a / t).exists()]
        taken = peer_has([root / s / a / t for s, a, t in cells])
        cells = [c for c in cells if str(root / c[0] / c[1] / c[2]) not in taken][::-1 if o.reverse else 1]
        return sorted(cells, key=lambda c: any((root / c[0] / c[1]).glob(f"{c[2]}.failed-infra-*")))

    print(f"{o.harness} {o.model} login {o.login}: {len(remaining())} cells to run", flush=True)
    started: list[float] = []  # (when each cell started: one just started has not reached its request rate yet)
    while True:  # (passes: cells set aside for the host's reasons go round again)
        set_aside_infra(root, o.slices, o.arms)
        todo = remaining()
        if not todo:
            if not live(root):
                break
            time.sleep(60)
            continue
        for s, a, t in todo:
            out = root / s / a / t
            if o.dry_run:
                print(" ".join(command(s, a, t, out, 40000, o)[0]))
                continue
            while True:
                login, auth = o.login, o.auth
                if (B / f"PAUSE-test-{o.login}").exists():
                    if not o.fallback_login or (B / f"PAUSE-test-{o.fallback_login}").exists():
                        time.sleep(30)
                        continue
                    login, auth = o.fallback_login, o.fallback_auth  # (the primary's quota line reached)
                rate, refused = pressure(login, o.slices if o.own_slices else None, root if o.own_root else None)
                cells = live(root)
                fresh = sum(1 for t0 in started if time.time() - t0 < 900)  # (a long cell takes 10+ minutes to reach its
                # request rate; 5 minutes let auth4 and personal overshoot to ~240/min with 429s, 11-24 19:49)
                per_cell = rate / max(1, cells - fresh) if cells > fresh else 10.0
                cpu = idle()
                load = cpu_load()  # (CPU and IO: a cell's services and image layers load the host minutes after
                # it starts, so idle CPU at the start alone overfilled sa, 11-24)
                taken = reserved()
                # (a 429 now and then is ChatGPT pacing one conversation, ~5 requests then a minute's wait, and Relay
                # sends again: ContextBench's dense cells always draw some; a fifth of the requests refused is the login's
                # limit, 11-30)
                free = shutil.disk_usage(ROOT).free / 1e9  # (sa's /usr0 holds Docker's root too; it sat full, 12-03)
                if (refused <= 0.2 * rate * 5 and rate + fresh * per_cell < o.rate and cpu >= o.gate and load < 0.85 * os.cpu_count()
                        and taken + CPUS.get(s, 1) <= os.cpu_count() and free >= o.min_free):
                    break
                time.sleep(15)
            if out.exists() or peer_has([out]):  # (another queue of the same harness and model took it meanwhile)
                continue
            port = pick_port()
            cmd, env = command(s, a, t, out, port, argparse.Namespace(**{**vars(o), "auth": auth}))  # (two ports a cell:
            # ContextBench's driver takes its own +1)
            out.mkdir(parents=True)
            log = open(out.parent / f"{t}.log", "a")
            subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=log, start_new_session=True)
            started.append(time.time())
            print(time.strftime("%H:%M:%S"), s, a, t, "port", port, f"cells {cells + 1}, {login} {rate:.0f} req/min "
                  f"(+{fresh} ramping), idle {cpu:.0f}%, load {load:.0f}, CPUs reserved {taken + CPUS.get(s, 1)}", flush=True)
            time.sleep(o.gap)
        if o.dry_run:
            break
    print("all done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

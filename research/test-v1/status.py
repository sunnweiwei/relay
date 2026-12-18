"""The test cells' state per queue and slice: started, finished (a result), failed (an exception or no result after
the runner ended), and Relay's 5xx and 429 answers so far.  status.py [harness-model ...]"""

import json
import os
import re
import sys
from pathlib import Path

ROOT = Path("/usr0/home/weiweis/marl-root/relay-evals-2026-11/test-v1")
CB_ARMS = {"native": "base", "compaction": "summary", "folding": "context_folding", "clm": "clm"}
CUSTOM = [a for a in os.environ.get("CUSTOM_ARMS", "").split(",") if a]  # (custom strategies' arms, as results.py)


def result(slice_: str, cell: Path) -> tuple[str, str]:
    """('done'|'failed'|'running', a note)."""

    if slice_ in ("cb", "cbns"):
        cell = cell.parent.parent / CB_ARMS.get(cell.parent.name, cell.parent.name) / cell.name
    found = sorted(cell.glob("**/jobs/*/*/result.json")) or sorted(cell.glob("jobs/*/*/result.json"))
    if found:
        data = json.loads(found[-1].read_text())
        info = data.get("exception_info") or {}
        exc, message = info.get("exception_type"), str(info.get("exception_message") or "")
        reward = ((data.get("verifier_result") or {}).get("rewards") or {}).get("reward")
        verifier = "".join(v.read_text(errors="replace")[-20000:] for v in found[-1].parent.glob("verifier/test-stdout.txt"))
        if exc and reward is None and "Too many open files (os error 24)" in verifier:
            return "infra", "the task's Next.js could not watch its files (host inotify)"
        if exc and reward is None:  # (ContextBench's turn limit, as v4's Codex arms also hit: "timeout", not a fault;
            # the host's (testq.INFRA): "infra", run again by the queue's next pass)
            if any(marker in message for marker in ("Docker compose command failed", "did not start", "address already in use",
                                                     "Verifier execution timed out")):
                return "infra", f"{exc} {message[:80]}"
            return ("timeout" if "timed out after 3600" in message else "failed"), f"{exc} {message[:80]}"
        return "done", f"{reward} {exc or ''}".strip()
    log = cell.parent / f"{cell.name}.log"
    text = log.read_text(errors="replace") if log.exists() else ""
    if slice_ == "cl" and (m := re.search(r"Score: (-?[0-9.]+)", text)):
        return "done", m.group(1)
    if "is already in use by container" in text[-3000:]:
        return "infra", "container name in use"
    if slice_ == "cl" and "Run 1/1 failed" in text[-6000:] and "timed out after" in text[-6000:]:
        return "timeout", "a turn past CL-Bench's limit"  # (the agent's: CL-Bench's own turn limit, every harness alike)
    if slice_ == "cl" and "ValidationError" in text[-6000:] and "Run 1/1 failed" in text[-6000:]:
        return "timeout", "agent's answer failed CL-Bench's schema after its repair turn"  # (an agent outcome, as timeouts)
    if slice_ == "edgebench" and (m := re.search(r'"best_score": (-?[0-9.]+|null)|"runtime_seconds": [0-9.]+', text)):
        return "done", m.group(1) or "no score"  # (a game with no session, or no submission, ends without a best score)
    import subprocess
    if subprocess.run(["pgrep", "-f", "--", f"--out {cell}"], capture_output=True).returncode == 0:
        return "running", ""  # (its runner still runs: a traceback in its log is the agent's own output)
    tail = text[-4000:]  # (the runner's own traceback: a line of its own, not an agent's output inside a JSON event)
    if re.search(r"^Traceback \(most recent call last\):", tail, re.M) and not text.rstrip().endswith("done"):
        last = [line for line in tail.strip().splitlines() if not line.startswith("{")]
        return "failed", (last[-1] if last else "")[:120]
    return "running", ""


def main() -> None:
    queues = sys.argv[1:] or sorted(p.name for p in ROOT.iterdir() if p.is_dir() and "-gpt-" in p.name)
    for queue in queues:
        print(f"== {queue}")
        for slice_dir in sorted((ROOT / queue).iterdir()):
            if not slice_dir.is_dir():
                continue
            counts, notes, bad = {"done": 0, "timeout": 0, "infra": 0, "failed": 0, "running": 0}, [], [0, 0]
            for arm_dir in sorted(p for p in slice_dir.iterdir() if p.is_dir() and (p.name in CB_ARMS or p.name in CUSTOM)):
                for cell in sorted(p for p in arm_dir.iterdir() if p.is_dir() and ".failed-" not in p.name):
                    state, note = result(slice_dir.name, cell)
                    counts[state] += 1
                    if state == "failed":
                        notes.append(f"{arm_dir.name}/{cell.name}: {note}")
                    real = cell.parent.parent / CB_ARMS.get(arm_dir.name, arm_dir.name) / cell.name if slice_dir.name in ("cb", "cbns") else cell
                    for log in real.glob("**/relay.log"):
                        text = log.read_text(errors="replace")
                        bad[0] += len(re.findall(r'" 5\d\d ', text))
                        bad[1] += len(re.findall(r'" 429 |HTTP/1.1 429', text))
            print(f"  {slice_dir.name:10} done {counts['done']:3}  running {counts['running']:3}  agent-end {counts['timeout']:3}  infra-retry {counts['infra']:2}  failed {counts['failed']:3}"
                  f"  relay 5xx {bad[0]}  429 {bad[1]}")
            for note in notes[:5]:
                print(f"     ! {note}")


if __name__ == "__main__":
    main()

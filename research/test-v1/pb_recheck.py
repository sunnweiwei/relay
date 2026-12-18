"""Grades written while sf was overloaded, graded again at low load and compared test by test: pb_recheck.py run
QUEUE/ARM/TASK ... (copies the submissions to pb-compare/ and grades them there), pb_recheck.py compare."""
import json, shutil, subprocess, sys
from pathlib import Path

T = Path(__file__).resolve().parent
G, C = T / "pb-grading", T / "pb-compare"


def statuses(path: Path) -> dict:
    return {(t.get("branch"), t.get("name")): t.get("status")
            for t in json.loads(path.read_text()).get("test_results") or []}


if sys.argv[1] == "run":
    dirs = set()
    for cell in sys.argv[2:]:
        (C / cell).mkdir(parents=True, exist_ok=True)
        shutil.copy(G / cell / "submission.tar.gz", C / cell / "submission.tar.gz")
        dirs.add(str(C / Path(cell).parent))
    subprocess.run(["docker", "run", "--rm", "-v", "/var/run/docker.sock:/var/run/docker.sock", "-v", f"{C}:{C}",
                    "-v", "/usr0/home/weiweis/marl-root/marl-team/cache:/cache", "marl-grader:0.1", "programbench", "eval",
                    *sorted(dirs), "-w", "12", "--docker-cpus", "4"], check=False)
else:
    for again in sorted(C.glob("*/*/*/*.eval.json")):
        cell = again.relative_to(C).parent
        first, second = statuses(G / cell / again.name), statuses(again)
        changed = [k for k in first.keys() | second.keys() if first.get(k) != second.get(k)]
        passed = lambda s: sum(v == "passed" for v in s.values())
        print(f"{cell}: {passed(first)}/{len(first)} then {passed(second)}/{len(second)}, {len(changed)} tests differ")

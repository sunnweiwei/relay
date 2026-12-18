"""Add (or redo) a maintainer task's regression ticket: the final commit's tests (tests/hidden) that pass both on the
session's starting code (environment/app) and on the real final code, run one file at a time with a time limit (a
slow file cannot sink the rest), minus every ticket's own tests; a sample of at most N goes in as T00-regression.
Run inside ar-gen:1. python3 add_regression.py TASK_DIR FINAL_SRC_DIR [--src-root .] [--max 400]"""
import argparse, json, random, re, shutil, subprocess, tempfile
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("task", type=Path)
p.add_argument("final_src", type=Path, help="the repo tree at the final commit")
p.add_argument("--src-root", default=".")
p.add_argument("--max", type=int, default=400)
a = p.parse_args()
tickets = json.loads((a.task / "tests/tickets.json").read_text())
own = {re.sub(r"\[.*$", "", n) for k, v in tickets.items() if not k.startswith("T00") for n in v}


def run(tree: Path) -> dict:
    w = Path(tempfile.mkdtemp())
    shutil.copytree(tree, w / "r", symlinks=True)
    shutil.copytree(a.task / "tests/hidden", w / "r/tests_hidden")
    res = {}
    for f in sorted((w / "r/tests_hidden").rglob("test*.py")):
        if "/_c/" in str(f):
            continue
        rel = f.relative_to(w / "r")
        try:
            out = subprocess.run(["python", "-m", "pytest", "-q", "-rA", "-p", "no:cacheprovider", "-o", "addopts=", str(rel)],
                                 cwd=w / "r", capture_output=True, text=True, timeout=300,
                                 env={"PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHONPATH": str(w / "r" / a.src_root)}).stdout
        except subprocess.TimeoutExpired:
            continue
        for st, node in re.findall(r"(?m)^(PASSED|FAILED|ERROR) (\S+)", out):
            node = re.sub(r"\[.*$", "", node)
            res[node] = res.get(node, True) and st == "PASSED"
    shutil.rmtree(w, ignore_errors=True)
    return res


base, final = run(a.task / "environment/app"), run(a.final_src)
keep = sorted(n for n, ok in base.items() if ok and final.get(n) and n not in own)
random.Random(0).shuffle(keep)
tickets = {k: v for k, v in tickets.items() if not k.startswith("T00")}
if keep:
    tickets["T00-regression"] = sorted(keep[:a.max])
(a.task / "tests/tickets.json").write_text(json.dumps(tickets, indent=1))
src = json.loads((a.task / "tests/source.json").read_text())
src["regression_tests"] = len(tickets.get("T00-regression", []))
(a.task / "tests/source.json").write_text(json.dumps(src, indent=1))
print(a.task.name, "regression", src["regression_tests"], "of", len(keep))

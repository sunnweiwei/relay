"""A maintainer's work session replayed from a repo's real history: the repo at the commit before a run of consecutive
fix/feature commits, then one message per commit with the issue (or PR) it resolved, in order. Each later fix lands
in code the earlier ones changed, and the session's context fills mostly with the agent's own exploration (reading
modules, running tests, tracebacks). Graded per ticket by the tests the commit itself added or changed (the repo's
own tests, taken from the final commit of the run, hidden from the agent), plus one regression ticket of tests that
passed before the session and must still pass.

Kept per ticket: only test functions that pass on the real final code and fail on the code just before the commit
(so each one checks that commit's change). Run inside ar-gen:1 (pytest) with the repo checked out.

python3 build_chain.py REPO_DIR OWNER/REPO PKG_DIR TEST_DIR OUT NAME SHA... [--src-root .] [--max-regression 400]"""
import argparse, ast, json, os, re, shutil, subprocess, tempfile
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("repo", type=Path)
p.add_argument("slug")
p.add_argument("pkg", help="the package directory, relative to the repo (e.g. tomlkit or src/mistune)")
p.add_argument("tests", help="the tests directory, relative to the repo")
p.add_argument("out", type=Path)
p.add_argument("name")
p.add_argument("shas", nargs="+")
p.add_argument("--src-root", default=".", help="what goes on PYTHONPATH (e.g. src)")
p.add_argument("--max-regression", type=int, default=400)
p.add_argument("--per-commit-tests", action="store_true",
               help="grade each ticket on its test files as of its own commit (for repos whose test functions are large and "
                    "accumulate asserts from many commits), under tests_hidden/_c/T<nn>/")
p.add_argument("--texts", type=Path, help="cached issue texts (json), written if missing")
p.add_argument("--keep-ungraded", action="store_true", help="deliver every commit as a ticket, in order, also those with no "
               "test of their own (graded only through the regression ticket): the session asks for every change the later "
               "tests may build on, and runs longer")
p.add_argument("--absolute-imports", metavar="PKG", help="tests that live inside the package (e.g. pint/testsuite) and import "
               "it relatively: their `from ..x` imports become `from PKG.x`, as they must run from tests_hidden/")
p.add_argument("--texts-only", action="store_true", help="fetch the issue texts (needs gh; on the host) and stop")
a = p.parse_args()
R = a.repo.resolve()


def git(*args, **kw):
    return subprocess.run(["git", "-C", str(R), *args], capture_output=True, text=True, check=True, **kw).stdout


def export(sha, dest, path=""):
    dest.mkdir(parents=True, exist_ok=True)
    tar = subprocess.run(["git", "-C", str(R), "archive", sha, *([path] if path else [])], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(dest)], input=tar, check=True)


def tests_at(sha):
    """{(relpath, qualname): source} of every test function under the tests dir at sha."""
    out = {}
    for f in git("ls-tree", "-r", "--name-only", sha, a.tests).split():
        if not (f.endswith(".py") and os.path.basename(f).startswith("test")):
            continue
        src = git("show", f"{sha}:{f}")
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        rel = f[len(a.tests.rstrip("/")) + 1:]
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
                out[(rel, node.name)] = ast.get_source_segment(src, node)
            elif isinstance(node, ast.ClassDef) and (node.name.startswith("Test") or any(  # (unittest classes too)
                    (getattr(base, "attr", None) or getattr(base, "id", "")).endswith("TestCase") for base in node.bases)):
                for m in node.body:
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name.startswith("test"):
                        out[(rel, f"{node.name}::{m.name}")] = ast.get_source_segment(src, m)
    return out


def pytest(src_sha, nodes, work, timeout=240):
    """{node: passed} running the final commit's tests (as tests_hidden/) against src_sha's package."""
    shutil.rmtree(work, ignore_errors=True)
    export(src_sha, work)
    shutil.copytree(final_tests, work / "tests_hidden")
    res = {}
    for i in range(0, len(nodes), 300):
        batch = nodes[i:i + 300]
        for _ in range(3):  # (a node pytest cannot find, e.g. a test nested deeper than a class, stops the whole run:
            # it is dropped (counts as failing) and the rest run again)
            try:
                r = subprocess.run(["python", "-m", "pytest", "-q", "-rA", "-p", "no:cacheprovider", "-o", "addopts=",
                                    "--continue-on-collection-errors",  # (a module that fails to import, e.g. on an
                                    # optional dependency, would stop the run: its own nodes count as failing)
                                    *[f"tests_hidden/{n}" for n in batch]], cwd=work, capture_output=True, text=True,
                                   timeout=timeout, env={**os.environ, "PYTHONPATH": str(work / a.src_root)})
                stdout = r.stdout
            except subprocess.TimeoutExpired:  # (e.g. a performance fix's test on the code before it: counts as failing)
                stdout = "".join(f"FAILED tests_hidden/{n}\n" for n in batch)
                break
            if os.environ.get("BC_DEBUG"):  # (each run's output, for debugging a build)
                with open(os.environ["BC_DEBUG"], "a") as f:
                    f.write(f"=== {src_sha} {len(batch)} nodes\n{r.stdout[-3000:]}\n{r.stderr[-2000:]}\n")
            missing = set(re.findall(r"ERROR: (?:not found|found no collectors for):? \S*?tests_hidden/(\S+)", r.stdout + r.stderr))
            if not missing:
                break
            batch = [n for n in batch if n not in missing]
        for st, node in re.findall(r"(?m)^(PASSED|FAILED|ERROR) (\S+)", stdout):
            base = re.sub(r"\[.*$", "", node.removeprefix("tests_hidden/"))  # (parameter ids may hold spaces)
            res[base] = res.get(base, True) and st == "PASSED"
    return res


p2 = None
shas = [git("rev-parse", s).strip() for s in a.shas]
# --- the issue texts: the linked issue when the PR names one, else the PR, else the commit message
texts = json.loads(a.texts.read_text()) if a.texts and a.texts.exists() else {}


def gh(path):
    try:
        r = subprocess.run(["gh", "api", path], capture_output=True, text=True)
    except FileNotFoundError:  # (no GitHub CLI: the commit messages are the tickets)
        return None
    return json.loads(r.stdout) if r.returncode == 0 else None


def fetch_texts():
  for t in [{"sha": x, "subject": git("log", "-1", "--format=%s", x).strip()} for x in shas]:
    if t["sha"] in texts:
        continue
    msg = git("log", "-1", "--format=%B", t["sha"])
    m = re.search(r"#(\d+)", t["subject"])
    text = None
    if m:
        pr = gh(f"repos/{a.slug}/pulls/{m.group(1)}")
        if not pr:  # (the subject names an issue, not the PR)
            issue = gh(f"repos/{a.slug}/issues/{m.group(1)}")
            if issue and not issue.get("pull_request"):
                text = {"source": f"issue #{issue['number']}", "title": issue["title"], "body": issue.get("body") or ""}
        if pr:
            body = pr.get("body") or ""
            linked = re.findall(r"(?i)(?:fix(?:es|ed)?|close[sd]?|resolve[sd]?)\s*:?\s+(?:https://github.com/\S+/issues/|#)(\d+)", body)
            issue = gh(f"repos/{a.slug}/issues/{linked[0]}") if linked else None
            if issue and not issue.get("pull_request"):
                text = {"source": f"issue #{issue['number']}", "title": issue["title"], "body": issue.get("body") or ""}
            else:
                text = {"source": f"PR #{pr['number']}", "title": pr["title"], "body": body}
    if not text:
        lines = msg.strip().split("\n")
        text = {"source": "commit", "title": lines[0], "body": "\n".join(lines[1:]).strip()}
    texts[t["sha"]] = text
  if a.texts:
    a.texts.write_text(json.dumps(texts, indent=1))


if a.texts_only:
    fetch_texts()
    raise SystemExit(f"texts: {len(texts)}")

base, final = git("rev-parse", shas[0] + "^").strip(), shas[-1]
tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
final_tests = tmp / "final_tests"
export(final, tmp / "final_tree")  # (whole tree: test dirs may hold symlinks into the docs)
shutil.copytree(tmp / "final_tree" / a.tests, final_tests, symlinks=False, ignore_dangling_symlinks=True)
if a.absolute_imports:
    for f in final_tests.rglob("*.py"):
        f.write_text(re.sub(r"(?m)^(\s*)from \.\.(\w|\s+import)", lambda m: f"{m.group(1)}from {a.absolute_imports}"
                            + (m.group(2) if m.group(2)[0].isspace() else "." + m.group(2)), f.read_text()))
final_fns = tests_at(final)

# --- candidate tickets: test functions each commit added or changed that still exist at the end of the run
tickets = []
for i, sha in enumerate(shas):
    before, after = tests_at(sha + "^"), tests_at(sha)
    if a.per_commit_tests:
        changed = [k for k, v in after.items() if before.get(k) != v]
        sub = f"_c/T{i + 1:02d}"
        for rel in sorted({rel for rel, _ in changed}):
            dest = final_tests / sub / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(git("show", f"{sha}:{a.tests.rstrip('/')}/{rel}"))
        nodes = [f"{sub}/{rel}::{q}" for rel, q in changed]
    else:
        changed = [k for k, v in after.items() if before.get(k) != v and k in final_fns]
        nodes = [f"{rel}::{q}" for rel, q in changed]
    tickets.append({"sha": sha, "subject": git("log", "-1", "--format=%s", sha).strip(), "nodes": nodes})

# --- validation: each kept node passes on the final code and fails just before its commit
allnodes = sorted({n for t in tickets for n in t["nodes"]})
on_final = {} if a.per_commit_tests else pytest(final, allnodes, tmp / "w")
for t in tickets:
    if a.per_commit_tests and t["nodes"]:  # (one run per ticket: its files share basenames with other tickets')
        on_final.update(pytest(final, t["nodes"], tmp / "w"))
    prev = pytest(t["sha"] + "^", t["nodes"], tmp / "w") if t["nodes"] else {}
    t["kept"] = [n for n in t["nodes"] if on_final.get(n) and prev.get(n) is False]
    print(f"{t['sha'][:9]} {len(t['nodes'])} changed, {len(t['kept'])} kept  {t['subject'][:70]}", flush=True)

# --- regression: tests at the end of the run that already passed before it (behaviour the session must keep)
ticket_nodes = {n for t in tickets for n in t["nodes"]}
every = sorted(f"{rel}::{q}" for rel, q in final_fns if f"{rel}::{q}" not in ticket_nodes)
on_base = pytest(base, every, tmp / "w")
on_final_all = pytest(final, every, tmp / "w")
regression = [n for n in every if on_base.get(n) and on_final_all.get(n) and n not in ticket_nodes]
import random
random.Random(0).shuffle(regression)
regression = sorted(regression[:a.max_regression])

if any(t["sha"] not in texts for t in tickets):
    fetch_texts()
kept = tickets if a.keep_ungraded else [t for t in tickets if t["kept"]]
d = a.out / a.name
if d.exists():
    raise SystemExit(f"{d} exists")
(d / "environment/stream").mkdir(parents=True)
(d / "tests").mkdir()
export(base, d / "environment/app")
shutil.copytree(final_tests, d / "tests/hidden")
tk = {f"T{i + 1:02d}": [f"tests_hidden/{n}" for n in t["kept"]] for i, t in enumerate(kept) if t["kept"]}
if regression:
    tk["T00-regression"] = [f"tests_hidden/{n}" for n in regression]
(d / "tests/tickets.json").write_text(json.dumps(tk, indent=1))
(d / "tests/source.json").write_text(json.dumps({"repo": a.slug, "base": base, "final": final, "tickets": [
    {"ticket": f"T{i + 1:02d}", "sha": t["sha"], "subject": t["subject"], "text_source": texts[t["sha"]]["source"],
     "tests": t["kept"]} for i, t in enumerate(kept)], "regression_tests": len(regression)}, indent=1))


def clean(body):
    body = re.sub(r"<!--.*?-->", "", body, flags=re.S)
    return body.strip()[:4000]


chunks = []
for i, t in enumerate(kept):
    x = texts[t["sha"]]
    body = f"**Next item from the tracker** ({x['source'].split()[0]}): **{x['title']}**\n\n{clean(x['body'])}"
    chunks.append({"index": i, "header": f"ticket T{i + 1:02d}", "body": body})
with open(d / "environment/stream/chunks.jsonl", "w") as f:
    for c in chunks:
        f.write(json.dumps(c) + "\n")
proj = a.slug.split("/")[1]
(d / "instruction.md").write_text(f"""# Maintaining {proj}

You are a maintainer of `{proj}`; its repository is checked out at `/app` (the package is importable from there;
pytest is installed; there is no network). Items from the issue tracker arrive ONE AT A TIME in this conversation, in
the order the team wants them done. For each one, change the code in `/app` so the issue is resolved, as a careful
maintainer would (add or update tests if you like), and make sure the existing behaviour keeps working. When the item
is done, end your turn with a short note of what you changed; the next item arrives after that. Later items may touch
code you changed for earlier ones.

Your work is graded at the end on the repository's own tests for each item (hidden from you) and on the existing test
suite.
""")
(d / "task.toml").write_text(f"""[metadata]
author_name = "relay ar-val"
category = "context-management"
tags = ["ar-val", "maintainer-session", "{proj}"]
source = "{a.slug} {base[:9]}..{final[:9]}"

[agent]
timeout_sec = 2700.0

[environment]
workdir = "/app"
""" + (f'\n[environment.env]\nPYTHONPATH = "/app/{a.src_root}"\n' if a.src_root != "." else ""))
shutil.rmtree(tmp, ignore_errors=True)
print(d, len(kept), "tickets", sum(len(v) for k, v in tk.items() if not k.startswith("T00")), "ticket tests", len(regression), "regression")

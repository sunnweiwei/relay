"""Grade the test set's finished ProgramBench cells with the official evaluator, as v4's pbgrade-v4.py did:
pbgrade.py WORKERS CPUS. Grades go to test-v1/pb-grading/<queue>/<arm>/<task>/ (a graded cell is skipped)."""
import glob, json, os, shutil, subprocess, sys
T = "/usr0/home/weiweis/marl-root/relay-evals-2026-11/test-v1"
G = f"{T}/pb-grading"
workers, cpus = sys.argv[1], sys.argv[2]
todo = []
for v in glob.glob(f"{T}/*-gpt-*/pb/*/*/*/jobs/*/*__*/verifier/submission.tar.gz"):
    if ".failed-" in v:
        continue
    queue, _, arm, task = v.split(T + "/")[1].split("/")[:4]
    d = f"{G}/{queue}/{arm}/{task}"
    if os.path.exists(f"{d}/submission.tar.gz"):
        continue
    os.makedirs(d, exist_ok=True)
    shutil.copy(v, f"{d}/submission.tar.gz")
    todo.append(f"{G}/{queue}/{arm}")
todo = sorted(set(todo))
print("queue-arms to grade", len(todo), flush=True)
for chunk in [todo[i:i + 8] for i in range(0, len(todo), 8)]:
    r = subprocess.run(["docker", "run", "--rm", "-v", "/var/run/docker.sock:/var/run/docker.sock", "-v", f"{G}:{G}",
                        "-v", "/usr0/home/weiweis/marl-root/marl-team/cache:/cache", "marl-grader:0.1", "programbench", "eval",
                        *chunk, "-w", workers, "--docker-cpus", cpus], capture_output=True, text=True)
    open(f"{G}/eval.log", "a").write(r.stdout[-20000:] + r.stderr[-20000:])
    print("graded", chunk, r.returncode, flush=True)
for f in sorted(glob.glob(f"{G}/*/*/*/*.eval.json")):
    d = json.load(open(f))
    res = d.get("test_results") or []
    print(f.split(G + "/")[1].split(".eval")[0], len(res), sum(t.get("status") == "passed" for t in res), d.get("error_code"), flush=True)

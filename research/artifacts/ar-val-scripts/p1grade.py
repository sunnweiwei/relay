"""Grade P1 (ProgramLab) cells with ProgramBench's evaluator (image ar-grader:0.1): each submission.tar.gz under
RUN_ROOT/<run>/<arm>/<instance>/ is copied to GRADE_DIR/<arm>/<instance>/ and graded; prints passed/total per cell.
python3 p1grade.py RUN_ROOT GRADE_DIR [WORKERS] [CPUS]"""
import glob, json, os, shutil, subprocess, sys

root, grade = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
workers = sys.argv[3] if len(sys.argv) > 3 else "2"
cpus = sys.argv[4] if len(sys.argv) > 4 else "8"
arms = set()
for sub in glob.glob(f"{root}/*/*/*/jobs/*/*__*/verifier/submission.tar.gz"):
    run, arm, task = sub[len(root) + 1:].split("/")[:3]
    d = f"{grade}/{run}/{arm}/{task}"  # (the run too: repeats of a cell are separate runs)
    if glob.glob(f"{d}/*.eval.json"):
        continue
    os.makedirs(d, exist_ok=True)
    shutil.copy(sub, f"{d}/submission.tar.gz")
    arms.add(f"{grade}/{run}/{arm}")
if arms:
    subprocess.run(["docker", "run", "--rm", "-v", "/var/run/docker.sock:/var/run/docker.sock", "-v", f"{grade}:{grade}",
                    "-v", "/usr0/home/weiweis/marl-root/marl-team/cache:/cache", "ar-grader:0.2", "programbench", "eval",
                    *sorted(arms), "-w", workers, "--docker-cpus", cpus], check=False, stdout=open(f"{grade}/eval.log", "a"),
                   stderr=subprocess.STDOUT)
for f in sorted(glob.glob(f"{grade}/*/*/*/*.eval.json")):
    d = json.load(open(f))
    res = d.get("test_results") or []
    run, arm, task = f[len(grade) + 1:].split("/")[:3]
    print(json.dumps({"run": run, "arm": arm, "task": task, "passed": sum(t.get("status") == "passed" for t in res), "total": len(res),
                      "error": d.get("error_code")}))

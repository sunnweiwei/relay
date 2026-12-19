"""Re-derive every incident-logs answer from the stream's text alone and compare with gold.json.
python3 incident_logs_solve.py TASK_DIR..."""
import json, re, sys
from pathlib import Path


def secs(hms):
    h, m, s = map(int, hms.split(":"))
    return 3600 * h + 60 * m + s


def solve(chunks):
    version, lines, answers = {}, [], {}
    for c in chunks:
        body = c["body"]
        if c["header"] == "morning versions":
            version = dict(re.findall(r"(?m)^- ([\w-]+): (\S+)$", body))
        elif c["header"].startswith("logs "):
            lines += body.split("```\n")[1].split("\n```")[0].splitlines()
        elif c["header"].startswith("question "):
            qid = c["header"].split()[1]
            if m := re.search(r"first log line with `err=(\w+)`", body):
                first = next(i for i, l in enumerate(lines) if f"err={m[1]}" in l)
                a = [l for l in lines[:first] if "svc=deployer" in l][-1].split("change=")[1].split()[0]
            elif m := re.search(r"first request that failed with `err=(\w+)`", body):
                a = next(l for l in lines if f"err={m[1]}" in l).split("trace=")[1].split()[0]
            elif m := re.search(r"Which service logged the first line with `err=(\w+)`", body):
                a = next(l for l in lines if f"err={m[1]}" in l).split("svc=")[1].split()[0]
            elif m := re.search(r"from `([\w-]+)` carry `err=(\w+)` with a timestamp from ([\d:]+) \(inclusive\) to ([\d:]+)", body):
                lo, hi = secs(m[3]), secs(m[4])
                a = str(sum(1 for l in lines if lo <= secs(l[11:19]) < hi and f"svc={m[1]} " in l and f"err={m[2]}" in l))
            elif m := re.search(r"from `([\w-]+)` have `status=(\d+)` with a timestamp from ([\d:]+) \(inclusive\) to ([\d:]+)", body):
                lo, hi = secs(m[3]), secs(m[4])
                a = str(sum(1 for l in lines if lo <= secs(l[11:19]) < hi and f"svc={m[1]} " in l and f" status={m[2]} " in l))
            else:
                m = re.search(r"version of `([\w-]+)` was running at ([\d:]+)", body)
                at, a = secs(m[2]), version[m[1]]
                for l in lines:
                    if "svc=deployer" in l and f"target={m[1]} " in l and secs(l[11:19]) < at:
                        a = l.split("version=")[1].split()[0]
            answers[qid] = f"{qid}={a};"
    return answers


if __name__ == "__main__":
    bad = 0
    for d in map(Path, sys.argv[1:]):
        chunks = [json.loads(l) for l in open(d / "environment/stream/chunks.jsonl")]
        gold = {q["key"]: q["value"] for q in json.load(open(d / "tests/gold.json"))["queries"]}
        got = solve(chunks)
        wrong = {q: (gold[q], got.get(q)) for q in gold if got.get(q) != gold[q]}
        bad += len(wrong)
        kinds = [c["body"].split("?")[0][-60:] for c in chunks if c["header"].startswith("question")]
        print(f"{d.name}: {len(gold)} questions, {len(gold) - len(wrong)} re-derived equal", wrong or "")
    sys.exit(1 if bad else 0)

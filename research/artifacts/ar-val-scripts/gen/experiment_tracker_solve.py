"""Re-derive every experiment-tracker answer from the stream's text alone and compare with gold.json (the generator's
state is not used). python3 experiment_tracker_solve.py TASK_DIR..."""
import json, re, sys
from pathlib import Path


def solve(chunks):
    runs, tags, answers = {}, {}, {}
    for ch in chunks:
        body, h = ch["body"], ch["header"]
        if h == "tracker":
            for e in body.splitlines()[2:]:
                if m := re.match(r"(r-\d+) launched by \S+: (.*)$", e):
                    runs[m[1]] = {"cfg": dict(kv.split("=") for kv in m[2].split()), "state": "running"}
                elif m := re.match(r"(r-\d+) finished: val_loss=(\S+) val_acc=(\S+) ", e):
                    runs[m[1]].update(state="finished", val_loss=m[2], val_acc=m[3])
                elif m := re.match(r"(r-\d+) crashed: (.+)$", e):
                    runs[m[1]].update(state="crashed", crash=m[2])
                elif m := re.match(r"tag `(\S+)` moved (?:from \S+ )?to (r-\d+)", e):
                    tags[m[1]] = m[2]
                elif e.startswith("eval fix by"):
                    for rid, acc in re.findall(r"(r-\d+) val_acc=(\S+?)(?:,|\s)", e):
                        runs[rid]["val_acc"] = acc
                elif m := re.match(r"(r-\d+) deleted by", e):
                    del runs[m[1]]
                else:
                    raise ValueError(e)
        elif h.startswith("question "):
            qid = h.split()[1]
            if m := re.search(r"what is the val_acc of (r-\d+)", body):
                answers[qid] = f"{m[1]}.val_acc={runs[m[1]]['val_acc']};"
            elif m := re.search(r"with (\w+)=(\S+) and (\w+)=(\S+), which has the (lowest val_loss|highest val_acc)", body):
                f1, v1, f2, v2, which = m.groups()
                metric = "val_loss" if "loss" in which else "val_acc"
                pool = [x for x, d in runs.items() if d["state"] == "finished" and d["cfg"][f1] == v1 and d["cfg"][f2] == v2]
                best = sorted(pool, key=lambda x: (float(runs[x][metric]) if metric == "val_loss" else -float(runs[x][metric]), x))[0]
                answers[qid] = f"best.{f1}:{v1}.{f2}:{v2}.{metric}={best};"
            elif m := re.search(r"how many runs with (\w+)=(\S+) have crashed with OOM", body):
                n = sum(1 for d in runs.values() if d["state"] == "crashed" and d["crash"] == "OOM" and d["cfg"][m[1]] == m[2])
                answers[qid] = f"oom.{m[1]}:{m[2]}={n};"
            elif m := re.search(r"which run holds the tag `(\S+)`", body):
                answers[qid] = f"tag.{m[1]}={tags.get(m[1], 'none')};"
    return answers


if __name__ == "__main__":
    bad = 0
    for d in map(Path, sys.argv[1:]):
        chunks = [json.loads(l) for l in open(d / "environment/stream/chunks.jsonl")]
        gold = {q["key"]: q["value"] for q in json.load(open(d / "tests/gold.json"))["queries"]}
        got = solve(chunks)
        wrong = {q: (gold[q], got.get(q)) for q in gold if got.get(q) != gold[q]}
        bad += len(wrong)
        print(f"{d.name}: {len(gold)} questions, {len(gold) - len(wrong)} re-derived equal", wrong or "")
    sys.exit(1 if bad else 0)

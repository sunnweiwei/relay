"""Re-derive every requirements-memory answer from the stream's text alone and compare with gold.json.
python3 requirements_memory_solve.py TASK_DIR..."""
import json, re, sys
from pathlib import Path


def solve(chunks):
    value, answers, history = {}, {}, {}
    for c in chunks:
        body = c["body"]
        if c["header"].startswith("decisions "):
            f = re.search(r"decisions for \*\*(.+?)\*\*", body)[1]
            value[f] = dict(re.findall(r"(?m)^- (.+?): (.+)$", body))
        elif c["header"].startswith("amend "):
            f, label, new = re.search(r"Updated decision \((.+?)\) - (.+?): (.+) \(was .+\)$", body, re.M).groups()
            history.setdefault((f, label), []).append(value[f][label])
            value[f][label] = new
        elif c["header"].startswith("question "):
            qid = c["header"].split()[1]
            if m := re.search(r"for \*\*(.+?)\*\*, what was the (.+?) just before its most recent change\?", body):
                answers[qid] = f"{qid}={history[(m[1], m[2])][-1]};"
            elif m := re.search(r"for \*\*(.+?)\*\*, how many times has the (.+?) been changed", body):
                answers[qid] = f"{qid}={len(history.get((m[1], m[2]), []))};"
            else:
                f, label = re.search(r"for \*\*(.+?)\*\*, what is the (.+?) now in force\?", body).groups()
                answers[qid] = f"{qid}={value[f][label]};"
    return answers


if __name__ == "__main__":
    bad = 0
    for d in map(Path, sys.argv[1:]):
        chunks = [json.loads(l) for l in open(d / "environment/stream/chunks.jsonl")]
        gold = {q["key"]: q["value"] for q in json.load(open(d / "tests/gold.json"))["queries"]}
        got = solve(chunks)
        wrong = {q: (gold[q], got.get(q)) for q in gold if got.get(q) != gold[q]}
        bad += len(wrong)
        amended = sum(c["header"].startswith("amend ") for c in chunks)
        print(f"{d.name}: {len(gold)} questions, {len(gold) - len(wrong)} re-derived equal, {amended} amendments", wrong or "")
    sys.exit(1 if bad else 0)

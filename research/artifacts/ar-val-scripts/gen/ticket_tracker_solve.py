"""Re-derive every ticket-tracker answer from the stream's text alone and compare with gold.json (the generator's state
is not used). python3 ticket_tracker_solve.py TASK_DIR..."""
import json, re, sys
from pathlib import Path


def solve(chunks):
    T, blocks, answers = {}, set(), {}
    closed = ("Done", "Won't Do")
    for ch in chunks:
        body, h = ch["body"], ch["header"]
        if h == "intro":
            for line in body.split("```\n")[1].split("```")[0].splitlines()[1:]:
                tid, _title, comp, prio, who, st, labels = [x.strip() for x in line.split(" | ")]
                T[tid] = dict(comp=comp, assignee=None if who == "unassigned" else who, status=st, dup=None,
                              labels=set() if labels == "labels: -" else set(labels[len("labels: "):].split(", ")))
        elif h == "digest":
            for line in body.splitlines()[2:]:
                e = line.split("] ", 1)[1]
                if m := re.match(r"(PLAT-\d+) created by \S+: \".*\" \(component (\w+), P\d\)$", e):
                    T[m[1]] = dict(comp=m[2], assignee=None, status="Open", dup=None, labels=set())
                elif m := re.match(r"(PLAT-\d+) assignee: \S+ → (\S+) \(by", e):
                    T[m[1]]["assignee"] = None if m[2] == "unassigned" else m[2]
                elif m := re.match(r"(PLAT-\d+) status: .+? → (.+?) \(by", e):
                    T[m[1]]["status"] = m[2]
                elif re.match(r"PLAT-\d+ priority:", e):
                    pass
                elif m := re.match(r"(PLAT-\d+) label (added|removed): (\S+) \(by", e):
                    (T[m[1]]["labels"].add if m[2] == "added" else T[m[1]]["labels"].discard)(m[3])
                elif m := re.match(r"(PLAT-\d+) now blocks (PLAT-\d+)", e):
                    blocks.add((m[1], m[2]))
                elif m := re.match(r"(PLAT-\d+) no longer blocks (PLAT-\d+)", e):
                    blocks.discard((m[1], m[2]))
                elif m := re.match(r"(PLAT-\d+) closed as duplicate of (PLAT-\d+)", e):
                    T[m[1]]["status"], T[m[1]]["dup"] = "Done", m[2]
                elif m := re.match(r"(PLAT-\d+) component: \w+ → (\w+)", e):
                    T[m[1]]["comp"] = m[2]
                elif m := re.match(r"Bulk change by \S+: every (\w+) ticket in status (.+?) assigned to (\S+) is now assigned to (\S+) \(", e):
                    for x in T.values():
                        if x["comp"] == m[1] and x["status"] == m[2] and x["assignee"] == m[3]:
                            x["assignee"] = m[4]
                elif m := re.match(r"Bulk change by \S+: label (\S+) added to every open (\w+) ticket", e):
                    for x in T.values():
                        if x["comp"] == m[2] and x["status"] not in closed:
                            x["labels"].add(m[1])
                else:
                    raise ValueError(e)
        elif h.startswith("question "):
            qid = h.split()[1]
            if m := re.search(r"who is (PLAT-\d+) assigned to", body):
                x = T[m[1]]
                answers[qid] = f"{m[1]}={x['assignee'] or 'unassigned'},{x['status']};"
            elif m := re.search(r"(PLAT-\d+) was closed as a duplicate", body):
                t = m[1]
                while T[t]["dup"]:
                    t = T[t]["dup"]
                answers[qid] = f"{m[1]}={t};"
            elif m := re.search(r"currently block (PLAT-\d+)\?", body):
                b = sorted((a for a, x in blocks if x == m[1] and T[a]["status"] not in closed), key=lambda z: int(z[5:]))
                answers[qid] = f"{m[1]}.blockers={','.join(b) or 'none'};"
            elif m := re.search(r"which labels does (PLAT-\d+) have", body):
                answers[qid] = f"{m[1]}.labels={','.join(sorted(T[m[1]]['labels'])) or 'none'};"
            elif m := re.search(r"how many (\w+) tickets are in status (.+?) right now", body):
                n = sum(1 for x in T.values() if x["comp"] == m[1] and x["status"] == m[2])
                answers[qid] = f"{m[1]}.{m[2].replace(' ', '_')}={n};"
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

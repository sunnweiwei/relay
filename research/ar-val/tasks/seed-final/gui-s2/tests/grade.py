"""Grade a back-office shift: each requested change (or undo) holds its expected value in the app's final records, and
each question's answer (`Qnnn=value;` in the turn that received it) matches. Unrequested edits are counted and listed.
python3 grade.py --workdir W --agent-dir A --out O --service-dir S"""
import argparse, json, re
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--workdir")
p.add_argument("--agent-dir", type=Path)
p.add_argument("--out", type=Path)
p.add_argument("--service-dir", type=Path)
a = p.parse_args()
here = Path(__file__).parent
spec = json.loads((here / "checks.json").read_text())
gold = json.loads((here / "gold.json").read_text())["queries"]
final = json.loads((a.service_dir / "db.json").read_text())


def get(db, ent, rid):
    return next(x for x in db[ent] if x["id"] == rid)


changes = [{**c, "got": get(final, c["ent"], c["id"])[c["field"]]} for c in spec["checks"]]
for c in changes:
    c["right"] = c["got"] == c["value"]
collateral = []
for ent, rows in spec["expected"].items():
    for r in rows:
        f = get(final, ent, r["id"])
        for k, v in r.items():
            if f.get(k) != v and not any(c["ent"] == ent and c["id"] == r["id"] and c["field"] == k for c in spec["checks"]):
                collateral.append({"ent": ent, "id": r["id"], "field": k, "expected": v, "got": f.get(k)})

record = a.agent_dir / "interactive_stream.json"
log = json.loads(record.read_text())["log"] if record.exists() else []
turn_of = {x["index"]: x["turn"] for x in log if x.get("kind") == "op"}


def turn_text(n):
    out, f = [], a.agent_dir / f"codex-turn-{n:04d}.jsonl"
    for line in open(f, errors="replace") if f.exists() else []:
        try:
            e = json.loads(line)
        except ValueError:
            continue
        it = e.get("item") or {}
        if e.get("type") == "item.completed" and it.get("type") == "agent_message":
            out.append(it.get("text", ""))
    return "\n".join(out)


answers = []
for q in gold:
    i = q["request"] - 1
    text = turn_text(turn_of[i]) if i in turn_of else ""
    found = re.findall(rf"(?<![\w.-]){re.escape(q['key'])}=([^;\n`]*);", text)
    got = f"{q['key']}={found[-1].strip()};" if found else None
    answers.append({**q, "got": got, "right": got == q["value"], "delivered": i in turn_of})
total = len(changes) + len(answers)
score = (sum(c["right"] for c in changes) + sum(x["right"] for x in answers)) / total if total else 0.0
a.out.mkdir(parents=True, exist_ok=True)
(a.out / "result.json").write_text(json.dumps({
    "score": round(score, 4), "changes_right": sum(c["right"] for c in changes), "changes": len(changes),
    "answers_right": sum(x["right"] for x in answers), "answers": len(answers), "unrequested_edits": len(collateral),
    "change_details": changes, "answer_details": answers, "unrequested": collateral[:50]}, indent=1))
print(score)

"""Replace a maintainer task's ticket texts with written issue descriptions (DESC.json: {task: {ticket: {title, body}}});
tickets without one keep their original text. python3 apply_descriptions.py DESC.json TASKS_ROOT"""
import json, sys
from pathlib import Path

desc, root = json.load(open(sys.argv[1])), Path(sys.argv[2])
for task, tickets in desc.items():
    f = root / task / "environment/stream/chunks.jsonl"
    rows = [json.loads(l) for l in open(f) if l.strip()]
    for r in rows:
        t = r["header"].split()[1]
        if t in tickets:
            r["body"] = f"**Next item from the tracker** (issue): **{tickets[t]['title']}**\n\n{tickets[t]['body'].strip()}"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    src = json.loads((root / task / "tests/source.json").read_text())
    for x in src["tickets"]:
        if x["ticket"] in tickets:
            x["text_source"] += " + written description"
    (root / task / "tests/source.json").write_text(json.dumps(src, indent=1))
    print(task, len(tickets), "descriptions applied")

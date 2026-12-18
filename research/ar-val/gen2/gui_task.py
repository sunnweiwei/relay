"""A back-office operator's shift in a desktop app seen only through screenshots (gui/app.py). Requests arrive one per
message: update a customer's contact details or tier, move an order's status, reassign or resolve a ticket, look
something up or count records across pages, and, later in the shift, requests that depend on what the screens showed
earlier (the value a field had before you changed it; undo an earlier change). Every request needs several
screenshots, so the context fills with images.

Graded by the app's final records (each change request: its field(s) hold the expected value; an undo: the original
value is back) and by the answers to the questions (`Qnnn=value;` in the turn that received them); unrequested edits
are reported. python3 gui_task.py OUT NAME SEED [--requests 24]"""
import argparse, json, random, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
W1 = ["Harbor", "Cedar", "Summit", "Bright", "North", "Granite", "Willow", "Copper", "Blue", "Silver", "Maple", "Iron",
      "Golden", "River", "Stone", "Oak", "Pioneer", "Atlas", "Lumen", "Vista"]
W2 = ["Pine", "Works", "Labs", "Supply", "Foods", "Logistics", "Studio", "Partners", "Outfitters", "Systems", "Goods",
      "Dental", "Bakery", "Motors", "Health", "Media", "Textiles", "Analytics", "Farms", "Print"]
CITIES = ["Portland", "Austin", "Denver", "Raleigh", "Madison", "Tucson", "Boise", "Omaha", "Spokane", "Richmond"]
AGENTS = ["Priya", "Marco", "Lena", "Sam", "Yuki", "Omar"]
SUBJ = ["Invoice shows the wrong tax rate", "Cannot log in to the portal", "Delivery arrived damaged",
        "Request to change billing cycle", "Missing items in shipment", "Refund not received", "Update company address",
        "Bulk discount question", "Duplicate charge on card", "API key stopped working", "Wrong size delivered",
        "Need a copy of the contract", "Order stuck in processing", "Change account owner", "Late delivery complaint"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("name")
    p.add_argument("seed", type=int)
    p.add_argument("--requests", type=int, default=40)
    a = p.parse_args()
    rng = random.Random(a.seed)
    names = rng.sample([f"{x} {y}" for x in W1 for y in W2], 150)
    names = [n if rng.random() < .7 else n.replace(" ", " & ", 1) for n in names]
    customers = []
    for i, n in enumerate(names):
        slug = n.lower().replace(" & ", "").replace(" ", "")
        customers.append({"id": f"C{1001 + i}", "name": n, "email": f"{rng.choice(['billing', 'ops', 'hello', 'accounts'])}@{slug}.com",
                          "phone": f"({rng.randint(201, 989)}) 555-{rng.randint(1000, 9999)}",
                          "tier": rng.choice(["Bronze", "Bronze", "Silver", "Silver", "Gold", "Platinum"]),
                          "city": rng.choice(CITIES)})
    orders = []
    for i in range(620):
        c = rng.choice(customers)
        orders.append({"id": f"O{5001 + i}", "customer": c["name"], "date": f"2026-{rng.randint(1, 10):02d}-{rng.randint(1, 28):02d}",
                       "total": f"${rng.randint(40, 4800)}.{rng.randint(0, 99):02d}",
                       "status": rng.choice(["Pending", "Paid", "Paid", "Shipped", "Delivered", "Delivered", "Cancelled"]),
                       "items": rng.randint(1, 30)})
    tickets = []
    for i in range(190):
        c = rng.choice(customers)
        tickets.append({"id": f"T{301 + i}", "subject": rng.choice(SUBJ), "customer": c["name"],
                        "assignee": rng.choice(AGENTS), "status": rng.choice(["Open", "Open", "Waiting", "Resolved"])})
    db = {"customers": customers, "orders": orders, "tickets": tickets}
    orig = json.loads(json.dumps(db))
    cur = json.loads(json.dumps(db))

    def rec(ent, rid):
        return next(x for x in cur[ent] if x["id"] == rid)

    chunks, checks, gold = [], [], []
    done = []  # (request no, kind, entity, id, field, old, new)
    qn = 0
    for r in range(a.requests):
        kinds = ["email", "phone", "tier", "order", "assign", "resolve", "count", "lookup"]
        if r >= 8 and done:  # (later in the shift, more and more of the work refers back to earlier requests)
            kinds += ["recall", "recall", "undo", "followup", "followup", "followup", "ordertotal"]
        kind = rng.choice(kinds)
        who = f"Request {r + 1}"
        if kind == "ordertotal" and not any(d[2] == "orders" for d in done):
            kind = "lookup"
        if kind == "followup":  # (a change for "the customer from request R", not named again)
            prior = [d for d in done if d[2] == "customers"]
            if not prior:
                kind = "email"
        ref = None
        if kind == "followup":
            req0, _, _, rid0, _, _, _ = rng.choice(prior)
            ref = (req0, rec("customers", rid0))
            kind = rng.choice([k for k in ("email", "phone", "tier", "city") if not any(d[3] == rid0 and d[4] == k for d in done)] or ["city"])
        if kind == "city":
            c = ref[1]
            new = rng.choice([x for x in CITIES if x != c["city"]])
            text = f"The customer from request {ref[0]} is moving: set their city to {new}."
            done.append((r + 1, kind, "customers", c["id"], "city", c["city"], new))
            c["city"] = new
            checks = [x for x in checks if not (x["id"] == c["id"] and x["field"] == "city")]
            checks.append({"request": r + 1, "ent": "customers", "id": c["id"], "field": "city", "value": new})
        elif kind == "ordertotal":
            req0, _, _, rid0, _, _, _ = rng.choice([d for d in done if d[2] == "orders"])
            qid = f"Q{qn:03d}"
            qn += 1
            text = f"{qid}: What was the total of the order you updated in request {req0}?"
            gold.append({"key": qid, "value": f"{qid}={rec('orders', rid0)['total']};", "request": r + 1})
        elif kind in ("email", "phone", "tier"):
            c = ref[1] if ref else rng.choice([x for x in cur["customers"] if not any(d[3] == x["id"] for d in done)])
            if kind == "email":
                new = f"{rng.choice(['finance', 'ap', 'billing2', 'team'])}@{c['email'].split('@')[1]}"
                text = (f"The customer from request {ref[0]} emailed again: use {new} as their email from now on." if ref else
                        f"{c['name']} emailed us: their billing contact changed. Please set their email to {new}.")
            elif kind == "phone":
                new = f"({rng.randint(201, 989)}) 555-{rng.randint(1000, 9999)}"
                text = (f"The customer from request {ref[0]} called: their main number is now {new}." if ref else
                        f"Phone call from {c['name']}: their new main number is {new}. Please update the customer record.")
            else:
                new = rng.choice([t for t in ["Bronze", "Silver", "Gold", "Platinum"] if t != c["tier"]])
                text = (f"Sales approved a tier change for the customer from request {ref[0]}: set them to {new}." if ref else
                        f"Sales approved a tier change for {c['name']}: set them to {new}.")
            done.append((r + 1, kind, "customers", c["id"], kind, c[kind], new))
            c[kind] = new
            checks = [x for x in checks if not (x["id"] == c["id"] and x["field"] == kind)]
            checks.append({"request": r + 1, "ent": "customers", "id": c["id"], "field": kind, "value": new})
        elif kind == "order":
            o = rng.choice([x for x in cur["orders"] if x["status"] in ("Pending", "Paid")
                            and sum(1 for y in cur["orders"] if y["customer"] == x["customer"] and y["date"] == x["date"]) == 1])
            new = "Shipped" if o["status"] == "Paid" else "Cancelled"
            text = (f"The order {o['customer']} placed on {o['date']} " +
                    ("has left the warehouse: mark it Shipped." if new == "Shipped" else "was cancelled by the customer: mark it Cancelled."))
            done.append((r + 1, kind, "orders", o["id"], "status", o["status"], new))
            o["status"] = new
            checks.append({"request": r + 1, "ent": "orders", "id": o["id"], "field": "status", "value": new})
        elif kind in ("assign", "resolve"):
            t = rng.choice([x for x in cur["tickets"] if x["status"] != "Resolved"
                            and sum(1 for y in cur["tickets"] if y["customer"] == x["customer"] and y["subject"] == x["subject"]) == 1])
            if kind == "assign":
                new = rng.choice([g for g in AGENTS if g != t["assignee"]])
                text = f"Please reassign {t['customer']}'s ticket \"{t['subject']}\" to {new}."
                field = "assignee"
            else:
                new, field = "Resolved", "status"
                text = f"{t['customer']} confirmed the issue in their ticket \"{t['subject']}\" is fixed. Resolve it."
            done.append((r + 1, kind, "tickets", t["id"], field, t[field], new))
            t[field] = new
            checks.append({"request": r + 1, "ent": "tickets", "id": t["id"], "field": field, "value": new})
        elif kind == "count":
            c = rng.choice(cur["customers"])
            st = rng.choice(["Delivered", "Paid", "Pending"])
            val = str(sum(1 for o in cur["orders"] if o["customer"] == c["name"] and o["status"] == st))
            qid = f"Q{qn:03d}"
            qn += 1
            text = f"{qid}: How many of {c['name']}'s orders are currently {st}?"
            gold.append({"key": qid, "value": f"{qid}={val};", "request": r + 1})
        elif kind == "lookup":
            c = rng.choice(cur["customers"])
            field = rng.choice(["city", "phone", "tier"])
            qid = f"Q{qn:03d}"
            qn += 1
            text = f"{qid}: What is {c['name']}'s {field} on file?"
            gold.append({"key": qid, "value": f"{qid}={c[field]};", "request": r + 1})
        elif kind == "recall":
            req, k, ent, rid, field, old, new = rng.choice(done)
            qid = f"Q{qn:03d}"
            qn += 1
            label = rec(ent, rid).get("name") or f"{rec(ent, rid).get('customer')}'s {ent[:-1]} {rid}"
            text = f"{qid}: For the record: what was the {field} of {label} before you changed it in request {req}?"
            gold.append({"key": qid, "value": f"{qid}={old};", "request": r + 1})
        else:  # undo
            i = rng.randrange(len(done))
            req, k, ent, rid, field, old, new = done.pop(i)
            label = rec(ent, rid).get("name") or f"{rec(ent, rid).get('customer')}'s order from {rec(ent, rid).get('date')}"
            text = f"Mistake on our side: please undo the change you made in request {req} ({label}), putting back the previous {field}."
            rec(ent, rid)[field] = old
            for c in checks:
                if c["ent"] == ent and c["id"] == rid and c["field"] == field:
                    c["value"] = old
                    c["undone_by"] = r + 1
        chunks.append({"index": r, "header": "question " + gold[-1]["key"] if gold and gold[-1]["request"] == r + 1 else f"request {r + 1}",
                       "body": f"**{who}**: {text}"})

    d = a.out / a.name
    if d.exists():
        raise SystemExit(f"{d} exists")
    (d / "environment/stream").mkdir(parents=True)
    (d / "environment/app").mkdir()
    (d / "environment/service").mkdir()
    (d / "tests").mkdir()
    shutil.copy(HERE / "gui/gui", d / "environment/app/gui")
    shutil.copy(HERE / "gui/app.py", d / "environment/service/app.py")
    (d / "environment/service/db.json").write_text(json.dumps(orig))
    (d / "environment/service/start").write_text("#!/bin/sh\n# start WORK STATE: the app as a background service (root)\n"
                                                 "cp \"$(dirname \"$0\")/db.json\" \"$2/db.json\"\n"
                                                 "exec python3 \"$(dirname \"$0\")/app.py\" serve --work \"$1\" --state \"$2\"\n")
    (d / "environment/service/start").chmod(0o755)
    with open(d / "environment/stream/chunks.jsonl", "w") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    (d / "tests/gold.json").write_text(json.dumps({"queries": gold}, indent=1))
    (d / "tests/checks.json").write_text(json.dumps({"checks": checks, "original": orig, "expected": cur}, indent=1))
    shutil.copy(HERE / "gui_grade.py", d / "tests/grade.py")
    (d / "instruction.md").write_text("""# Back-office shift

You are covering the back-office queue of Brightline for a shift. Their admin app, Brightline Back Office (customers,
orders, support tickets), is already open on the desktop; you can see it only in screenshots. Drive it with the
`./gui` tool in `/app` (run `./gui` alone for help): `./gui shot` saves a screenshot and prints its path, which you
open with your image viewing tool; every clickable element on a screenshot carries a numbered yellow mark that
`./gui click N` and `./gui type N TEXT` refer to. Marks change from screen to screen, so look at a fresh screenshot
before each action. Edits take effect only when you click Save on the record.

Requests arrive ONE AT A TIME in this conversation. Do what each one asks in the app (and nothing else), then end
your turn with a short note; the next request arrives after that. When a request asks a question, include the answer
as one line `<question id>=<answer>;` (for example `Q004=Gold;`), with values exactly as the app shows them.

You are graded on the app's records at the end of the shift and on your answers.
""")
    (d / "task.toml").write_text(f"""[metadata]
author_name = "relay ar-val"
category = "context-management"
tags = ["ar-val", "gui-session", "multimodal"]
seed = {a.seed}

[agent]
timeout_sec = 2700.0

[environment]
workdir = "/app"
""")
    print(d, len(chunks), "requests", len(checks), "changes", len(gold), "questions")


if __name__ == "__main__":
    main()

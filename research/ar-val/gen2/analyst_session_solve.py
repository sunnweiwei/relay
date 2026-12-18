"""Re-derive every analyst_session answer with plain Python (csv, zoneinfo; no pandas) from the task's data files and
each question's recorded definitions, and compare with gold. python3 analyst_session_solve.py TASK_DIR"""
import csv, json, sys
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

d = Path(sys.argv[1])
cust = {r["customer_id"]: r for r in csv.DictReader(open(d / "environment/app/data/customers.csv"))}
orders = list(csv.DictReader(open(d / "environment/app/data/orders.csv")))
gold = {q["key"]: q for q in json.load(open(d / "tests/gold.json"))["queries"]}
qs = json.load(open(d / "tests/questions.json"))
by_id = {q["qid"]: q for q in qs}


def rows(r):
    out = []
    for o in orders:
        dom = cust[o["customer_id"]]["email"].split("@")[1]
        if any(dom == x or dom.endswith("." + x) for x in r["internal"]) or o["customer_id"] in set(r.get("blocked") or []):
            continue
        qty = int(o["qty"])
        if r["bulk"] is not None and qty >= r["bulk"] and o["channel"] != "wholesale":
            continue
        t = datetime.strptime(o["created_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=ZoneInfo("UTC"))
        if r["tz"] != "UTC":
            t = t.astimezone(ZoneInfo(r["tz"]))
        day = t.date()
        month = f"{day.year:04d}-{day.month:02d}"
        back = day.weekday() if r["week_start"] == "monday" else (day.weekday() + 1) % 7
        cat = o["category"]
        if r["merge"] and cat in ("Home", "Garden"):
            cat = "Home & Garden"
        rev = (qty * float(o["unit_price"]) * (1 - float(o["discount"])) - float(o["refund_amount"])) * r["fx"][month][o["currency"]]
        out.append({"country": o["country"], "channel": o["channel"], "month": month, "cat": cat, "rev": rev,
                    "is_rev": o["status"] in ("completed", "partially_refunded"), "cid": o["customer_id"],
                    "seg": cust[o["customer_id"]]["segment"], "week": str(day - timedelta(days=back))})
    return out


cache, bad = {}, 0
for q in qs:
    key = json.dumps(q["rules"], sort_keys=True)
    if key not in cache:
        cache[key] = rows(q["rules"])
    R = cache[key]
    k = q["kind"]
    if k == "delta":
        p = by_id[q["of"]]
        now = sum(x["rev"] for x in R if x["is_rev"] and x["country"] == p["country"] and x["month"] == p["month"])
        val = f"{now - float(p['value']):.2f}"
    elif k == "revenue":
        val = f"{sum(x['rev'] for x in R if x['is_rev'] and x['country'] == q['country'] and x['month'] == q['month']):.2f}"
    elif k == "orders":
        val = str(sum(1 for x in R if x["channel"] == q["channel"] and x["week"] == q["week"]))
    elif k == "buyers":
        val = str(len({x["cid"] for x in R if x["is_rev"] and x["month"] == q["month"] and x["seg"] == q["segment"]}))
    elif k == "topcat":
        g = defaultdict(float)
        for x in R:
            if x["is_rev"] and x["month"] == q["month"]:
                g[x["cat"]] += x["rev"]
        val = sorted(g, key=g.get, reverse=True)[1]
    elif k == "aov":
        s = [x["rev"] for x in R if x["is_rev"] and x["channel"] == q["channel"] and x["month"] == q["month"]]
        val = f"{sum(s) / len(s):.2f}"
    want = gold[q["qid"]]["value"].split("=", 1)[1].rstrip(";")
    tol = gold[q["qid"]].get("tolerance", 0)
    ok = abs(float(val) - float(want)) <= tol if tol else val == want
    bad += not ok
    if not ok:
        print("MISMATCH", q["qid"], k, val, want)
print(f"{len(qs) - bad}/{len(qs)} answers re-derived")
sys.exit(1 if bad else 0)

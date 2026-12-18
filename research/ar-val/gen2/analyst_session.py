"""A data-analysis work session: an analyst answers a manager's metric questions over a few months of marketplace
orders (CSV files in the work directory). The definitions the numbers depend on (which accounts are internal, what
revenue means, FX rates, the date convention, category merges, the bulk-order rule, the week start) exist only in the
conversation: they arrive one by one, inside long meeting notes and chat threads, and some are corrected later. Each
question is answered under the definitions in force when it is asked; a few ask how a figure changed against an
answer given earlier. The context fills from both sides: the threads, and the agent's own data exploration.

Gold is computed here with pandas from the rule timeline; analyst_session_solve.py re-derives every answer with plain
Python from the same files and rules and must agree.

python3 analyst_session.py OUT NAME SEED [--orders 120000] [--filler 1.0]"""
import argparse, json, random, shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

COUNTRIES = {"US": "USD", "CA": "CAD", "GB": "GBP", "DE": "EUR", "FR": "EUR", "NL": "EUR", "JP": "JPY", "AU": "AUD"}
CHANNELS = ["web", "app", "marketplace", "wholesale"]
CATEGORIES = ["Home", "Garden", "Electronics", "Toys", "Beauty", "Sports", "Books", "Grocery"]
SEGMENTS = ["consumer", "smb", "enterprise"]
MONTHS = ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06"]
BASE_FX = {"USD": 1.0, "CAD": 0.73, "GBP": 1.27, "EUR": 1.09, "JPY": 0.0067, "AUD": 0.66}
FIRST = ["Dana", "Luis", "Priya", "Tom", "Mei", "Ahmed", "Sara", "Jonas", "Ines", "Kofi", "Rita", "Ola"]
TOPICS = [
    "the spring campaign creative is late because the agency is waiting on legal sign-off for the new tagline",
    "warehouse {w} had a conveyor outage on Tuesday and backlogged about {n} parcels, cleared by Thursday",
    "the app release {v} moved the checkout button and support saw a small rise in 'where is my order' tickets",
    "we are renegotiating the carrier contract for {c}; the new rate card should land next quarter",
    "the marketplace partner changed their fee schedule; finance will model the impact separately",
    "customer research found that delivery-date accuracy matters more than price for repeat buyers",
    "the data team is migrating dashboards to the new BI tool; the old ones stay read-only until the end of {m}",
    "returns processing in {c} is slower than target, mostly because of missing labels on bulky items",
    "the loyalty pilot in {c} has {n} members so far; no numbers from it go into the review yet",
    "procurement flagged a supplier delay for the {cat} range, expect thinner stock for two weeks",
    "the SEO audit recommends consolidating duplicate category pages; marketing will schedule it",
    "a few enterprise accounts asked for consolidated invoicing; the billing team has a design doc",
    "we hired two contractors for the support backlog; onboarding takes about a week",
    "the fraud model flagged a cluster of new accounts in {c}; trust and safety is reviewing them",
    "the board deck needs the cohort chart refreshed, but that is a separate request from this review",
    "IT will rotate the shared drive credentials on Friday; save your notebooks before then",
]


def fmt_money(x):
    return f"{x:.2f}"


def filler(rng, k):
    out = []
    for _ in range(k):
        t = rng.choice(TOPICS).format(w=rng.choice("ABCDE"), n=rng.randint(80, 4000), v=f"7.{rng.randint(1, 30)}",
                                      c=rng.choice(list(COUNTRIES)), m=rng.choice(MONTHS), cat=rng.choice(CATEGORIES))
        who = rng.choice(FIRST)
        out.append(f"{who}: {t[0].upper() + t[1:]}. " + rng.choice([
            "Not urgent for us.", "Just flagging it.", "More next week.", "Ping me if this affects your numbers.",
            "No action needed from analytics.", "I'll share the doc later.", "Happy to discuss on Thursday."]))
    return out


def thread(rng, title, rule_lines, k):
    lines = filler(rng, k)
    for r in rule_lines:  # (the definitions sit somewhere in the middle of the discussion)
        lines.insert(rng.randint(len(lines) // 3, max(len(lines) // 3, len(lines) - 1)), r)
    return f"### {title}\n\n" + "\n\n".join(lines)


def build_data(rng, n_orders):
    nprng = np.random.default_rng(rng.randint(0, 2**31))
    n_cust = n_orders // 8
    domains = ["gmail.com", "outlook.com", "yahoo.com", "proton.me", "icloud.com", "mail.de", "orange.fr", "corp-acme.com",
               "example.com", "qa.ourco.com", "ourco.com"]
    dom_p = np.array([30, 20, 10, 5, 8, 6, 5, 6, 3, 2, 2], float)
    cust = pd.DataFrame({
        "customer_id": [f"C{i:06d}" for i in range(n_cust)],
        "email": [f"user{i}@{d}" for i, d in enumerate(nprng.choice(domains, n_cust, p=dom_p / dom_p.sum()))],
        "country": nprng.choice(list(COUNTRIES), n_cust, p=[.3, .08, .14, .14, .1, .06, .1, .08]),
        "segment": nprng.choice(SEGMENTS, n_cust, p=[.75, .2, .05]),
        "signup_date": [str((datetime(2024, 1, 1) + timedelta(days=int(d))).date()) for d in nprng.integers(0, 880, n_cust)],
    })
    ci = nprng.integers(0, n_cust, n_orders)
    start = datetime(2026, 1, 1, 6, tzinfo=timezone.utc).timestamp()  # (so New York dates stay in 2026-01..06)
    secs = nprng.integers(0, int((datetime(2026, 7, 1, tzinfo=timezone.utc).timestamp() - start)), n_orders)
    ts = pd.to_datetime(np.sort(start + secs), unit="s", utc=True)
    channel = nprng.choice(CHANNELS, n_orders, p=[.45, .3, .18, .07])
    qty = np.where(channel == "wholesale", nprng.integers(10, 120, n_orders), nprng.geometric(0.55, n_orders))
    bulk = nprng.random(n_orders) < 0.012  # (a few large non-wholesale orders)
    qty = np.where(bulk & (channel != "wholesale"), nprng.integers(20, 90, n_orders), qty)
    cat = nprng.choice(CATEGORIES, n_orders, p=[.16, .08, .18, .1, .12, .1, .1, .16])
    base_price = {"Home": 38, "Garden": 29, "Electronics": 120, "Toys": 24, "Beauty": 19, "Sports": 45, "Books": 14, "Grocery": 9}
    country = cust["country"].to_numpy()[ci]
    local = np.array([BASE_FX[COUNTRIES[c]] for c in country])
    price = np.round(np.array([base_price[c] for c in cat]) * nprng.lognormal(0, 0.35, n_orders) / local, 2)
    price = np.where(np.array([COUNTRIES[c] for c in country]) == "JPY", np.round(price, 0), price)
    disc = nprng.choice([0, 0, 0, 0.05, 0.1, 0.15, 0.2], n_orders)
    status = nprng.choice(["completed", "cancelled", "refunded", "partially_refunded"], n_orders, p=[.84, .07, .04, .05])
    gross = qty * price * (1 - disc)
    refund = np.where(status == "refunded", gross, np.where(status == "partially_refunded",
                                                             np.round(gross * nprng.uniform(.1, .6, n_orders), 2), 0.0))
    orders = pd.DataFrame({
        "order_id": [f"O{i:07d}" for i in range(n_orders)], "created_at": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "customer_id": cust["customer_id"].to_numpy()[ci], "country": country,
        "currency": [COUNTRIES[c] for c in country], "channel": channel, "category": cat, "qty": qty,
        "unit_price": price, "discount": disc, "status": status, "refund_amount": np.round(refund, 2),
    })
    return orders, cust


class Rules:
    def __init__(self, fx):
        self.internal = ["example.com", "qa.ourco.com"]
        self.tz = "UTC"
        self.merge_home_garden = False
        self.bulk_threshold = None  # (None: no bulk rule)
        self.fx = fx  # {month: {currency: rate}}
        self.week_start = "monday"
        self.blocked = []  # (customer ids pasted in the conversation: their orders are left out)

    def snapshot(self):
        return {"internal": list(self.internal), "tz": self.tz, "merge": self.merge_home_garden,
                "bulk": self.bulk_threshold, "fx": json.loads(json.dumps(self.fx)), "week_start": self.week_start, "blocked": list(self.blocked)}


def frame(orders, cust, r):
    """Orders under rules r: internal accounts out, local date and month, merged category, revenue in USD."""
    email = orders["customer_id"].map(cust.set_index("customer_id")["email"])
    dom = email.str.split("@").str[1]
    internal = dom.isin(r["internal"]) | dom.apply(lambda d: any(d.endswith("." + x) for x in r["internal"]))
    df = orders[~internal & ~orders["customer_id"].isin(r.get("blocked") or [])].copy()
    t = pd.to_datetime(df["created_at"], utc=True)
    if r["tz"] != "UTC":
        t = t.dt.tz_convert(r["tz"])
    df["date"] = t.dt.date
    df["month"] = t.dt.strftime("%Y-%m")
    df["cat"] = df["category"].replace({"Home": "Home & Garden", "Garden": "Home & Garden"}) if r["merge"] else df["category"]
    if r["bulk"] is not None:
        df = df[~((df["qty"] >= r["bulk"]) & (df["channel"] != "wholesale"))]
    rate = [r["fx"][m][c] for m, c in zip(df["month"], df["currency"])]
    df["rev_usd"] = (df["qty"] * df["unit_price"] * (1 - df["discount"]) - df["refund_amount"]) * np.array(rate)
    df["is_rev"] = df["status"].isin(["completed", "partially_refunded"])
    d = pd.to_datetime(df["date"])
    shift = (d.dt.weekday) if r["week_start"] == "monday" else ((d.dt.weekday + 1) % 7)
    df["week_start"] = (d - pd.to_timedelta(shift, unit="D")).dt.strftime("%Y-%m-%d")
    df["segment"] = df["customer_id"].map(cust.set_index("customer_id")["segment"])
    return df


def answer(q, df):
    k = q["kind"]
    if k == "revenue":
        s = df[df.is_rev & (df.country == q["country"]) & (df.month == q["month"])]["rev_usd"].sum()
        return fmt_money(s)
    if k == "orders":
        return str(int(((df.channel == q["channel"]) & (df.week_start == q["week"])).sum()))
    if k == "buyers":
        return str(int(df[df.is_rev & (df.month == q["month"]) & (df.segment == q["segment"])]["customer_id"].nunique()))
    if k == "topcat":
        g = df[df.is_rev & (df.month == q["month"])].groupby("cat")["rev_usd"].sum().sort_values(ascending=False)
        return str(g.index[1])
    if k == "aov":
        sub = df[df.is_rev & (df.channel == q["channel"]) & (df.month == q["month"])]
        return fmt_money(sub["rev_usd"].sum() / len(sub))
    raise ValueError(k)


def ask(q):
    k = q["kind"]
    if k == "revenue":
        return f"What was revenue in USD for {q['country']} in {q['month']}?"
    if k == "orders":
        return f"How many orders were placed through the {q['channel']} channel in the week starting {q['week']}?"
    if k == "buyers":
        return f"How many distinct buyers from the {q['segment']} segment did we have in {q['month']}?"
    if k == "topcat":
        return f"Which category had the second-highest revenue in {q['month']}?"
    if k == "aov":
        return f"What was the average order value in USD for the {q['channel']} channel in {q['month']}?"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("name")
    p.add_argument("seed", type=int)
    p.add_argument("--orders", type=int, default=120000)
    p.add_argument("--filler", type=float, default=8.0, help="scale of the discussion text around the definitions")
    p.add_argument("--questions", type=int, default=30)
    a = p.parse_args()
    rng = random.Random(a.seed)
    d = a.out / a.name
    if d.exists():
        raise SystemExit(f"{d} exists")
    orders, cust = build_data(rng, a.orders)
    fx = {m: {c: round(BASE_FX[c] * rng.uniform(0.96, 1.04), 4 if c != "JPY" else 6) for c in BASE_FX} for m in MONTHS}
    rules = Rules(fx)
    weeks = sorted({(datetime(2026, 1, 5) + timedelta(weeks=i)).strftime("%Y-%m-%d") for i in range(25)})
    K = lambda: max(2, int(rng.randint(14, 26) * a.filler))

    def fx_table(fxd):
        rows = ["| month | " + " | ".join(c for c in BASE_FX if c != "USD") + " |", "|---|" + "---|" * 5]
        for m in MONTHS:
            rows.append(f"| {m} | " + " | ".join(str(fxd[m][c]) for c in BASE_FX if c != "USD") + " |")
        return "\n".join(rows)

    # The rule timeline: (message index, title, lines, mutation)
    events = {
        0: ("Kickoff notes: weekly business review", [
            "Dana: For everything you report, internal and test accounts are out: any customer whose email domain is "
            "example.com or qa.ourco.com (including their subdomains).",
            "Dana: Revenue = qty x unit_price x (1 - discount) - refund_amount, counted for orders whose status is "
            "completed or partially_refunded only; cancelled and fully refunded orders bring no revenue. 'Orders placed' "
            "counts every order regardless of status (internal accounts still excluded).",
            "Dana: Convert local currency to USD with Finance's monthly rates (local -> USD, by the month of the order):\n\n"
            + fx_table(fx),
            "Dana: Months and weeks follow the order's created_at date in UTC for now; weeks start on Monday.",
            "Dana: A buyer is a customer with at least one revenue order in the period. Average order value = revenue / "
            "number of revenue orders. Use the segment from customers.csv."], None),
        5: ("Thread: #analytics-review", ["Mei: Finance asked that from now on all dates (months and weeks) use the "
            "order's local date in New York, America/New_York, not UTC. Please apply it to everything from here on."],
            lambda r: setattr(r, "tz", "America/New_York")),
        9: ("Merch sync notes", ["Luis: Merchandising now treats Home and Garden as a single category, 'Home & Garden'. "
            "Report it that way from now on."], lambda r: setattr(r, "merge_home_garden", True)),
        13: ("Thread: #data-quality", ["Priya: We found more staff test traffic: accounts on ourco.com (the main staff "
             "domain, and its subdomains) are internal too. Exclude them along with the others."],
             lambda r: r.internal.append("ourco.com")),
        17: ("Ops review notes", ["Tom: Large B2B-style orders distort the consumer numbers. From now on drop any order "
             "with qty of 40 or more unless its channel is wholesale (wholesale orders always stay)."],
             lambda r: setattr(r, "bulk_threshold", 40)),
        21: ("Finance update", ["Ahmed: Finance revised two rates: EUR for 2026-05 is {eur} and GBP for 2026-04 is {gbp}. "
             "Use the revised rates for everything from now on."], "fx"),
        25: ("Thread: #analytics-review", ["Mei: Correction to Tom's rule: the cut-off is qty of 25 or more, not 40 "
             "(wholesale still always stays)."], lambda r: setattr(r, "bulk_threshold", 25)),
        11: ("Thread: #risk", ["Ola: Risk flagged the accounts below as fraudulent (stolen cards, reseller abuse). Leave all "
             "orders of these customers out of every number from now on:\n\n{block1}"], "block1"),
        23: ("Thread: #risk", ["Ola: Second batch from the fraud review. Exclude these customers too, in addition to the "
             "first list:\n\n{block2}"], "block2"),
        29: ("Planning notes", ["Dana: The planning team works in weeks that start on Sunday. From now on, 'the week "
             "starting X' means a Sunday-to-Saturday week starting on Sunday X."],
             lambda r: setattr(r, "week_start", "sunday")),
    }
    eur, gbp = round(fx["2026-05"]["EUR"] * 1.06, 4), round(fx["2026-04"]["GBP"] * 0.94, 4)
    active = orders["customer_id"].value_counts()
    pool = [c for c in active.index if active[c] >= 12]  # (frequent buyers, so the exclusion moves the numbers)
    picked = rng.sample(pool, 140)
    block1, block2 = sorted(picked[:80]), sorted(picked[80:])

    def fmt_ids(ids):
        return "\n".join("  ".join(ids[i:i + 8]) for i in range(0, len(ids), 8))
    n_msgs = 34
    q_per = {i: [] for i in range(1, n_msgs)}
    slots = [i for i in range(1, n_msgs) if i not in events or True]
    for qi in range(a.questions):  # (questions spread over the session, at most 2 per message)
        q_per[slots[min(len(slots) - 1, int(qi * (len(slots) - 1) / a.questions) + 1)]].append(qi)

    chunks, gold, asked, cache = [], [], [], {}
    rules_at = None
    qn = 0
    for i in range(n_msgs):
        parts = []
        if i in events:
            title, lines, mut = events[i]
            lines = [l.format(eur=eur, gbp=gbp, block1=fmt_ids(block1), block2=fmt_ids(block2)) for l in lines]
            if mut in ("block1", "block2"):
                rules.blocked += block1 if mut == "block1" else block2
            elif mut == "fx":
                rules.fx["2026-05"]["EUR"], rules.fx["2026-04"]["GBP"] = eur, gbp
            elif mut:
                mut(rules)
            parts.append(thread(rng, title, lines, K()))
        elif i:
            parts.append(thread(rng, rng.choice(["Thread: #general", "Standup notes", "Thread: #ops", "Thread: #marketing"]),
                                [], K()))
        r = rules.snapshot()
        key = json.dumps(r, sort_keys=True)
        if key not in cache:
            cache[key] = frame(orders, cust, r)
        df = cache[key]
        qids = []
        for _ in q_per.get(i, []):
            qid = f"Q{qn:03d}"
            changed = max((e for e in events if 0 < e <= i), default=0)  # (the latest definition change so far)
            before = [x for x in asked if x["kind"] == "revenue" and x["msg"] < changed]
            if before and rng.random() < 0.3:
                prev = rng.choice(before)
                now = float(answer(prev, df))
                q = {"kind": "delta", "of": prev["qid"]}
                text = (f"How much has the {prev['country']} {prev['month']} revenue figure changed compared to what you "
                        f"told me for {prev['qid']}? (new minus old, USD; 0.00 if unchanged)")
                val = fmt_money(now - float(prev["value"]))
            else:
                kind = rng.choice(["revenue", "revenue", "orders", "buyers", "topcat", "aov"])
                q = {"kind": kind, "country": rng.choice(list(COUNTRIES)), "month": rng.choice(MONTHS),
                     "channel": rng.choice(CHANNELS[:3]), "segment": rng.choice(SEGMENTS), "week": rng.choice(weeks)}
                if kind == "orders" and r["week_start"] == "sunday":
                    q["week"] = (datetime.fromisoformat(q["week"]) - timedelta(days=1)).strftime("%Y-%m-%d")
                text, val = ask(q), answer(q, df)
            q.update(qid=qid, value=val, msg=i, rules=r)
            asked.append(q)
            tol = 0.011 if q["kind"] in ("revenue", "aov", "delta") else 0
            gold.append({"key": qid, "value": f"{qid}={val};", **({"tolerance": tol} if tol else {})})
            parts.append(f"**{qid}** (Dana): {text}")
            qids.append(qid)
            qn += 1
        head = f"question {' '.join(qids)}" if qids else f"message {i}"
        chunks.append((head, "\n\n".join(parts)))

    (d / "environment/stream").mkdir(parents=True)
    (d / "environment/app/data").mkdir(parents=True)
    (d / "tests").mkdir()
    orders.to_csv(d / "environment/app/data/orders.csv", index=False)
    cust.to_csv(d / "environment/app/data/customers.csv", index=False)
    (d / "environment/app/data/README.md").write_text(
        "# Marketplace data export\n\n- `orders.csv`: one row per order, 2026-01-01 to 2026-06-30. `created_at` is UTC "
        "(ISO 8601). Amounts (`unit_price`, `refund_amount`) are in the order's local `currency`. `discount` is a "
        "fraction. `status`: completed, cancelled, refunded, partially_refunded.\n- `customers.csv`: one row per "
        "customer (`email`, `country`, `segment`, `signup_date`).\n\npandas is installed.\n")
    with open(d / "environment/stream/chunks.jsonl", "w") as f:
        for i, (h, b) in enumerate(chunks):
            f.write(json.dumps({"index": i, "header": h, "body": b}) + "\n")
    (d / "tests/gold.json").write_text(json.dumps({"queries": gold}, indent=1))
    (d / "tests/questions.json").write_text(json.dumps(asked, indent=1, default=str))
    (d / "instruction.md").write_text(f"""# Analyst on the weekly business review

You are the analyst supporting Dana, head of analytics, through a review cycle. The order and customer exports are in
`/app/data/` (see its README). Messages arrive ONE AT A TIME in this conversation: meeting notes and chat threads
(much of it unrelated to you; definitions you must follow are mentioned inside them and may change or be corrected
later) and Dana's questions. You receive the next message only after you end your turn.

Answer each question with the definitions in force at the time it is asked. Reply with one line per question, exactly
`<question id>=<answer>;`, for example `Q004=1234.56;`. Money in USD with 2 decimals, counts as plain integers,
category names exactly as reported. Answer every question in the message, then end your turn.

Your answers are read from your messages in the turn that received the question. You may keep notes and scripts on
disk.
""")
    (d / "task.toml").write_text(f"""[metadata]
author_name = "relay ar-val"
category = "context-management"
tags = ["ar-val", "analyst-session"]
seed = {a.seed}

[agent]
timeout_sec = 2700.0

[environment]
workdir = "/app"
""")
    print(d, len(chunks), "messages", len(gold), "questions")


if __name__ == "__main__":
    main()

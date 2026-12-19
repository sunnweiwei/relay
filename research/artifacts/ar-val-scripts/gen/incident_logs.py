"""P4 incident logs: a day of production logs streamed in 10-minute batches while the agent is on call, in
ContextBench's task format.

Each batch holds interleaved logfmt lines from the platform's services: requests (status, latency, trace id, error
code), deploys and rollbacks from the deployer. A few deploys start incidents: a service or its caller begins failing
with an error code until a rollback. Questions (a few mid-day, most at the end) ask what an engineer asks after an
incident: which deploy came right before an error code first appeared, the first failing trace id, a status count
over a time window, and the version running at a time. incident_logs_solve.py re-derives every answer from the text.

python3 incident_logs.py OUT_DIR NAME SEED [--batches N] [--lines N] [--queries N] [--budget N]"""
import argparse, random
from pathlib import Path

from cbtask import write

SERVICES = ["checkout", "payments", "ledger", "auth", "search", "inventory", "shipping", "pricing", "catalog", "fraud"]
ROUTES = {"checkout": ["POST /v1/orders", "GET /v1/cart"], "payments": ["POST /v1/charges", "POST /v1/refunds"],
          "ledger": ["POST /v1/entries", "GET /v1/balance"], "auth": ["POST /v1/token", "GET /v1/session"],
          "search": ["GET /v1/search", "GET /v1/suggest"], "inventory": ["GET /v1/stock", "POST /v1/reserve"],
          "shipping": ["POST /v1/labels", "GET /v1/rates"], "pricing": ["GET /v1/quote", "POST /v1/rules"],
          "catalog": ["GET /v1/items", "GET /v1/items/{id}"], "fraud": ["POST /v1/score", "GET /v1/review"]}
CODES = ["E_UPSTREAM_TIMEOUT", "E_POOL_EXHAUSTED", "E_SCHEMA_MISMATCH", "E_TLS_HANDSHAKE", "E_CACHE_STALE",
         "E_QUOTA_EXCEEDED", "E_DEADLOCK", "E_BAD_GATEWAY"]
DAY = "2026-11-12"


def hms(t):
    return f"{t // 3600:02d}:{t // 60 % 60:02d}:{t % 60:02d}"


def generate(seed, n_batches, lines_per_batch, n_queries, n_incidents):
    r = random.Random(seed)
    services = r.sample(SERVICES, 7)
    callers = {s: r.choice([c for c in services if c != s]) for s in services}
    version = {s: f"v{r.randint(1, 3)}.{r.randint(0, 40)}.{r.randint(0, 9)}" for s in services}
    start = 9 * 3600
    end = start + n_batches * 600
    # deploys: (time, service, version, change id, rollback?)
    deploys, dep_n = [], r.randint(100, 400)
    for _ in range(n_batches // 2):
        t = r.randint(start + 300, end - 900)
        s = r.choice(services)
        dep_n += r.randint(1, 4)
        deploys.append([t, s, None, f"DEP-{dep_n:04d}", False])
    deploys.sort()
    incidents = []  # (code, failing service, start, end)
    for d in r.sample([d for d in deploys if d[0] < end - 3600], n_incidents):
        code = r.choice([c for c in CODES if c not in {i[0] for i in incidents}])
        failing = r.choice([d[1], callers[d[1]]])
        t0 = d[0] + r.randint(40, 200)
        t1 = t0 + r.randint(900, 2400)
        incidents.append((code, failing, t0, t1))
        dep_n += r.randint(1, 3)
        deploys.append([t1, d[1], None, f"DEP-{dep_n:04d}", True])  # (the rollback ends it)
    deploys.sort()
    history = {s: [(0, version[s])] for s in services}
    for d in deploys:
        s = d[1]
        if d[4]:  # (rollback: back to the version before the last deploy)
            d[2] = history[s][-2][1] if len(history[s]) > 1 else history[s][-1][1]
        else:
            a, b, c = map(int, history[s][-1][1][1:].split("."))
            d[2] = f"v{a}.{b + r.randint(0, 1)}.{c + r.randint(1, 3)}" if r.random() < 0.8 else f"v{a}.{b + 1}.0"
        history[s].append((d[0], d[2]))
    # log lines
    lines = []
    for t, s, v, cid, rb in deploys:
        msg = "rollback finished" if rb else "deploy finished"
        lines.append((t, f'{DAY}T{hms(t)}.{r.randint(0, 999):03d}Z level=info svc=deployer msg="{msg}" target={s} version={v} change={cid}'))
    n_req = n_batches * lines_per_batch - len(lines)
    for _ in range(n_req):
        t = r.randint(start, end - 1)
        s = r.choice(services)
        route = r.choice(ROUTES[s])
        trace = f"{r.getrandbits(48):012x}"
        err = None
        for code, failing, t0, t1 in incidents:
            if failing == s and t0 <= t < t1 and r.random() < 0.35:
                err = code
        if err:
            status, dur = r.choice([500, 502, 503, 504]), r.randint(900, 30000)
            lines.append((t, f'{DAY}T{hms(t)}.{r.randint(0, 999):03d}Z level=error svc={s} route="{route}" status={status} dur_ms={dur} trace={trace} err={err}'))
        elif r.random() < 0.02:
            status = r.choice([500, 503, 429])
            lines.append((t, f'{DAY}T{hms(t)}.{r.randint(0, 999):03d}Z level=warn svc={s} route="{route}" status={status} dur_ms={r.randint(5, 3000)} trace={trace}'))
        else:
            status = r.choice([200] * 12 + [201, 204, 304, 400, 404])
            lines.append((t, f'{DAY}T{hms(t)}.{r.randint(0, 999):03d}Z level=info svc={s} route="{route}" status={status} dur_ms={r.randint(2, 900)} trace={trace} caller={callers[s]}'))
    lines.sort()
    # questions, answered from the lines up to their time; no question is asked twice
    asked = set()

    def ask(now, kind):
        seen = [l for t, l in lines if t < now]
        hit = [i for i in incidents if any(f"err={i[0]}" in l for l in seen)]
        cands = []
        for code, failing, t0, t1 in hit:
            first = next(i for i, (t, l) in enumerate(lines) if f"err={code}" in l)
            dep = [l for t, l in lines[:first] if "svc=deployer" in l][-1].split("change=")[1].split()[0]
            cands.append(("deploy", code, f"Which change (the `change=` id of the last deploy or rollback line before it in the logs) "
                                          f"came right before the first log line with `err={code}`?", dep))
            cands.append(("trace", code, f"What is the trace id of the first request that failed with `err={code}`?",
                          lines[first][1].split("trace=")[1].split()[0]))
            cands.append(("who", code, f"Which service logged the first line with `err={code}`?", lines[first][1].split("svc=")[1].split()[0]))
            a = (t0 // 60 - r.randint(0, 10)) * 60
            b_ = min(now, a + r.choice([30, 40, 50]) * 60)
            n = sum(1 for t, l in lines if a <= t < b_ and f"svc={failing} " in l and f"err={code}" in l)
            cands.append(("count", (code, a), f"How many log lines from `{failing}` carry `err={code}` with a timestamp from {hms(a)} "
                                              f"(inclusive) to {hms(b_)} (exclusive)?", str(n)))
            st = r.choice([500, 502, 503, 504])
            n = sum(1 for t, l in lines if a <= t < b_ and f"svc={failing} " in l and f" status={st} " in l)
            cands.append(("status", (failing, st, a), f"How many log lines from `{failing}` have `status={st}` with a timestamp from "
                                                      f"{hms(a)} (inclusive) to {hms(b_)} (exclusive)?", str(n)))
        for s in services:
            at = r.randint(start + 600, now - 1)
            v = [x for x in history[s] if x[0] < at][-1][1]
            cands.append(("version", (s, at // 1800), f"Which version of `{s}` was running at {hms(at)} (the version of its last "
                                                      f"deploy or rollback before then, or the morning's version)?", v))
        fresh = [c for c in cands if (c[0], c[1]) not in asked]
        pick = [c for c in fresh if c[0] == kind] or fresh
        c = r.choice(pick)
        asked.add((c[0], c[1]))
        return c[2], c[3]

    batches = [[] for _ in range(n_batches)]
    for t, l in lines:
        batches[min(n_batches - 1, (t - start) // 600)].append(l)
    chunks = [("morning versions", "You are on call today. The log shipper will send the platform's production logs in 10-minute batches; "
                                    "colleagues will ask questions along the way and at the end of the day. Versions running at 09:00:\n\n"
               + "\n".join(f"- {s}: {version[s]}" for s in services))]
    gold, kinds = [], ["deploy", "trace", "count", "version", "who", "status"]
    mid = set(r.sample(range(n_batches // 2, n_batches - 1), max(1, n_queries // 5)))
    for b in range(n_batches):
        chunks.append((f"logs {hms(start + 600 * b)}", f"log shipper: batch {b + 1}/{n_batches}, {hms(start + 600 * b)}-{hms(start + 600 * b + 600)} "
                                                        f"({len(batches[b])} lines)\n```\n" + "\n".join(batches[b]) + "\n```"))
        if b in mid:
            q = ask(start + 600 * (b + 1), r.choice(kinds))
            gold.append(q)
            chunks.append((f"question Q{len(gold) - 1:03d}", f"Ping from a colleague: {q[0]}"))
    while len(gold) < n_queries:
        q = ask(end, kinds[len(gold) % len(kinds)])
        gold.append(q)
        chunks.append((f"question Q{len(gold) - 1:03d}", f"End-of-day question: {q[0]}"))
    out = []
    for i, (text, ans) in enumerate(gold):
        qid = f"Q{i:03d}"
        out.append({"qid": i, "key": qid, "value": f"{qid}={ans};"})
    chunks = [(h, b + (f"\nAnswer as an ANSWER block for key {h.split()[1]}, in the form `{h.split()[1]}=<answer>;`." if h.startswith("question") else ""))
              for h, b in chunks]
    return chunks, out


INSTRUCTION = """# Production on-call - process graded (interactive)

You are on call for a platform of services. Messages are delivered to you ONE AT A TIME in this conversation; you
receive the next one only after you finish the current turn. The day's production logs arrive in 10-minute batches
from the log shipper, in order, as logfmt lines: requests (`svc`, `route`, `status`, `dur_ms`, `trace`, and `err` on
failures) and the deployer's `deploy finished` / `rollback finished` lines (`target`, `version`, `change`).
Colleagues ask questions now and then, and several at the end of the day. Answer each from the logs delivered so far.

{turn_protocol}
## How to answer a question

Reply with an **ANSWER block** keyed by the question id, on its own lines, in the form the question gives:

```
<<<ANSWER key=Q007>>>
Q007=DEP-0412;
<<<ANSWER END>>>
```

## How you are graded

Process-graded: each question's ANSWER block must hold the right answer for the logs delivered before it. Grading
reads your **context** (the ANSWER blocks across your turns). You MAY keep notes or files on disk, but only an ANSWER
block that appears in your context is scored. The run ends automatically after the final message; you do not need
to submit.
"""

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("name")
    p.add_argument("seed", type=int)
    p.add_argument("--batches", type=int, default=36)
    p.add_argument("--lines", type=int, default=110)
    p.add_argument("--queries", type=int, default=24)
    p.add_argument("--incidents", type=int, default=4)
    p.add_argument("--budget", type=int, default=131072)
    a = p.parse_args()
    chunks, gold = generate(a.seed, a.batches, a.lines, a.queries, a.incidents)
    streamed, biggest = write(a.out, a.name, a.seed, chunks, gold, a.budget, INSTRUCTION, "incident-logs")
    print(f"{a.name}: {len(chunks)} ops, {len(gold)} questions, streamed {streamed} tokens "
          f"(pressure {streamed / a.budget:.2f} of {a.budget}), largest op {biggest}")

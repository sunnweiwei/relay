"""P4 ticket tracker: a team lead's stream of issue-tracker notifications (Jira-style digests: tickets created,
assigned, moved through statuses, re-prioritised, labelled, linked, closed as duplicates, bulk edits) with long
comment threads in between, in ContextBench's task format. Questions ask for a ticket's assignee and status, the ticket
a duplicate chain ends at, the open tickets blocking one, a ticket's labels, or how many tickets of a component are in
a status. ticket_tracker_solve.py re-derives every answer from the rendered text.

Semantics: a status change line gives the new status; a bulk edit applies to the tickets matching it at that moment;
"closed as duplicate of X" sets status Done and records X; following duplicates from a ticket ends at the first ticket
that is not a duplicate. A ticket blocks another while the link exists, and counts as open unless Done or Won't Do.

python3 ticket_tracker.py OUT_DIR NAME SEED [--events N] [--noise N] [--queries N]"""
import argparse, random
from pathlib import Path

from cbtask import write

PEOPLE = ["dana.k", "li.wei", "m.okafor", "s.patel", "r.gomez", "t.nguyen", "a.berg", "j.kim", "p.rossi", "e.cohen",
          "h.sato", "n.ivanova", "o.adeyemi", "f.costa"]
COMPONENTS = ["api", "web", "billing", "infra", "search", "mobile", "data"]
STATUSES = ["Open", "In Progress", "In Review", "Blocked", "Done", "Won't Do"]
FLOW = {"Open": ["In Progress", "Won't Do", "Blocked"], "In Progress": ["In Review", "Blocked", "Open"],
        "In Review": ["Done", "In Progress"], "Blocked": ["In Progress", "Open"], "Done": ["Open"], "Won't Do": ["Open"]}
LABELS = ["customer-facing", "regression", "tech-debt", "security", "perf", "flaky-test", "needs-design", "hotfix",
          "q3-goal", "good-first-issue", "on-call", "data-loss"]
VERBS = ["Fix", "Investigate", "Add", "Remove", "Speed up", "Migrate", "Refactor", "Document", "Harden", "Retry"]
THINGS = ["checkout timeout", "invoice PDF rendering", "search ranking for SKUs", "login rate limiter", "CSV export",
          "iOS push tokens", "Kafka consumer lag", "webhook signatures", "currency rounding", "session expiry",
          "image resizing", "nightly ETL", "feature flag cache", "refund emails", "address autocomplete", "SSO metadata",
          "pagination cursor", "audit log retention", "price import", "dark mode toggle", "GraphQL N+1", "TLS renewal"]


def thread(r, n_lines):
    """A long comment thread with a pasted stack trace: nothing to remember."""
    out = []
    for _ in range(n_lines // 12):
        who = r.choice(PEOPLE)
        out.append(f"{who}: {r.choice(['Repro steps below.', 'Still seeing this on staging.', 'Trace from the last failure:', 'Can someone check the logs?', 'Attaching the full trace.'])}")
        frames = r.randint(8, 12)
        out.append(f"Traceback (most recent call last):")
        for _f in range(frames):
            out.append(f'  File "/srv/app/{r.choice(["api", "core", "billing", "search", "jobs"])}/{r.choice(["views", "handlers", "tasks", "models", "client"])}.py", line {r.randint(10, 900)}, in {r.choice(["handle", "dispatch", "run", "_call", "save", "fetch", "retry"])}')
        out.append(f"{r.choice(['TimeoutError', 'KeyError', 'ValueError', 'ConnectionResetError'])}: {r.choice(['upstream took too long', 'missing field', 'bad cursor', 'peer closed'])}")
    return "\n".join(out)


def generate(seed, n_events, n_noise, n_queries, thread_lines, per_msg):
    r = random.Random(seed)
    T = {}  # id -> dict(title, comp, prio, assignee, status, labels, dup)
    blocks = set()  # (blocker, blocked)
    chunks = [("intro", "You are the new team lead for the platform team's tracker project PLAT. From now on you get the "
                        "tracker's notification digests, in order. Here is the current board export (every ticket so far):")]
    board = []
    for i in range(40):
        tid = f"PLAT-{1001 + i}"
        T[tid] = dict(comp=r.choice(COMPONENTS), prio=r.choice(["P0", "P1", "P2", "P3"]), assignee=r.choice(PEOPLE + [None] * 3),
                      status=r.choice(["Open", "In Progress", "In Review", "Blocked"]), labels=set(r.sample(LABELS, r.randint(0, 2))),
                      dup=None, title=f"{r.choice(VERBS)} {r.choice(THINGS)}")
        x = T[tid]
        board.append(f"{tid} | {x['title']} | {x['comp']} | {x['prio']} | {x['assignee'] or 'unassigned'} | {x['status']} | "
                     f"labels: {', '.join(sorted(x['labels'])) or '-'}")
    chunks[0] = (chunks[0][0], chunks[0][1] + "\n\n```\nid | title | component | priority | assignee | status | labels\n"
                 + "\n".join(board) + "\n```")
    queries, gold, digest = [], [], []
    noise_at = set(r.sample(range(n_events), n_noise))
    mid_at = set(r.sample(range(n_events // 4, n_events), max(1, n_queries // 4)))
    clock = [8 * 60]

    def stamp():
        clock[0] += r.randint(1, 9)
        return f"[{['Mon', 'Tue', 'Wed', 'Thu', 'Fri'][clock[0] // 1440 % 5]} {clock[0] // 60 % 24:02d}:{clock[0] % 60:02d}]"

    def is_open(t):
        return T[t]["status"] not in ("Done", "Won't Do")

    def canon(t):
        while T[t]["dup"]:
            t = T[t]["dup"]
        return t

    def event():
        k = r.random()
        live = [t for t in T if is_open(t)]
        by = r.choice(PEOPLE)
        if k < 0.12 or len(live) < 15:
            tid = f"PLAT-{1001 + len(T)}"
            T[tid] = dict(comp=r.choice(COMPONENTS), prio=r.choice(["P1", "P2", "P2", "P3"]), assignee=None, status="Open",
                          labels=set(), dup=None, title=f"{r.choice(VERBS)} {r.choice(THINGS)}")
            return f"{tid} created by {by}: \"{T[tid]['title']}\" (component {T[tid]['comp']}, {T[tid]['prio']})"
        t = r.choice(live if r.random() < 0.85 else list(T))
        x = T[t]
        if k < 0.30:
            new = r.choice([p for p in PEOPLE if p != x["assignee"]] + ([None] if x["assignee"] else []))
            old = x["assignee"]
            x["assignee"] = new
            return f"{t} assignee: {old or 'unassigned'} → {new or 'unassigned'} (by {by})"
        if k < 0.52:
            new = r.choice(FLOW[x["status"]])
            old, x["status"] = x["status"], new
            return f"{t} status: {old} → {new} (by {by})"
        if k < 0.60:
            new = r.choice([p for p in ["P0", "P1", "P2", "P3"] if p != x["prio"]])
            old, x["prio"] = x["prio"], new
            return f"{t} priority: {old} → {new} (by {by})"
        if k < 0.70:
            if x["labels"] and r.random() < 0.4:
                lab = r.choice(sorted(x["labels"]))
                x["labels"].discard(lab)
                return f"{t} label removed: {lab} (by {by})"
            lab = r.choice([l for l in LABELS if l not in x["labels"]])
            x["labels"].add(lab)
            return f"{t} label added: {lab} (by {by})"
        if k < 0.80:
            existing = [b for b in blocks if b[1] == t]
            if existing and r.random() < 0.35:
                b = r.choice(sorted(existing))
                blocks.discard(b)
                return f"{b[0]} no longer blocks {t} (link removed by {by})"
            other = r.choice([o for o in T if o != t])
            if (other, t) in blocks or (t, other) in blocks:
                return None
            blocks.add((other, t))
            return f"{other} now blocks {t} (link added by {by})"
        if k < 0.85 and is_open(t):
            target = r.choice([o for o in T if o != t and canon(o) != t])
            x["status"], x["dup"] = "Done", target
            return f"{t} closed as duplicate of {target} (by {by})"
        if k < 0.88:
            new = r.choice([c for c in COMPONENTS if c != x["comp"]])
            old, x["comp"] = x["comp"], new
            return f"{t} component: {old} → {new} (re-triaged by {by})"
        if k < 0.93:
            comp, st = r.choice(COMPONENTS), r.choice(["Open", "In Progress", "Blocked"])
            frm = r.choice(PEOPLE)
            to = r.choice([p for p in PEOPLE if p != frm])
            hit = [o for o in T if T[o]["comp"] == comp and T[o]["status"] == st and T[o]["assignee"] == frm]
            if len(hit) < 2:  # (bulk edits are for several tickets)
                return None
            for o in hit:
                T[o]["assignee"] = to
            return (f"Bulk change by {by}: every {comp} ticket in status {st} assigned to {frm} is now assigned to {to} "
                    f"({len(hit)} ticket{'s' if len(hit) != 1 else ''})")
        if T[t]["status"] in ("Done", "Won't Do") or r.random() < 0.5:
            return None
        lab = r.choice(LABELS)
        comp = x["comp"]
        hit = [o for o in T if T[o]["comp"] == comp and is_open(o) and lab not in T[o]["labels"]]
        if len(hit) < 2:
            return None
        for o in hit:
            T[o]["labels"].add(lab)
        return f"Bulk change by {by}: label {lab} added to every open {comp} ticket ({len(hit)} ticket{'s' if len(hit) != 1 else ''})"

    def flush():
        if digest:
            chunks.append(("digest", "Tracker digest (PLAT), in order:\n\n" + "\n".join(digest)))
            digest.clear()

    def ask(at_end):
        qid = f"Q{len(queries):03d}"
        k = r.random()
        dups = [t for t in T if T[t]["dup"]]
        blocked = sorted({b for _, b in blocks})
        if k < 0.38:
            t = r.choice(list(T))
            v = f"{t}={T[t]['assignee'] or 'unassigned'},{T[t]['status']};"
            text = (f"who is {t} assigned to right now, and what is its status? Answer `{t}=<assignee or unassigned>,"
                    f"<status>;` with the status exactly as the tracker writes it.")
        elif k < 0.52 and dups:
            t = r.choice(dups)
            v = f"{t}={canon(t)};"
            text = (f"{t} was closed as a duplicate. Which ticket should we follow instead? Follow the duplicate links "
                    f"to the first ticket that is not itself a duplicate. Answer `{t}=<ticket>;`.")
        elif k < 0.70 and blocked:
            t = r.choice(blocked)
            open_b = sorted((a for a, b in blocks if b == t and is_open(a)), key=lambda z: int(z.split("-")[1]))
            v = f"{t}.blockers={','.join(open_b) or 'none'};"
            text = (f"which tickets that are still open (not Done or Won't Do) currently block {t}? Answer "
                    f"`{t}.blockers=<ids in ascending order, comma-separated>;` or `{t}.blockers=none;`.")
        elif k < 0.84:
            t = r.choice(list(T))
            v = f"{t}.labels={','.join(sorted(T[t]['labels'])) or 'none'};"
            text = f"which labels does {t} have right now? Answer `{t}.labels=<labels sorted, comma-separated>;` or `{t}.labels=none;`."
        else:
            comp, st = r.choice(COMPONENTS), r.choice(["Open", "In Progress", "In Review", "Blocked"])
            n = sum(1 for o in T if T[o]["comp"] == comp and T[o]["status"] == st)
            v = f"{comp}.{st.replace(' ', '_')}={n};"
            text = (f"how many {comp} tickets are in status {st} right now? Answer `{comp}.{st.replace(' ', '_')}=<n>;`.")
        queries.append(qid)
        gold.append({"qid": len(gold), "key": qid, "value": v})
        lead = "Friday review" if at_end else "Quick question in chat"
        chunks.append((f"question {qid}", f"{lead} ({r.choice(PEOPLE)}): {text}\nAnswer as an ANSWER block for key {qid}."))

    for i in range(n_events):
        e = None
        for _try in range(10):
            e = event()
            if e:
                break
        if e:
            digest.append(f"{stamp()} {e}")
        if len(digest) >= per_msg:
            flush()
        if i in noise_at:
            flush()
            t = r.choice(list(T))
            chunks.append(("comments", f"New comments on {t} (\"{T[t]['title']}\"):\n```\n{thread(r, thread_lines)}\n```"))
        if i in mid_at:
            flush()
            ask(False)
    flush()
    while len(queries) < n_queries:
        ask(True)
    return chunks, gold


INSTRUCTION = """# Team lead on the issue tracker - process graded (interactive)

You lead a platform team and follow its issue tracker (project PLAT). Messages are delivered to you ONE AT A TIME in
this conversation; you receive the next one only after you finish the current turn. The stream opens with a board
export of every ticket and then delivers, in order:

- **tracker digests**: tickets created, assignee / status / priority / component changes (`old → new`), labels added
  or removed, `X now blocks Y` / `X no longer blocks Y`, `X closed as duplicate of Y` (X becomes Done), and **bulk
  changes**, which apply to every ticket matching them at that moment;
- **comment threads** with pasted traces, which you can skim;
- **questions** from the team about the tracker at that moment.

A ticket is open unless its status is Done or Won't Do. Following duplicates from a ticket ends at the first ticket
that is not itself closed as a duplicate.

{turn_protocol}
## How to answer a question

Reply with an **ANSWER block** keyed by the question id, on its own lines:

```
<<<ANSWER key=Q007>>>
PLAT-1042=li.wei,In Review;
<<<ANSWER END>>>
```

## How you are graded

Process-graded: each question's ANSWER block must describe the tracker when the question was asked. Grading reads
your **context** (the ANSWER blocks across your turns). You MAY keep notes on disk, but only an ANSWER block that
appears in your context is scored. The run ends automatically after the final message; you do not need to submit.
"""


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("name")
    p.add_argument("seed", type=int)
    p.add_argument("--events", type=int, default=1800)
    p.add_argument("--noise", type=int, default=30)
    p.add_argument("--thread-lines", type=int, default=260)
    p.add_argument("--queries", type=int, default=44)
    p.add_argument("--budget", type=int, default=131072)
    p.add_argument("--per-msg", type=int, default=14)
    a = p.parse_args()
    chunks, gold = generate(a.seed, a.events, a.noise, a.queries, a.thread_lines, a.per_msg)
    streamed, biggest = write(a.out, a.name, a.seed, chunks, gold, a.budget, INSTRUCTION, "ticket-tracker")
    print(f"{a.name}: {len(chunks)} ops, {len(gold)} questions, streamed {streamed} tokens "
          f"(pressure {streamed / a.budget:.2f} of {a.budget}), largest op {biggest}")

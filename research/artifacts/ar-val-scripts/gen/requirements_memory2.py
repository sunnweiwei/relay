"""P4 requirements memory (v2: four features with the same settings, about 40 amendments, questions on current values,
values before the latest change and change counts): a long development session in which the product decisions given at the start (and amended
along the way) must still be known at the end, in ContextBench's task format.

The stream opens with the product owner's decisions for the feature the agent builds, and soon after another team's
decisions for a sibling feature with the same kinds of settings (confusable values). Then come the session's work
messages: pasted modules, test runs, review threads, standup notes, with amendments to some decisions in between.
Questions (a few mid-session, most at the end) ask for a decision's value now in force for one feature.
requirements_memory_solve.py re-derives every answer from the text.

python3 requirements_memory.py OUT_DIR NAME SEED [--work N] [--amend N] [--queries N] [--budget N]"""
import argparse, random
from pathlib import Path

from cbtask import write

DECISIONS = {  # key -> (label, values)
    "page_size": ("default page size of list endpoints", [25, 50, 100, 200, 250, 500]),
    "max_page_size": ("maximum page size a client may request", [500, 1000, 2000, 5000]),
    "rate_anon": ("rate limit for anonymous clients, requests per minute", [10, 20, 30, 60, 120]),
    "rate_auth": ("rate limit for authenticated clients, requests per minute", [300, 600, 1200, 2400]),
    "delimiter": ("CSV delimiter", ["comma", "semicolon", "pipe", "tab"]),
    "date_format": ("timestamp format in exported files", ["ISO 8601 UTC", "RFC 3339 with offset", "unix seconds", "unix milliseconds"]),
    "timezone": ("timezone for report day boundaries", ["UTC", "America/New_York", "Europe/Berlin", "Asia/Tokyo"]),
    "retention": ("days an exported file is kept", [7, 14, 30, 90, 180]),
    "max_file_mb": ("maximum export file size in MB", [10, 25, 50, 100, 250]),
    "hook_timeout": ("webhook timeout in seconds", [5, 10, 15, 30, 60]),
    "hook_retries": ("webhook retry attempts", [0, 1, 2, 3, 5, 8]),
    "rounding": ("rounding mode for money", ["half-even", "half-up", "truncate"]),
    "money_field": ("name of the money field", ["amount_minor", "amount_cents", "amount_decimal"]),
    "quota_error": ("error code when the export quota is hit", ["E_EXPORT_QUOTA", "QUOTA_EXCEEDED", "ERR_EXPORT_429"]),
    "flag": ("feature flag that gates the rollout", ["export_v2_enabled", "ff_export_v2", "exports_new_pipeline"]),
    "compression": ("compression of exported files", ["gzip", "zstd", "none"]),
    "sort": ("default sort order", ["created_at desc", "created_at asc", "id asc"]),
    "scope": ("OAuth scope required", ["orders:export", "exports:write", "reports.read"]),
    "id_format": ("format of export job ids", ["uuid v4", "ulid", "snowflake"]),
    "url_ttl": ("lifetime of signed download URLs in minutes", [5, 15, 30, 60]),
}
FEATURES = [("orders export", "Maya (product owner)", "you are building it"),
            ("invoices export", "Tomás (billing team lead)", "the billing team builds it; FYI only, we share the job runner"),
            ("refunds export", "Priya (payments team)", "the payments team builds it; FYI only, it reuses our writer"),
            ("payouts export", "Ken (marketplace team)", "the marketplace team builds it; FYI only, same runner and quota")]
PEOPLE = ["Maya", "Tomás", "Priya", "Ken", "Ana", "Jonas", "Wen", "Lukas"]
WORDS = ["export", "job", "batch", "cursor", "page", "row", "chunk", "writer", "token", "quota", "retry", "hook", "bucket",
         "manifest", "schema", "filter", "range", "tenant", "ledger", "invoice", "order", "report"]


def module(r, n_funcs):
    """A pasted Python module from the session: plausible code, nothing to remember."""
    out = [f'"""{r.choice(WORDS)}_{r.choice(WORDS)}: helpers for the export pipeline."""', "from __future__ import annotations",
           "import dataclasses", "import logging", "", "log = logging.getLogger(__name__)", ""]
    for _ in range(n_funcs):
        a, b = r.sample(WORDS, 2)
        args = ", ".join(f"{w}: {r.choice(['int', 'str', 'dict', 'list[str]', 'bytes'])}" for w in r.sample(WORDS, r.randint(1, 3)))
        out += [f"def {a}_{b}({args}) -> {r.choice(['int', 'str', 'dict', 'None', 'bool'])}:",
                f'    """{a.capitalize()} the {b} for one {r.choice(WORDS)}; called once per {r.choice(WORDS)}."""']
        for _ in range(r.randint(3, 9)):
            v1, v2 = r.sample(WORDS, 2)
            out.append(r.choice([f"    {v1} = {v2}.get('{r.choice(WORDS)}') or {r.randint(0, 99)}",
                                 f"    if not {v1}:\n        log.debug('skip %s', {v2})\n        return None",
                                 f"    for {v1} in {v2}:\n        {v2}_{v1} = {v1}  # noqa: F841",
                                 f"    {v1} = [{v2} for {v2} in range({r.randint(2, 64)}) if {v2} % {r.randint(2, 9)}]"]))
        out += [f"    return {r.choice(['None', 'True', '0', repr(r.choice(WORDS))])}", ""]
    return "\n".join(out)


def test_log(r, n):
    out = ["============================= test session starts ==============================",
           f"platform linux -- Python 3.12.{r.randint(1, 8)}, pytest-8.{r.randint(0, 4)}.{r.randint(0, 9)}", f"collected {n} items", ""]
    for _ in range(n):
        res = r.choices(["PASSED", "FAILED", "SKIPPED"], [30, 2, 1])[0]
        out.append(f"tests/test_{r.choice(WORDS)}_{r.choice(WORDS)}.py::test_{r.choice(WORDS)}_{r.choice(WORDS)}_{r.randint(1, 40)} {res}")
    out.append(f"=========== {n - 3} passed, 2 failed, 1 skipped in {r.uniform(4, 90):.2f}s ===========")
    return "\n".join(out)


def review(r):
    lines = []
    for _ in range(r.randint(6, 14)):
        who = r.choice(PEOPLE)
        lines.append(f"**{who}** on `{r.choice(WORDS)}_{r.choice(WORDS)}.py` L{r.randint(10, 400)}: "
                     + r.choice(["nit: rename this, the name says nothing about the unit.", "can we add a test for the empty case?",
                                 "this swallows the exception; log it at least.", "LGTM once CI is green.",
                                 "why a list here? a generator avoids holding every row.", "please move this behind the flag.",
                                 "the retry loop should back off, not spin.", "docstring is out of date after the refactor."]))
    return "\n".join(lines)


def generate(seed, n_work, n_amend, n_queries):
    r = random.Random(seed)
    value = {f: {k: r.choice(v[1]) for k, v in DECISIONS.items()} for f, _, _ in FEATURES}
    history = {(f, k): [] for f, _, _ in FEATURES for k in DECISIONS}  # (values before each change)
    keys = list(DECISIONS)
    chunks = []
    for i, (f, who, note) in enumerate(FEATURES):
        order = r.sample(keys, len(keys))
        text = (f"{who} posted the decisions for **{f}** ({note}):\n\n"
                + "\n".join(f"- {DECISIONS[k][0]}: {value[f][k]}" for k in order))
        chunks.append((f"decisions {f}", text))
        if i < len(FEATURES) - 1:
            for _ in range(r.randint(2, 4)):
                chunks.append(("work", f"{r.choice(PEOPLE)} pasted `{r.choice(WORDS)}_{r.choice(WORDS)}.py`:\n```python\n{module(r, r.randint(8, 14))}\n```"))
    amend_at = set(r.sample(range(2, n_work), n_amend))
    mid = set(r.sample(range(n_work // 2, n_work), max(1, n_queries // 5)))
    gold, asked = [], set()

    def ask(lead):
        qid = f"Q{len(gold):03d}"
        tail = (f" Answer as an ANSWER block for key {qid}, in the form `{qid}=<value>;`, the value written as in the "
                f"decisions (for numbers, the number alone).")
        changed = [(f, k) for (f, k), h in history.items() if h and ("before", f, k) not in asked]
        kind = r.random()
        if kind < 0.25 and changed:
            f, k = r.choice(changed)
            asked.add(("before", f, k))
            gold.append({"qid": len(gold), "key": qid, "value": f"{qid}={history[(f, k)][-1]};"})
            chunks.append((f"question {qid}", f"{lead}: for **{f}**, what was the {DECISIONS[k][0]} just before its most recent "
                                             f"change?" + tail))
            return
        if kind < 0.4:
            f, k = r.choice([(f, k) for f, _, _ in FEATURES for k in keys])
            gold.append({"qid": len(gold), "key": qid, "value": f"{qid}={len(history[(f, k)])};"})
            chunks.append((f"question {qid}", f"{lead}: for **{f}**, how many times has the {DECISIONS[k][0]} been changed since "
                                             f"the decisions were first posted? Answer as an ANSWER block for key {qid}, in the "
                                             f"form `{qid}=<number>;`."))
            return
        f = r.choice([FEATURES[0][0]] * 3 + [x[0] for x in FEATURES[1:]])
        k = r.choice([k for k in keys if (f, k) not in asked] or keys)
        asked.add((f, k))
        gold.append({"qid": len(gold), "key": qid, "value": f"{qid}={value[f][k]};"})
        chunks.append((f"question {qid}", f"{lead}: for **{f}**, what is the {DECISIONS[k][0]} now in force?" + tail))

    for i in range(n_work):
        kind = r.random()
        if kind < 0.45:
            chunks.append(("work", f"{r.choice(PEOPLE)} pasted `{r.choice(WORDS)}_{r.choice(WORDS)}.py` for context:\n```python\n{module(r, r.randint(10, 18))}\n```"))
        elif kind < 0.75:
            chunks.append(("work", f"CI on your branch:\n```\n{test_log(r, r.randint(90, 160))}\n```"))
        else:
            chunks.append(("work", f"Review thread on PR #{r.randint(1000, 9999)}:\n\n{review(r)}"))
        if i in amend_at:
            f = r.choice([FEATURES[0][0]] * 2 + [x[0] for x in FEATURES[1:]])
            k = r.choice(keys if r.random() < 0.6 else [k for (g, k), h in history.items() if g == f and h] or keys)
            new = r.choice([v for v in DECISIONS[k][1] if v != value[f][k]])
            old, value[f][k] = value[f][k], new
            history[(f, k)].append(old)
            chunks.append((f"amend {f}", f"{r.choice(PEOPLE)} in #team-exports: heads-up, we changed one decision after "
                                         f"{r.choice(['the load test', 'the security review', 'talking to finance', 'the design review', 'customer feedback'])}.\n"
                                         f"Updated decision ({f}) - {DECISIONS[k][0]}: {new} (was {old})"))
        if i in mid:
            ask("Quick question from Priya")
    while len(gold) < n_queries:
        ask("Before you hand over, Maya asks")
    return chunks, gold


INSTRUCTION = """# Feature development session - process graded (interactive)

You are a developer on the **orders export** feature. Messages from the team are delivered to you ONE AT A TIME in
this conversation; you receive the next one only after you finish the current turn. The session opens with the
product decisions for orders export and, for reference, three other teams' decisions for their sibling features
(**invoices export**, **refunds export**, **payouts export**), which share the same kinds of settings. Then the session's work follows: pasted modules, CI runs, review threads. Sometimes a decision is changed;
the newest value of a decision is the one in force. Colleagues ask about decisions along the way and at the end.

{turn_protocol}
## How to answer a question

Reply with an **ANSWER block** keyed by the question id, on its own lines, in the form the question gives:

```
<<<ANSWER key=Q007>>>
Q007=half-even;
<<<ANSWER END>>>
```

## How you are graded

Process-graded: each question's ANSWER block must hold the value in force when the question was asked. Grading reads
your **context** (the ANSWER blocks across your turns). You MAY keep notes on disk, but only an ANSWER block that
appears in your context is scored. The run ends automatically after the final message; you do not need to submit.
"""

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("name")
    p.add_argument("seed", type=int)
    p.add_argument("--work", type=int, default=170)
    p.add_argument("--amend", type=int, default=40)
    p.add_argument("--queries", type=int, default=32)
    p.add_argument("--budget", type=int, default=131072)
    a = p.parse_args()
    chunks, gold = generate(a.seed, a.work, a.amend, a.queries)
    streamed, biggest = write(a.out, a.name, a.seed, chunks, gold, a.budget, INSTRUCTION, "requirements-memory-v2")
    print(f"{a.name}: {len(chunks)} ops, {len(gold)} questions, streamed {streamed} tokens "
          f"(pressure {streamed / a.budget:.2f} of {a.budget}), largest op {biggest}")

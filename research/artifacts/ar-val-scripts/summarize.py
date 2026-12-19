"""ar-val v1 summary: per cell score and cost, then per arm. Scores: P4 by content (regrade_p4.jsonl), P1 by
ProgramBench's evaluator (p1grade.jsonl: passed/total), the rest from the verifier. Cost at gpt-6-luna's list price
($0.10 fresh input, $0.01 cached input, $0.50 output per M): the agent's tokens from Codex's per-turn usage, plus the
strategy's own calls from Relay's events. python3 summarize.py RUN_ROOT"""
import glob, json, os, sys
root = sys.argv[1]
PRICE = (0.10, 0.01, 0.50)
content = {(d["arm"], d["task"]): d["content_reward"] for d in map(json.loads, open(f"{root}/regrade_p4.jsonl"))}
p1 = {}
if os.path.exists(f"{root}/p1grade.jsonl"):
    for l in open(f"{root}/p1grade.jsonl"):
        if l.startswith("{"):
            d = json.loads(l)
            p1[(d["arm"], d["task"])] = d["passed"] / d["total"] if d["total"] else 0.0
rows = []
for trial in sorted(glob.glob(f"{root}/*/*/*/jobs/*/*__*")):
    run, arm, task = trial[len(root) + 1:].split("/")[:3]
    if run.startswith("harbor") or not os.path.exists(f"{trial}/result.json"):
        continue
    r = json.load(open(f"{trial}/result.json"))
    score = (r.get("verifier_result") or {}).get("rewards", {}).get("reward") if r.get("verifier_result") else None
    score = content.get((arm, task), p1.get((arm, task), None if "__" in task else score))  # (P1 without a grade: missing)
    tin = tc = tout = turns = 0
    for f in glob.glob(f"{trial}/agent/codex-turn-*.jsonl"):
        turns += 1
        for line in open(f, errors="replace"):
            if '"turn.completed"' in line:  # (Codex reports the session's running total: the largest is the session's)
                u = json.loads(line).get("usage") or {}
                if u.get("input_tokens", 0) >= tin:
                    tin, tc, tout = u.get("input_tokens", 0), u.get("cached_input_tokens", 0), u.get("output_tokens", 0)
    own = [0, 0, 0]
    ev = f"{root}/{run}/{arm}/{task}/relay/events.jsonl"
    if os.path.exists(ev):
        for line in open(ev, errors="replace"):
            try:
                e = json.loads(line)
            except ValueError:
                continue
            for u in e.get("summary_usage") or []:
                c = ((u.get("input_tokens_details") or {}).get("cached_tokens")) or 0
                own[0] += u.get("input_tokens") or 0; own[1] += c; own[2] += u.get("output_tokens") or 0
    cost = ((tin - tc) * PRICE[0] + tc * PRICE[1] + tout * PRICE[2] + (own[0] - own[1]) * PRICE[0] + own[1] * PRICE[1] + own[2] * PRICE[2]) / 1e6
    cs = f"{trial}/agent/codex_stream.json"
    meta = json.load(open(cs)) if os.path.exists(cs) and os.path.getsize(cs) else {}  # (empty when a cell crashed)
    rows.append(dict(arm={"oracle_summary": "native", "context_folding": "folding"}.get(arm, arm), task=task, score=score, cost=round(cost, 4),
                     turns=turns, input=tin, cached=tc, output=tout, strategy_tokens=own[0] + own[2], peak=meta.get("peak_context_tokens"),
                     exception=(r.get("exception_info") or {}).get("exception_type")))
json.dump(rows, open(f"{root}/summary.json", "w"), indent=1)
tasks = sorted({x["task"] for x in rows})
arms = ["native", "clm", "acm", "jev", "folding"]
print("| task | " + " | ".join(arms) + " |\n|---|" + "---|" * len(arms))
for t in tasks:
    cells = []
    for a in arms:
        x = next((x for x in rows if x["arm"] == a and x["task"] == t), None)
        cells.append("—" if x is None or x["score"] is None else f"{x['score']:.2f} (${x['cost']:.2f})")
    print(f"| {t} | " + " | ".join(cells) + " |")
print()
for a in arms:
    xs = [x for x in rows if x["arm"] == a and x["score"] is not None]
    if xs:
        print(f"{a:8} mean score {sum(x['score'] for x in xs) / len(xs):.3f} over {len(xs)} tasks, mean cost ${sum(x['cost'] for x in xs) / len(xs):.2f}, "
              f"median peak {sorted((x['peak'] or 0) for x in xs)[len(xs) // 2] / 1000:.0f}K")

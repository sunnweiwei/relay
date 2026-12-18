"""Cost per cell of the test set (read-only): every billed call's tokens priced at list price, per queue (harness-model),
slice, arm and task. python3 -I cost.py   (rows: cost.jsonl; markdown summary on stdout)

Sources per cell (agent calls + Relay's own strategy calls, `summary_usage` in relay/events.jsonl):
- Codex: the rollouts' per-response usage records (input incl. cached, output incl. reasoning; Codex's own remote
  compactions included, which its running total leaves out); ContextBench: the largest cumulative `turn.completed`.
- OpenCode: step_finish tokens (input excludes cache reads; output excludes reasoning, so output + reasoning).
- Claude Code: the LiteLLM gateway's log of every billed call (prompt incl. cached, completion; Relay's own calls go
  through it too). The gateway does not log cached tokens: those come from the CLI's result events (per invocation,
  `model_usage_since_last_result`) and Relay's own usage, and calls with no such record get the pooled cached share.
- ContextBench: Relay's trace (every agent request's input and cached tokens) replaces the harness's input counts.
A Relay arm whose recorded requests miss >= 10% (and >= 5) of Relay's successful upstream calls is `incomplete` (a
lower bound, left out of the means), as is a Harbor OpenCode log that starts > 10 min after the agent did."""

import glob
import json
import mmap
import os
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS = json.loads((ROOT / "v4-tasks.json").read_text())
SLICES = {"tb": "tb", "science": "science", "pb": "pb", "lhtb": "lhtb", "edgebench": "edgebench", "cl": "cl",
          "cb": "contextbench", "cbns": "contextbench-noskill"}
HARBOR = ("tb", "science", "pb", "lhtb")
CUSTOM = tuple(a for a in os.environ.get("CUSTOM_ARMS", "").split(",") if a)  # (as results.py: auto-research's strategies)
ARMS = ("native", "compaction", "clm", "folding") + CUSTOM
CB_ARMS = {"native": "base", "compaction": "summary", "folding": "context_folding", "clm": "clm"} | {a: a for a in CUSTOM}
QUEUES = ("opencode-gpt-6-luna", "claude_code-gpt-6-luna", "codex-gpt-5.6-luna", "codex-gpt-6.1-terra", "codex-gpt-6.2-sol") + (
    ("codex-gpt-6-luna",) if CUSTOM else ())  # (Codex + gpt-6-luna: v4's arms are costed in audit4; the custom ones here)
PRICES = {"gpt-6-luna": (0.10, 0.01, 0.50), "gpt-5.6-luna": (0.20, 0.02, 1.20),  # $/M: fresh input, cached input, output
          "gpt-6.1-terra": (1.00, 0.05, 5.00), "gpt-6.2-sol": (2.00, 0.10, 10.00)}
GROUP = {"tb": "short", "science": "short", "pb": "short", "lhtb": "long", "edgebench": "long", "cl": "cl", "cb": "cb", "cbns": "cb"}
BILLED = re.compile(r"Billable request priced at .*?prompt_tokens=(\d+) completion_tokens=(\d+)")
POST = re.compile(r'HTTP Request: POST (\S+) "HTTP/1\.1 (\d+)')
RUN_ID = re.compile(r"\d{4}-\d\d-\d\dT[\d-]+\.\d+Z")


def jsonl(path):
    """Dict records of a JSON-lines file or a log whose lines may carry a prefix before the JSON."""
    try:
        with open(path, errors="replace") as f:
            for line in f:
                i = line.find("{")
                if i < 0:
                    continue
                try:
                    e = json.loads(line[i:])
                except ValueError:
                    continue
                if isinstance(e, dict):
                    yield e
    except OSError:
        return


def tok(input=0, cached=0, output=0, requests=0):
    return dict(input=input, cached=cached, output=output, requests=requests)


def add(a, b):
    return {k: a[k] + b.get(k, 0) for k in a}


# ---------- harness sources ----------

def codex_rollouts(files):
    """Codex's per-response usage records (token_usage_record: every response, its own remote compactions included),
    deduplicated by response id; a session without such records counts its running total at the session's end
    (total_token_usage, which leaves compactions out). Copies of a session (CL-Bench snapshots) count once."""
    records, best = {}, {}
    for f in files:
        sid = Path(f).name[-41:-6]
        last, compacted = None, 0
        with open(f, errors="replace") as fh:
            for line in fh:
                head = line[:200]
                if '"compacted"' in head:
                    compacted += 1
                elif '"token_usage_record"' in head:
                    try:
                        e = json.loads(line)
                    except ValueError:
                        continue
                    p = e.get("payload") or {}
                    records[p.get("response_id") or (sid, e.get("ordinal"))] = (sid, p.get("usage") or {})
                elif '"token_count"' in line:
                    try:
                        info = (json.loads(line).get("payload") or {}).get("info")
                    except ValueError:
                        continue
                    last = (info or {}).get("total_token_usage") or last
        last = last or {}
        if sid not in best or last.get("input_tokens", 0) > best[sid][0]["input"]:
            best[sid] = (tok(last.get("input_tokens", 0), last.get("cached_input_tokens", 0), last.get("output_tokens", 0)), compacted)
    out, running = tok(), tok()
    for sid, u in records.values():
        out = add(out, tok(u.get("input_tokens", 0), u.get("cached_input_tokens", 0), u.get("output_tokens", 0), 1))
    with_records = {sid for sid, _ in records.values()}
    for sid, (t, _) in best.items():
        running = add(running, t)
        if sid not in with_records:
            out = add(out, t)
    return out, dict(sessions=len(best), files=len(files), sessions_without_records=len(set(best) - with_records),
                     running_total=running, codex_compactions=sum(v[1] for v in best.values()))


def codex_turns(files):
    """ContextBench: `codex exec resume` per operation; turn.completed carries the conversation's running total."""
    best = {}
    for f in files:
        for e in jsonl(f):
            if e.get("type") == "turn.completed":
                u = e.get("usage") or {}
                if u.get("input_tokens", 0) >= best.get("input_tokens", 0):
                    best = u
    return tok(best.get("input_tokens", 0), best.get("cached_input_tokens", 0), best.get("output_tokens", 0)), dict(files=len(files))


def opencode_steps(files):
    """OpenCode step_finish tokens (CL-Bench: its `result` records carry them as opencode_tokens)."""
    out, first_ts = tok(), None
    for f in files:
        with open(f, errors="replace") as fh:
            for line in fh:
                if first_ts is None and '"timestamp"' in line:
                    m = re.search(r'"timestamp": ?(\d+)', line)
                    first_ts = int(m[1]) / 1000 if m else None
                if '"step_finish"' not in line and '"opencode_tokens"' not in line:
                    continue
                i = line.find("{")
                try:
                    e = json.loads(line[i:])
                except ValueError:
                    continue
                t = e.get("opencode_tokens") or ((e.get("part") or {}).get("tokens") if e.get("type") == "step_finish" else None)
                if not t:
                    continue
                c = t.get("cache") or {}
                out = add(out, tok(t.get("input", 0) + c.get("read", 0) + c.get("write", 0), c.get("read", 0),
                                   t.get("output", 0) + t.get("reasoning", 0), 1))
    return out, dict(files=len(files), first_event_ts=first_ts)


def claude_results(files):
    """Claude Code result events, one per CLI invocation: model_usage_since_last_result (every model call of the
    invocation, subagents and compaction included); `usage` (main loop only) when that field is absent."""
    out, n = tok(), 0
    for f in files:
        for e in jsonl(f):
            if e.get("type") != "result":
                continue
            n += 1
            if "model_usage_since_last_result" in e:
                for d in (e.get("model_usage_since_last_result") or {}).values():
                    out = add(out, tok(d.get("inputTokens", 0) + d.get("cacheReadInputTokens", 0) + d.get("cacheCreationInputTokens", 0),
                                       d.get("cacheReadInputTokens", 0), d.get("outputTokens", 0)))
            else:
                u = e.get("usage") or {}
                out = add(out, tok(u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0) + u.get("cache_creation_input_tokens", 0),
                                   u.get("cache_read_input_tokens", 0), u.get("output_tokens", 0)))
            out["requests"] += e.get("num_turns") or 0
    return out, dict(files=len(files), results=n)


# ---------- Relay / gateway sources ----------

def relay_own(d):
    """Relay's own strategy calls (summary_usage), OpenAI or Anthropic usage shape."""
    out = tok()
    for e in jsonl(f"{d}/events.jsonl"):
        for u in e.get("summary_usage") or []:
            if e.get("protocol") == "anthropic_messages" or "cache_read_input_tokens" in u:
                cached = u.get("cache_read_input_tokens") or 0
                total = (u.get("input_tokens") or 0) + cached + (u.get("cache_creation_input_tokens") or 0)
            else:
                total = u.get("input_tokens") or u.get("prompt_tokens") or 0
                cached = (u.get("input_tokens_details") or u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            out = add(out, tok(total, cached, u.get("output_tokens") or u.get("completion_tokens") or 0, 1))
    return out


def relay_posts(d):
    """Relay's upstream model calls by outcome (relay.log)."""
    ok = other = 0
    try:
        text = open(f"{d}/relay.log", errors="replace").read()
    except OSError:
        return None
    for path, status in POST.findall(text):
        if path.split("?")[0].endswith(("/responses", "/v1/messages")):
            ok, other = (ok + 1, other) if status == "200" else (ok, other + 1)
    return dict(ok=ok, failed=other)


def trace(path):
    """Relay's trace: every agent request's input (incl. cached) and cached tokens; skips the request bodies."""
    out = tok()
    try:
        if os.path.getsize(path) == 0:
            return out
        with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            pos = 0 if mm[:10] == b'{"usage": ' else mm.find(b'\n{"usage": ') + 1 or -1
            while pos > -1:
                end = mm.find(b"\n", pos)
                try:
                    e = json.loads(mm[pos:end if end >= 0 else len(mm)])
                    if isinstance(e.get("usage"), int):
                        out = add(out, tok(e["usage"], e.get("cached") or 0, 0, 1))
                except ValueError:
                    pass
                nxt = mm.find(b'\n{"usage": ', pos)
                pos = nxt + 1 if nxt >= 0 else -1
    except (OSError, ValueError):
        return None
    return out


def gateway(path):
    """LiteLLM's log of every billed call (Claude Code's gateway): prompt incl. cached, completion."""
    out, starts = tok(), 0
    try:
        with open(path, errors="replace") as f:
            for line in f:
                if "Started server process" in line:
                    starts += 1
                elif "Billable request" in line:
                    m = BILLED.search(line)
                    if m:
                        out = add(out, tok(int(m[1]), 0, int(m[2]), 1))
    except OSError:
        return None
    out["server_starts"] = starts
    return out


# ---------- cells ----------

def agent_start(cell_jobs):
    starts = []
    for f in glob.glob(f"{cell_jobs}/*/result.json"):
        try:
            t = (json.load(open(f)).get("agent_execution") or {}).get("started_at")
            starts.append(datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp())
        except (OSError, ValueError, AttributeError, TypeError):
            pass
    return min(starts) if starts else None


def cell_row(queue, slice_, arm, task):
    harness, model = queue.split("-", 1)
    root = ROOT / queue / slice_
    cell = root / (CB_ARMS[arm] if slice_ in ("cb", "cbns") else arm) / task
    row = dict(queue=queue, harness=harness, model=model, slice=slice_, arm=arm, task=task, cell=str(cell.relative_to(ROOT)))
    if not cell.is_dir():
        return {**row, "status": "missing", "reason": "no cell folder"}
    c = str(cell)
    if slice_ in HARBOR:
        run = "custom" if arm in CUSTOM else arm  # (a custom strategy's cell runs the runners' `custom` arm)
        base, jobs = f"{c}/{run}", f"{c}/{run}/jobs/{run}"
        relay, gw = f"{base}/relay", f"{base}/gateway/litellm.log"
        agent = {"codex": f"{jobs}/*/agent/**/rollout-*.jsonl", "opencode": f"{jobs}/*/agent/opencode.txt",
                 "claude_code": f"{jobs}/*/agent/claude-code.txt"}[harness]
        files = sorted(glob.glob(agent, recursive=True))
    elif slice_ == "edgebench":
        relay, gw, jobs = f"{c}/relay", f"{c}/gateway/litellm.log", None
        files = ([f for f in glob.glob(f"{c}/**/rollout-*.jsonl", recursive=True) if "/relay/" not in f] if harness == "codex"
                 else [f"{c}.log"] if os.path.exists(f"{c}.log") else [])
    elif slice_ == "cl":
        relay, gw, jobs = f"{c}/relay", f"{c}/gateway/litellm.log", None
        if harness == "codex":
            files = sorted(glob.glob(f"{c}/results/**/rollout-*.jsonl", recursive=True, include_hidden=True)
                           + glob.glob(f"{c}/home/.cache/**/rollout-*.jsonl", recursive=True, include_hidden=True))
        else:  # one events.jsonl per CL-Bench run (finished: traces/<run>/artifacts/run_*; failed: artifacts/failed_*)
            runs = {}
            for f in sorted(glob.glob(f"{c}/results/*/traces/*/artifacts/*/events.jsonl") + glob.glob(f"{c}/results/*/artifacts/*/events.jsonl")):
                runs.setdefault((RUN_ID.findall(f) or [f])[0], f)
            files = list(runs.values())
    else:
        relay, gw, jobs = f"{c}/relay", f"{c}/relay/gateway/litellm.log", f"{c}/jobs/{task}"
        files = sorted(glob.glob(f"{jobs}/*/agent/{harness}-turn-*.jsonl"))
    if harness == "codex":
        h, hx = (codex_turns if slice_ in ("cb", "cbns") else codex_rollouts)(files)
    elif harness == "opencode":
        h, hx = opencode_steps(files)
    else:
        h, hx = claude_results(files)
    own = relay_own(relay)
    posts = relay_posts(relay)
    tr = trace(f"{relay}/trace.jsonl") if slice_ in ("cb", "cbns") else None
    g = gateway(gw) if harness == "claude_code" else None
    row.update(harness_tokens=h, harness_info=hx, relay_own=own, relay_posts=posts, trace=tr, gateway=g)
    if not files and not g and not tr:
        return {**row, "status": "no-data", "reason": "no harness log, gateway log or Relay trace"}

    reasons, est_out = [], 0
    if harness == "claude_code":
        # the gateway holds every billed call (agent + Relay's own); cached tokens are known for the calls the CLI's
        # results (or Relay's trace on ContextBench) and Relay's own usage cover
        if g:
            seen = tr if tr else h
            known = add(seen, own)
            row["tokens"] = dict(input=g["input"], output=g["output"], requests=g["requests"], agent_known=[seen["input"], seen["cached"]],
                                 cached_known=known["cached"], prompt_known=min(known["input"], g["input"]))
        else:
            known = add(h, own)
            row["tokens"] = dict(input=known["input"], output=known["output"], requests=known["requests"], agent_known=[h["input"], h["cached"]],
                                 cached_known=known["cached"], prompt_known=known["input"])
            reasons.append("no gateway log: CLI results only")
        if g and g["server_starts"] > 1:
            reasons.append(f"gateway restarted {g['server_starts']}x")
        if g and known["input"] > g["input"] * 1.02:
            reasons.append(f"CLI+Relay prompt exceeds gateway by {known['input'] / g['input'] - 1:.1%}")
        status = "ok" if not g or row["tokens"]["prompt_known"] >= 0.98 * g["input"] else "estimated"
        if not g:
            status = "incomplete" if not hx["results"] else "ok"
    else:
        agent = dict(h)
        if tr:  # ContextBench: Relay saw every agent request
            cover = h["input"] / tr["input"] if tr["input"] else 1.0
            if cover < 0.98 and h["input"]:
                est_out = round(h["output"] * (1 / cover - 1))
                reasons.append(f"harness logs cover {cover:.0%} of Relay's input tokens: output scaled up")
            elif not h["input"] and tr["input"]:
                reasons.append("no harness output tokens")
            agent = dict(input=tr["input"], cached=tr["cached"], output=h["output"] + est_out, requests=tr["requests"])
        total = add(agent, own)
        row["tokens"] = dict(input=total["input"], cached=total["cached"], output=total["output"], requests=total["requests"])
        status = "ok" if not est_out else "estimated"
        if not tr and posts and posts["ok"]:
            # Relay's successful upstream calls vs the requests the harness recorded (+ its own calls, + OpenCode's title call)
            seen = h["requests"] + own["requests"] + (1 if harness == "opencode" else 0)
            row["coverage"] = round(seen / posts["ok"], 3)
            if seen < 0.9 * posts["ok"] and posts["ok"] - seen >= 5:
                status = "incomplete"
                reasons.append(f"harness recorded {seen} of Relay's {posts['ok']} successful upstream calls")
        if harness == "opencode" and slice_ in HARBOR:  # OpenCode's stdout log keeps only the run's tail at times
            start = agent_start(jobs)
            if start and (hx["first_event_ts"] or start) - start > 600:
                status = "incomplete"
                reasons.append(f"OpenCode's log starts {(hx['first_event_ts'] - start) / 60:.0f} min after the agent did")
    row["estimated_output"] = est_out
    return {**row, "status": status, "reason": "; ".join(reasons)}


def pool_keys(r):
    return (r["slice"], r["arm"]), (GROUP[r["slice"]], r["arm"]), ("all but cb", r["arm"])


def price(rows):
    """Claude Code agent calls without a cached count get the cached share of the agent calls with one (Relay's own
    calls left out), pooled by (slice, arm), else (slice group, arm), else arm over the non-ContextBench slices (>= 1M
    known tokens); then every row is priced. `total_range`: the total at a cached share of 0.995 and of 0.90."""
    pools = defaultdict(lambda: [0, 0])
    for r in rows:
        t = r.get("tokens")
        if r["harness"] == "claude_code" and t:
            for key in pool_keys(r)[:2] + (pool_keys(r)[2:] if GROUP[r["slice"]] != "cb" else ()):
                pools[key][0] += t["agent_known"][1]
                pools[key][1] += t["agent_known"][0]
    for r in rows:
        t = r.get("tokens")
        if not t:
            continue
        p_in, p_cached, p_out = PRICES[r["model"]]
        if r["harness"] == "claude_code":
            unknown = max(0, t["input"] - t["prompt_known"])
            share, pool = 0.0, None
            for key in pool_keys(r):
                if pools[key][1] >= 1e6:
                    share, pool = pools[key][0] / pools[key][1], "/".join(key)
                    break
            t["cached_estimated"] = round(unknown * share)
            t["cached_share_pool"] = [pool, round(share, 4)] if unknown else None
            t["cached"] = t["cached_known"] + t["cached_estimated"]
        fresh = t["input"] - t["cached"]
        r["cost"] = dict(fresh=round(fresh * p_in / 1e6, 4), cached=round(t["cached"] * p_cached / 1e6, 4),
                         output=round(t["output"] * p_out / 1e6, 4))
        r["cost"]["total"] = round(sum(r["cost"].values()), 4)
        own = r["relay_own"]  # (part of the total) Relay's own strategy calls
        r["cost"]["relay_own"] = round(((own["input"] - own["cached"]) * p_in + own["cached"] * p_cached + own["output"] * p_out) / 1e6, 4)
        if r["harness"] == "claude_code" and t["cached_estimated"]:
            r["cost"]["total_range"] = [round(r["cost"]["total"] - (x * unknown - t["cached_estimated"]) * (p_in - p_cached) / 1e6, 4)
                                        for x in (0.995, 0.90)]


def main():
    rows = [cell_row(q, s, a, t) for s, bench in SLICES.items() for t in TASKS[bench] for a in ARMS for q in QUEUES
            if not (q == "codex-gpt-6-luna" and a not in CUSTOM)]
    price(rows)
    with open(ROOT / "cost.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    usable = lambda r: r["status"] in ("ok", "estimated")
    print(__doc__.split("\n\n")[0].replace("\n", " "), "\n")
    print("## Mean $ per cell — queue × slice × arm\n")
    print("Mean over cells with complete token data; (n/m) = such cells / expected cells. `~` = some of the $ rests on an "
          "estimated cached share (Claude Code calls the CLI never reported) or estimated output.\n")
    print("| queue | slice | " + " | ".join(ARMS) + " |\n|---|---|" + "---|" * len(ARMS))
    means = {}
    for q in QUEUES:
        for s in SLICES:
            cells = []
            for a in ARMS:
                got = [r for r in rows if (r["queue"], r["slice"], r["arm"]) == (q, s, a)]
                ok = [r for r in got if usable(r)]
                if ok:
                    means[q, s, a] = sum(r["cost"]["total"] for r in ok) / len(ok)
                    mark = "~" if any(r["status"] == "estimated" for r in ok) else ""
                    cells.append(f"{mark}{means[q, s, a]:.2f} ({len(ok)}/{len(got)})")
                else:
                    cells.append(f"— (0/{len(got)})")
            print(f"| {q} | {s} | " + " | ".join(cells) + " |")
    print("\n## Mean $ per cell — queue × arm, averaged over slices\n")
    print("The mean of the per-slice means above; [k] = slices with data (of 8).\n")
    print("| queue | " + " | ".join(ARMS) + " |\n|---|" + "---|" * len(ARMS))
    for q in QUEUES:
        cells = []
        for a in ARMS:
            v = [means[q, s, a] for s in SLICES if (q, s, a) in means]
            cells.append(f"{sum(v) / len(v):.2f} [{len(v)}]" if v else "—")
        print(f"| {q} | " + " | ".join(cells) + " |")
    print("\n## Cells left out\n")
    left = defaultdict(list)
    for r in rows:
        if not usable(r):
            left[r["queue"], r["slice"], r["status"]].append(r)
    for (q, s, st), rs in sorted(left.items()):
        print(f"- {q} {s}: {len(rs)} {st} — e.g. {rs[0]['arm']}/{rs[0]['task']}: {rs[0].get('reason', '')}")
    print("\n## Claude Code: calls whose cached share is estimated\n")
    print("Per slice: share of prompt tokens with no cached count (the CLI was killed or retried before reporting them), "
          "and the mean $ per cell with those calls at a cached share of 0.995 – pooled estimate – 0.90.\n")
    print("| slice | estimated share | " + " | ".join(ARMS) + " |\n|---|---|" + "---|" * len(ARMS))
    for s in SLICES:
        cc = [r for r in rows if r["harness"] == "claude_code" and r["slice"] == s and usable(r)]
        total = sum(r["tokens"]["input"] for r in cc)
        unknown = sum(r["tokens"]["input"] - r["tokens"]["prompt_known"] for r in cc)
        if not total or unknown < 0.05 * total:
            continue
        cells = []
        for a in ARMS:
            rs = [r for r in cc if r["arm"] == a]
            if not rs:  # (a custom arm not run with Claude Code)
                cells.append("—")
                continue
            lo, hi = (sum(r["cost"].get("total_range", [r["cost"]["total"]] * 2)[i] for r in rs) / len(rs) for i in (0, 1))
            cells.append(f"{lo:.2f} – {sum(r['cost']['total'] for r in rs) / len(rs):.2f} – {hi:.2f}")
        print(f"| {s} | {unknown / total:.0%} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()

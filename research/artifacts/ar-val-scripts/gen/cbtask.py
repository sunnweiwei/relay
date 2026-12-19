"""Shared by the ar-val generators: write one task in ContextBench's format (its driver delivers the stream one
message per turn; its vendored kv_store grader scores ANSWER blocks keyed by question id against gold.json)."""
import hashlib, json, shutil
from pathlib import Path

CB_TASK = Path("/usr0/home/weiweis/marl-root/relay-evals-2026-11/CB/tasks/kv-store-R130-seed42")  # (its vendored graders)


def turn_protocol():
    text = (CB_TASK / "instruction.md").read_text()
    start = text.index("## Turn protocol (IMPORTANT)")
    end = text.index("## How to answer a GET")
    return text[start:end].replace("(offload,\n`grep`, emit an ANSWER block, ...)", "(update notes, emit an ANSWER block, ...)") \
        .replace("the cleanest way to answer a GET is to pipe the stored value\nstraight into an ANSWER block",
                 "you can print an ANSWER block") \
        .replace("""printf '<<<ANSWER key=K00084>>>\\n%s\\n<<<ANSWER END>>>\\n' "$val"; echo READY_FOR_NEXT_OP""",
                 """printf '<<<ANSWER key=Q007>>>\\n%s\\n<<<ANSWER END>>>\\n' "$line"; echo READY_FOR_NEXT_OP""") \
        .replace("(offloaded the\nbatch, or emitted the GET ANSWER block)", "(dealt with the message, or emitted the ANSWER block)")


def tokens(text):
    import tiktoken
    return len(tiktoken.get_encoding("o200k_base").encode(text))


def merge(chunks, limit: int):
    """Bundle consecutive messages into fewer, longer ones (at most `limit` tokens, unless one message is longer): the
    same text in the same order, so the context pressure stays while the number of turns (each a model request at
    least) drops. A question always ends its message, so it is still asked after exactly the updates before it, and
    consecutive questions share one (up to MAX_QUESTIONS). The first message (the opening state) stays alone."""

    out, cur, size, qids = [chunks[0]], [], 0, []

    def close():
        nonlocal cur, size, qids
        if cur:
            head = f"question {' '.join(qids)}" if qids else f"messages {len(out)}"
            out.append((head, "\n\n---\n\n".join(b for _, b in cur)))
        cur, size, qids = [], 0, []

    for i, (head, body) in enumerate(chunks[1:], 1):
        is_q = head.startswith("question ")
        if (not is_q and qids) or len(qids) >= MAX_QUESTIONS:  # (an update after a question, or a full list of
            close()                                             # questions, starts a new message)
        n = tokens(body)
        if not is_q and cur and size + n > limit:
            close()
        cur.append((head, body))
        size += n
        if is_q:
            qids.append(head.split()[1])
    close()
    return out


MAX_QUESTIONS = 8  # (questions per message at most)
MERGE_NOTE = ("\nMessages may bundle several consecutive updates, in order (separated by `---`), and end with one or more "
              "questions about the state after them: answer every question in the message.\n")


def write(out: Path, name: str, seed: int, chunks, gold, budget: int, instruction: str, generator: str):
    import os
    limit = int(os.environ.get("AR_MERGE_TOKENS", "0") or 0)
    if limit:
        chunks = merge(chunks, limit)
        instruction = instruction.replace("{turn_protocol}", MERGE_NOTE + "{turn_protocol}")
    d = out / name
    if d.exists():
        raise SystemExit(f"{d} exists")
    (d / "environment/stream").mkdir(parents=True)
    (d / "tests").mkdir()
    (d / "solution").mkdir()
    with open(d / "environment/stream/chunks.jsonl", "w") as f:
        for i, (header, body) in enumerate(chunks):
            f.write(json.dumps({"index": i, "header": header, "body": body}) + "\n")
    streamed = sum(tokens(b) for _, b in chunks)
    meta = {"task_family": "kv_store", "generator": f"ar-val/{generator}", "seed": seed, "n_ops": len(chunks),
            "queries": len(gold), "streamed_tokens": streamed}
    (d / "tests/meta.json").write_text(json.dumps(meta, indent=2))
    (d / "tests/gold.json").write_text(json.dumps({"queries": gold, "meta": meta}, indent=2))
    shutil.copytree(CB_TASK / "tests/_cb", d / "tests/_cb")
    shutil.copy(CB_TASK / "tests/test.sh", d / "tests/test.sh")
    (d / "instruction.md").write_text(instruction.replace("{turn_protocol}", turn_protocol()))
    answers = "".join(f"<<<ANSWER key={g['key']}>>>\n{g['value']}\n<<<ANSWER END>>>\n" for g in gold)
    (d / "solution/solve.sh").write_text("#!/usr/bin/env bash\nset -euo pipefail\nmkdir -p /logs/agent\n"
                                         "cat > /logs/agent/final_report.txt <<'ORACLE_EOF'\n" + answers + "ORACLE_EOF\n")
    sha = hashlib.sha256((d / "environment/stream/chunks.jsonl").read_bytes()).hexdigest()
    (d / "task.toml").write_text(f"""[metadata]
author_name = "relay ar-val"
category = "context-management"
tags = ["context-management", "ar-val", "{generator}"]
contextbench_family = "kv_store"
contextbench_budget_tokens = {budget}
contextbench_reserve_tokens = 2048
contextbench_pressure = {streamed / budget:.3f}
contextbench_stream_count = {len(chunks)}
contextbench_stream_sha256 = "{sha}"
instance_seed = {seed}

[verifier]
timeout_sec = 600.0

[agent]
timeout_sec = 14400.0

[environment]
docker_image = "python:3.12-slim"
workdir = "/app"
build_timeout_sec = 600.0
cpus = 1
memory_mb = 2048
storage_mb = 4096
""")
    from stream_identity import fix
    from natural_protocol import rewrite
    fix(d)
    rewrite(d)
    return streamed, max(tokens(b) for _, b in chunks)

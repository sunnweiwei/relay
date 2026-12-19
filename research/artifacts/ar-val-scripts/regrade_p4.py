"""Grade P4 stream cells by content: a question's answer is the last `<id>=value;` the agent wrote (messages and command
output) in the turn that received the question (the delivery log maps each op to its turn), where <id> is the question
id, or for config drift the `service.env.key` path. It must equal gold exactly. The vendored kv grader also requires the
<<<ANSWER key=...>>> wrapper; models that kept the answers but not the wrapper scored 0 there.
python3 regrade_p4.py RUN_ROOT TASKS_DIR"""
import glob, json, os, re, sys
root, tasks = sys.argv[1], sys.argv[2]


def turn_text(trial, n):
    out = []
    for line in open(f"{trial}/agent/codex-turn-{n:04d}.jsonl", errors="replace") if os.path.exists(f"{trial}/agent/codex-turn-{n:04d}.jsonl") else []:
        try:
            e = json.loads(line)
        except ValueError:
            continue
        it = e.get("item") or {}
        if e.get("type") == "item.completed":
            out.append(it.get("text", "") if it.get("type") == "agent_message" else
                       (it.get("aggregated_output") or "") if it.get("type") == "command_execution" else "")
    return "\n".join(out)


for trial in sorted(glob.glob(f"{root}/*/*/*/jobs/*/*__*")):
    run, arm, task = trial[len(root) + 1:].split("/")[:3]
    gold_p = f"{tasks}/{task}/tests/gold.json"
    if not os.path.exists(gold_p) or not os.path.exists(f"{trial}/agent/interactive_stream.json"):
        continue
    gold = {q["key"]: q["value"] for q in json.load(open(gold_p))["queries"]}
    ops = [json.loads(l) for l in open(f"{tasks}/{task}/environment/stream/chunks.jsonl")]
    turn_of = {x["index"]: x["turn"] for x in json.load(open(f"{trial}/agent/interactive_stream.json"))["log"] if x.get("kind") == "op"}
    right = answered = 0
    for i, op in enumerate(ops):
        if not op["header"].startswith("question "):
            continue
        if i not in turn_of:
            continue
        text = turn_text(trial, turn_of[i])
        for qid in op["header"].split()[1:]:  # (a bundled message may end with several questions)
            want = gold[qid]
            key = want.split("=", 1)[0]
            found = re.findall(rf"(?<![\w.-]){re.escape(key)}=([^;\n`]*);", text)
            if found:
                answered += 1
                right += f"{key}={found[-1].strip()};" == want
    print(json.dumps({"run": run, "arm": arm, "task": task, "content_reward": right / len(gold), "answered": answered,
                      "right": right, "total": len(gold)}))

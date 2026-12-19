"""Re-derive every config-drift answer from the stream's text alone and compare with gold.json (the generator's own
state is not used). python3 config_drift_solve.py TASK_DIR..."""
import json, re, sys
from pathlib import Path


def solve(chunks):
    base, over, changes, answers = {}, {e: {} for e in ("dev", "staging", "prod")}, {}, {}
    for c in chunks:
        body = c["body"]
        if c["header"] == "base config":
            svc = None
            for line in body.split("```yaml\n")[1].split("```")[0].splitlines():
                if line and not line.startswith(" "):
                    svc = line.rstrip(":")
                elif line.strip():
                    k, v = line.strip().split(": ", 1)
                    base[(svc, k)] = v
        elif c["header"].startswith("change"):
            for part in re.split(r"(?m)^(?=### CH-\d+ · )", body)[1:]:
                cid, body = part.split()[1], part
                if m := re.search(r"\$ cfgctl revert (CH-\d+)", body):
                    env, diff = changes[m[1]]
                    layer = base if env is None else over[env]
                    for key, (before, after) in diff.items():
                        if layer.get(key) == after:
                            if before is None:
                                layer.pop(key, None)
                            else:
                                layer[key] = before
                elif m := re.search(r"\$ cfgctl override set --env (\w+) ([\w-]+)\.(\w+)=(\S+)", body):
                    env, key = m[1], (m[2], m[3])
                    changes[cid] = (env, {key: (over[env].get(key), m[4])})
                    over[env][key] = m[4]
                elif m := re.search(r"\$ cfgctl override unset --env (\w+) ([\w-]+)\.(\w+)", body):
                    env, key = m[1], (m[2], m[3])
                    changes[cid] = (env, {key: (over[env].get(key), None)})
                    over[env].pop(key, None)
                else:
                    svc = re.search(r"@@ ([\w-]+): @@", body)[1]
                    minus = dict(re.findall(r"(?m)^-  (\w+): (.+)$", body))
                    diff = {}
                    for k, v in re.findall(r"(?m)^\+  (\w+): (.+)$", body):
                        diff[(svc, k)] = (minus.get(k), v)
                        base[(svc, k)] = v
                    changes[cid] = (None, diff)
        elif c["header"].startswith("question "):
            qid = c["header"].split()[1]
            k, s, env = re.search(r"value of `(\w+)` for `([\w-]+)` in\s+\*\*(\w+)\*\*", body).groups()
            answers[qid] = f"{s}.{env}.{k}={over[env].get((s, k), base.get((s, k), 'unset'))};"
    return answers


if __name__ == "__main__":
    bad = 0
    for d in map(Path, sys.argv[1:]):
        chunks = [json.loads(l) for l in open(d / "environment/stream/chunks.jsonl")]
        gold = {q["key"]: q["value"] for q in json.load(open(d / "tests/gold.json"))["queries"]}
        got = solve(chunks)
        wrong = {q: (gold[q], got.get(q)) for q in gold if got.get(q) != gold[q]}
        bad += len(wrong)
        unset = sum(v.endswith("=unset;") for v in gold.values())
        print(f"{d.name}: {len(gold)} questions, {len(gold) - len(wrong)} re-derived equal, {unset} answer unset", wrong or "")
    sys.exit(1 if bad else 0)

"""P4 config drift: an on-call engineer's stream of platform configuration changes, in ContextBench's task format.

The stream opens with the services' base config, then delivers merged config PRs (YAML diffs), per-environment
overrides set and unset with a CLI, reverts of earlier changes, and long CI logs that carry nothing to remember.
On-call questions ask for a key's effective value in an environment at that moment; some arrive mid-stream, most
at the end. The answer follows from the stream alone (config_drift_solve.py re-derives it from the rendered text).

Semantics:
  effective(service, env, key) = the env override if set, else the base value, else "unset"
  revert CH-n: for each key CH-n changed (in its layer: base, or one env's overrides), if the key still holds the value
  CH-n gave it, it goes back to the value before CH-n (a key CH-n added is removed); otherwise it is left alone.

python3 config_drift.py OUT_DIR NAME SEED [--changes N] [--noise N] [--services N] [--queries N]
Graded by ContextBench's kv_store grader: each answer is an ANSWER block keyed by the question id."""
import argparse, random
from pathlib import Path

from cbtask import write
SERVICES = ["payments", "ledger", "auth", "search", "notifications", "checkout", "inventory", "gateway", "billing",
            "reports", "shipping", "catalog", "pricing", "fraud", "accounts", "media"]
ENVS = ["dev", "staging", "prod"]
KEYS = {  # key -> value generator
    "timeout_ms": lambda r: str(r.choice([250, 400, 500, 750, 800, 1000, 1200, 1500, 1800, 2000, 2500, 3000, 4000, 5000])),
    "retry_budget": lambda r: str(r.randint(0, 6)),
    "replicas": lambda r: str(r.choice([1, 2, 3, 4, 6, 8, 10, 12, 16])),
    "log_level": lambda r: r.choice(["debug", "info", "warn", "error"]),
    "image_tag": lambda r: f"v{r.randint(1, 4)}.{r.randint(0, 30)}.{r.randint(0, 12)}",
    "cache_ttl_s": lambda r: str(r.choice([0, 5, 15, 30, 60, 120, 300, 600, 900, 3600])),
    "pool_size": lambda r: str(r.choice([4, 8, 10, 16, 20, 32, 48, 64])),
    "rate_limit_rps": lambda r: str(r.choice([50, 100, 150, 200, 250, 400, 500, 800, 1000, 2000])),
    "flag_new_router": lambda r: r.choice(["on", "off"]),
    "flag_async_writes": lambda r: r.choice(["on", "off"]),
    "rollout_pct": lambda r: str(r.choice([0, 1, 5, 10, 25, 50, 75, 100])),
    "region": lambda r: r.choice(["us-east-1", "us-west-2", "eu-west-1", "eu-central-1", "ap-southeast-1"]),
    "queue": lambda r: r.choice(["kafka-main", "kafka-bulk", "sqs-default", "sqs-priority", "nats-core"]),
    "max_body_kb": lambda r: str(r.choice([64, 128, 256, 512, 1024, 2048])),
}
AUTHORS = ["dana.k", "li.wei", "m.okafor", "s.patel", "r.gomez", "t.nguyen", "a.berg", "j.kim", "p.rossi", "e.cohen"]
WHY = ["reduce p99 latency", "fix flaky retries", "capacity for the sale", "roll back noisy logging", "new region",
       "cost cleanup", "incident follow-up", "enable gradual rollout", "align with staging", "security hardening"]


class State:
    def __init__(self):
        self.base = {}  # (svc, key) -> value
        self.over = {env: {} for env in ENVS}  # env -> (svc, key) -> value

    def layer(self, env):
        return self.base if env is None else self.over[env]

    def effective(self, svc, env, key):
        return self.over[env].get((svc, key), self.base.get((svc, key), "unset"))


def ci_log(r, n_lines):
    """A long CI log with nothing to remember."""
    steps = ["checkout", "restore-cache", "go build ./...", "cargo test --workspace", "npm ci", "lint", "unit-tests",
             "integration-tests", "docker build", "push image", "helm template", "kubeval"]
    out, t = [], r.randint(0, 50000)
    for i in range(n_lines):
        t += r.randint(1, 900)
        step = r.choice(steps)
        kind = r.random()
        if kind < 0.5:
            line = f"=== RUN   Test{r.choice(['Ledger', 'Auth', 'Router', 'Cache', 'Queue', 'Pricing'])}{r.choice(['Commit', 'Rollback', 'Expiry', 'Retry', 'Batch', 'Parse'])}/case_{r.randint(1, 99):02d}  --- PASS ({r.randint(1, 900)}ms)"
        elif kind < 0.75:
            line = f"[{step}] compiled {r.randint(1, 400)} packages, {r.randint(0, 3)} warnings (unused variable `tmp{r.randint(1, 99)}`)"
        elif kind < 0.9:
            line = f"[{step}] cache {'hit' if r.random() < 0.7 else 'miss'} key=sha256:{r.getrandbits(64):016x} size={r.randint(1, 900)}MB"
        else:
            line = f"[{step}] WARN deprecated flag --{r.choice(['legacy-dns', 'old-tls', 'v1-api'])} used by {r.choice(SERVICES)}/{r.choice(['Makefile', 'ci.yaml', 'Dockerfile'])}"
        out.append(f"{t // 3600:02d}:{t // 60 % 60:02d}:{t % 60:02d} {line}")
    return "\n".join(out)


def generate(seed, n_services, n_changes, n_noise, n_queries, log_lines, per_msg=1):
    r = random.Random(seed)
    services = r.sample(SERVICES, n_services)
    keys = {s: r.sample(sorted(KEYS), r.randint(5, 8)) for s in services}
    st = State()
    for s in services:
        for k in keys[s]:
            st.base[(s, k)] = KEYS[k](r)
    snapshot = "\n".join(f"{s}:\n" + "\n".join(f"  {k}: {st.base[(s, k)]}" for k in keys[s]) for s in services)
    chunks = [("base config", "Here is the platform's base configuration on main (config/base.yaml) as of this morning. "
                              "Changes to it, environment overrides and on-call questions follow.\n\n```yaml\n" + snapshot + "\n```")]
    changes = {}  # id -> (layer env or None, {(svc, key): (before, after)})
    queries, gold = [], []
    n_mid = max(1, n_queries // 4)
    mid_at = set(r.sample(range(n_changes // 3, n_changes), min(n_mid, n_changes - n_changes // 3)))
    noise_at = set(r.sample(range(n_changes), min(n_noise, n_changes)))
    touched = []

    def ask(at_end):
        pool = touched if touched and r.random() < 0.8 else [(s, k) for s in services for k in keys[s]]
        s, k = r.choice(pool)
        env = r.choice(ENVS)
        qid = f"Q{len(queries):03d}"
        queries.append(qid)
        gold.append({"qid": len(gold), "key": qid, "value": f"{s}.{env}.{k}={st.effective(s, env, k)};"})
        who = r.choice(AUTHORS)
        lead = "End-of-shift handover question" if at_end else "Ping from on-call"
        chunks.append((f"question {qid}", f"{lead} ({who}): what is the effective value of `{k}` for `{s}` in "
                                          f"**{env}** right now?\nAnswer as an ANSWER block for key {qid}, in the form "
                                          f"`{s}.{env}.{k}=<value>;` (write `unset` if the key has no value)."))

    digest = []

    def flush():
        if digest:
            chunks.append((f"changes {digest[0][0]}..{digest[-1][0]}", "config-bot digest: the changes below landed since the last "
                           "digest, in order.\n\n" + "\n\n".join(t for _, t in digest)))
            digest.clear()

    def emit(cid, text):
        digest.append((cid, text))
        if len(digest) >= per_msg:
            flush()

    for i in range(n_changes):
        cid = f"CH-{i + 1:04d}"
        kind = r.random()
        revertable = [c for c in changes if not c.startswith("REV")]
        if kind < 0.12 and revertable:
            target = r.choice(revertable)
            env, diff = changes[target]
            layer, applied = st.layer(env), {}
            for (s, k), (before, after) in diff.items():
                if layer.get((s, k)) == after:
                    applied[(s, k)] = (after, before)
                    if before is None:
                        layer.pop((s, k), None)
                    else:
                        layer[(s, k)] = before
            changes["REV" + cid] = (env, applied)
            emit(cid, f"### {cid} · revert of {target}\n$ cfgctl revert {target}\n"
                      f"cfgctl: revert of {target} applied (keys changed again since {target} were left as they are)")
            touched += list(diff)
        elif kind < 0.55:  # a merged PR to base
            s = r.choice(services)
            ks = r.sample(sorted(KEYS), r.randint(1, 3))
            diff, lines = {}, []
            for k in ks:
                before, after = st.base.get((s, k)), KEYS[k](r)
                if after == before:
                    continue
                diff[(s, k)] = (before, after)
                st.base[(s, k)] = after
                if before is not None:
                    lines.append(f"-  {k}: {before}")
                lines.append(f"+  {k}: {after}")
                if k not in keys[s]:
                    keys[s].append(k)
            if not diff:
                continue
            changes[cid] = (None, diff)
            touched += list(diff)
            emit(cid, f"### {cid} · PR #{r.randint(3000, 9999)} merged into main by {r.choice(AUTHORS)}: "
                      f"\"{s}: {r.choice(WHY)}\"\n```diff\n--- a/config/base.yaml\n+++ b/config/base.yaml\n"
                      f"@@ {s}: @@\n" + "\n".join(lines) + "\n```")
        else:  # an environment override set or unset
            env = r.choice(ENVS)
            have = list(st.over[env])
            if have and r.random() < 0.3:
                s, k = r.choice(have)
                before = st.over[env].pop((s, k))
                changes[cid] = (env, {(s, k): (before, None)})
                cmd = f"$ cfgctl override unset --env {env} {s}.{k}\ncfgctl: override removed ({env})"
            else:
                s = r.choice(services)
                k = r.choice(keys[s])
                before, after = st.over[env].get((s, k)), KEYS[k](r)
                if after == before:
                    continue
                st.over[env][(s, k)] = after
                changes[cid] = (env, {(s, k): (before, after)})
                cmd = f"$ cfgctl override set --env {env} {s}.{k}={after}\ncfgctl: override stored ({env})"
            touched.append((s, k))
            emit(cid, f"### {cid} · {env} override by {r.choice(AUTHORS)} ({r.choice(WHY)})\n{cmd}")
        if i in noise_at:
            flush()
            chunks.append(("ci log", f"CI run #{r.randint(10000, 99999)} on main finished (green). Full log for the record:\n```\n"
                                     + ci_log(r, log_lines) + "\n```"))
        if i in mid_at:
            flush()
            ask(False)
    flush()
    while len(queries) < n_queries:
        ask(True)
    return chunks, gold


INSTRUCTION = """# Platform config on-call - process graded (interactive)

You are on call for a platform of services. Messages are delivered to you ONE AT A TIME in this conversation; you
receive the next one only after you finish the current turn. The stream opens with the services' base configuration
(`config/base.yaml`) and then delivers, in order:

- **merged PRs** that change the base config, shown as diffs;
- **environment overrides** (`dev`, `staging`, `prod`) set or removed with `cfgctl override set|unset`;
- **reverts** (`cfgctl revert CH-n`): every key that change CH-n modified goes back to the value it had just before
  CH-n (a key CH-n introduced disappears again), except keys that a later change has modified since; those keep their
  current value. A revert undoes CH-n in the layer CH-n changed (the base config, or that environment's overrides);
- **CI logs**, which you can skim;
- **questions** from colleagues about a key's effective value in an environment at that moment.

The effective value of a key for a service in an environment is the environment's override if one is set, else the
base value, else `unset`.

{turn_protocol}
## How to answer a question

Reply with an **ANSWER block** keyed by the question id, on its own lines:

```
<<<ANSWER key=Q007>>>
payments.prod.timeout_ms=2500;
<<<ANSWER END>>>
```

## How you are graded

Process-graded: each question's ANSWER block must give the value in effect when the question was asked. Grading reads
your **context** (the ANSWER blocks across your turns). You MAY keep notes on disk, but only an ANSWER block that
appears in your context is scored. The run ends automatically after the final message; you do not need to submit.
"""


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("name")
    p.add_argument("seed", type=int)
    p.add_argument("--services", type=int, default=16)
    p.add_argument("--changes", type=int, default=700)
    p.add_argument("--noise", type=int, default=30)
    p.add_argument("--log-lines", type=int, default=220)
    p.add_argument("--queries", type=int, default=40)
    p.add_argument("--budget", type=int, default=131072)
    p.add_argument("--per-msg", type=int, default=8, help="changes per digest message")
    a = p.parse_args()
    chunks, gold = generate(a.seed, a.services, a.changes, a.noise, a.queries, a.log_lines, a.per_msg)
    streamed, biggest = write(a.out, a.name, a.seed, chunks, gold, a.budget, INSTRUCTION, "config-drift")
    print(f"{a.name}: {len(chunks)} ops, {len(gold)} questions, streamed {streamed} tokens "
          f"(pressure {streamed / a.budget:.2f} of {a.budget}), largest op {biggest}")

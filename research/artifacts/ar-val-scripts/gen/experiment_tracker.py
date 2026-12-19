"""P4 experiment tracker: an ML engineer's stream of experiment-tracker notifications (runs launched with their config,
finished with metrics, crashed, re-tagged, metric corrections after an eval bug, runs deleted) with long training logs
in between, in ContextBench's task format. Questions ask for a run's current metric, the best finished run under some
config filter, how many runs crashed in a slice, or which run holds a tag. experiment_tracker_solve.py re-derives every
answer from the rendered text.

Semantics: a run counts as finished once its finish line arrives; a correction replaces the named runs' val_acc; a
deleted run no longer exists; a tag is held by one run at a time (moving it takes it from the previous holder).

python3 experiment_tracker.py OUT_DIR NAME SEED [--events N] [--noise N] [--queries N]"""
import argparse, random
from pathlib import Path

from cbtask import write

MODELS = ["125m", "350m", "760m", "1.3b", "2.7b"]
LRS = ["1e-4", "2e-4", "3e-4", "6e-4", "1e-3"]
BATCHES = [64, 128, 256, 512]
DATA = ["web-v3", "web-v4", "code-v2", "mix-v5"]
OPT = ["adamw", "lion", "sgd"]
TAGS = ["baseline", "promoted", "paper-fig2", "candidate"]
PEOPLE = ["dana.k", "li.wei", "m.okafor", "s.patel", "r.gomez", "t.nguyen", "a.berg", "j.kim"]


def train_log(r, n):
    out, loss = [], r.uniform(3.5, 5.0)
    for i in range(n):
        loss = max(1.2, loss - r.uniform(0.0, 0.02) + r.uniform(-0.01, 0.01))
        out.append(f"step {i * 50:>6} | loss {loss:.4f} | lr {r.uniform(1e-5, 1e-3):.2e} | grad_norm {r.uniform(0.2, 3):.2f} | "
                   f"tok/s {r.randint(30000, 90000)} | mem {r.randint(20, 79)}GB")
    return "\n".join(out)


def generate(seed, n_events, n_noise, n_queries, log_lines, per_msg):
    r = random.Random(seed)
    runs = {}  # id -> dict(cfg, state, val_loss, val_acc, crash)
    tags = {}
    nid = [0]
    chunks = [("intro", "You help a pre-training team keep track of its experiments. From now on you get the experiment "
                        "tracker's notifications, in order, plus questions from the team.")]
    queries, gold, digest = [], [], []
    noise_at = set(r.sample(range(n_events), n_noise))
    mid_at = set(r.sample(range(n_events // 4, n_events), max(1, n_queries // 4)))

    def event():
        k = r.random()
        running = [x for x in runs if runs[x]["state"] == "running"]
        done = [x for x in runs if runs[x]["state"] == "finished"]
        by = r.choice(PEOPLE)
        if k < 0.30 or len(running) < 4:
            nid[0] += 1
            rid = f"r-{nid[0]:04d}"  # (ids are never reused, deleted runs included)
            cfg = dict(model=r.choice(MODELS), lr=r.choice(LRS), batch=r.choice(BATCHES), data=r.choice(DATA),
                       opt=r.choice(OPT), seed=r.randint(0, 9))
            runs[rid] = dict(cfg=cfg, state="running", val_loss=None, val_acc=None, crash=None)
            return (f"{rid} launched by {by}: model={cfg['model']} lr={cfg['lr']} batch={cfg['batch']} data={cfg['data']} "
                    f"opt={cfg['opt']} seed={cfg['seed']}")
        if k < 0.62 and running:
            rid = r.choice(running)
            x = runs[rid]
            base = {"125m": 3.1, "350m": 2.8, "760m": 2.6, "1.3b": 2.45, "2.7b": 2.3}[x["cfg"]["model"]]
            x["val_loss"] = f"{base + r.uniform(-0.15, 0.25):.3f}"
            x["val_acc"] = f"{r.uniform(0.30, 0.62):.3f}"
            x["state"] = "finished"
            return f"{rid} finished: val_loss={x['val_loss']} val_acc={x['val_acc']} ({r.randint(2, 40)}h on {r.choice([8, 16, 32, 64])} GPUs)"
        if k < 0.72 and running:
            rid = r.choice(running)
            x = runs[rid]
            x["state"] = "crashed"
            x["crash"] = "OOM" if x["cfg"]["batch"] >= 256 and r.random() < 0.7 else r.choice(["NaN loss", "node failure", "OOM"])
            return f"{rid} crashed: {x['crash']}"
        if k < 0.80 and done:
            tag = r.choice(TAGS)
            rid = r.choice(done)
            prev = tags.get(tag)
            tags[tag] = rid
            return f"tag `{tag}` moved {f'from {prev} ' if prev else ''}to {rid} (by {by})"
        if k < 0.86 and len(done) > 6:
            data = r.choice(DATA)
            same = [x for x in done if runs[x]["cfg"]["data"] == data]
            hit = sorted(r.sample(same, min(3, len(same))))
            if not hit:
                return None
            fixes = []
            for x in hit:
                runs[x]["val_acc"] = f"{max(0.0, float(runs[x]['val_acc']) - r.uniform(0.01, 0.06)):.3f}"
                fixes.append(f"{x} val_acc={runs[x]['val_acc']}")
            return (f"eval fix by {by}: the {data} eval set had leaked examples; val_acc recomputed for: " + ", ".join(fixes)
                    + " (val_loss unchanged)")
        if k < 0.90 and done:
            rid = r.choice([x for x in done if x not in tags.values()] or [None])
            if not rid:
                return None
            del runs[rid]
            return f"{rid} deleted by {by} (wrong tokenizer, results invalid)"
        return None

    def flush():
        if digest:
            chunks.append(("tracker", "Experiment tracker notifications, in order:\n\n" + "\n".join(digest)))
            digest.clear()

    def ask(at_end):
        qid = f"Q{len(queries):03d}"
        k = r.random()
        done = [x for x in runs if runs[x]["state"] == "finished"]
        if k < 0.30 and done:
            rid = r.choice(done)
            v = f"{rid}.val_acc={runs[rid]['val_acc']};"
            text = f"what is the val_acc of {rid} as the tracker has it now? Answer `{rid}.val_acc=<value>;`."
        elif k < 0.62 and done:
            for _ in range(50):
                f1, f2 = r.sample(["model", "data", "lr", "batch", "opt"], 2)
                v1, v2 = r.choice(sorted({runs[x]["cfg"][f1] for x in done}, key=str)), None
                pool = [x for x in done if runs[x]["cfg"][f1] == v1]
                v2 = r.choice(sorted({runs[x]["cfg"][f2] for x in pool}, key=str))
                pool = [x for x in pool if runs[x]["cfg"][f2] == v2]
                if len(pool) >= 2:
                    break
            metric = r.choice(["val_loss", "val_acc"])
            sign = 1 if metric == "val_loss" else -1
            best = min(pool, key=lambda x: (sign * float(runs[x][metric]), x))  # (ties: the smaller run id)
            v = f"best.{f1}:{v1}.{f2}:{v2}.{metric}={best};"
            text = (f"among the finished runs (not deleted) with {f1}={v1} and {f2}={v2}, which has the "
                    f"{'lowest val_loss' if metric == 'val_loss' else 'highest val_acc'}? Ties go to the smaller run id. "
                    f"Answer `best.{f1}:{v1}.{f2}:{v2}.{metric}=<run id>;`.")
        elif k < 0.80:
            f1 = r.choice(["model", "batch", "data"])
            v1 = r.choice({"model": MODELS, "batch": BATCHES, "data": DATA}[f1])
            n = sum(1 for x in runs.values() if x["state"] == "crashed" and x["crash"] == "OOM" and x["cfg"][f1] == v1)
            v = f"oom.{f1}:{v1}={n};"
            text = (f"how many runs with {f1}={v1} have crashed with OOM so far (deleted runs excluded)? Answer "
                    f"`oom.{f1}:{v1}=<n>;`.")
        else:
            tag = r.choice(TAGS)
            v = f"tag.{tag}={tags.get(tag, 'none')};"
            text = f"which run holds the tag `{tag}` right now? Answer `tag.{tag}=<run id>;` or `tag.{tag}=none;`."
        queries.append(qid)
        gold.append({"qid": len(gold), "key": qid, "value": v})
        lead = "Weekly sync" if at_end else "Question from the team"
        chunks.append((f"question {qid}", f"{lead} ({r.choice(PEOPLE)}): {text}\nAnswer as an ANSWER block for key {qid}."))

    for i in range(n_events):
        e = None
        for _try in range(10):
            e = event()
            if e:
                break
        if e:
            digest.append(e)
        if len(digest) >= per_msg:
            flush()
        if i in noise_at:
            flush()
            rid = r.choice(list(runs))
            chunks.append(("log", f"Training log tail of {rid}, pasted by {r.choice(PEOPLE)}:\n```\n{train_log(r, log_lines)}\n```"))
        if i in mid_at:
            flush()
            ask(False)
    flush()
    while len(queries) < n_queries:
        ask(True)
    return chunks, gold


INSTRUCTION = """# Experiment tracking for a pre-training team - process graded (interactive)

You keep track of a pre-training team's experiments. Messages are delivered to you ONE AT A TIME in this conversation;
you receive the next one only after you finish the current turn. They are, in order:

- **tracker notifications**: runs launched (with their config), finished (with val_loss and val_acc), crashed (with
  the reason), tags moved between runs (a tag is held by one run at a time), **eval fixes** that replace the val_acc of
  the runs they name, and runs deleted (a deleted run no longer counts anywhere);
- **training logs**, which you can skim;
- **questions** from the team about the tracker at that moment.

{turn_protocol}
## How to answer a question

Reply with an **ANSWER block** keyed by the question id, on its own lines:

```
<<<ANSWER key=Q007>>>
r-0042.val_acc=0.512;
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
    p.add_argument("--events", type=int, default=1300)
    p.add_argument("--noise", type=int, default=30)
    p.add_argument("--log-lines", type=int, default=160)
    p.add_argument("--queries", type=int, default=44)
    p.add_argument("--budget", type=int, default=131072)
    p.add_argument("--per-msg", type=int, default=10)
    a = p.parse_args()
    chunks, gold = generate(a.seed, a.events, a.noise, a.queries, a.log_lines, a.per_msg)
    streamed, biggest = write(a.out, a.name, a.seed, chunks, gold, a.budget, INSTRUCTION, "experiment-tracker")
    print(f"{a.name}: {len(chunks)} ops, {len(gold)} questions, streamed {streamed} tokens "
          f"(pressure {streamed / a.budget:.2f} of {a.budget}), largest op {biggest}")

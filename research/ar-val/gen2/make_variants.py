"""Two variants of a maintainer session (build_chain.py), same repository, tickets and grading:
- NAME-ci: after each ticket the next message opens with CI's result on it (its hidden tests: passed / failing, short
  errors), as a team's CI or reviewer would report, so later work can use what earlier feedback showed;
- NAME-long: one instruction with every ticket at once (the stream is a single message), one long stretch of work
  whose context fills with the agent's own exploration, tests and debugging.
Both get the long-task limit (2 h). python3 make_variants.py TASK_DIR [--seconds 7200]"""
import argparse, json, re, shutil
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("task", type=Path)
p.add_argument("--seconds", type=int, default=7200)
p.add_argument("--passes", type=int, default=8, help="NAME-long: 'keep going' messages after the backlog")
a = p.parse_args()
src = a.task
chunks = [json.loads(l) for l in open(src / "environment/stream/chunks.jsonl") if l.strip()]
instruction = (src / "instruction.md").read_text()
toml = (src / "task.toml").read_text()
toml = re.sub(r"timeout_sec = [\d.]+", f"timeout_sec = {a.seconds:.1f}", toml)

ci = src.parent / f"{src.name}-ci"
shutil.copytree(src, ci)
(ci / "task.toml").write_text(toml.replace("[metadata]\n", '[metadata]\nfeedback = "tickets"\n', 1)
                              .replace('"maintainer-session"', '"maintainer-session", "ci-feedback"'))
(ci / "instruction.md").write_text(instruction.replace(
    "Your work is graded at the end", "After you finish an item, the next message starts with the project's CI result on "
    "it (its tests: how many passed, which failed, short errors); you may go back and fix earlier items at any time.\n\n"
    "Your work is graded at the end"))

long = src.parent / f"{src.name}-long"
shutil.copytree(src, long)
items = "\n\n".join(f"### {c['header'].split()[1]}\n\n" + c["body"].replace("**Next item from the tracker** ", "", 1)
                    for c in chunks)
CONTINUE = ["Keep going with the backlog. Go through every item again: is each one fully resolved, with the existing "
            "behaviour intact? Run the tests that matter, fix what is not done, and end your turn when you have checked "
            "the whole list.",
            "Continue: review the backlog once more against the code as it is now (later changes can break earlier "
            "items), finish anything incomplete, and re-run the relevant tests.",
            "One more pass over the backlog, please: check each item and the existing tests, and fix what you find."]
with open(long / "environment/stream/chunks.jsonl", "w") as f:  # (the backlog, then a reviewer's "keep going" each
    f.write(json.dumps({"index": 0, "header": "tickets " + " ".join(c["header"].split()[1] for c in chunks),  # time the
                        "body": f"Here is the backlog for this session, in the order the team wants it done:\n\n{items}"}) + "\n")
    for k in range(1, a.passes + 1):  # turn ends: a long stretch of work, as long-horizon harnesses keep an agent going)
        f.write(json.dumps({"index": k, "header": f"continue {k}", "body": CONTINUE[(k - 1) % len(CONTINUE)]}) + "\n")
(long / "instruction.md").write_text(re.sub(
    r"Items from the issue tracker arrive ONE AT A TIME.*?the next item arrives after that\.",
    "The backlog of issues to resolve follows below, all at once. Work through every item: change the "
    "code in `/app` so each issue is resolved, as a careful maintainer would (add or update tests if you like), and "
    "make sure the existing behaviour keeps working. Take the time you need; end your turn only when you are done with "
    "the whole backlog; a reviewer may then ask you to keep going.", instruction, flags=re.S))
(long / "task.toml").write_text(toml.replace('"maintainer-session"', '"maintainer-session", "single-instruction"'))
print(ci, long)

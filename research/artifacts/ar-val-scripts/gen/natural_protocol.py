"""The turn protocol of ar-val stream tasks (natural turns: the next message arrives when the agent ends its turn;
run with CB_NATURAL_TURNS=1), and an in-place rewrite of older instructions' protocol sections.
python3 natural_protocol.py TASK_DIR..."""
import re, sys
from pathlib import Path


def protocol(noun="message"):
    return f"""## Turn protocol (IMPORTANT)

Messages arrive ONE AT A TIME: you receive the next {noun} only when you end your turn. Do everything the current {noun}
needs first; then end your turn with a short reply. Do not wait for the next {noun} inside your turn: it cannot arrive
until your turn has ended.
"""


NOUN = {"repo-session": "ticket", "signal-lab": "round", "__": "request"}


def rewrite(d: Path):
    p = d / "instruction.md"
    s = p.read_text()
    noun = next((v for k, v in NOUN.items() if k in d.name), "message")
    pat = re.compile(r"## (?:Turn protocol \(IMPORTANT\)|How this session works \(IMPORTANT\))\n.*?(?=\n## |\Z)", re.S)
    if not pat.search(s):
        raise SystemExit(f"{d}: no protocol section")
    lead = ""
    if "How this session works" in s:  # (P1: keep its framing)
        lead = (f"The work is split into requests from your team, delivered as messages in this conversation. Work on each "
                f"request in `/workspace`, building on what you did before. After the last request, your workspace is "
                f"graded with the hidden behavioral tests.\n\n")
    s = pat.sub(lambda m: lead + protocol(noun), s, count=1)
    s = s.replace("echo READY_FOR_NEXT_OP", "").replace("(Do NOT emit the marker", "(")
    assert "READY_FOR_NEXT_OP" not in s, d
    p.write_text(s)


if __name__ == "__main__":
    for d in map(Path, sys.argv[1:]):
        rewrite(d)
        print(d.name, "ok")

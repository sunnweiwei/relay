"""Scripted trajectories and message helpers for the offline test (offline_test.py).

The model is a script: one bash command per turn, either ordinary work (long output) or the strategy's own signal
(clm: an edit of Relay's context file; autocompact / acm / folding: a lone `echo` of the signal).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

OWN_REPLY = ("Summary of the work so far: searched for the question's entities, read two documents, found that "
             "the answer is Djedefre. Next: verify and submit.")

# clm: rewrite turn 2's result in Relay's context file to a short note ({mirror} = the file Relay names)
PY_EDIT = '''python3 - <<'PY'
import re; p="{mirror}"; s=open(p).read()
s=re.sub(r"(\\[\\[CTX_TURN [^\\]]* index=2 [^\\]]*\\]\\]).*?(?=\\n\\[\\[CTX_TURN|\\Z)",
         r"\\1\\n[search done: successor = Djedefre]", s, flags=re.S)
open(p,"w").write(s)
PY'''


def work(n: int, start: int = 0) -> list[tuple[str, None]]:
    return [(f'web_search "Khufu successor {k}"', None) for k in range(start, start + n)]


SCRIPTS: dict[str, list[tuple[str, str | None]]] = {
    "clm": work(5) + [(PY_EDIT, "edit")] + work(4, 5),
    "autocompact": work(4) + [('echo "[compact]"', "compact")] + work(4, 4),
    "acm": work(4) + [('echo "[manage_context]"', "manage_context")] + work(2, 4)
           + [('echo "[query_memory] 1 :: who was the son of Khufu"', "query_memory")] + work(2, 6),
    "folding": work(3) + [('echo "[branch] 2 :: look up Djedefre"', "branch")] + work(2, 3)
               + [('echo "[return] Djedefre succeeded Khufu"', "return")] + work(3, 5),
    "selfcompact": work(25),
    **{name: work(10) for name in ("compaction", "prolong", "ace", "mem1", "rlm", "rlm_persistent")},
}
EXTERNAL = {"jev": "needs the Typesafe service (jev_url / API key)", "headroom": "needs the Headroom service"}


def settings_for(name: str, tmp: Path) -> dict[str, Any]:
    """Relay settings for one scripted run: a small window so compactions and clm's limit happen within ~10 turns."""
    return {"strategy": name, "context_window": 32768, "compact_threshold": 9000, "clm_budget": 12000,
            "clm_dir": str(tmp / "ctx"), "clm_overflow": "demand", "acm_dir": str(tmp / "acm"),
            "prolong_log": str(tmp / "prolong" / "log.jsonl"), "ace_playbook": str(tmp / "playbook.md")}


def tool_call(cid: str, command: str) -> dict:
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": cid, "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": command})}}]}


def tool_result(cid: str, output: str, rc: int = 0) -> dict:
    return {"role": "tool", "tool_call_id": cid, "content": json.dumps({"returncode": rc, "output": output})}

"""miles_hooks_fold's scope judge against a fake judge server: FoldAgent's prompt is sent with the branch's task and
returned message, the verdict is parsed as FoldAgent parses it, one judgement per branch per session, a branch with
no returned message is not judged.

  python rl/tests/test_fold_scope.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

RL = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RL / "adapter"), str(RL / "middle"), str(RL.parent)]
SEEN: list[str] = []


class Judge(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["messages"][0]["content"]
        SEEN.append(prompt)
        answer = "<good> stayed on task" if "look up Djedefre" in prompt else "<fine> a small detour" \
            if "check the dates" in prompt else "<error> did other things"
        out = json.dumps({"choices": [{"message": {"content": answer}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):  # noqa: D401
        pass


def main() -> int:
    server = HTTPServer(("127.0.0.1", 0), Judge)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    os.environ["JUDGE_URL"] = f"http://127.0.0.1:{server.server_port}/v1"
    import miles_hooks_fold as fold

    fails = []
    for text, want in (("<good> x", 1), ("<fine> x", 0), ("<error> x", -1), ("no tag", -1), ("<good> <error>", 1)):
        if fold.verdict(text) != want:
            fails.append(f"verdict({text!r}) = {fold.verdict(text)}, want {want}")

    class S:
        def __init__(self, sid):
            self.metadata = {"session_id": sid, "mid_fold": {"judge": [
                {"task": "2 :: look up Djedefre", "message": "Djedefre succeeded Khufu"},
                {"task": "3 :: check the dates", "message": "2566 BC"},
                {"task": "4 :: read the list", "message": "and also searched other kings"},
                {"task": "5 :: never returned", "message": None}]}}

    async def go():
        a, b = S("s1"), S("s1")              # two pieces of one session: one judgement per branch
        out = await asyncio.gather(fold._scopes(a), fold._scopes(b))
        return out

    first, second = asyncio.run(go())
    if [v for v, _ in first] != [1, 0, -1, None]:
        fails.append(f"verdicts {[v for v, _ in first]}, want [1, 0, -1, None]")
    if first != second:
        fails.append("the second piece of the session got other verdicts")
    if len(SEEN) != 3:
        fails.append(f"{len(SEEN)} judge calls, want 3 (one per returned branch, once per session)")
    if not all(p.startswith("You are an evaluator.") and "# Assigned Task:\n\n2 :: look up Djedefre" in SEEN[0]
               for p in SEEN):
        fails.append("the prompt is not FoldAgent's with the task filled in")
    if "# Agent Completion Task:\n\nDjedefre succeeded Khufu" not in SEEN[0]:
        fails.append("the returned message is not in the prompt")
    server.shutdown()
    for f in fails:
        print("  FAIL", f)
    print("FOLD SCOPE PASS" if not fails else f"{len(fails)} FAILURE(S)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

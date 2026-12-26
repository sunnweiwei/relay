"""Live test of keeper_server.py as the job runs it (uvicorn in a child process) against a dummy upstream that answers
in JSON or as an SSE stream, the way MILES' session server does:
  chat:      call 0 (JSON tool call) -> Relay's own probe on top of it (SSE text) -> call 1 must get call 0's notice back
             and NOT the probe's prompt -> call 2 after a streamed tool call (deltas) must carry both notices
  anthropic: the notice as an extra content block of the last user message, put back as sent
    python rl/tests/test_keeper_server.py
"""
import http.server
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
seen, answers = [], []


class Upstream(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers.get("content-length", 0))
        seen.append((self.path, json.loads(self.rfile.read(n))))
        kind, body = answers.pop(0)
        if kind == "json":
            data, ctype = json.dumps(body).encode(), "application/json"
        else:
            data = "".join(f"data: {json.dumps(e)}\n\n" for e in body).encode() + b"data: [DONE]\n\n"
            ctype = "text/event-stream"
        self.send_response(200)
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.status, r.read()


def call(cid, cmd, index=True):
    c = {"id": cid, "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": cmd})}}
    return {**c, "index": 0} if index else c


def main():
    up_port, k_port = free_port(), free_port()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", up_port), Upstream)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    trace = tempfile.mktemp(suffix=".jsonl")
    env = {**os.environ, "KEEPER_PORT": str(k_port), "KEEPER_UPSTREAM": f"http://127.0.0.1:{up_port}", "KEEPER_TRACE": trace}
    proc = subprocess.Popen([sys.executable, os.path.join(HERE, "..", "middle", "keeper_server.py")], env=env)
    try:
        base = f"http://127.0.0.1:{k_port}"
        for _ in range(60):
            try:
                urllib.request.urlopen(base + "/keeper/v1/status", timeout=2)
                break
            except Exception:
                time.sleep(0.5)
        else:
            raise SystemExit("KEEPER SERVER FAIL: did not come up")
        chat = base + "/sessions/s1/v1/chat/completions"
        S, Q = {"role": "system", "content": "S"}, {"role": "user", "content": "Q"}
        n = lambda i: {"role": "user", "content": f"[context: ~{i}/26624 tokens]"}
        t = lambda i: {"role": "tool", "tool_call_id": f"c{i}", "content": f"o{i}"}
        a0 = {"role": "assistant", "content": "", "tool_calls": [call("c0", "ls", index=False)]}   # as the harness echoes it
        a1 = {"role": "assistant", "content": "", "tool_calls": [call("c1", "cat x", index=False)]}
        P = {"role": "user", "content": "Should the context be compacted now? Answer yes or no."}
        # call 0: JSON tool call (content null, index 0: what the server sends)
        answers.append(("json", {"id": "r0", "choices": [{"index": 0, "message": {
            "role": "assistant", "content": None, "tool_calls": [call("c0", "ls")]}, "finish_reason": "tool_calls"}]}))
        post(chat, {"model": "m", "messages": [S, Q, n(0)]})
        # Relay's own probe on top of call 0: answered as a stream of text
        answers.append(("sse", [{"id": "r1", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "n"}}]},
                                {"id": "r1", "choices": [{"index": 0, "delta": {"content": "o"}, "finish_reason": "stop"}]}]))
        post(chat, {"model": "m", "messages": [S, Q, a0, t(0), P], "tool_choice": "none"})
        # call 1: answered with a streamed tool call
        answers.append(("sse", [
            {"id": "r2", "choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": [
                {"index": 0, "id": "c1", "type": "function", "function": {"name": "bash", "arguments": ""}}]}}]},
            {"id": "r2", "choices": [{"index": 0, "delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": json.dumps({"command": "cat x"})[:9]}}]}}]},
            {"id": "r2", "choices": [{"index": 0, "delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": json.dumps({"command": "cat x"})[9:]}}]}, "finish_reason": "tool_calls"}]}]))
        post(chat, {"model": "m", "messages": [S, Q, a0, t(0), n(1)]})
        answers.append(("json", {"id": "r3", "choices": [{"index": 0, "message": {"role": "assistant", "content": "done"}}]}))
        post(chat, {"model": "m", "messages": [S, Q, a0, t(0), a1, t(1), n(2)]})
        got = [b["messages"] for p, b in seen if p.endswith("chat/completions")]
        assert got[0] == [S, Q, n(0)], got[0]
        assert got[1] == [S, Q, n(0), a0, t(0), P], got[1]                       # the probe hangs under call 0
        assert got[2] == [S, Q, n(0), a0, t(0), n(1)], got[2]                    # call 0's notice back, no probe prompt
        assert got[3] == [S, Q, n(0), a0, t(0), n(1), a1, t(1), n(2)], got[3]    # the streamed reply was understood
        # anthropic: the notice is a content block of the last user message
        msgs = base + "/sessions/s2/v1/messages"
        u0 = {"role": "user", "content": [{"type": "text", "text": "Q"}, {"type": "text", "text": "[notice 0]"}]}
        b0 = {"role": "assistant", "content": [{"type": "tool_use", "id": "t0", "name": "bash", "input": {"command": "ls"}}]}
        answers.append(("sse", [{"type": "message_start"},
                                {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "t0", "name": "bash", "input": {}}},
                                {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": "{\"command\""}},
                                {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": ": \"ls\"}"}},
                                {"type": "content_block_stop", "index": 0}, {"type": "message_stop"}]))
        post(msgs, {"model": "m", "system": "S", "messages": [u0]})
        u1 = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t0", "content": "o0"},
                                          {"type": "text", "text": "[notice 1]"}]}
        answers.append(("json", {"id": "m1", "content": [{"type": "text", "text": "ok"}]}))
        post(msgs, {"model": "m", "system": "S", "messages": [{"role": "user", "content": "Q"}, b0, u1]})
        got = [b["messages"] for p, b in seen if p.endswith("/messages")]
        assert got[1] == [u0, b0, u1], got[1]
        status = json.loads(urllib.request.urlopen(base + "/keeper/v1/status", timeout=5).read())
        assert status["errors"] == 0 and status["no_reply"] == 0 and status["reinserted"] == 4, status
        rows = [json.loads(l) for l in open(trace)]
        assert [r["kind"] for r in rows] == ["new", "reinserted", "reinserted", "reinserted", "new", "reinserted"], rows
        print("KEEPER SERVER PASS", status)
    finally:
        proc.terminate()
        proc.wait(timeout=20)
        srv.shutdown()


if __name__ == "__main__":
    main()

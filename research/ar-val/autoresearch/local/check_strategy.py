#!/usr/bin/env python3
"""Load a strategy file as Relay does (strategy=custom) and run plan() on synthetic requests past the window, with a
stub summarizer (no model): catches import, interface and runtime errors in seconds.
  check-strategy [FILE]        (default /workspace/strategy.py; --quick: 20 requests)"""
import json, os, sys, tempfile
sys.path.insert(0, "/opt/relay-src")
from relay.core.ir import Context, Item, Kind, Request
from relay.transport.proxy import _custom_strategy

args = [x for x in sys.argv[1:] if not x.startswith("--")]
path = args[0] if args else "/workspace/strategy.py"
steps = 20 if "--quick" in sys.argv else 80
os.environ.setdefault("RELAY_HOME", tempfile.mkdtemp())
strategy = _custom_strategy(path)
print("loaded:", type(strategy).__name__, "name =", getattr(strategy, "name", None))
print("fingerprint:", json.dumps(strategy.fingerprint())[:300])


class Stub:
    def summarize(self, cut, prompt):
        return "SUMMARY (stub) of the first %d items" % cut

    def complete(self, items):
        return "ANSWER (stub)"


state = None
history = []
for n in range(1, steps + 1):
    history += [Item(Kind.USER, "message %d: " % n + "x " * (4000 * 80 // steps)), Item(Kind.ASSISTANT, "reply %d" % n)]
    tokens = sum(len(i.text) // 4 for i in history)
    req = Request(history=tuple(history), current=tuple(history), boundaries=frozenset(range(len(history) + 1)),
                  tokens=tokens, window=131072, state=state, conversation="check", tools=True)
    out = strategy.plan(req, Stub())
    if out is not None:
        assert isinstance(out, Context), "plan() must return a Context or None"
        state = out.state
        json.dumps(state)  # (state goes back as JSON)
print("plan() ran on %d synthetic requests (up to %d tokens) without errors" % (steps, tokens))

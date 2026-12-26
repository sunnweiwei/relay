"""Slot A offline: run_mini's response record (every response litellm returns, a format error's too) and its merge
with the edit flags, with litellm and mini-swe-agent stubbed (neither is installed on this Mac).
    python rl/tests/test_slot_a.py
"""
import importlib.util
import json
import sys
import types
from pathlib import Path

ADAPTER = Path(__file__).resolve().parents[1] / "adapter"


def stub(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


class Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def response(rid, *commands, bad=False):
    calls = [Obj(function=Obj(arguments="{not json" if bad else json.dumps({"command": c}))) for c in commands]
    return Obj(id=rid, choices=[Obj(message=Obj(tool_calls=calls or None))])


queue = []
stub("yaml", safe_load=lambda *a: {})
stub("litellm", completion=lambda *a, **k: queue.pop(0))
stub("minisweagent", __file__=str(ADAPTER / "x.py"))
stub("minisweagent.agents"), stub("minisweagent.environments"), stub("minisweagent.models")
stub("minisweagent.agents.default", DefaultAgent=object)
stub("minisweagent.environments.local", LocalEnvironment=object)
stub("minisweagent.models.litellm_model", LitellmModel=object)
spec = importlib.util.spec_from_file_location("run_mini", ADAPTER / "harness" / "run_mini.py")
rm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rm)

rm.record_responses()
import litellm  # noqa: E402  (the stub, now wrapped)
queue[:] = [response("r1", "ls"), response("r2", 'echo "[compact]"'), response("r3", "x", bad=True), response("r4")]
for _ in range(4):
    litellm.completion(model="m", messages=[])
assert [r["response_id"] for r in rm.RESPONSES] == ["r1", "r2", "r3", "r4"], rm.RESPONSES
assert rm.RESPONSES[1]["commands"] == ['echo "[compact]"'] and rm.RESPONSES[2]["commands"] == ["{not json"]
assert rm.RESPONSES[3]["commands"] == []
src = (ADAPTER / "harness" / "run_mini.py").read_text()
assert 'result["harness_responses"]' in src and '"response_id": rid' in src
print("SLOT A PASS", rm.RESPONSES)

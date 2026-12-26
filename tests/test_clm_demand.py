"""CLM's `clm_overflow=demand`: the CLM paper's own harness past the context limit (clm_agent, utils/budget.py),
for RL: the newest turns are rolled back and a compaction is demanded, `retries` times; then one final turn; then
the run stops (the request is refused as too long). The default (`guard`, pi-clm's overflow guard) is unchanged.
Also the engine's per-request report in the event log, which the RL pipeline reads instead of guessing."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
import unittest
from pathlib import Path

from relay.core.budget import BudgetExceeded
from relay.core.engine import Engine
from relay.strategies import ContextLanguageModel

from tests.test_clm import CODEC, HARNESS, TOOLS, body, call, msg, unreachable


class DemandTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = Path(tempfile.mkdtemp())
        self.log = self.directory / "requests.jsonl"
        self.engine = Engine(ContextLanguageModel(budget=4_000, reserve=200, directory=str(self.directory),
                                                  overflow="demand", retries=2, margin=500),
                             request_log=str(self.log))

    def send(self, *items, force: bool = False):
        return self.engine.prepare(CODEC, HARNESS, body(*items), tenant="Bearer key-1", post=unreachable, force=force)

    def text(self, exchange) -> str:
        return json.dumps(exchange.body["input"])

    def requests(self) -> list[dict]:
        return [r for r in map(json.loads, self.log.read_text().splitlines()) if r.get("event") == "request"]

    def grow_past_the_limit(self, history: list, start: int = 1) -> tuple[list, object, int]:
        i = start
        while True:
            history += call(i)
            sent = self.send(*history)
            if "CONTEXT LIMIT HIT" in self.text(sent):
                return history, sent, i
            i += 1

    def test_past_the_limit_the_newest_turns_are_rolled_back_and_a_compaction_demanded(self) -> None:
        history, sent, i = self.grow_past_the_limit([msg("user", "read the files")])
        text = self.text(sent)
        self.assertIn("CONTEXT LIMIT HIT (retry 1/2)", text)
        self.assertNotIn("overflow guard", text)  # nothing withheld: the paper's harness rolls back instead
        self.assertNotIn(f"output {i} ", text)  # the newest result is gone
        readout = sent.body["input"][-1]["content"][0]["text"]
        tokens = int(re.search(r"\[context: ~(\d+)/3800 tokens", readout).group(1))
        self.assertLessEqual(tokens, 3800 - 500)  # the margin freed for the edit
        self.assertEqual(self.requests()[-1]["report"]["overflow"], "rollback")
        self.assertEqual(self.requests()[-1]["report"]["limit_hits"], 1)

    def test_after_the_retries_one_final_turn_then_the_run_stops(self) -> None:
        history, sent, i = self.grow_past_the_limit([msg("user", "read the files")])
        seen = ["rollback"]
        for j in range(i + 1, i + 40):  # the model never edits: every new result blows the limit again
            history += call(j)
            try:
                sent = self.send(*history)
            except BudgetExceeded as error:
                self.assertIn("run ends", str(error))
                # what the harness's client reads: OpenAI's code and wording for a context overflow, so that it stops
                # rather than retrying (litellm: "this model's maximum context length is" -> ContextWindowExceededError)
                payload = error.payload()["error"]
                self.assertEqual(payload["code"], "context_length_exceeded")
                self.assertIn("this model's maximum context length is", payload["message"].lower())
                # the proxy retries once, forced; it must stop as well (no recovery compaction in this mode)
                with self.assertRaises(BudgetExceeded):
                    self.send(*history, force=True)
                break
            report = self.requests()[-1]["report"]
            if report.get("overflow"):
                seen.append(report["overflow"])
        else:
            self.fail("the run never stopped")
        self.assertEqual(seen, ["rollback", "rollback", "final"])
        self.assertIn("FINAL TURN", self.text(sent))

    def test_an_edit_that_fits_ends_the_emergency(self) -> None:
        history, sent, i = self.grow_past_the_limit([msg("user", "read the files")])
        (path,) = self.directory.glob("*.md")
        text = path.read_text()
        first = text.index("[[CTX_TURN")
        path.write_text(text[:first] + "notes: the files say x.\n")  # plain text: everything after the task, one note
        history += [msg("assistant", "condensed"), *call(i + 1)]
        after = self.send(*history)
        self.assertNotIn("CONTEXT LIMIT HIT", self.text(after))
        self.assertNotIn("FINAL TURN", self.text(after))
        report = self.requests()[-1]["report"]
        self.assertEqual(report["edit"], "applied")
        self.assertIsNone(report.get("overflow"))

    def test_the_default_is_still_the_overflow_guard(self) -> None:
        engine = Engine(ContextLanguageModel(budget=4_000, reserve=200, directory=str(self.directory)))
        history = [msg("user", "read the files")]
        for i in range(1, 45):
            history += call(i)
            sent = engine.prepare(CODEC, HARNESS, body(*history), tenant="t", post=unreachable)
        text = json.dumps(sent.body["input"])
        self.assertIn("overflow guard", text)
        self.assertNotIn("CONTEXT LIMIT HIT", text)

    def test_every_request_is_reported_with_the_tenant_hashed(self) -> None:
        self.send(msg("user", "read the files"), *call(1))
        self.send(msg("user", "read the files"), *call(1), *call(2))
        records = self.requests()
        self.assertEqual(len(records), 2)  # one per request, changed or not
        want = hashlib.sha256(b"Bearer key-1").hexdigest()[:16]
        self.assertTrue(all(r["tenant"] == want and r["strategy"] == "clm" for r in records))
        self.assertNotIn("key-1", self.log.read_text())  # the key itself is never written
        self.assertTrue(all("time" in r and "tokens" in r and "summary_requests" in r for r in records))
        self.assertTrue(all(r["managed"] for r in records))

    def test_a_request_the_strategy_failed_on_is_reported_unmanaged(self) -> None:
        class Broken(ContextLanguageModel):
            def plan(self, request, summarizer):
                raise RuntimeError("boom")
        engine = Engine(Broken(budget=4_000, directory=str(self.directory)), request_log=str(self.log))
        engine.prepare(CODEC, HARNESS, body(msg("user", "hi"), *call(1)), tenant="t", post=unreachable)
        self.assertFalse(self.requests()[-1]["managed"])

    def test_the_tally_per_key_counts_what_the_strategy_did(self) -> None:
        history, sent, i = self.grow_past_the_limit([msg("user", "read the files")])
        for j in range(i + 1, i + 40):
            history += call(j)
            try:
                self.send(*history)
            except BudgetExceeded:
                break
        tally = self.engine.tally(hashlib.sha256(b"Bearer key-1").hexdigest()[:16])
        self.assertEqual(tally["strategy"], "clm")
        self.assertEqual(tally["managed"], tally["requests"])
        self.assertEqual(tally["overflow"], {"rollback": 2, "final": 1, "stop": 1})
        self.assertIsNone(self.engine.tally("0" * 16))

    def test_no_request_log_no_file_but_still_the_tally_and_the_event_log_keeps_its_format(self) -> None:
        events = self.directory / "events.jsonl"
        engine = Engine(ContextLanguageModel(budget=4_000, reserve=200, directory=str(self.directory),
                                             overflow="demand", retries=2, margin=500), event_log=str(events))
        history = [msg("user", "read the files")]
        for i in range(1, 45):
            history += call(i)
            try:
                engine.prepare(CODEC, HARNESS, body(*history), tenant="t", post=unreachable)
            except BudgetExceeded:
                break
        self.assertFalse(self.log.exists())
        self.assertGreater(engine.tally(hashlib.sha256(b"t").hexdigest()[:16])["requests"], 1)
        for line in events.read_text().splitlines():  # only changes of context, as before: every one has these
            record = json.loads(line)
            self.assertNotIn("event", record)
            self.assertIn("summary_usage", record)

    def test_settings(self) -> None:
        home = Path(tempfile.mkdtemp())
        old = os.environ.get("RELAY_HOME")
        os.environ["RELAY_HOME"] = str(home)
        try:
            def given(**values) -> ContextLanguageModel:
                (home / "settings.json").write_text(json.dumps(values))
                os.utime(home / "settings.json", ns=(time.time_ns(), time.time_ns() + len(json.dumps(values))))
                return ContextLanguageModel.from_settings()
            clm = given(clm_overflow="demand", clm_overflow_retries=6, clm_retry_margin=2048)
            self.assertEqual((clm.overflow, clm.retries, clm.margin), ("demand", 6, 2048))
            self.assertEqual(given(clm_guard="off").overflow, "off")
            self.assertEqual(given().overflow, "guard")
        finally:
            if old is None:
                os.environ.pop("RELAY_HOME", None)
            else:
                os.environ["RELAY_HOME"] = old

if __name__ == "__main__":
    unittest.main()

"""Opt-in settings for RL that follow each paper's own environment past the context limit (defaults unchanged):
folding_overflow=end (no fallback compaction; FoldAgent's branch overflow) and mem1_keep=last (MEM1's rollout keeps
only the previous turn, whether or not it wrote an internal state)."""

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

from relay.core.budget import BudgetExceeded
from relay.core.engine import Engine
from relay.core.ir import Item, Kind
from relay.strategies import MEM1, Compaction, ContextFolding
from relay.strategies.folding import LAST, OVERFLOW, RETURNED
from tests.test_baselines import TASK, Scripted, request, step
from tests.test_folding import BRANCH, CODEC, HARNESS, RETURN, TOOLS, msg, read, run

OVER = "this model's maximum context length is"


def big(i: int) -> list[dict[str, Any]]:
    return run(i, f"cat big_{i}", f"big {i} " + "x" * 1_000)


class FoldingEndTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = Engine(ContextFolding(Compaction(threshold=2_000, min_gain=0), overflow="end"))
        self.history = [msg("developer", "rules"), msg("user", "read the files"), *read(1)]

    def send(self, *items: dict[str, Any], force: bool = False) -> Any:
        return self.engine.prepare(CODEC, HARNESS, {"model": "m", "input": list(items), "tools": TOOLS},
                                   tenant="t", post=lambda r: self.fail("no summary is asked for"), force=force)

    def text(self, item: dict[str, Any]) -> str:
        return CODEC.classify(item).text

    def grow_branch(self) -> tuple[list[dict[str, Any]], Any, int]:
        """A branch that grows step by step until it crosses the limit: the history, the answer, the last step."""

        history = [*self.history, *BRANCH]
        self.send(*history)
        for i in range(2, 30):
            history += big(i)
            sent = self.send(*history)
            if OVERFLOW[:40] in json.dumps(sent.body):
                return history, sent, i
        self.fail("the branch never crossed the limit")

    def test_the_main_thread_past_the_limit_ends_the_run(self) -> None:
        history = list(self.history)
        for i in range(2, 30):
            history += big(i)
            try:
                self.send(*history)
            except BudgetExceeded as error:
                self.assertIn(OVER, str(error).lower())
                with self.assertRaises(BudgetExceeded):  # (the proxy's forced retry stops as well)
                    self.send(*history, force=True)
                return
        self.fail("the run never ended")

    def test_a_branch_past_the_limit_loses_its_newest_step_and_is_told_to_return(self) -> None:
        history, sent, i = self.grow_branch()
        body = json.dumps(sent.body)
        self.assertNotIn(f"big {i} ", body)  # the newest step, rolled back
        self.assertIn(f"big {i - 1} ", body)  # the step before it stays
        self.assertIn(OVERFLOW, self.text(sent.body["input"][-1]))  # FoldAgent's message, last
        self.assertIn("ROLE CHANGE: `MODE: BRANCH`", body)  # the branch is still open

    def test_a_return_after_the_notice_folds_the_branch_with_its_message(self) -> None:
        history, _, i = self.grow_branch()
        sent = self.send(*history, *RETURN)
        body = json.dumps(sent.body)
        self.assertIn(json.dumps(RETURNED.format(message="file_2: c2, file_3: c3"))[1:-1], body)
        self.assertNotIn("x" * 1_000, body)
        later = self.send(*history, *RETURN, *read(40)).body["input"]  # the main thread goes on from the fold
        self.assertEqual(later[-2:], read(40))
        self.assertNotIn("x" * 1_000, json.dumps(later))

    def test_no_return_after_the_notice_closes_the_branch_with_its_last_message(self) -> None:
        history, _, i = self.grow_branch()
        answer = [msg("assistant", "Read file_2: c2. file_3 is still pending."), *run(41, "cat file_3.txt", "file 3")]
        sent = self.send(*history, *answer)
        body = json.dumps(sent.body)
        self.assertIn(json.dumps(LAST.format(message="Read file_2: c2. file_3 is still pending."))[1:-1], body)
        self.assertNotIn("x" * 1_000, body)
        self.assertNotIn(OVERFLOW[:40], body)
        later = self.send(*history, *answer, *read(42)).body["input"]
        self.assertEqual(later[-2:], read(42))
        self.assertNotIn("x" * 1_000, json.dumps(later))

    def test_within_the_limit_nothing_changes(self) -> None:
        sent = self.send(*self.history, *read(2))
        self.assertFalse(sent.compacted)
        self.assertEqual(sent.body["input"][2:], [*self.history[1:], *read(2)])


class MEM1LastTests(unittest.TestCase):
    strategy = MEM1(keep="last")

    def test_only_the_previous_turn_stays_without_an_internal_state(self) -> None:
        items = (TASK, *step(1), *step(2), *step(3))
        self.assertEqual(self.strategy.plan(request(*items), Scripted()).items[1:], (TASK, *step(3)))

    def test_an_older_internal_state_does_not_keep_the_turns_after_it(self) -> None:
        later = Item(Kind.USER, "and file_3?", 9)
        items = (TASK, *step(1, say="<IS>file_1: c1</IS>"), *step(2), later, *step(3))
        self.assertEqual(self.strategy.plan(request(*items), Scripted()).items[1:], (TASK, later, *step(3)))

    def test_the_default_still_keeps_everything_before_an_internal_state(self) -> None:
        items = (TASK, *step(1), *step(2))
        self.assertEqual(MEM1().plan(request(*items), Scripted()).items[1:], items)


class SettingsTests(unittest.TestCase):
    def test_settings(self) -> None:
        home = Path(tempfile.mkdtemp())
        old = os.environ.get("RELAY_HOME")
        os.environ["RELAY_HOME"] = str(home)
        try:
            def given(strategy, **values):
                (home / "settings.json").write_text(json.dumps(values))
                os.utime(home / "settings.json", ns=(time.time_ns(), time.time_ns() + len(json.dumps(values))))
                return strategy.from_settings()
            self.assertEqual(given(ContextFolding, folding_overflow="end").overflow, "end")
            self.assertEqual(given(ContextFolding).overflow, "compact")
            self.assertEqual(given(MEM1, mem1_keep="last").keep, "last")
            self.assertEqual(given(MEM1).keep, "state")
            for strategy, name in ((ContextFolding, "folding_overflow"), (MEM1, "mem1_keep")):
                with self.assertRaises(ValueError):
                    given(strategy, **{name: "sometimes"})
            # Only a setting that differs from the default shows in the fingerprint (cached contexts stay valid).
            self.assertNotIn("overflow", ContextFolding().fingerprint())
            self.assertEqual(ContextFolding(overflow="end").fingerprint()["overflow"], "end")
            self.assertNotIn("keep", MEM1().fingerprint())
        finally:
            if old is None:
                os.environ.pop("RELAY_HOME", None)
            else:
                os.environ["RELAY_HOME"] = old


if __name__ == "__main__":
    unittest.main()

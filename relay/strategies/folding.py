"""Context Folding (FoldAgent, Sun et al.) as a Relay strategy: the agent branches off a sub-task and
returns from it with a message, and the branch's steps fold away.

As in FoldAgent (github.com/sunnweiwei/FoldAgent), a branch inherits the whole conversation and is
told it is a branch ("ROLE CHANGE: `MODE: BRANCH`" with its task); its steps follow; when it
returns, the main conversation keeps only the branch call, answered by "Branch has finished its
task, the returned message is: ...". The harness's own tools stand in for FoldAgent's `branch` and
`return`: the agent runs `echo "[branch] <description> :: <task>"` and `echo "[return] <message>"`
(the guidance says how), and the echo's result is rewritten in place, to the branch message when it
opens and to the returned message when it folds. Everything before the branch call stays as it was,
so the prompt cache holds through it. A branch cannot branch (FoldAgent's rule); a call to do so is
answered by its message to return first. The conversation itself says which branches are open or
done, so the strategy keeps no state. Fixed-threshold compaction is the fallback, as in AutoCompact:
when the context as folded still reaches the compaction threshold (the agent did not branch, or a
branch grew past it), the conversation is compacted as `compaction` compacts it.

`folding_overflow=end` (for RL) is FoldAgent's own rollout past the limit instead (agents/fold_agent.py, utils.py
`react`): no compaction. A branch past the limit loses its newest step and is told to finish and return (FoldAgent's
message); its next response closes it, as a return or, failing one, with that response's text ("The last message
was: ..."). The main thread past the limit is refused as too long and the run ends, as FoldAgent's does when its
generation runs out of room.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Any

from ..core.ir import Context, Item, Kind, Request
from ..core.tokens import item_tokens
from .base import Summarizer
from .compaction import Compaction, mode, too_long
from .conversation import ignored, responses, signalled, step

GUIDANCE = """## Branches (context folding)

For a focused sub-task (exploring code, reading a set of files, trial and error), open a branch:
run the shell command `echo "[branch] <3-5 word description> :: <task: objectives and what to
report>"`, alone (no other tool call beside it). You keep everything you know; work on the sub-task
only. When it is done, or you cannot go further, run `echo "[return] <message>"`, alone (no other
tool call beside it): a comprehensive message with the outcome, every exact value found, files
changed, and what is still pending. Then the branch's steps are folded away and only your message
stays, so put everything that matters into it. A branch cannot
open another branch."""
# FoldAgent's messages (agents/prompts.py BRANCH_MESSAGE, agents/fold_agent.py).
BRANCH = """ROLE CHANGE: `MODE: BRANCH`

You are now a branch. You have been assigned a specific task by MAIN as shown above and inherit their full context and understanding of the problem.

Your role is to focus exclusively on the assigned task. Return immediately after completing it, and never perform actions beyond the specified task. Focus exclusively on the assigned task.

Your final response must be clear and compact, while faithfully and comprehensively capture:
* Outcome of your assigned task.
* Any files modified, created, or deleted; any environment changes or commands that affected the system.
* Key insight: Important discoveries about the codebase, problem patterns, architecture understanding, or technical details that future phases need to know
* What you assumed from previous context, what future phases should know, any unresolved questions or potential issues
* Any additional notes you would like to inform MAIN about.

Assigned task ({description}):
{task}

* You are now in branch mode: {description}. Conduct the sub task based on instruction, and when you complete the assigned sub task, use return to return (`echo "[return] <message>"`), do not perform action beyond the assigned sub task."""
RETURNED = "Branch has finished its task, the returned message is:\n\n{message}"
# folding_overflow=end: FoldAgent's message to a branch past the limit, and a branch closed without a return (its first
# words are RETURNED's, so a branch closed so reads as returned).
OVERFLOW = ("The context limit has been exceeded for the branch. Please finish the sub task directly and clearly state "
            "the progress made and the pending jobs of the sub task. Only summarize the sub task progress, using the "
            "return tool (`echo \"[return] <message>\"`).")
LAST = "Branch has finished its task. The last message was:\n\n{message}"
OVERFLOWS = ("compact", "end")
NESTED = "You are in branch mode and cannot branch task or finish the task. Use return to go back to the main agent."
SIGNAL = re.compile(r"\[(branch|return)\][ \t]*([^\n]*)")  # an echoed signal, to the end of its line


@dataclass(frozen=True)
class ContextFolding:
    fallback: Compaction = field(default_factory=Compaction)  # the fixed-threshold limit, if folding does not hold it
    overflow: str = "compact"  # past the limit: "compact" (the fallback) or "end" (FoldAgent's: see the docstring)
    name: str = "folding"

    @classmethod
    def from_settings(cls) -> ContextFolding:
        return cls(Compaction.from_settings(), mode("folding_overflow", "compact", OVERFLOWS))

    def fingerprint(self) -> dict[str, Any]:
        return {"name": self.name, "fallback": self.fallback.fingerprint(), "guidance": GUIDANCE, "branch": BRANCH,
                **({"overflow": self.overflow, "message": OVERFLOW} if self.overflow != "compact" else {})}

    def plan(self, request: Request, summarizer: Summarizer) -> Context | None:
        if not request.tools:
            return None
        items, changed, opened = list(request.current), False, None  # opened: the open branch's result, its step's end
        notes, n = (), 0
        while (found := step(items, n)) is not None:
            start, first, end = found
            results = items[first:end]
            if any(BRANCH[:20] in result.text for result in results):
                opened = first, end  # opened earlier, still open (a branch opens alone: the one result)
            elif any(RETURNED[:20] in result.text for result in results):
                opened = None
            if (signal := _signal(items[start:first], results)) is None:
                n = end
                continue
            kind, text, k, alone = signal
            if not alone:  # beside other calls
                notes += ignored(items, None if k is None else first + k, end, kind)
                changed |= k is not None
                n = end
                continue
            if kind == "branch" and opened is not None:  # (its only call: the one result)
                items[first] = replace(items[first], text=NESTED)
            elif kind == "branch":
                description, _, task = text.partition("::")
                items[first] = replace(items[first], text=BRANCH.format(description=description.strip(), task=task.strip()))
                opened = first, end
            elif opened is not None:  # the branch returns: its steps and the return call fold away
                items[opened[0]] = replace(items[opened[0]], text=RETURNED.format(message=text))
                del items[opened[1]:end]
                end, opened = opened[1], None
            else:  # a return with no branch open: left as it is
                n = end
                continue
            changed = True
            n = end
        guidance = Item(Kind.SYSTEM, GUIDANCE)
        if self.overflow == "end":
            return self._end(request, items, changed, opened, notes, guidance)
        folded = items if changed else list(request.current)
        tokens = request.tokens - sum(map(item_tokens, request.current)) + sum(map(item_tokens, folded))
        if (context := self.fallback.plan(replace(request, tokens=tokens), summarizer)) is not None:
            return Context((guidance, *context.items), notes=notes)  # (the summary covers the branches' steps too)
        return Context((guidance, *folded), notes=notes)

    def _end(self, request: Request, items: list[Item], changed: bool, opened: tuple[int, int] | None,
             notes: tuple[str, ...], guidance: Item) -> Context:
        """folding_overflow=end: FoldAgent past the limit (see the docstring)."""

        if opened is not None and (request.state or {}).get("branch_overflow"):  # told to return, it did not
            last = max((n for n in responses(items) if n >= opened[1]), default=None)
            if last is not None:
                said = [item.text for item in items[last:] if item.kind is Kind.ASSISTANT]
                said = said or [item.text for item in items[last:] if item.kind is Kind.TOOL_CALL]
                items[opened[0]] = replace(items[opened[0]], text=LAST.format(message="\n".join(said).strip()))
                items = [*items[:opened[1]], *(item for item in items[opened[1]:] if item.kind is Kind.USER)]
                changed, opened = True, None
        folded = items if changed else list(request.current)
        tokens = request.tokens - sum(map(item_tokens, request.current)) + sum(map(item_tokens, folded))
        over, limit = self.fallback.due(replace(request, tokens=tokens))
        if not (over or request.force):
            return Context((guidance, *folded), notes=notes)
        if opened is None:
            raise too_long(tokens, limit, "folding_overflow=end: the main thread is past the limit, the run ends")
        # A branch past the limit: its newest step (a response and its results) goes, and it is told to return.
        newest = max((n for n in responses(folded) if n >= opened[1]), default=None)
        if newest is not None:
            folded = [*folded[:newest], *(item for item in folded[newest:] if item.kind is Kind.USER)]
        return Context((guidance, *folded), {"branch_overflow": True}, (*notes, OVERFLOW))


def _signal(response: list[Item], results: list[Item]) -> tuple[str, str, int | None, bool] | None:
    """A branch signal, what it says, which result is the echo's and whether it ran alone (see
    `signalled`); None once its output is rewritten."""

    if any(mark[:20] in result.text for result in results for mark in (BRANCH, RETURNED, NESTED)):
        return None
    return signalled(response, results, SIGNAL, whole=True)

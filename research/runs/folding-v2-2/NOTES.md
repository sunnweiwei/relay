# Folding with exact handoffs

## Baseline and hypothesis

Across the 24 folding panel cells, Relay recorded 45 summary calls and one other
context rewrite. The role-based instructions were present in the snapshots.
Most work therefore reached the generic compactor without going through a
branch. A branch also consumes an extra shell call at each end, so small steps
are poor candidates for folding.

In analyst-s1 r1, the cut between snapshots 43 and 44 stopped showing the
original FX table and the exclusion list. The handoff retained revised rates
but referred to the other rates and to the 80 excluded IDs by message number.
Those messages were no longer visible. Several questions also failed before the
cut. The baseline alone cannot attribute every wrong answer to context loss.
In maint-sqlglot-b-long r1, the first handoff remembered ticket IDs and broad
implementation status, but the original backlog was no longer available
verbatim. The distinction between implemented, verified, and outstanding
behavior matters when the user asks for another pass through the backlog.

The candidate will make branches optional for substantial, independently
verifiable subtasks, keep a compact evidence-bearing outcome, and let the
agent work directly on short tasks. At fallback compaction it will preserve the
initial task when it fits, keep a contiguous recent working tail, and request
exact live rules, exceptions, lists and prior answers in the handoff. Guidance
also encourages maintaining reusable working state when definitions evolve.
Less branch ceremony and fewer dropped results should reduce re-reads.
Predicted gains are stronger follow-up answers after the analyst cuts and less
ticket re-discovery in long backlog work. Raw recent tool traces should retain
the in-progress command, evidence and images when they fit.

## Mechanism checks

`check-strategy` loaded the candidate and ran 80 synthetic requests. Focused
replays checked explicit and implicit branch closure, retention of a
mid-branch user correction and recent visual evidence, stable replay of
closed branches, more than ten branches, legal call/result cuts, exact
exclusion-list carryover in a stubbed handoff, and recovery from a failed
summary request. These checks exercise context behavior without estimating
benchmark scores.

A separate oversized-turn fixture exposed a cut that could summarize a new
specification even though it could fit beside the previous work's handoff.
The revised cut preserves that user turn verbatim. It passed the fixture and
the 80-request loader check. The first panel launch was stopped in favor of
evaluating the revised candidate.

## Live mechanism evidence

The revised panel job is `1216-095629-exact-handoffs-v2` (strategy commit
`49d22dc`). In analyst-s1 r1, the first branch folded the data inspection into
a handoff with the path of a runnable analysis script and its checked counts.
Early live runs also folded investigation and verification work in maintainer
sessions. Replays of the analyst-s1, maint-sqlglot-b-long and repo-session-boltons
baseline traces preserved the initial user request and used legal tool
boundaries, retaining 16, 179 and 80 raw suffix items respectively with a stub
summary.

The actual first handoffs in analyst-s1 r1 (snapshot 48) and analyst-s2 r3
(snapshot 50) contained the same full set of exclusion IDs as the earlier source
messages. They retained the working definitions and conversion rates, and the
initial user request survived verbatim. The candidate's analyst-s1 r1 then
returned Q020 = 198109.25, the graded value. The baseline r1 returned 83108.78.
This is one mechanism comparison. The repeated panel establishes the accuracy
and cost outcomes.

The Q020 turn used one shell execution in the candidate trajectory and six
in the baseline trajectory. The branch outcome also round-tripped through
Relay's OpenAI Responses, OpenAI Chat, Anthropic Messages and Gemini codecs
in synthetic fixtures with all surviving tool calls paired.

Across all three repeats, analyst-s1 scored 0.800 versus the reference's
0.556. Q020, Q022, Q024, Q025, Q026 and Q027 went from zero of three correct to
three of three. Analyst-s2 scored 0.786 versus 0.655. The two-task mean gain
was 0.188 with a 95% interval of [0.125, 0.256]. Mean cost rose from $0.077
to $0.084 per cell. Most of the increase came from analyst-s2 r1 ($0.126),
which opened branches around many individual questions. Its cached-input rate
was still above 97%, and r2 and r3 each cost under $0.075.

## Short-branch cost probe

The costly analyst-s2 repeat closed 23 branches, 20 of which removed at most
four context items. As of 10:17 UTC, none of the coding folds removed so few.
This suggests that the extra inference calls for opening and closing a branch
can dominate the savings for brief tool work. The next candidate keeps the
same folding and fallback behavior and gives a one-request reminder after
a short, explicitly returned branch. It also gives concrete examples of short
work in its operating guidance. The prediction is fewer repeated branch
signals for quick work, with similar answer quality and useful large folds.
A focused analyst-s2 comparison checks that mechanism while the main panel runs.

## Branch return acknowledgement

In maint-tomlkit-b-ci r3, several turns issued two successful return echoes.
The first T02 echo was recognized and folded, which the forwarded tool result
confirms. The new request contained the outcome at the earlier opening call,
while the just-completed return command had disappeared. The agent then echoed
a second return. Other turns used more than one return, including T03, T04,
T10 and T11. This replay issue explains extra tool work; it does not establish
the cause of those tickets' grading failures. T02 and T03 CI failures remained
visible in the handoffs, but the agent left them unresolved during follow-ups.

A one-request acknowledgement at the point of explicit closure should make
the completed return visible without keeping its transcript or growing the
stored prefix. A focused comparison on the CI feedback task will count extra
return echoes and check whether outcomes or costs move.

The short-branch probe (`1216-101808-short-branch-cost`, `a729f2b`) finished
at the same mean analyst-s2 score, 0.786, with mean cost falling from $0.091
to $0.073. It closed one branch per repeat, versus 23, 1 and 1 in the earlier
candidate. The returned guidance can therefore preserve the analyst gain
without the observed branch-every-question trajectory. The combined
acknowledgement candidate (`348b648`) is being checked on the CI feedback
task and on analyst-s2 to see whether its own initial return changes that
behavior.

The earlier candidate's first finished repository-session repeat
(repo-session-boltons r2) scored 0.832 at $0.248. The reference costs for
this task were $0.127–$0.136. That candidate used 17.2 million input tokens
and 84.8 thousand output tokens, versus 8.4–10.0 million input and 33.8–52.5
thousand output in the reference repeats. Its first fallback still ran once,
so the increase was in agent work across the session. The combined
acknowledgement candidate will also be compared on this repository task.

In the combined acknowledgement checks, analyst-s2 scored 0.798 at $0.074
over three repeats. TOMLKit CI scored 0.882 at $0.108, compared with 0.843
at $0.177 in the earlier candidate and 0.921 at $0.124 in the reference.
Successful returns beyond the number of branch openings per turn fell from
29 to 22 across the three CI repeats. One verified return was repeated despite
the acknowledgement, so the change reduced the observed excess rather than
eliminating it. Grade changes included better T10, T11 and T14 outcomes and
worse T02 outcomes than in the earlier candidate.

Two coverage probes exercise the combined version on a single-instruction
coding backlog and a screenshot-only application session. The coding probe
tests whether the original specification survives fallback across a long
turn. The visual probe tests whether the recent suffix carries actionable
screenshots and whether older image content enters the handoff. These single
runs check coverage and are not used as evidence of a score gain.

All three combined-version analyst-s2 handoffs were checked against the raw
source messages. Each retained the opening request verbatim and included all
80 exact exclusion IDs at the first compaction.

The single TOMLKit long-turn probe scored 0.682 at $0.077, versus 0.815 at
$0.099 in the reference trajectory. It folded six branches and did not reach
fallback compaction, so it checked preservation across folds only. Both runs
missed T02 and T03. The candidate also missed T06, T07 and T13, and passed T11.

The live visual probe crossed the fallback threshold twice by operation 31.
Relay's forwarded trace retained 10 and 11 screenshot-bearing result items
respectively from before those two cuts. The forwarded contexts after the
cuts were about 29K and 31K tokens, with the new screenshots and handoffs
both present.

The visual coverage run (`1216-105801-long-turn-and-visual-coverage`) finished
at 1.000 on all 38 graded changes/answers at $0.413, versus 0.974 and $0.370
for the single reference trajectory. The result confirms successful operation
through actual image-bearing cuts. The single-run score/cost tradeoff is
descriptive.

## Selected strategy

`strategy.py` is the combined acknowledgement version from `348b648`.
It keeps the exact handoff and intact working tail, encourages direct tool
work for brief steps, and lets the agent see when a return was recorded.
On the three shared repeated tasks it saved cost relative to the earlier
candidate while slightly improving overall mean score. The per-task results
show where that tradeoff comes from.

| Task | Start score | Earlier candidate | Selected score | Start cost | Earlier cost | Selected cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| analyst-s2 | 0.655 | 0.786 | 0.798 | $0.077 | $0.091 | $0.074 |
| maint-tomlkit-b-ci | 0.921 | 0.843 | 0.882 | $0.124 | $0.177 | $0.108 |
| repo-session-boltons | 0.787 | 0.838 | 0.807 | $0.132 | $0.255 | $0.215 |

The selected version's task-paired mean gain over the start across these
three tasks is +0.041 with a 95% interval of [-0.040, +0.135]. Mean cost is
$0.132 per task, 1.19× the start on those tasks. The analyst gain and direct
retention checks are clear. The repository-session cost increase and the
mixed coding scores leave the broader score/cost objective unconfirmed.

At 11:47 UTC, the earlier candidate's full panel job still had six active
cells. Its 18 finished cells covered seven tasks and yielded a provisional
task-paired gain of +0.043 with a 95% interval of [-0.032, +0.126], at
$0.310 per task (1.32× the matched reference). SQLGlot sustained the high
costs, while the one finished Pint backlog repeat was cheaper than the
reference. These results describe `49d22dc`; the selected version has
three repeated panel tasks and the two separate coverage probes above.
The long panel job was left running.

## Context pressure and branch use

Continuation began with a comparison of completed command events and Relay
rewrites. In the selected Boltons repeats, each run issued 30 branch openings.
Relay recorded 85 of 90 opening rewrites below two-thirds of the configured
input window. The selected runs issued 198–252 shell executions versus
100–108 in the start runs. Removing the explicit branch signals still leaves
additional commands, so control-call cost by itself does not explain the
higher bill. All 41 openings in the selected TOMLKit CI repeats were also
below two-thirds of the window. The earlier SQLGlot candidate issued
475–584 shell executions versus 314–363 in its three reference runs, and
roughly doubled model output in two repeats.

The next candidate keeps the same branch protocol and exact fallback.
Its stable guidance defaults to direct work, and Relay offers a branch once
when the context reaches roughly two-thirds of the window. It can offer again
after a large reduction. Agents can still choose a branch for a predictably
large phase. The mechanism should cut the number of early and routine
branches, retain useful branches during genuinely long phases, and preserve
the analyst definitions independently through the existing handoff. The
prediction is lower agent context spend on the repository and maintenance
tasks without a meaningful decline in the panel score. The repeated panel
will test that jointly.

The pressure cue passed a deterministic check for threshold crossing,
one-request delivery, rearming after shrinkage, branch closure, and fallback
retention. Relay's loader check passed all 80 synthetic requests. The full
panel for commit `47f7d1c` is `1216-114954-branch-on-pressure`. The working
file retains the previously selected version during the trial.

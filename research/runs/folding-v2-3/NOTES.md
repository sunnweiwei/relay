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
implementation status. A later byte-for-byte check found that the original
backlog also remained visible alongside the handoff. The distinction between
implemented, verified, and outstanding behavior matters when the user asks
for another pass through the backlog.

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

## Resume at a user-turn boundary

The continuation job for `47f7d1c` is `1216-173347-branch-on-pressure-resumed`.
Across the available reference traces for analyst-s1, TOMLKit backlog,
SQLGlot long, Pint backlog, Boltons and the first screenshot session, eleven
large drops in forwarded input occurred during tool work. Ten had an earlier
request starting a user turn in the same context window above 109K tokens.
At the TOMLKit cut during ticket T15, the preceding request already had
121K tokens. The reference then summarized away the first tool exchange of
the new ticket. Boltons and Pint also lost the latest tool result at a cut.

The next candidate starts fallback around 80% of the window when older work
has reached that level and a new user turn is waiting. It retains the pending
turn and favors starting the recent raw tail at a user message. Mid-turn
fallback still waits for the existing threshold and keeps a whole recent
exchange when it fits. The prediction is fewer cuts during tool work on
interactive sessions, fewer repeated reads of the affected results, and less
input spend on steps that would otherwise run at high occupancy. More handoffs
are possible, so the score and total cost need separate confirmation.

An open branch can also cross a mid-turn cut. If its opening exchange was
inside the summarized prefix, the strategy previously forgot the branch and
ignored a later return. Retaining the small opening exchange alongside the
handoff should let the agent return normally while keeping only recent raw
work. The replay will follow such a branch through fallback and return.

Focused checks replayed analyst-s1, TOMLKit backlog, Pint backlog and Boltons
at representative user-turn boundaries using the recorded input budgets.
Each new cut was legal and kept the new user message verbatim, three, nine,
eleven and six requests before the reference cuts, respectively. These
replays used a stub summary, so they verify the cut and raw retention.
Synthetic checks covered unchanged mid-turn thresholds, explicit settings,
oversized pending text, a large latest tool result with an attached image,
branch return after a cut, and failed summaries both before and at the
ordinary threshold. The 80-request loader check passed.

The turn-boundary candidate is `5e25c3e`, running as
`1216-174122-turn-boundary-handoffs` with three repeats per panel task.

## Verbatim tables from older user turns

The pressure-guided panel's six analyst cells reached the first handoff. The
handoff text kept all 80 fraud-review IDs from an earlier user message in
one repeat, 79 in another, and none in four repeats. All six still carried
the complete list in tool-call arguments in their first raw suffix. The
snapshot's text-only message fields had hidden that distinction in the
initial count. The values can disappear when those calls eventually leave
the suffix. The source rows themselves are compact. Most of the cost of
pinning the entire source message would go to the surrounding discussion.

The next candidate will carry a small exact appendix of tables from older
user turns in the fallback handoff. It will recognize Markdown tables and
aligned rows of values, keep each complete block with its immediate caption,
and carry forward the same source across later handoffs within budget. The
model's normal handoff will still describe which rules are active. The
prediction is complete source-value survival in the handoff itself with a
small input increase. That provides a source for follow-up work after the
raw tool calls leave. The direct check will count IDs in the handoff and in
the full forwarded context, then compare question scores separately.

The six recorded analyst cuts replayed with a stub that returned no data
values. The new handoff contained all 80 exact IDs in each replay. A
separate fixture checked a Markdown table and its caption through two
successive cuts after the original message had left the raw context. The
appendix remained within the handoff budget and did not duplicate the table.
The branch and turn-boundary checks still passed. A focused live comparison
uses both analyst tasks plus the CI-feedback task to check for a coding
regression and measure the total spend.

The focused job is `1216-174716-verbatim-tables-mechanism` (`d7d27c8`).

The resumed pressure panel also exposes a separate early issue. Both first
questions were correct in all six exact-handoff repeats and in two of six
pressure-guided repeats. In the four misses the answers match counting raw
channel orders without applying the standing internal-account exclusion.
The first wrong calculation read only the orders file. The successful
calculation in the same job also read the customers file, joined on customer
ID, and applied the exclusion. These questions precede any cut. The branch
setup often had the agent explicitly record the standing definitions, which
may have helped. If the newer variants repeat this regression, prioritize
capturing standing rules at setup in the stable guidance while keeping
routine short work direct.

Branch continuity through fallback also round-tripped in the Anthropic
Messages, Gemini and OpenAI Chat codecs. Each synthetic case kept every
surviving call paired with its result and recorded the eventual return.

## Carry standing rules into the first task action

The pressure-guided CI repeats used 92–103 shell executions, close to the
start's 90–105 and down from 157–198 in the acknowledgement candidate.
Only one branch opened across the three runs. Score was 0.871 versus
0.882 for the acknowledgement candidate and 0.921 for the start. The large
reduction in branch overhead should be preserved.

The early analyst errors occur while all guidance and source messages are
still present. Moving the existing working-record guidance before the
branch instructions and explicitly asking the agent to carry applicable
standing constraints into later requests targets this early failure. The
guidance will leave the choice of tools and record location to the agent.
The prediction is more correct first answers in both analyst tasks without
restoring routine branches. A repeated probe will track initial correctness,
branch events and commands as well as total scores.

The probe is `1216-175525-standing-rules-probe` (`dea8028`). The table
candidate's screenshot coverage run is `1216-174927-verbatim-tables-visual-coverage`.

The first completed turn-boundary coding repeat was Boltons r3. It cut at
the start of request 27, reducing the recorded input from 112,759 to 33,251
tokens and forwarding that request byte-for-byte. It scored 0.746 at $0.118.
Its corresponding reference repeat scored 0.846. The changed ticket grades
were all on requests delivered before the cut, so this run only confirms
the placement and preservation mechanism.

The visual coverage trial's first live cut was also at a user-turn boundary.
Relay forwarded the new message verbatim and kept 13 screenshot-bearing tool
results in the raw tail. The recorded input fell from 113,496 to 33,059
tokens. In the first finished table-appendix analyst repeat, the live
handoff contained all 80 values alongside their original caption. The cell
scored 0.800 at $0.074. The repeats will establish how representative it is.

A single SVLint program-rebuild run is a coverage check for a long session
with repeated implementation and verification work. It will check whether
the strategy can carry progress across the official harness's context cuts.
Its score will be reported as one run, separate from the panel comparison.

The screenshot run finished all 38 graded checks and scored 1.000 at $0.395.
It compacted three times, always at a user-turn boundary, and retained 13,
11 and 11 screenshot-bearing results. The reference coverage run scored
0.974 at $0.370. This is a single-run comparison.

The official SVLint coverage job `1216-182121-standing-rules-rebuild-coverage`
and an Oak retry `1216-182609-standing-rules-rebuild-retry` both ended with a
`RuntimeError` before a logged model request. Relay reported a successful
startup and status check in each case, and the harness reported zero model
spend. Those results provide no program-rebuild performance evidence.
The Oak control `1216-185934-rebuild-launch-control` used the start strategy
and hit the same zero-spend launch failure, including the successful Relay
status check. The official rebuild check is blocked by the host harness.

After six focused cells finished, `d7d27c8` had a provisional paired gain of
0.122 on three panel tasks [0.011, 0.200] at 0.94x reference cost. It had
three analyst-s1 repeats, two analyst-s2 repeats and one TOMLKit CI repeat.
That provisional signal justifies running the five remaining panel tasks
with three repeats on exactly the same commit. The full comparison will
combine `1216-184850-verbatim-tables-panel-completion` with the completed
focused cells.

Across three analyst repeats per task, the table variant scored 0.744 on
analyst-s1 and 0.798 on analyst-s2 at $0.074 and $0.072 per cell. Some of the
additional correct answers preceded fallback, including both first questions
in five of the six repeats. Its stable guidance was the same as the previous
pressure-guided versions, which illustrates the early trajectory variance.
Later analyst-s2 questions Q021, Q022 and Q025 went from two to three correct
repeats, and Q026 went from zero to two. The appendix mechanism is confirmed
by all 80 values appearing in each of the six live handoffs and their
replays. The aggregate score difference covers both earlier and later
questions. The working file uses the table variant while its full panel
and the standing-rule probe finish.

The completed Boltons pressure-guided repeats used 108–117 shell executions
and opened zero branches. The previously selected acknowledgement version
used 198–252 shell executions and opened 30 branches in each repeat. Both
scored 0.807 after rounding. Mean cost fell from $0.215 to $0.149. This
isolates the branch-overuse improvement relative to the earlier candidate.
The start on Boltons scored 0.787 at $0.132.

The standing-rule prompt probe finished all six repeats. It averaged 0.770
at $0.079 per analyst cell, compared with 0.771 at $0.073 for the table
variant. Four of six runs answered both first questions correctly, versus
five of six with the table variant's guidance. Neither opened a branch in
these analyst runs. The prompt ordering produced no measured improvement,
so the working file keeps the table variant's guidance.

## Forced recovery with different token estimates

A synthetic rejected request contained a single specification too large to
summarize as an earlier prefix. Using Relay's estimate for Claude, the
table variant returned about 125K tokens in a 128K window despite setting a
105K recovery target. The shared middle-truncation helper uses a default
byte-to-token conversion outside strict-counter mode. Recovery needs a
check against the same item counter used to choose its allowance. The
proposed fix applies only to recovery and will check that the specification's
head and tail survive while the recovered input fits the target.

The counter-aware check passed with both default density and Relay's
denser Claude estimate, recovering the severe single-message fixture to
about 80K tokens while keeping both ends. The loader and turn-boundary
checks passed. The panel retains the exact `d7d27c8` strategy copy. The
recovery patch changes the emergency shortening path only.

## Completed panel comparisons

The turn-boundary candidate `5e25c3e` finished all 24 cells. Its paired
change was +0.016 with a 95% interval of [-0.021, +0.063]. Cost was
$0.288 per task, 1.11x the start. It did most of its handoffs below the
ordinary threshold (51 of 62), while all 51 pressure-only handoffs reached
it. SQLGlot accounted for much of the additional spend. The candidate moved
the cuts as intended, and the resulting panel score and cost do not support
selecting the turn-boundary change by itself.

The resumed pressure-guided candidate `47f7d1c` also finished all 24 cells.
Its paired change was -0.006 with a 95% interval of [-0.044, +0.040], and
mean cost was $0.270 per task (1.05x the start). Reduced routine branch
work helped relative to the high-branch candidate, while coding scores and
overall cost were close to the start's.

The table candidate's first SQLGlot long repeat scored 0.719 at $0.425 and
had three fallback handoffs across a session that started with a 37K-character
specification. The exact original user message survived all three cuts and
was still visible at the end. The corresponding reference repeat also kept
the original request across its two cuts, which corrects the initial
interpretation of that trace near the start of these notes.

## Final selection

The verbatim-table candidate `d7d27c8` completed three repeats on all eight
panel tasks. The mean score was 0.777, up from 0.732 for the start. The
paired gain was +0.045 with a 95% interval of [-0.007, +0.105]. Mean cost
was $0.283 per task versus $0.258 for the start, a 9% increase. The panel
therefore leaves the score gain uncertain and did not meet the cost target.

| Task | Start score | Table score | Start cost | Table cost |
| --- | ---: | ---: | ---: | ---: |
| analyst-s1 | 0.556 | 0.744 | $0.076 | $0.074 |
| analyst-s2 | 0.655 | 0.798 | $0.077 | $0.072 |
| maint-sqlglot-b | 0.708 | 0.708 | $0.394 | $0.494 |
| maint-tomlkit-b-ci | 0.921 | 0.915 | $0.124 | $0.108 |
| maint-sqlglot-b-long | 0.614 | 0.666 | $0.420 | $0.515 |
| maint-pint-backlog | 0.728 | 0.712 | $0.426 | $0.453 |
| maint-tomlkit-backlog | 0.885 | 0.858 | $0.418 | $0.395 |
| repo-session-boltons | 0.787 | 0.812 | $0.132 | $0.150 |

The analyst tasks account for most of the positive score difference and
cost slightly less. The two SQLGlot tasks account for almost all of the net
cost increase. Fifty of the candidate's 62 panel handoffs took place below
the ordinary threshold. The end-to-end traces confirm earlier cut placement,
verbatim source retention and screenshot continuity. The coding scores and
costs show that those mechanisms benefit some work more than others.

`strategy.py` uses the table candidate with the counter-aware recovery fix
from `352ed6f`. This had the highest paired mean score of the completed
panel candidates. The panel ran the table candidate before the recovery
patch. There were no forced rewrites, logged handoff failures, or rewrites
past the hard threshold without a handoff in those 24 runs. The final file
passed the 80-request loader check, the codec and retention replays, and
the separate forced-recovery checks for both token estimates.

## Completed tool work at turn-boundary cuts

The continuation compared model requests and output on all three repeats
of the costly SQLGlot tasks. The table variant averaged about 541 recorded
steps and 151K output tokens on the interactive task, versus 448 and 107K
for the start. On the long backlog it averaged 488 steps and 138K output
tokens, versus 449 and 103K. The average input per step was about 67K versus
66K on the interactive task and 81K versus 73K on the long task. Extra
turns account for much of the spending increase. Cutting the context
budget solely to suppress agent work has no support in these results.

The forwarded traces expose another cost with a direct intervention. Many
user-boundary cuts on Pint and SQLGlot kept 18–23K raw tokens from the
previous work. Nearly all were tool exchanges and model reasoning. In the
analyst cuts the old raw tail instead held mostly verbatim user messages.
The candidate will reduce the completed raw tail to roughly 8K tokens
only at early cuts with a tool-dominated previous tail. The pending user
message stays verbatim. The handoff sees the older exchanges that leave
the raw tail. Cuts through active work and cuts where this would remove
media retain their existing policy. The prediction is fewer carried tokens
with the live request and relevant recent observations still present.
Replays will measure the actual cut and verify pairings and retention
before the panel measures scores and total cost.

Across 51 forwarded user-boundary traces, the median previous raw tail
was 19,207 tokens, of which 18,782 were model and tool items. The new
request had a median of 333 tokens. The replay moved three coding cuts to
later legal boundaries. With the same stub handoff, conversation size
fell from 25,197 to 11,851 tokens on TOMLKit backlog, from 25,494 to 10,615
on Pint backlog and from 23,910 to 9,983 on Boltons. The analyst replay
stayed at 40,352 tokens. Each replay kept the new user message exactly and
all surviving tool calls paired. The synthetic check also retained the
latest result and final reply and preserved the original cut when narrowing
would have removed an image. The loader check passed 80 requests.

The shorter-tail candidate is `ba70fff`, running all eight panel tasks
with three repeats in `1216-211256-completed-tool-tail`. The working file
keeps the previously selected strategy during that comparison.

A steering fixture exposed a distinction the first candidate missed. A
user can send a correction immediately after a tool result while the
assistant is still working. The narrower tail then moved some active tool
evidence into the handoff. The guarded candidate requires a preceding
assistant reply and a legal boundary before the new user message. The
fixture keeps the full active tail again, and the three coding replays
still save the same tokens. All 50 earlier table-panel cuts below the
ordinary threshold followed assistant replies. The in-flight panel keeps
its original strategy copy. The steering guard was checked separately.

The first four live coding cuts on Pint and SQLGlot had a median old raw
tail of 8,087 tokens and a median full forwarded context of 22,298 tokens.
All four followed assistant replies with legal boundaries and kept the
pending user text. This confirms that the saved raw tokens also appear
in the live contexts. The effect on total spend remains a panel question.

The first analyst results warrant a matched control. Analyst-s1's three
shorter-tail runs lost several later answers even though their forwarded
older tails were still about 16K tokens with only 1.5–2.4K model or tool
tokens. The rule should never fire on those user-dominated tails. An
unforced replay will compare the exact handoff input, prompt and forwarded
items with the selected strategy. A concurrent three-repeat analyst probe
of that selected strategy will test whether the score difference repeats
under the current lab conditions.

The six unforced analyst replays matched exactly with the selected strategy,
including the cuts, prompts and returned items. All six live handoffs kept
the 80 original exclusion IDs. The three analyst-s1 handoffs shared a
different failure. The model returned a file-status message of 26–31
words, describing a saved record or an
inability to edit it. None of those replies carried the current timezone
or domain exclusion. The earlier successful repeats carried both inline.
At Q018 the three shorter-tail runs all applied the 80 IDs. The New York
date boundary or current domain exclusion was missing in the later code.
Q018 went from three correct repeats to zero, followed by related misses.
The contemporaneous control is `1216-212248-contemporaneous-analyst-control`.

## Inline handoff replies

The next candidate starts from the selected table strategy and makes the
reply itself the working handoff. References can point to evidence without
standing in for the live instructions. A short reply that only reports
file status or an inability to write gets one retry on the same prefix.
The prediction is recovery of the omitted rules in the returned text,
without changing branch or tail selection. The check will replay the
actual file-status replies and verify the retry, the exact-source appendix,
and the behavior if the retry fails. The panel will check score and spend.

The check retried all three recorded file-status replies, left the three
substantive replies alone, and preserved the exact-source excerpt in every
replay. A simulated retry failure kept the initial reply and the excerpt.
The normal loader, boundary and branch recovery checks passed.

Two of the three notes paths actually existed in the analyst workspaces,
but the agent did not consult them until Q022. The third path omitted the
work subdirectory and its first lookup failed at Q018. This is a gap
between having source data in a workspace and showing the active rules in
the next context.

The inline candidate is `287da67`. Its three-repeat panel is
`1216-212643-inline-handoffs`. The selected table strategy remains in the
working file while both candidate panels and the analyst control run.

The retry detector matched the three analyst-s1 failures and none of the
175 recorded handoffs from the completed pressure, turn-boundary and
table panels. The first inline analyst-s1 handoff included the exact
timezone and domain rule in one model call. The first two contemporaneous
analyst-s1 controls also included those rules and both answered Q018
correctly. Their total scores varied, so this is evidence about the
handoff and the relevant answer.

The six contemporaneous controls finished at 0.700 on analyst-s1 and
0.774 on analyst-s2 with mean cost $0.073. On these two tasks the board
shows +0.132 against the start with a 95% interval of [0.044, 0.206]. All
six returned the active timezone and domain exclusions inline and answered
Q018 correctly. The first three inline-variant analyst-s1 handoffs likewise
included both rules in one call. This confirms that the failure is absent
in those traces for both versions.

All six inline analyst runs kept both rules and the exact 80-value excerpt,
answered Q018 correctly, and used one model call for the first handoff.
They scored 0.756 on analyst-s1 and 0.774 on analyst-s2 at a mean cost of
$0.073. Paired against the contemporaneous control with the board's
bootstrap procedure, the two-task gain was +0.028 with a 95% interval of
[-0.055, +0.146]. This leaves the overall analyst score difference uncertain.

## Shorter-tail panel outcome

`ba70fff` completed all 24 repeats. The board shows -0.013 against the
start with a 95% interval of [-0.053, +0.034] at $0.260 per task. Against
the selected table version the paired difference was -0.058
[-0.123, -0.008], using the board's estimator with the table version as
reference. Mean cost was $0.023 lower per task. The score difference
remained negative when substituting the contemporaneous analyst repeats
for the selected version's earlier analyst scores (-0.049, interval
[-0.110, -0.004]). On the six coding tasks the difference was -0.031
[-0.063, +0.0003]. The selection favors the table version's full tail.

The live coding traces confirm the intended mechanism. The median old raw
tail at early cuts fell from 19,348 to 8,026 tokens, and the median full
forwarded context at those cuts fell from 36,322 to 22,723 tokens. The
shorter-tail panel had 30 early coding cuts and the table comparison had
44. All 36 early cuts in the shorter-tail panel followed an assistant
reply and a legal boundary. The per-cut savings came with a lower panel
score.

## Inline panel outcome and selected version

`287da67` completed all 24 cells. The board shows a gain of +0.033
against the start, with a 95% interval of [-0.024, +0.099], at $0.263 per
task. The earlier table version scored +0.045 [-0.007, +0.105] against
the start at $0.283 per task. Compared directly with that table version,
the inline candidate's paired score change was -0.012 [-0.040, +0.018]
and cost change was -$0.020 [-$0.049, +$0.003]. Both intervals span zero.
Substituting the contemporaneous analyst controls gives a score change of
-0.004 [-0.038, +0.037].

| Task | Selected score | Shorter-tail score | Inline score | Selected cost | Shorter-tail cost | Inline cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| analyst-s1 | 0.744 | 0.489 | 0.756 | $0.074 | $0.077 | $0.075 |
| analyst-s2 | 0.798 | 0.774 | 0.774 | $0.072 | $0.073 | $0.072 |
| maint-sqlglot-b | 0.708 | 0.646 | 0.740 | $0.494 | $0.402 | $0.449 |
| maint-tomlkit-b-ci | 0.915 | 0.899 | 0.871 | $0.108 | $0.108 | $0.102 |
| maint-sqlglot-b-long | 0.666 | 0.625 | 0.646 | $0.515 | $0.541 | $0.477 |
| maint-pint-backlog | 0.712 | 0.724 | 0.747 | $0.453 | $0.380 | $0.397 |
| maint-tomlkit-backlog | 0.858 | 0.845 | 0.824 | $0.395 | $0.366 | $0.393 |
| repo-session-boltons | 0.812 | 0.750 | 0.761 | $0.150 | $0.130 | $0.139 |

All 54 live inline handoffs used one call and passed the check for brief
file-status replies. The retry itself was exercised on the
three recorded failures. The TOMLKit CI repeats in all three variants
finished without fallback, so their score differences arose outside the
handoff changes. The two completed panels support the narrower mechanism
claims and leave the score and cost tradeoff of the inline variant open.
The working file retains the table strategy with the counter-aware
recovery fix, which has the highest observed score on the full panel.

## Isolate the retry for file-status replies

The inline panel bundled two changes. It changed the first summary prompt
and added a retry for a short reply about a file. The panel leaves their
individual effects unresolved. The traces support a narrower intervention.
Three analyst-s1 handoffs lost active rules by sending a file reference or
a write-status message. None of the 175 earlier pressure, boundary, and
table handoffs met the same trigger. The next candidate keeps the selected
strategy's original prompt and adds the retry alone. The prediction is
identical cuts, prompts and context on a substantive first reply, with
recovery confined to the recorded failure mode. A paired replay will
check both paths. The remaining experiment time permits a three-repeat
analyst-s1 diagnostic, with selection still governed by the full panel.

The six replayed first calls used the exact original cuts and prompts.
The three substantive replies produced identical contexts. The three
file-status replies retried at the same cut. Using the actual substantive
replies from the contemporaneous control as retry fixtures restored the
active timezone and domain rules, and all 80 exclusion IDs still appeared.
A failed retry preserved the initial reply and the excerpt. The candidate
passed the 80-request loader check. The live diagnostic covers both
analyst tasks with three repeats each.

The retry-only candidate is `4df66cd` and the six-cell probe is
`1216-232252-retry-only-analyst-probe`. The selected table strategy remains
in the working file during this diagnostic.

## Very short replies during large compactions

The audit found three more failed handoffs outside the file-status detector.
A pressure-panel reply gave a task-formatted answer to Q016 that contradicted
the correct answer the assistant had already sent. Two turn-boundary
replies promised a handoff without supplying its text. These
three responses measured 14, 20 and 38 visible tokens with framing. The
three file-status bodies measured 66–78. Among 284 handoffs from the
completed pressure, boundary, table, shorter-tail, inline and control runs,
the shortest remaining body was 408 tokens. The shortest among the 41
start-strategy panel handoffs was 271 tokens.

A length check can cover these distinct failures without interpreting the
language or the output format. For a large handoff, the prototype retries
an initial reply below 128 tokens once on the same prefix. It keeps the
initial text if the retry fails or is still brief. Small handoffs retain
their existing behavior. The replay should retry each of the six observed
failures and preserve the ordinary replies. This is a mechanism check.

The three source jobs supplied 18 real analyst handoff requests for an
unforced replay. The prototype preserved all 18 first prompts and cuts,
retried the six bad replies, and kept the other 12 resulting contexts
byte-for-byte at the strategy boundary. The archived substantive replies
restored the missing rules in each of the six replayed retries. The exact
source excerpts survived a failed retry and another brief reply. The
16K-window fixture also kept a valid brief handoff after one call.
The 80-request loader check passed. The length guard has replay evidence.

## What more repetitions can resolve

The board resamples tasks as well as repeats. Holding the observed task
means fixed and resampling only the eight tasks gave a table-versus-start
interval of [-0.001, +0.103] around the same +0.045 mean. For inline versus
table the corresponding score interval was [-0.033, +0.011]. These are
sensitivity calculations. The official intervals still govern selection.
Redistributing repeats on the same tasks would reduce run-to-run noise.
The current differences across task types account for much of the score
uncertainty. The selected table gain on the six coding tasks was +0.005
[-0.025, +0.041]. Across the seven tasks excluding analyst-s1, the mean gain
was +0.024. This explains why a short analyst probe can verify a handoff
behavior with limited evidence about a panel gain.

## Keep the two retry triggers together

In the live retry-only probe, analyst-s1 r2 used two summary calls. The
first used 95,094 input tokens and the second used 95,121, an increase of
27 for the retry instruction. The forwarded handoff included the active
rules. The first usage record contains 212 output tokens outside the
reported reasoning count. Usage can include multiple output parts and
does not establish the visible reply's exact length. The event supports
keeping the file-status check alongside the length check. The combined
candidate preserved all 18 first prompts and cuts and the 12 substantive
contexts. It retried all six recorded failures and restored the rules
from the archived substantive replies. The synthetic above-floor
file-status response triggered one retry on the same prefix and forwarded
the complete reply. The small-window, failed-retry, still-brief reply,
and 80-request loader checks passed. The combined candidate is `4b35b7f`.
The live probe uses the narrower file-status retry alone.

In the one live retry, the forwarded handoff already included the New
York timezone, the expanded domain exclusion, all 80 source IDs, and the
rule excluding orders with quantity 40 or above unless wholesale. The
agent used the timezone, domains and IDs for Q018, and its executed
query left out the quantity rule. On the cell's data, the query returned
1,303 and applying just that forwarded rule brought the result to the
expected 1,293. The handoff recovered the information. This question
also measures whether the downstream agent applies all the recovered
rules.

The live retry-only diagnostic `1216-232252-retry-only-analyst-probe`
finished all six repeats. Both versions forwarded the current timezone,
domain exclusion and all 80 IDs in all six handoffs. The retry-only
version made seven summary calls across six handoffs and the selected
control made six. Q018 was correct in 4/6 and 6/6 respectively. The other
retry-only miss was analyst-s2 r1. Its one-call handoff kept the category
merge and the query correctly put Home & Garden second. The agent
reported third-place Sports.

`exp board --min-tasks 2` puts retry-only at +0.115 [+0.037, +0.178]
against the start on the two analyst tasks, versus +0.132 [+0.044,
+0.206] for the selected-strategy control. A direct comparison using
the board's task-and-repeat bootstrap puts retry-only minus control
at −0.016 [−0.144, +0.084], with cost $0.074 versus $0.073 per task
(difference +$0.0002 [−$0.0017, +$0.0022]). These intervals leave the
analyst score and cost effects unresolved. The combined candidate
has replay coverage and no live panel result. `strategy.py` remains
revision 9. Its evaluated normal path on all eight tasks is +0.045
[−0.007, +0.105] against start at $0.283/task. The interval crosses zero.

# ACM improvement log

## Initial evidence and hypothesis before testing

The baseline directories here contain result.json only, including the repeated runs.
The shipped analyst-s1 and s2 runs terminate at budget_wall after 26 and 28
of 34 operations with zero strategy calls, leaving 8 and 6 graded questions
unanswered. The first maint-sqlglot-b run clears only the regression ticket.
maint-pint-backlog clears T01 through T04 and misses every later ticket.
repo-session-boltons misses T13 through T19 and T22 onward. Each of those
three coding runs makes zero strategy calls. ACM tells agents to end the
investigation, switches answer format, and discourages tools when space gets
short. Even before STOP the meter includes an output allowance and the
instructions warn that the conversation ends. This could cause early
abandonment even on tasks where the harness continues. Editing a previous
result for a moving meter can also break prefix reuse. I'll run fresh ACM
controls for analyst and repo work to examine the missing trajectories.

Prediction for the first candidate: keep the model's manage_context and
query_memory commands, replace the stop instruction with continuation and a
reserve-triggered invocation of the same archive-and-summarize operation when
the agent misses the opportunity (including incoming user-only traffic).
Preserve the latest task and a recent legal suffix verbatim, store calls
alongside their results, carry earlier user decisions and exact outputs into
an indexed, bounded handoff. Use turn boundaries to reduce the amount of
irrelevant output a new task sees. Expect later repo tickets and the last
analyst questions to get real attempts and recent feedback to survive a cut.
Shorter prompts and stable cached prefixes should reduce per-request cost.
Total cost could increase on tasks where ACM gave up early.

## Mechanism check and follow-up hypothesis

The fresh analyst-s1 control (1224-080444-control) reached budget_wall with
27/34 operations delivered, score 0.367 and no cuts. The candidate's first
analyst-s1 cut (1224-080829-mechanism, snapshots 31–32) dropped from 76,377
to 30,021 tokens. The archive summary kept the New York timezone,
the Home & Garden merge and the fraud exclusion. The archive and the
remaining suffix contain distinct parts of the same question in this cut.

In all three first maint-sqlglot-b-long summaries from 1224-080830-bounded-acm,
the summary instructed the agent to recover a supposedly incomplete backlog.
The original request remains in each forwarded prompt. The summary call sees
only head/tail excerpts of that preserved request and confuses its input
budget with loss of the main request. The next candidate will label the
excerpts as retained context, direct the model to report omissions only from
the archive, and prefer cuts before whole user turns when the additional
retained tokens are modest. I expect fewer instructions to recover a
request that is still visible, and fewer handoffs that present completed work
as pending. Keep the headroom thresholds the same to isolate these changes.

A screenshot cell will exercise the same cut and recall path with real image
attachments. The expectation is that the most recent actionable screen
stays in the tool suffix when feasible. Archived screen state should name
visible labels, record observed changes and carry the attachment reference.
The offline mechanism checks already exercise byte-preserving retrieval by
exact reference.

## Early results

The analyst mechanism run completed all 34 operations at 0.70 and $0.0871.
The fresh ACM control scored 0.3667 at $0.1275 with 27 operations delivered.
Ten questions improved in the ticket comparison, including four unanswered in
the control (Q021, Q023, Q026 and Q027 had graded answers in the mechanism run;
Q019 and Q020 had incorrect answers in the control). Results varied across
repeats, and the two-task interval at this checkpoint spans zero. The earlier
candidate (d4d8d46) was up 0.069 on the two analyst tasks (95% interval
[-0.046, +0.173]), at 0.81x baseline cost. All six scored candidate analyst
runs delivered all 34 operations.

Panel jobs are 1224-080830-bounded-acm (d4d8d46) and
1224-082114-complete-turn-panel (352a32b), each with three scheduled runs per
task. The earlier job was still running the long coding cells at the above
checkpoint. The latter job covers the retained-request prompt and whole-turn
cuts. The separate mechanism job for that revision is
1224-081447-complete-turns, and the screenshot check is 1224-081529-visual-check.

## Validate that a summary is a summary

The fresh repo-session-boltons ACM control scored 0.3298 at $0.2341,
with zero cuts. Its snapshots confirm STOP interrupted work from around
T11 onward, despite the subsequent user messages. The mechanism trial
continued tool work through those turns. This directly confirms the
interruption hypothesis. The two-task analyst checkpoint with all seven
candidate analyst cells had a score delta of +0.086, 95% interval
[-0.022, +0.183], at 0.80x the reference cost.

The weak analyst repeats show a concrete summary failure. All three
analyst-s2-r3 summaries were one-line answers to old questions, and the
agent returned the superseded category name on Q016, Q018, Q019, Q023 and
Q024. In analyst-s1-r3 both summaries were one-line old answers as well.
Accepting any nonempty completion let those answers replace the transcript.
The next candidate will frame the transcript and retained request excerpts
as quoted input, put the summary instruction after the input, require a
nontrivial memory block, and retry once with a smaller transcript after a
malformed response. A fallback will still archive the originals and show
excerpts. I expect no one-line task answers to be accepted as summaries.
Successful first responses should retain the one-call cost.

The first repo-session-boltons mechanism run completed all 30 operations,
scoring 0.7723 at $0.1544 against the control's 0.3298 at $0.2341.
The ticket comparison shows full gains at T12, T13, T16–T18, T22–T25,
T27 and T29, with regressions at T06 and T09. Snapshots show continued
tool work after the point where the control first received STOP.
This is one coding comparison. The repeated panel will give the
cross-task estimate.

The bounded retry passed a regression check using a malformed first
completion and a valid second one. The targeted live job for aa73015 is
1224-082924-validated-summary, and its three-repeat full panel is
1224-083422-validated-summary-panel.

The GUI trial's first cut archived 250 items in one summary call. Relay's
estimate dropped from 74,673 to 25,793 tokens. The summary distinguished
saved changes from an in-progress action and included the visible labels,
record IDs, assignees, statuses and a specific archived image reference.
It also guessed that older requests were still pending. The retained
messages that follow a summary are the authority on work completed after
its cut, especially when the cut falls inside a user turn.

I stopped the older whole-turn panel after the validated-summary revision
was ready, to free its slots for the latter panel. Exclude the interrupted
cells from comparisons for that revision. Its completed analyst-s2 cell
scored 0.6786 at $0.0786 and delivered all 34 operations.

The validated-summary revision's first live cut, on
maint-sqlglot-b-long-r3, used one summary call. It reduced the Relay
estimate from 72,028 to 39,631 tokens. The summary distinguished
unverified parser findings from completed work and did not instruct the
agent to recover its retained request. The full panel is still pending.

## Preserve exact source passages in the summary

Replay of the archived input for analyst-s1-r1 shows the entire source
text reached the summarizer, including both exclusion lists, their scope,
the revised rates and the wholesale exception. Summary 3 identifies only
the endpoints of each exclusion list and names entries for recall. The
agent made no recall in the sampled wrong turns across analyst-s1-r3 and
analyst-s2-r3. Some scripts still contain the IDs from recent commands,
so loss of the lists alone does not explain their wrong answers. The
category rule, status rules and rate changes likewise need to travel with
the numbers. Separately, the GUI trace shows why marking sources as
historical is important when later visible actions supersede them.

The next mechanism check will let the existing summarizer select short
paragraph ranges from archived user messages when downstream work depends
on exact wording or values. The strategy can copy those passages itself,
with archive and entry provenance, under a small token budget. This should
retain instructions and associated tables without a recall call or reliance
on the model to transcribe a list. A replay will verify passage survival,
including the directive immediately before a multi-line list, and check
the token cost. The current validated-summary panel is still pending, so
this probe will run from a separate candidate file.

The replay exposed a concrete transcription error. The first exclusion
list contains 80 distinct IDs and the summary called it a list of 69.
A first prototype numbered every paragraph, adding 11,808 and 7,843
tokens to two real summary inputs. I dropped those labels. The candidate
uses existing entry numbers and an exact, unique paragraph prefix.
It copies at most four selections and 1,500 tokens, and rejects missing,
ambiguous and oversized references. In the same replay, the first set
of retained passages added 471 main-context tokens, including all 80 IDs
and their scope. The second set added 337 and included all 60 IDs and
the revised rates. The replay stubs the model's selection and checks the
copying path. Live runs will measure whether the model selects those
passages and whether they help across repeated cells.

The verbatim passage probe is 1224-085752-verbatim-evidence, three cells
per analyst task. The full aa73015 panel remains the comparison for that
probe. I canceled the duplicate targeted aa73015 queue after its first
cell finished to leave room for the panel and the new probe. The single
finished cell validates the live summary path, including three successful
cuts, and gives limited score evidence. The prototype remains under
exp/prototypes while the workspace strategy stays on aa73015.

One remaining miss in the validated analyst cell illustrates a different
failure. In analyst-s2-r2 Q022 asked for the difference from the answer
given to Q009. Snapshot 56 contained both the reported 269353.09 and the
later recalculation of 266810.49, clearly labeled in summary 2. The
agent computed the correct new value (237139.93), then subtracted the
recalculation. The issue was the choice of reference value. Copying more
source text would not by itself resolve this miss. The exact-passage
probe seeks to address observed omissions and transcription errors.
The reproducible check is in research/replay_verbatim.py.

At the 09:12 UTC checkpoint, exp board showed aa73015 at +0.202
[+0.179, +0.214] and 0.69x baseline cost on analyst-s2. This uses two
candidate runs on one of the eight tasks. It is not a panel conclusion.
The six verbatim cells were still waiting for shared slots. The two
live job snapshots and the replay identify the remaining verification
without requiring a change to strategy.py.

## Cost of large tool outputs in coding summaries

While the verbatim probe waits for slots, I measured archived text in
three live coding cells at aa73015. The first SQLGlot backlog archive has
32,915 text tokens, with 25,302 in its three largest search and file-read
results. The first TOMLKit backlog archive has 44,321 text tokens, with
11,906 in one combined test and discovery result. Whole-result duplication
is rare across the sampled coding archives. Deduplicating identical
outputs would save at most 456 tokens in any of those archives.

I will replay a single change to the summary input. For text-only tool
results longer than 4,096 tokens, show the beginning, end, and smaller
interior excerpts. This tests whether useful cues and chronological
evidence survive when the large tool results occupy less of the summary
input. Full tool results remain in the original archive for recall.
The first test measures input reduction and exact retention of messages
and short results. A live comparison would be needed to assess whether
the missing lines matter for score.

The replay across ten coding archives saved 42,007 of 403,876
summary-input text tokens (10.4%). It preserved media, short outputs,
user and assistant messages, and both ends of sampled outputs.
In TOMLKit's first archive, the missing-fixture collection failure,
52-pass test result, and recursion diagnostics still reached the summary
input. In SQLGlot's first backlog archive, the sampler cut the sole
`ARRAY_INTERSECT` occurrence. The live summary had cited that existing
mapping as the implementation lead for ticket T28. This is direct
evidence of losing useful source material, though the score impact is
unmeasured. The gain applies to summary input only. For scale, six
summary calls accounted for $0.0188 of $0.2883 in the completed whole-turn
SQLGlot backlog cell. I deferred the sampling prototype and left the
existing panel and verbatim probe in the queue. The replay is
research/replay_tool_excerpts.py and the prototype is in
exp/prototypes/tool-excerpts.py.

When the whole-turn SQLGlot backlog mechanism run finished, exp board
reported +0.101 [+0.032, +0.167] and 0.54x baseline cost over three
tasks for 352a32b. Each task had one completed run. At this checkpoint
aa73015 still had two scored analyst-s2 cells, with the other seven
tasks awaiting scores. These intervals cover different task sets.

## Replaying omissions and checking coding handoffs

In validated-summary-panel/analyst-s2-r3, summary 3 described both fraud
exclusions, gave the first list as 75 IDs rather than 80, and quoted two
IDs from the second list. Snapshots 62 and 65 had 0/80 and 2/60 IDs in
message text. The same snapshots included both complete lists in earlier
tool-call arguments. I initially counted message text alone. The full
snapshot shows that the verbatim probe tests whether the agent finds and
uses the rules and values when they are presented together. The older
commands already provide a source for the values if the agent finds them.

The agent omitted the exclusion filter on Q025 and Q026. The replay in
research/replay_analyst_exclusions.py reproduced both answers from the
recorded filters. Adding the union of the two archived lists, with the
other filters unchanged, changed Q025 from 371862.17 to the expected
366494.47 and Q026 from 1254 to the expected 1234. The same revision's r1
applied all 140 IDs and got both right. In Q014, both misses used a fixed
168-hour window that crossed the New York daylight saving transition.
Both already applied the first list. The successful repeat filtered by
local calendar date. Use Q025 and Q026 to check the verbatim mechanism.

The first finished aa73015 SQLGlot backlog cell delivered all nine user
operations with five cuts. The repeat review requests were explicit.
Summary 4 kept the T06 smoke result `SAFE_CAST(x AS NUMERIC)` and marked
the probe successful. The grade showed that the code stripped ordinary
type parameters but lost the wide numeric range. Summary 4 also kept the
Databricks `MERGE` edit while the original pinned T11 request still
specified strict unsupported-writer handling. Summary 5 noted the legacy
`OPTIMIZE FULL` expectation conflict. The grader additionally found
ZORDER column and invalid-clause cases outside the smoke coverage. If this
pattern recurs across coding repeats, a handoff that records precisely
what each probe verified could help later reviews target uncovered cases.
These trajectories do not establish that a cut caused the coding misses.

At 09:32 UTC, exp board showed aa73015 at +0.079 [-0.062, +0.202]
and 0.44x baseline cost across two tasks. d4d8d46 was at +0.291
[+0.129, +0.436] and 0.93x across five tasks, with at least one run per
task. Their only common scored task was analyst-s2. 352a32b and aa73015
overlapped on two tasks. Applying the board's bootstrap to those paired
task means gave +0.011 [-0.062, +0.107] for aa73015 minus 352a32b. The
validated revision remains in strategy.py while broader results arrive.
It passed check-strategy on 80 synthetic requests. The repeated verbatim
probe was still queued with all 20 slots occupied.

The 352a32b GUI mechanism cell also finished. It delivered 40/40 operations
through six cuts, scored 0.9737 at $0.3769 and answered all 11 questions.
The lone missed edit and the unrequested edit were the same action.
Request 37 referred to “the customer from request 8.” The agent selected
Maple Dental (C1126). Request 8 named Oak & Supply (C1095). Summary 2
preserved the original Oak & Supply action, customer ID, and confirmed
save, but dropped the request number. Summary 5 kept Maple Dental's
city answer and used a request number for a different Oak & Supply edit.
Request 37 proceeded without recall. This gives a concrete follow-up
mechanism for screenshot and other multi-turn tasks. Ask the summarizer
to retain user-supplied reference labels with the affected entity and
action. Then check the mapping in the forwarded summary and the entity
the agent selects. This GUI cell is outside the eight-task score panel.

## Guide image recall with nearby transcript evidence

The same GUI run asked `query_memory` for Copper Outfitters’ tier before
Request 3. It selected the correct archive and the recall completion
reported insufficient evidence. The agent ultimately answered Bronze
correctly. Screenshots 0015–0017 show Bronze on the customer list, edit
form, and open tier menu. They survive in archive 1 as images 127.1,
136.1 and 145.1. Replaying recall with the cell's declared counter selects
six later images (207.1 through 251.1). The query ranks matching messages
highly, while the image-only tool results tie on their generic text and
are selected newest first.

I will replay weighting a media item by the strongest query match in its
user turn and by nearby matching transcript entries. Exact references
will retain priority. I expect the six input slots to contain before- and
after-edit evidence for Request 3 at the same image cost. Check a second
entity and a neighboring request in the same archive so the replay also
tests how ranking behaves when a related request is present.

The candidate used six images in every replay, still charging 8,268
estimated media tokens. Its Request 3 recall selected images 127.1
and 145.1, which show Bronze, and later images 154.1 and 163.1, which
show the change to Silver. It also selected a legible before-edit
image for Silver Dental in archive 1, Blue & Labs in archive 3 and
Golden Works in archive 4. Baseline recall omitted those four pieces
of evidence. The exact attachment reference, a query with no matches,
and the ordinary compression input passed their regression checks.
This verifies selection of evidence. Whether the recall model reads
it correctly is the next live check.

The prototype is `exp/prototypes/visual-recall.py` and the reproducible
diff against aa73015 is `research/visual_recall.patch`. It passed
`check-strategy` on 80 synthetic requests. The live GUI mechanism job
is `1224-094048-visual-recall-ranking`. Check the query, attachments and
answer if the model requests memory. The earlier GUI cell answered
Q010 correctly despite the recall response, so the grader alone would
miss the effect. A single GUI result does not rank the candidate.

At 09:40 UTC the board showed aa73015 at +0.053 [-0.042, +0.171]
and 0.50x baseline cost across three tasks. d4d8d46 remained at
+0.292 [+0.127, +0.447] and 0.95x across five tasks. The first new
aa73015 analyst-s1 repeat added a third shared task with 352a32b.
The first verbatim analyst-s2 cell started, with no scored results
for that candidate yet. The deliverable is aa73015.

## Give later cuts the earlier working summaries

In validated-summary-panel/analyst-s1-r2, the kickoff set the date basis
to UTC. Finance changed it to New York local dates in Q003. Summary 1
preserved the correction and the scripts used New York through Q020.
After the next cut, summary 2 said UTC superseded the local-date scripts.
Snapshot 48 contains both conflicting summaries. The summary call saw
the kickoff excerpt and archived scripts. The original correction was
already in archive 1, and the strategy only passes earlier summaries to
the model when merging them. The agent subsequently used UTC in Q022,
Q023, Q024 and Q026–Q029, and reused a UTC calculation on Q025.

I will replay giving the summarizer bounded excerpts from the earlier
summaries that remain in the main prompt. Include them as chronological
evidence and ask the summarizer to tie changes to user corrections or
observed outcomes. This should make the original date rule and its
superseding correction visible on the same call and avoid reintroducing
superseded rules. The new summary should describe the archived segment
with the earlier summaries available for reference. Compare how a date
filter replay changes the wrong answers, then check the new summary in
repeated live cells. The extra input tokens are capped and measured.

The replay reproduced all eight recorded misses. Changing just the date
basis fixed Q022–Q027. Q028 and Q029 still differed from the expected
answers with the same filters and rates. The summary-input replay restored
the Finance correction for 761 additional input tokens. It captured the
prompt with a stub completion. The prototype passed check-strategy, and
the three-repeat analyst-s1 mechanism job is 1224-095119-summary-history.
Check whether later summaries recognize the correction, whether their
scripts use New York dates, and whether the six targeted answers improve.
The replay and the reproducible diff are under research/.

The first live verbatim cell (analyst-s2-r3) answered Q025 and Q026
correctly. None of its three summaries included the candidate's verbatim
excerpts. In codex-turn-0023.jsonl the agent wrote a temporary script
with both exclusion lists (140 IDs), then reused its filters for both
questions. The mechanism for this success was reuse of the saved script.
The other five repeats remain pending. At this checkpoint the verbatim
row was +0.202 [+0.179, +0.214] at 0.68x baseline cost on one task with
one candidate run. The interval samples baseline variability and has
one candidate observation.

At 09:51 UTC aa73015 remained at +0.053 [-0.042, +0.171] and 0.50x
baseline cost across three tasks. d4d8d46 was +0.312 [+0.165, +0.449]
at 0.85x across six tasks. Applying the board's paired bootstrap to the
two shared analyst tasks gave +0.004 [-0.150, +0.190] for aa73015 minus
d4d8d46. The aa73015 panel includes more coding trials in progress.
The workspace deliverable is aa73015.

## Attribute coding costs and check live passage selection

Two completed d4d8d46 TOMLKit CI cells each cleared the checks for 13 of
the 14 tickets and scored 0.9318. Both missed T03. The shipped ACM panel
scores ranged from 0.3985 to 0.5609. The candidate cells cost $0.4880 and
$0.4919, including $0.0247 and $0.0227 for strategy calls. In the outgoing
request traces, 94.4% and 91.8% of uncached input tokens landed outside
the initial request, the cuts and the three requests immediately following
each cut. At a cut the two runs spent 2.0% of uncached input each, with
a further 3.3% and 6.0% in the next three requests. Ordinary requests
preserved the shared prefix apart from their last two items. The CI runs
also generated 113K and 132K agent output tokens versus 33K–44K for the
shipped runs. Changes limited to summary input or the moment of compaction
address a small share of the observed CI cost. The trace audit is in
research/audit_cut_cost.py. It attributes tokens by request position and
does not infer why the upstream missed a cache hit.

The newly finished aa73015 TOMLKit backlog cell and all three d4d8d46
repeats completed 50 operations. The new cell used 324 successful main
requests, versus 448 in d4d8d46-r3, with prices of $0.3073 and $0.3828.
This is a trace-level cost comparison. The older version and aa73015
now overlap on both analyst tasks and this coding task. At 10:05 UTC
the paired bootstrap on those three tasks was -0.022 [-0.174, +0.123]
for aa73015 minus d4d8d46. Relative to shipped ACM, exp board reported
+0.118 [-0.073, +0.337] at 0.48x across four tasks for aa73015 and
+0.312 [+0.160, +0.440] at 0.86x across six tasks for d4d8d46. The
shared-task interval still includes zero. Keep aa73015 for this checkpoint.

The second scored analyst-s1 cell of aa73015 reproduced the date-rule
failure. Its first summary described Finance's correction and its later
summaries promoted UTC again. It missed all six targeted questions.
The first verbatim analyst-s1 cell also missed all six and had the same
reversal. Two summary-history trials have started. They will check whether
giving the later cut the first summary corrects the reversal.

The verbatim analyst-s1 cell made three raw KEEP requests. For the two
fraud lists the model supplied entry numbers one greater than the exact
source, asked for just the directive paragraph and, in one case, exceeded
the prefix limit. The strategy forwarded no excerpts. Resolving each
unique source prefix to its actual user entry and selecting two paragraphs
in replay copied the full lists of 80 and 60. That identifies three
separate requirements for a usable selector. At this checkpoint exp
board reports +0.051 [-0.100, +0.208] at 0.78x across two analyst tasks
for verbatim, with one scored repeat on each. Additional repeats and the
summary-history trials take priority over promoting a selector change.

## Replay the model's original passage selections

The two exclusion-list selections already contain exact source prefixes.
The failures were in locating the source and including the adjoining
list. I will test a prototype that accepts a longer exact prefix, tries
the reported entry first and falls back only to a unique exact match in
archived user text. When a single selected paragraph ends in a colon
and introduces a separate multiline block, copy both under the existing
budget. Replay the original model replies byte for byte. The first and
second lists should survive without requiring the model to repair its
entry numbers or paragraph counts. Ambiguous, non-user, and oversized
sources should continue to be rejected.

Replaying the three raw completions from verbatim analyst-s1-r2
recovered all 80 IDs in archive 2 and all 60 in archive 3 from the
original model selections. The quoted sections cost 374 and 345 tokens,
respectively. The earlier resolver emitted no excerpts from these replies.
The prototype also rejected ambiguous, tool-only and oversized sources
and passed check-strategy. The patch in research/verbatim_resolver.patch
applies to the saved strategy from job 1224-085752-verbatim-evidence.
This was an offline copy-path replay. No live scores exist for the patch.

## Select the first version with full panel coverage

At 10:18 UTC, d4d8d46 covered all eight panel tasks. Exp board showed a
score gain of +0.239 [+0.089, +0.374] at 0.80x shipped ACM cost.
The aa73015 panel covered five tasks and showed +0.176 [ -0.010, +0.367 ]
at 0.63x. I restored the d4d8d46 implementation to strategy.py as the
version with a confirmed full-panel gain and verified it on 80 synthetic
requests with check-strategy. Coverage has uneven repeats, and all three
d4d8d46 SQLGlot long-backlog cells timed out after delivering one of nine
operations. The Relay logs record upstream throttling and service errors
in those runs. The full-panel estimate includes the timeout scores. The
running aa73015 experiments use their own saved snapshot.

The earlier-summary prototype kept the New York correction in three
later summary outputs across two live cells. The raw requests included
the earlier summaries, and the second and third summaries of r1 cited
summary 1 as the source of the correction. The two completed cells
answered 11 of the 12 targeted questions correctly. The three scored
aa73015 analyst-s1 runs missed all six target questions. The prototype's
one-task board result after two repeats was +0.167 [+0.133, +0.200]
at 1.55x shipped ACM cost. The strategy calls cost $0.0199 and $0.0166.
The higher-cost run had 1.84M uncached agent input tokens versus 0.26M
in the other. The third repeat is in progress.

## Extend the earlier-summary evaluation across the panel

The expensive analyst-s1 repeat had a 55.5% token cache-hit rate before
its first cut and 47.2% overall. The cheaper repeat was at 94.3% before
its first cut and 92.8% overall. The expensive repeat spent 83.3% of its
uncached input outside the initial request, cut requests and the next
three requests after each cut. The two cells ran on different logins.
Ordinary requests in both maintained their established prefixes. The
cache gap precedes the mechanism that sends prior summaries to later cuts.
Retain both cells in the cost estimate.

The two completed cells answered 11 of 12 target questions, and the later
summaries directly preserved the correction from the earlier summaries.
I will evaluate the same file on the seven remaining panel tasks with two
repeats each. The existing three analyst-s1 runs supply the eighth task.
This checks transfer to coding and measures the cost across task types.
Use the paired score intervals and cost from exp board for promotion.

The seven-task extension is job 1224-102208-summary-history-panel. It
shares the exact strategy snapshot and board key `2fffa34f` with the
analyst-s1 mechanism job. All 14 extension cells were queued at 10:23
UTC. At that checkpoint d4d8d46 was still the current strategy with
+0.239 [+0.089, +0.374] at 0.80x across all eight tasks. The aa73015
panel was at +0.179 [-0.004, +0.367] at 0.63x across five tasks.

The second finished verbatim analyst-s2 run answered Q025 and Q026
correctly. Two of its summaries included exact excerpts, with zero
customer IDs in those passages. This gives live evidence that copying
can run, while the broader exclusion-list selection mechanism remains
unverified in that run. The original verbatim trials continue.

## Check the live mechanisms against the panel results

The bounded and validated revisions now share five scored tasks. Applying
the board's paired bootstrap to that overlap gives +0.048
[-0.080, +0.163] for aa73015 minus d4d8d46, at 0.96x the bounded revision's
cost. The three bounded SQLGlot long-backlog cells each saw 197–214
upstream 429 responses, 5–7 upstream 503 responses, and 35–42 minutes
of logged retry delays. All ran on the same login, delivered one of
nine operations, and timed out. The validated cells used the other
login, recorded only HTTP 200 responses, and delivered all nine
operations in 38–44 minutes. Both revisions completed their first
cuts before any 429s. The bounded first summaries each described the
backlog as truncated, while the validated summaries identified it as
retained. That verifies a handoff difference. Login and backend also
varied, so the completion-time difference cannot be attributed to the
handoff alone. Both sides remain in the board comparison.

The completed bounded trajectories contained 11 short answers to old
questions in place of summaries across 152 recorded archives. All 11
were in analyst cells. The completed validated trajectories contained
zero such answers across 49 recorded archives. Counts use unique
summary IDs in Relay events. The third earlier-summary probe also
kept the New York date basis in summaries 2 and 3. Replaying the
4,000-token earlier-summary input cap on saved validated coding cuts
showed that the oldest summary first drops out at SQLGlot sequential
cut 7 and long-backlog cut 5 in those two cells. The full summaries
are still visible to the agent at those cuts. I have yet to identify
a downstream coding mistake caused by that limit.

The verbatim analyst-s1-r3 trajectory copied the complete 80- and
60-ID lists into summaries 2 and 3. Its final commands for Q022–Q027
included all 140 IDs and used New York dates. All six answers passed.
The prior summary also carried the date correction, so the score
does not isolate the effect of copying. At this checkpoint the
verbatim version's two-task board estimate was +0.126
[-0.025, +0.208] at 1.40x shipped ACM cost. The successful replay of
the selector and this live copy are mechanism evidence. The full
panel strategy selection remains d4d8d46.

## Complete the analyst mechanism checks

All three earlier-summary analyst-s1 repeats completed. The agent
answered 17 of 18 target questions correctly, versus zero of 18
for aa73015. All three repeats' later summaries kept the New York
date basis. Exp board gives +0.178 [+0.133, +0.200] at 1.29x shipped
ACM cost on analyst-s1. Applying the same bootstrap against d4d8d46
on that task gives +0.078 [-0.022, +0.203]. The broader extension has
started coding and analyst-s2 cells, with results pending.

All six original verbatim cells completed. The board gives +0.112
[-0.039, +0.208] at 1.26x shipped ACM cost across the two analyst tasks.
Eight of 19 summaries included verbatim excerpts and one cell received
both complete ID lists in excerpts. Replaying the accepted model
completions from all six cells with the revised resolver increased
excerpt coverage to 12 of 19 summaries. Both lists would have reached
the agent in two additional cells, analyst-s1-r2 and analyst-s2-r1.
The replay also shows one cell emitted zero KEEP requests and had
zero excerpts under both resolvers. The replay script is
research/replay_verbatim_selections.py. This checks what gets copied.
The revised resolver's effect on live answers remains unmeasured.

The three expensive runs across both prototype jobs had 34–47% cache
hit rates and ran on one login. The other six had 91–93% hit rates and
ran on the other login. All runs remain in the board cost estimates.
At 10:34 UTC, d4d8d46 remained at +0.239 [+0.089, +0.374] at 0.80x cost
with eight-task coverage and was the selected deliverable.

## Trace earlier summaries through the first coding cuts

In the earlier-summary panel's SQLGlot long-backlog repeat 2,
the second summary call received 688 tokens from summary 1. The
repository's lack of Git metadata appeared in those tokens and was
absent from the retained request excerpts and the newly archived
transcript. The next summary repeated the fact and cited summary 1.
It also cited the earlier Teradata parser location. In the sequential
SQLGlot repeat 2, the second call received 483 earlier-summary tokens.
The long-backlog output confirms the summarizer used the supplied
history. Both cells had already recorded upstream 429 responses before
their second cut. Their scores and the effect on subsequent work are
pending.

I also inspected four live summary merges in the bounded revision.
Each names the earlier archive IDs. For Pint backlog repeat 1, summary
14 merges 13 previous summaries. It carries the active T19 edits and
the immediately preceding test results, and omits the labels from
T01–T18. No recall result appeared in the merge event records. This
shows the depth of the reduction in visible evidence. A concrete
downstream error tied to the merge remains unverified.

At 10:41 UTC, the validated revision reached six tasks and a board
estimate of +0.185 [+0.027, +0.340] at 0.65x shipped ACM cost. On the
same six tasks, its difference against d4d8d46 was -0.004
[-0.145, +0.134], with a cost ratio of 0.78x. The bounded revision
remains selected with a positive interval across the full panel.

## Follow the Pint merge into tests and recall

In Pint backlog repeat 1, snapshots 337 and 338 show 13 summaries
replaced by summary 14, with the forwarded context dropping from
36,946 to 7,507 tokens. Summary 11 described the T16 timedelta
arithmetic change and its focused test. The merged summary kept the
runtime conversion to float seconds, the active T19 typing changes,
and the pending checks. The agent finished the T19 edits and reported
a focused suite result of 554 passed and 2 skipped. It ran that suite
twice after editing and reported that Pyright was unavailable. This
trajectory shows continuity through the merge for the active task.
The broader consequences for the earlier tickets remain unverified.

I also replayed recall with a stub that captured the selected evidence.
Asking archive 14 for the exact T16 test output supplied the older
summary's reference to entries 127–145 in archive 11. Asking archive
11 supplied the original tool result, `4 passed, 551 deselected`.
The agent made neither recall call in the observed T19 turn. This
confirms that a merged archive gives access to earlier summaries and
that exact evidence is available through their original archive IDs.
The trace has yet to show a failure that would justify changing recall.

The first analyst-s2 cell in the earlier-summary extension finished.
Exp board now reports +0.208 [+0.156, +0.244] at 0.99x shipped ACM
cost across the two analyst tasks. The second task has one scored
repeat, and coding scores are pending. The bounded revision remains
the workspace deliverable at +0.239 [+0.089, +0.374] and 0.80x shipped
ACM cost across all eight tasks.

## Trace the late analyst exclusions to their sources

In the earlier-summary analyst-s2 repeat 2, snapshots 60 and 62 show
all 140 exclusions in prior tool calls. The retained Q019 message
contains the second batch of 60. The visible summaries name both
batches, contain two IDs from the first batch, and keep the New York
date basis. The Q025 and Q026 commands on agent turns 30 and 31 apply
both complete lists and return 366494.47 and 1234. Q014 also passes.
Its first snapshot, 36, still contains the original 80-ID directive,
and its commands use local calendar dates and all 80 IDs.

I checked the first Q025 and Q026 snapshots in ten completed long
analyst-s2 repeats across the bounded, validated, verbatim, and
earlier-summary revisions. Eight expose all 140 IDs in prior tool
calls at both questions. The bounded repeat 2 and validated repeat 3
omit the exclusion filter despite that visibility and miss both
questions. The bounded repeat 3 uses all 140 IDs and UTC dates and
misses both. The verbatim repeat 1 executes both queries with 139 IDs.
Replaying its Q026 query with the one missing ID restores the expected
count of 1234 from 1235. The verbatim repeat 2 reads all 80 IDs from
`calc_q010.py`, adds the second list, and answers both correctly.
These trajectories suggest that a summary's reference to a reusable
script can matter as much as preserving the data. The earlier-summary
cell's passes show that the agent applied the full lists available in
its prior tool calls and user messages.

Q002, Q004, Q013, Q017, and Q020 missed in every one of the ten
repeats. Q002 and Q004 precede the first cut in the earlier-summary
cell. Replaying its recorded calculations reproduced four of those
five mismatches. For the replayed queries, changing the email-domain
test to match only exact domains and dot-delimited subdomains changed
zero selected rows. Those discrepancies remain unexplained.

At 10:50 UTC, exp board put d4d8d46 at +0.239 [+0.087, +0.382]
at 0.78x shipped ACM cost across all eight tasks, with at least two
scored repeats each. The validated revision aa73015 was at +0.219
[+0.070, +0.360] at 0.66x across seven tasks. The board's bootstrap
on the seven shared tasks gave aa73015 minus d4d8d46 as +0.007
[-0.112, +0.118] at 0.79x the bounded revision's cost. These results
include the SQLGlot timeouts on both sides. The earlier-summary
revision was at +0.208 [+0.156, +0.244] at 0.99x across the two
analyst tasks, with coding results pending. Keep d4d8d46 in
`strategy.py` pending broader results. It passed `check-strategy`
on 80 synthetic requests.

## Check what coding summaries carry across cuts

In earlier-summary SQLGlot sequential repeat 2, snapshots 70 and 78
show summaries 3 and 4 retaining the fact that the checkout lacks
Git metadata. Both cite summary 2. I reconstructed the earlier-summary
input from the saved snapshots with the cell's configured token
counter. It contributes 1,415 and 2,206 tokens at those two cuts.
The exact `Git metadata` phrase occurs in those excerpts and neither
new archive. Summary 4 also keeps the missing DuckDB package, but
leaves out the earlier unit suite's missing `setuptools` import and
test count. Summary 3 still supplies those details in snapshot 78.
This verifies that later summarizers use earlier notes and carry
forward selected environmental constraints. The resulting effect on
repeated work remains unmeasured.

In TOMLKit CI repeat 1, the second cut drops the forwarded context
from 59,546 to 20,429 tokens between snapshots 135 and 136. Summary 2
names the exact T06 test that failed after a broad newline change,
records the failing assertion, and suggests narrowing the change.
The full failing result is also present in a retained tool message.
The cut happens during T08, after the agent narrowed the T06 fix,
passed both focused tests and all 349 available local tests, and
received the T06 CI report of 1/1 passing. Snapshot 136 exposes the
older failure and the subsequent success together. The summary
describes the archive boundary, which falls during T06, and arrives
too late to have influenced the repair.

That same summary says CI passed for T01–T05. The last recorded T02
CI report in archive 2 was 1/4 passing. The agent repaired T02 during
T03 and subsequently recorded four focused local passes and 346
available-suite passes. I found no subsequent T02 CI report in those
turns. This is a concrete case of a summary overstating the source
of verification. If this recurs, a targeted mechanism check would
test whether the summary preserves the latest external result and the
later local recheck as separate events with their recorded outcomes.

At 10:55 UTC, the board remained at +0.239 [+0.087, +0.382] and
0.78x shipped ACM cost across all eight tasks for d4d8d46. The
earlier-summary coding cells above are still in progress. Keep
d4d8d46 in `strategy.py` and use the running panel for the next
score comparison. The deliverable passed all 80 synthetic requests.

## Replay the TOMLKit verification evidence

I reconstructed the input to the earlier-summary repeat 1's second
summary call from archive 2 and snapshot 136, using the cell's token
counter. The rendered transcript includes the exact external results
for T02 at 1/4, T03 at 0/1, T04 at 1/1, and T05 at 2/2. It also
includes the later T02 local recheck and 346 local passes. The
summary's claim that CI passed every ticket from T01 through T05
contradicts two reports that survived serialization and sampling.
The earlier T06 repair and its local and CI results were in the
retained suffix. I corrected the timeline above after checking the
first forwarded snapshot containing the summary.

I reviewed CI-related claims in the available summaries from nine
TOMLKit CI cells across four revisions. I found no second explicit
claim upgrading a partial CI result to a pass. Bounded repeat 2's
summary 3 keeps the local results and says the earlier T02 CI report
has no successor. Its final grader gives T02 full credit, as it does
for both other bounded repeats, despite initial CI results of 0/4,
1/4, and 2/4. T03 initially gets 0/1 in all three bounded repeats
and earns zero final credit in all three. Later local results and
final grading can diverge from initial CI in either direction. The
replay exposes a summary error, with its effect on subsequent work
still unverified.

At 10:59 UTC, exp board still gave d4d8d46 +0.239 [+0.087, +0.382]
at 0.78x shipped ACM cost across the full panel. The earlier-summary
revision still had two scored tasks and no completed coding cells.
The selected strategy remains d4d8d46.

## Check the first live visual recall

In the visual-ranking cell `1224-094048-visual-recall-ranking`,
the agent queried archive 2 for the pre-edit assignee of Harbor Works
ticket T487 on Q004. Snapshot 326 has an earlier summary naming the
new assignee, Marco. The recall result in snapshot 327 identifies Omar
and cites the pre-edit list at image 202.1 and the later editor at
216.1 and 224.1. I inspected the archived screenshots and confirmed
the cited values. The agent submitted `Q004=Omar;`, which matches the
expected answer.

I replayed the exact query on that saved archive with the cell's
counter. The candidate selected images 8, 185, 193, 202, 216, and 224.
Both d4d8d46 and aa73015 picked 209, 216, 224, 233, 240, and 248.
Each selection costs 8,268 estimated media tokens. The candidate's
list screenshot at 202 identifies the ticket and shows Omar. The
baseline selection includes the same pre-edit value in the editor at
209. Both retain visual evidence for the subsequent change to Marco.
The live call confirms that the recall model extracted and cited the
value. The matched replay gives both selectors sufficient visual
evidence, so this query does not establish an accuracy gain. The
earlier Copper Outfitters replay remains a case where the ranking
restored missing visual evidence. The visual cell is still running
and sits outside the score panel.

At 11:03 UTC, d4d8d46 was at +0.239 [+0.087, +0.382] and 0.78x
shipped ACM cost across eight tasks. With a second scored TOMLKit
backlog repeat, aa73015 was at +0.224 [+0.063, +0.366] and 0.67x
shipped ACM cost across seven tasks. Using the board's bootstrap on
the shared tasks, aa73015 minus d4d8d46 was +0.012 [-0.106, +0.126]
at 0.80x the bounded revision's cost. The earlier-summary version
still had two scored tasks. Keep d4d8d46 in `strategy.py` while the
remaining evaluations run. It passed all 80 synthetic requests.

## Trace a user reference from the active context to its archive

I compared the first forwarded contexts for Requests 10, 26, and 37
in the whole-turn GUI cell `1224-081529-visual-check`. Request 10
arrives in snapshot 168 with the original Request 8 still visible.
By Request 26 in snapshot 374, summary 2 describes the phone edit
and identifies Oak & Supply as C1095, but leaves out its Request 8
label. Summary 3 names Oak & Supply for Request 10, and the agent
still selects the correct customer. At Request 37 in snapshot 514,
both earlier notes remain visible. Summary 5 also records the
Request 26 email change for Oak & Supply and the more recent city
answer for Maple Dental. The agent calls Maple Dental the customer
from Request 8, searches for that name, and updates its tier without
calling recall.

I replayed the current strategy's selector on the saved archives
with the query `Which customer was named in user Request 8? Return
the exact account name and ID.` In archive 2, the original user
message at entry 135 ranks first and the rendered transcript carries
the direct reference to Oak & Supply. In archives 3 and 5, the top
entries instead repeat the Request 8 reference from Requests 10 and
26. Neither of those user messages names the original customer.
The original name is recoverable once the agent picks the source
archive. The observed error occurred before that step, while the
agent was trying to resolve the reference from the working context.

In the running visual-ranking cell, summary 3 explicitly pairs
Request 7 with Maple Farms and Request 8 with Oak & Supply. At
Request 22, snapshot 328 includes the Request 7 mapping and the
agent correctly uses Maple Farms without recall. The visual prototype
does not change the summary prompt, so that contrast is a useful
example of a surviving mapping and cannot be attributed to image
ranking. The later Request 37 comparison is pending.

At 11:06 UTC, the full-panel result for d4d8d46 remains +0.239
[+0.087, +0.382] at 0.78x shipped ACM cost. No version gained panel
coverage in this checkpoint, and the validated revision's direct
comparison still spans zero. D4d8d46 remains in `strategy.py` and
passes 80 synthetic requests.

## Attribute the new Boltons cost spread

The second scored Boltons repeat for aa73015 completed all 30
operations. It cost $0.5384, versus $0.1648 for the other completed
repeat of the same revision. I ran `research/audit_cut_cost.py` on
both trajectories. The expensive run had ten cuts and spent $0.0369
on strategy calls. The cheaper run had four cuts and spent $0.0167
on strategy calls. Both retained stable prefixes on ordinary requests
before the final two shared items. In the expensive run, 87.5% of
uncached input accrued on requests beyond the first request, the cuts,
and the three requests following each cut.

The cache hit rates before the first cut were 45.2% and 96.5%,
respectively. After the first cut they were 53.2% and 96.7%. Relay
logged 51 HTTP 429s, three 503s, and 298 seconds of retry delays for
the expensive run. The cheaper run logged only HTTP 200s. The cache
gap precedes compaction and persists on ordinary requests. The extra
summary calls account for $0.0202 of the $0.3736 cost difference.
Both cells remain in the board estimate.

At 11:08 UTC, `exp board` gave aa73015 +0.226 [+0.073, +0.371]
at 0.75x shipped ACM cost across seven tasks. The shared-task
bootstrap gave aa73015 minus d4d8d46 as +0.015 [-0.106, +0.126]
at 0.90x the bounded revision's cost, up from 0.80x at the previous
checkpoint. d4d8d46 remained at +0.239 [+0.087, +0.382] at 0.78x
shipped ACM cost across all eight tasks and remains in `strategy.py`.
The running visual cell had completed Request 25. Request 26 and the
later Request 37 comparison are pending.

## Complete the bounded panel and check the first coding result

The bounded panel completed all 24 cells. Pint repeat 1 timed out
after 25 of 50 delivered operations and cost $1.1670. The other two
delivered all 50 operations at $0.3959 and $0.4718. Repeat 1 logged
243 HTTP 429s and 2,142 seconds of retry delays. Cache hits were
55.1% before its first cut and 57.0% afterward, versus at least
94.4% before and 96.8% after in both completed comparisons. In
repeat 1, 88.9% of uncached input came outside the initial request,
the cuts, and the next three requests after each cut. This cost
pattern was already present before the merge examined above. The
timeout and all costs remain in the board interval.

The last validated Boltons repeat showed the same pattern as its
other expensive repeat. It cost $0.5769, with $0.0320 for nine cuts.
It had a 61.7% cache hit rate before its first cut and 52.9% after,
and 90.2% of uncached input came on ordinary requests outside the
immediate cut windows. Relay logged 61 HTTP 429s and 302 seconds of
retry delays. No ordinary request changed the established prefix
before the final two shared items.

The first earlier-summary coding result was TOMLKit CI repeat 2.
It completed 14 of 14 operations with one cut, before T06. T03's
failed CI check was already reported before that cut. T06 and T10
passed their immediate CI checks and received zero final credit.
Both arrived after the sole cut. T13 failed immediate CI with its
request still in the recent context. These traces establish the
timing of the failures. They leave the cause of the final regression
and any effect of the single cut unresolved.

At 11:13 UTC, d4d8d46 was at +0.225 [+0.070, +0.361] at 0.86x
shipped ACM cost, with at least three scored runs on each of the
eight tasks. The validated revision was at +0.245 [+0.077, +0.403]
at 0.87x on seven tasks. On those seven shared tasks its direct
difference was +0.034 [-0.078, +0.128] at 1.05x d4d8d46's cost.
The earlier-summary revision reached three tasks at +0.208
[+0.162, +0.246] and 0.85x shipped cost. Its direct difference
on the shared tasks was -0.009 [-0.271, +0.190] at 0.50x d4d8d46's
cost. Keep d4d8d46 in `strategy.py`. The visual cell reached a
series of upstream 429s after Request 25. Its Request 26 outcome
remains pending.

## Reproduce the late TOMLKit regressions

In the earlier-summary TOMLKit CI repeat 2, the recorded T06 and
T10 commands produced the expected exact strings immediately after
their edits. The final grader shows T06 raising `TypeError` in
`SingleKey(None)` and T10 emitting an extra leading newline. I
traced the intervening edits in the tool calls and ran those same
inputs against a temporary copy of the final package. The final
code reproduced both failures. Undoing only the T14 call to
`_insert_at(..., None, Whitespace(...))` removes the `TypeError`,
but T06 still renders the keys in the wrong order. Removing the
table insertion branch added at T13 restores the exact T06 result.
Restoring the pre-T13 parser guard on the earlier insertion path
then restores the exact T10 result. The same T14 call also explains
the final T13 `TypeError`. Undoing the T13 edits brings back the T13
scope bug, so this replay is causal isolation rather than a package
fix. The original cell files were left intact.

Those regressions are reproducible from code changes made many
turns after the only context cut. The T06 and T10 requests and
their immediate CI passes occurred after that cut, so the cut could
not have dropped those checks. I found no additional cut before
the regressing changes. This trajectory gives no reason to change
the summary mechanism to address these two final failures.

At 11:18 UTC, the validated revision had scored all eight tasks
and stood at +0.265 [+0.116, +0.405] at 0.80x shipped ACM cost.
The direct full-panel comparison with d4d8d46 was +0.040
[-0.059, +0.123] at 0.92x the bounded revision's cost. Some
validated tasks still have only one scored repeat. The earlier-
summary revision reached four tasks at +0.274 [+0.185, +0.391]
at 0.86x shipped cost. Its direct comparison on the four shared
tasks was +0.025 [-0.144, +0.156] at 0.62x the bounded cost.
Keep the fully repeated d4d8d46 in `strategy.py` at +0.225
[+0.070, +0.361] and 0.86x shipped ACM cost. It passed the 80
synthetic requests again.

## Trace reuse of a test command across Boltons cuts

During T11 in earlier-summary Boltons repeat 1, the full suite
could not collect because `namedutils.namedtuple` was still a stub
scheduled for T20. Two attempts to exclude its test module through
pytest flags also hit the collection error. Explicitly passing the
remaining test paths succeeded with 353 passes. Archive 2 contains
the original command, and summary 2 records the exact workaround
and why it was needed.

At T19, snapshots 107, 110, and 111 contain the exact command only
in summary 2. The agent attempted the requested full-suite fallback,
observed the same collection error, and reused the recorded command
without repeating the two failed exclusion approaches. The result
was again 353 passes. The earlier-summary replay also shows the
repository's lack of Git metadata carried through summaries 3 and
4, where the new archives lacked that detail. The successful suite
command was already visible in summary 2 during T19, so its reuse
does not isolate the effect of supplying earlier notes to the
summarizer. The final grader still gave T19 zero credit.

The visual-ranking cell resumed and completed Request 26. In
snapshot 371, summary 3 explicitly pairs Request 8 with Oak &
Supply and records its saved phone edit. The agent selected Oak &
Supply, saved the email change, and made no recall call during
that turn. Both GUI runs handled Request 26 correctly. The later
Request 37 outcome is still pending.

At 11:21 UTC, the earlier-summary revision reached five tasks at
+0.290 [+0.205, +0.388] and 0.73x shipped ACM cost after its first
sequential SQLGlot run. Its direct comparison with d4d8d46 on the
five shared tasks was +0.053 [-0.083, +0.168] at 0.53x the bounded
cost. Against aa73015 on those tasks it was +0.031 [-0.069, +0.150]
at 0.53x the validated cost. The bounded revision remains the
selected deliverable at +0.225 [+0.070, +0.361] across eight tasks
at 0.86x shipped ACM cost. It passed all 80 synthetic requests.

## Replay the second live visual recall

On Q009 in the visual-ranking cell, snapshot 422 shows summary 3
naming Request 14 as unfinished and summary 4 recording the actual
Blue & Labs edit with a screenshot reference. The agent first
queried archive 3. That archive ends before Request 14, and the
recall result in snapshot 423 reports that it lacks the old value.
The agent then queried archive 4, referring to `image 79.1` from
summary 4. The recall result in snapshot 424 cites images 79.1 and
86.1 for Lena and entry 94 for the change to Priya. I inspected
these screenshots and verified the values. The agent submitted the
expected `Q009=Lena;`.

The live query's image reference had no brackets, so it followed
the ordinary ranking path. At the same 8,268 estimated media tokens,
the candidate selects images 63, 71, 79, 86, 94, and 106. The
bounded selector picks 193, 202, 211, 220, 229, and 237, all order
screens. Both selections are unchanged if the query omits the
image reference. Providing `[image 79.1]` instead makes the bounded
selector include the relevant screenshot. This case shows the
ranking recovering the actual evidence the recall model used,
and the first call shows the role of choosing the archive that
contains execution evidence. The earlier GUI run also answered
Q009 correctly. This check establishes a retrieval effect and
leaves its effect on aggregate accuracy open.

At 11:24 UTC, the panel comparisons were unchanged. D4d8d46
remains selected at +0.225 [+0.070, +0.361] across eight tasks
and 0.86x shipped ACM cost. It passed all 80 synthetic requests.

## Make the live visual recall checks reproducible

Added a `--live` replay mode to `research/replay_visual_recall.py`.
It reads the original Q004 and Q009 commands from the saved turns,
checks which archive contains Request 14, and compares selection at
the same media budget. The checks distinguish evidence in each
archive by its local entry number. They also verify that bracketing
the Q009 image reference causes the bounded selector to include it.
Both the original four-case replay and the new live replay passed
on the saved cells. Request 37 remains pending in the live run.

The second validated Pint run completed all 50 operations. At
11:29 UTC, aa73015 was at +0.268 [+0.119, +0.408] at 0.81x shipped
ACM cost. Its direct eight-task comparison with d4d8d46 was +0.044
[-0.055, +0.131] at 0.94x the bounded revision's cost. The earlier-
summary revision's five-task comparison with d4d8d46 still spanned
zero. The fully repeated bounded revision remains selected at
+0.225 [+0.070, +0.361] and 0.86x shipped ACM cost, and passed all
80 synthetic requests.

## Compare sequential SQLGlot under different upstream conditions

The second validated SQLGlot repeat timed out after 18 of 29
operations and cost $1.2149. The first validated repeat finished
all 29 at $0.5145, and the first earlier-summary repeat finished
all 29 at $0.2548. The timed-out run recorded 168 upstream 429s,
four 503s, and 968 seconds of retry delays. Its cache hit rate
was 50.6% before the first cut and 50.1% afterward. The other
validated repeat had 93.7% and 97.0% cache hits in the same phases.
The earlier-summary repeat had 95.4% and 97.7%.

In the timeout, 87.5% of uncached input came on ordinary requests
outside the initial request and the cut windows. The strategy used
$0.0571 for 17 cuts, and ordinary requests kept the established
prefix before the final two shared items. The cache gap was already
visible before compaction. The completed runs earned credit on the
same five tickets after T10, including T28 and T29, which the timed-
out run never received. Across the six scored sequential SQLGlot
runs, retrospective credit over T01–T10 ranged from 3.5 to 5 points.
Those prefix scores still reflect the final package and can be
affected by later edits. The trajectory comparison helps explain
the delivery gap, and all six runs remain in the board estimates.

At 11:31 UTC, aa73015 had at least two scored repeats on all eight
tasks and stood at +0.259 [+0.113, +0.404] and 0.93x shipped ACM
cost. Its direct comparison with d4d8d46 was +0.034 [-0.059, +0.116]
at 1.08x the bounded revision's cost. The earlier-summary revision
remained at five scored tasks. D4d8d46 remains selected at +0.225
[+0.070, +0.361] and 0.86x shipped ACM cost across all eight tasks.

## Isolate the remaining Q014 error in the earlier-summary runs

The first earlier-summary analyst-s2 repeat preserved the New York
date basis in all three summaries and used all 80 applicable
exclusions on Q014. Its reported 1,278 orders came from adding a
168-hour interval to Monday midnight. The New York DST transition
put that endpoint at 01:00 the following Monday. Replaying the same
filters with a midnight calendar endpoint removes 12 orders and
returns the expected 1,266, matching repeat 2's calculation. This
remaining error occurred with the right time zone and full list
available, during implementation of the week boundary.

Both earlier-summary repeats now pass Q025 and Q026. In repeat 1,
snapshots 62 and 64 include both complete lists in earlier tool
calls, with only four of the 140 IDs in message text. Summary 3
understates the first list as 77 IDs. The actual commands apply all
140 IDs and the New York date basis. The snapshot check separates
retaining the governing rule from carrying the full list in prose.

At 11:34 UTC, the board remained at +0.225 [+0.070, +0.361] for
d4d8d46 across all eight tasks at 0.86x shipped ACM cost. The direct
comparison for the earlier-summary version still spans zero across
five scored tasks. The bounded revision remains selected.

## Test unbracketed attachment references

The live Q009 command copied `image 79.1` from summary 4 without
brackets. The bounded selector missed both screenshots showing the
old assignee. Manually bracketing the reference restored screenshot
79.1 in the replay. I will test a narrow parser change on the
bounded revision that accepts unbracketed typed attachment labels.
I expect it to restore the cited screenshot within the same
selection budget, preserve the original bracketed syntax, and
leave the plain-text Q004 query and normal compression unchanged.
Check that the claimed media type matches the archived attachment
and that a bare reference alone still returns the original.

The prototype restores image 79.1 to the Q009 input and keeps the
recall model's selection budget at 8,268 estimated media tokens.
It selects the same six images the bounded revision selects when
given the bracketed reference. The mixed question also forwards
image 79.1 to the agent, adding 1,378 estimated media tokens to
that request. Both reference forms return the original directly
without a model call when the query contains only the reference.
The replay verified type and part checks, deduplication, unchanged
selection for Q004, and unchanged normal compression. The prototype
passed all 80 synthetic requests. Its patch applies to d4d8d46
and is saved in `research/attachment_references.patch`.

This mechanism check covers queries that explicitly cite an image.
It leaves live accuracy and total cost unmeasured. At 11:38 UTC the
board still gave d4d8d46 +0.225 [+0.070, +0.361] at 0.86x shipped
ACM cost across all eight tasks. Keep d4d8d46 in `strategy.py`.

## Replay the evidence for the next GUI undo

After Request 30, the visual-ranking run's archive 5 contains the
earlier Golden Works email edit from Request 18. The previous
address appears in the customer list and edit form at entries 26
and 33. The later form and saved screenshot at entries 41 and 49
show the replacement. I verified the four images. The old address
appears only in the archive's images.

I replayed selection using the Request 31 wording and a shorter
query for the email before Request 18. Both queries produced the
same result at 8,268 estimated media tokens. The visual selector
included all four relevant screenshots. The bounded selector
included entries 189, 197, 205, 214, 221, and 228. This is a
second archive layout for the Golden Works evidence, distinct
from the earlier whole-turn run where the agent successfully
undid the edit. The live Request 31 outcome is pending.

At 11:41 UTC, a second Boltons repeat brought the earlier-summary
revision to +0.283 [+0.203, +0.367] at 0.73x shipped ACM cost on
five tasks. Its direct comparison with d4d8d46 was +0.046
[-0.099, +0.159] at 0.53x the bounded revision's cost. The full
eight-task result for d4d8d46 remains +0.225 [+0.070, +0.361] at
0.86x shipped ACM cost. It remains the selected strategy.

## Separate Pint ticket coverage from final credit

The validated Pint panel has three finished repeats, all with 50
operations delivered. The bounded panel has two completed streams
and one timeout at 25 delivered operations. The board bootstrap on
Pint alone puts validated minus bounded at +0.104
[-0.027, +0.326], including the timeout.

In final grading, the timed-out bounded run earned 13.59 points
on the scored tickets through T25 and zero later. The two bounded
runs with full delivery each earned 12.09 through T25 and 14.50
later. The validated runs earned 10.59–12.34 through T25 and
14.00–15.50 later. This descriptive split locates most of the
aggregate Pint difference in the timeout's missing second half.
The grades reflect final package state, so the early-ticket points
also include any effect from later edits. The board retains all runs.

At 11:43 UTC, validated scored +0.257 [+0.104, +0.400] at 0.93x
shipped ACM cost. Its direct full-panel comparison with d4d8d46
was +0.033 [-0.056, +0.119] at 1.08x the bounded revision's cost.
D4d8d46 remains selected at +0.225 [+0.070, +0.361] across eight
tasks at 0.86x shipped ACM cost. It passed all 80 synthetic
requests. The latest GUI snapshots still show 30 delivered
operations, so the Golden Works undo outcome remains pending.

## Audit cost for unfinished SQLGlot turns and select aa73015

All three bounded SQLGlot backlog runs timed out during their
first agent turn. Their `result.json` files charge for summary
calls and report zero agent tokens. The grader gets the agent's
usage from completed-turn events. Relay nevertheless records
201, 194, and 182 successful ordinary requests in those cells.
Pricing their input alone at the configured fresh and cached rates
adds at least $0.6140, $0.5459, and $0.5303 to the respective run
totals. The estimate excludes model output and any requests without
usage records. The same check found no zero-agent-cost timeout in
the shipped baseline or in aa73015. One other bounded SQLGlot
timeout also recorded less agent cost than its trace input alone.

At 11:48 UTC, the official board put d4d8d46 at +0.225
[+0.070, +0.361] and $0.331 per task. It put aa73015 at +0.257
[+0.104, +0.400] and $0.358 per task. The paired score difference
was +0.033 [-0.056, +0.119]. Adding only the observed input missing
from the three first-turn timeouts raises the bounded estimate to
at least $0.402 per task, compared with $0.384 reported for shipped
ACM. This is a cost audit using the saved trace and board task
weights. The official records and score intervals are intact.

I selected the already evaluated aa73015 for `strategy.py`. The
paired interval leaves the score difference unresolved. The input
audit reverses the apparent bounded cost advantage, and the earlier
mechanism check found that summary validation rejected the one-line
answers that bounded ACM had accepted as memory. The validated
panel has at least two scored repeats per task with three cells
pending. The earlier-summary prototype covers five tasks.

## Reproduce the timeout cost audit

`research/audit_cut_cost.py --prices-from /opt/ar/config.json`
now prints the cost of input tokens observed in successful Relay
responses and the minimum gap above the recorded agent cost. The
audit reproduced the gaps of $0.6140, $0.5459, and $0.5303 for the
three bounded SQLGlot backlog timeouts. In a completed validated
run of the same task, Relay's counts matched the grader exactly:
383,198 fresh and 16,555,915 cached input tokens. The resulting
$0.2039 input estimate fits within the $0.2316 reported agent cost.
This control checks the accounting method against a completed turn.

At 11:50 UTC the validated panel still covered eight tasks with
+0.257 [+0.104, +0.400] at 0.93x the shipped ACM cost reported by
the board. `strategy.py` matches the evaluated aa73015 revision.

## Replay summary validation on the recorded failures

Across the completed bounded panel, 11 of 178 distinct summaries
were one-line replies to old analyst questions. The validated panel
has zero such replies in 132 distinct summaries across 21 scored
cells. The completed earlier-summary cells and analyst-s1 probes
also have zero such replies in 31 summaries. The scan identifies
this specific format of summary failure.

I replayed all 11 bounded replies as first completions to aa73015
on their original archives. The validator rejected each reply and
issued one smaller retry. The retry input was about 23,800 rendered
text tokens in each replay, compared with 40,100–62,400 on the first
attempt. I supplied a known valid block to exercise recovery, then
replayed each case with the invalid reply repeated. The second
invalid result produced archived excerpts in all 11 cases. These
checks verify validation and fallback behavior. Recovery quality on
those inputs would require live model completions.

At 11:53 UTC, `exp board` still put aa73015 at +0.257
[+0.104, +0.400] across all eight tasks at 0.93x the reported
shipped ACM cost. It remains selected in `strategy.py`.

## Verify the Golden Works undo in the completed GUI run

Request 31 reached the visual-ranking run, which queried archive 5
for the exact previous Golden Works email. Relay's forwarded trace
shows the recall answer citing image 33.1 for `ops@goldenworks.com`.
The next UI commands used that value, and the final grader confirms
the restored address. Relay's trace preserves the exchange because
the timeout left the harness's final turn file with usage only.

Replaying the exact live query at 8,268 estimated media tokens
selects entries 10, 19, 26, 33, 49, and 163 with visual ranking.
Entries 26 and 33 show the original value. The selected aa73015
strategy picks 189, 197, 205, 214, 221, and 228. This confirms that
the visual prototype supplied the image cited by the live recall
and that the agent used it in a saved edit.

The GUI cell timed out at 31 of 40 delivered operations, with 157
upstream 429s and 1,338 seconds of logged retry delays. It scored
0.7632 at $1.2682, with all ten delivered questions correct and
19 of 27 final edits correct. Request 37 was beyond the delivered
prefix, so the comparison for that customer reference is unavailable
in this run. This cell sits outside the eight-task panel.

At 11:55 UTC, the validated revision remained at +0.257
[+0.104, +0.400] on the board at 0.93x shipped ACM's reported cost.
`strategy.py` remains at aa73015.

## Check sensitivity to individual panel tasks

Using the board's bootstrap, I omitted one whole task at a time
from the direct comparisons. Every resulting 95% interval still
spanned zero. On the five shared tasks, the earlier-summary revision
led aa73015 by 0.040 on average. Omitting analyst-s1 moved that
estimate to -0.012 [-0.096, +0.056], a sign change consistent with
the large analyst-s1 gain from carrying forward the date correction.
This sensitivity check leaves the full board estimates in place.

I also replayed the earlier-summary input cap on the live sequential
SQLGlot trajectory. At cut 8, snapshot 197 shows seven older
summaries available to the agent. The summarizer's 3,997-token
excerpt carries summaries 2–7 and omits summary 1. Later notes still
supply the repository's lack of Git metadata. Relay events suggest
a similar omission at cut 7 in the long-backlog repeat, where the
first forwarded snapshot for that cut was unavailable. No downstream
failure from the cap has been established.

At 11:58 UTC, the earlier-summary revision still covered five of
eight tasks. `exp board` put aa73015 at +0.257 [+0.104, +0.400]
across all eight tasks at 0.93x reported shipped ACM cost. I kept the
evaluated aa73015 in `strategy.py`.

## Check the completed TOMLKit backlog repeats

All six bounded and validated backlog runs received all 50
operations. The board's bootstrap puts validated minus bounded
at +0.053 [-0.003, +0.103] on this task. All three validated runs
earned full credit for T21, the newline after a dotted inline
table. All three bounded runs earned zero. I compared repeat 2
in each arm. Both received the full T21 request and produced the
expected string during T21. The validated run also caught an
empty-table regression during local testing and narrowed the fix.
A read-only replay against each final package reproduced grading.
The bounded package moved the following scalar ahead of the dotted
entry, while the validated package kept their original order. The
bounded trajectory therefore shows a later regression. Its first
responsible edit remains unverified.

At 12:01 UTC, aa73015 scored +0.260 [+0.115, +0.403] across the
eight-task panel at 0.95x reported shipped ACM cost. Its direct
comparison with d4d8d46 was +0.036 [-0.058, +0.122]. The earlier-
summary revision still covered five tasks. The deliverable remains
the evaluated aa73015.

## Candidate: recover unbracketed attachment references

The GUI trajectory 1224-094048-visual-recall-ranking shows a concrete recall miss. The agent asked for `image 79.1` without brackets while investigating the old assignee. The current selector recognizes only bracketed references, so it did not force the cited screenshot into the recall input. The replay in the prior section shows that accepting the typed `image/file/audio N.M` form restores the intended screenshot within the same six-image budget and keeps the bracketed form working. This is a narrow, protocol-independent change aimed at screenshot sessions and any text that cites archived media without punctuation.

I will first run a mechanism check for parsing, exact media forwarding, mixed textual queries, invalid type or bounds, and ordinary recall ranking. If it passes, I will evaluate the candidate on the full panel with repeats because the panel does not include the GUI seed and the final score effect is uncertain. The candidate should have unchanged non-visual behavior and near-zero cost change.

The attachment candidate mechanism check passed. It accepts bracketed and unbracketed typed references, rejects wrong media types, out-of-range parts and path-like suffixes, deduplicates references, forwards cited media into ranked recall, and leaves the no-media transcript path unchanged. `check-strategy strategy-attachment.py` also passed all 80 synthetic requests. I changed its fingerprint version so stored state cannot be mixed with the new parser. The next step is a repeated panel evaluation to test whether this screenshot-targeted change has any measurable regression or cost impact on the broader tasks.


## Attachment candidate panel result and decision

The unbracketed attachment candidate passed its focused mechanism checks and completed 23 of 24 scheduled panel cells before I cancelled the final Pint cell after the other repeated cells had finished. `exp board` had enough paired runs for all eight tasks and reported a score difference of +0.334 [+.216, +.458] versus the start, above zero. Its reported cost was $1.168 per task, 3.04x aa73015's $0.365. The parser change has no effect on text-only panel inputs and made no additional summarizer calls, so this cost increase is not a mechanism-supported improvement. I did not promote it. `strategy.py` remains aa73015, whose board result is +0.260 [+.115, +.403] at $0.365/task. The GUI replay evidence still supports the parser as a targeted future experiment, but the current panel cost makes it unsuitable as the selected version.

## Narrow summary-history candidate

The validated analyst panel repeatedly missed Q002/Q004/Q013/Q017/Q020 in analyst-s2 and Q004/Q010/Q011/Q014/Q022–Q029 in analyst-s1. Earlier replay traced the analyst-s1 cluster to a corrected New York date basis and revised Finance rates recorded in summary 1, which later summaries sometimes reverted. The summary-history prototype supplied prior summaries and fixed 11 of 12 targeted answers in two analyst cells, but its broad panel was cancelled after four tasks and did not justify promotion. Its 4,000-token cap can omit summary 1 once many newer summaries exist. I will test a narrower handoff that reserves space for the oldest prior summary, then fills remaining space with the newest summaries. The hypothesis is that foundational corrections survive at lower duplication cost, with no change to archive contents or agent-facing context.

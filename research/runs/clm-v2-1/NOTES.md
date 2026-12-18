# Context strategy experiments

## Hypothesis before testing

The reference loses useful detail during manual edits before overflow. In `repo-session-boltons` run 1, turns 33–34 dropped from 45,870 to 15,291 snapshot tokens during ticket T05. Several exact ticket messages disappeared and the replacement included a literal `CTX_TURN` header glued to its text. T03 received zero, and the edit happened after the T03 operation had been delivered. In `maint-pint-backlog` run 1, turns 152–153 dropped from 33,837 to 7,420 snapshot tokens during T09. The corresponding edit reduced 167 items to eight. T09 received partial credit and T10–T11 received zero or little credit. The edit demonstrates how much history disappeared at once. The same run spent six strategy model calls on three overflow recoveries.

In `analyst-s2` run 1, an edit on turn 28 replaced earlier user messages with repeated pointers to a notes file. Q002 and Q004 were already wrong before the edit. Q013, Q017 and Q020 were wrong afterward, so the useful mechanism to test is whether exact definitions, including their effective dates and earlier reported values, remain available across edits. Use the trajectories to establish causality. Screenshot tasks show repeated large cuts. Older screenshots are plausible candidates for archival if the agent can retrieve them without replaying actions.

Change the CLM edit workflow to consolidate stale spans while keeping exact requirements, feedback, and live evidence. Archive original changed blocks so an assistant can recover an exact quote or attachment after a coarse edit. Repair unambiguous known block headers joined to preceding text. Under pressure, reclaim space in a batch by replacing older bulky tool results with recoverable previews, using active results only if needed. On forced recovery, keep the original task and a useful recent tail, and summarize a legal prefix. I expect the targeted checks to show exact facts and media recoverable, complete recent tool exchanges preserved, and fewer repeated overflow edits. The panel should determine whether these changes improve ticket completion and analyst accuracy within the time limit and reduce total token cost.

## Mechanism checks

- Replayed edits using the exact user text from Boltons turns 33–34 and analyst-s2 turns 27–28. The full T03 ticket and analyst message 9 were absent from the reference's post-edit user messages. The new candidate preserved their exact text in its archive even when the edited mirror replaced them with short pointers.
- Synthetic round trips verified continuation after a glued header, user text stability after Relay validation, preservation of the original task and newly appended tool results, attachment export, verbatim overflow output recovery, prefix recovery at a legal tool boundary, and regeneration after an unreadable mirror.
- `check-strategy strategy.py` completed 80 requests reaching about 160K estimated tokens.

## Follow-up hypothesis before testing

The first live run exposed a repair failure. In `analyst-s1-r2`, the assistant intentionally replaced the old span with a working note and incremented the displayed revision while keeping the correct document ID. Relay rejected the edit and rebased the mirror onto the original transcript. Relay had already discarded the working note when the assistant repaired the first line and received a success receipt. Use the document ID to bind the metadata to the snapshot, and retain rejected drafts for repair.

The baseline Boltons run made 52 context-related commands. The Pint backlog made 101, with about 109,000 command characters. Several commands repeatedly enumerated or parsed block headers. A model-chosen bulk edit in the mirror can discard older tool chatter using Relay's legal boundary while retaining exact user turns and assistant answers. It should make common edits shorter and reduce the incentive to delete a whole span. The model can still rewrite or remove individual blocks when it has reason to do so.

The follow-up passed a replay with a valid document ID and an incremented revision, including CRLF normalization. A request to prune across the middle of a tool exchange backed up to a legal boundary. User and assistant text and the complete recent exchange survived. A foreign document ID was refused, and its draft was recoverable. Multi-request edit round trips passed with Relay's OpenAI Responses, Anthropic Messages, and Gemini codecs.

A deterministic pressure replay supplied 75 older lookup results and then 44 further calls. The start strategy changed the prompt in 12 overflow-guard batches and the candidate in 3. Aggregate estimated context size fell from 1,258,665 to 1,180,377 tokens (6.2%). The candidate kept the exact early user correction, the short verified lookup result, and the final lookup result. This measures the guard mechanism without an upstream model or prefix cache.

The remote program-rebuild attempt, `1217-073229-clm-rebuild`, returned `RuntimeError` before any model requests or agent output. The same failure reproduced with unmodified `start_strategy.py` in `1217-073448-rebuild-start-control`. Both jobs stopped before strategy execution on a model request.

## Bulk edit follow-up hypothesis before testing

In the first bulk-edit analyst-s2 run, snapshot 46 removed 66 old tool or reasoning blocks but freed only 8,418 tokens. The run then attempted four more bulk edits at high occupancy, freeing 1,475, 719, 1,369, and zero tokens. The remaining context was mostly material outside the tool-only edit. In the first Tomlkit backlog run with the same strategy, one bulk edit did free 20,010 tokens, so keep the shortcut. Give the assistant an explicit size target and direct it to consolidate older settled user and assistant material after a small high-pressure bulk edit. This should reduce repeated low-gain edits without shortening active tool evidence.

Several analyst-s1 drafts also copied an earlier document ID in a newly created note header. A new note has no original item to bind to, so allow its header to omit the document or carry a copied ID. Continue validating the document ID for retained original blocks and the mirror's first line.

The focused replay confirmed that a low-yield bulk edit at high occupancy receives guidance to consolidate settled discussion and a token target. A new note with a copied document ID applied while a mismatched document still failed the original-block check. The bounded Relay engine also recovered from both a successful summary and a rejected summary request, retaining the original task and fresh tool exchange in each case.

## Edit frequency hypothesis before testing

The bulk-edit SQLGlot long cell (`1217-073645-clm-bulk-panel/maint-sqlglot-b-long-r3`) repeatedly edited around 49,000 of 136,124 tokens. Several consecutive bulk edits freed little or nothing there. It was still on the first operation when its Relay log reached 48 context changes. Move task work ahead of routine editing when there is ample space. Make the halfway nudge informational and have a successful bulk edit below 75% explicitly tell the agent to resume the task. Keep urgent guidance and exact evidence retention at high pressure.

## Forced recovery edge case before testing

Two live bulk-edit recoveries in Tomlkit and SQLGlot left only three conversation items. Their last legal tool groups contained about 26K tokens of reasoning followed by a short tool call and result. The normal 17% recent-tail allowance was smaller than those indivisible groups. The original recovery therefore sent a handoff and omitted the just-requested tool result. On an overflow retry, keep one complete latest group when it is too large for the normal allowance but fits comfortably after prefix compaction. Preserve the original task and bound the size of the handoff.

Replaying the exact requests through bounded Relay with a stub model verified the change. The old version omitted the latest result in both runs. The revised version retained both calls and results along with their reasoning, with valid protocol boundaries. The forwarded contexts were about 36K and 41K tokens. The number of stub summary requests stayed the same in each replay.

## Live experiment jobs

| Candidate | Job | Coverage |
|---|---|---|
| `8ce59ee172` | `1217-072650-clm-recoverable` | Eight-task panel, three repeats |
| `c5fc3854e4` | `1217-073157-clm-bulk-edit`, `1217-073645-clm-bulk-panel`, `1217-073646-clm-bulk-panel-third` | Eight-task panel, three repeats in all, plus two GUI runs |
| `2588217376` | `1217-074716-clm-edit-target`, `1217-074716-clm-edit-target-ci` | Two analyst-s2 and one CI-feedback run |
| `7c7c526ec2` | `1217-080506-clm-edit-pacing` | One SQLGlot long run and one analyst-s2 run |
| `3fadbc0` | Bounded replays of the recorded live overflows | Recovery behavior with the original contexts and a stub model |

In the first panel candidate, analyst-s1 stayed at 0.778 over three runs and analyst-s2 rose from 0.702 to 0.786. Analyst-s2 answers Q021, Q022, and Q025 went from one to three correct runs each. Q027 went from two to three. The exact quantity cutoff correction was already visible in one reference run with wrong answers, so retention of that sentence alone cannot explain the score difference. Candidate runs also retained or restated the working definitions and earlier reported values. These analyst results are part of the ongoing paired comparison.

## Handoff at the budget wall before testing

Bulk-edit analyst-s1 run 1 stopped at 25 of 34 operations with a budget-wall termination at 129,167 snapshot tokens. Twice the agent replaced the mirror with useful running notes and left a previously used `CTX_PRUNE` line at the top. Both drafts were rejected because they contained prose instead of block headers. The shortcut has nothing to trim in a prose handoff, so preserve the original CLM plain-text edit behavior. Set aside at least one-sixteenth of the reported window so the guard can act before a large tool result or accounting difference consumes the remainder.

The exact first rejected draft was replayed with the current document binding. The earlier version preserved the whole 125K-token synthetic history after rejection. The new version accepted the running notes, kept the original task, archived the replaced exact user rule, and reduced the estimated context to about 15.6K tokens. Bounded overflow replays and the three-codec edit round trips still pass.

## Screenshot trial

The first completed GUI bulk-edit cell (`gui-s1-r2`) scored 1.000 with all 27 state changes and 11 answers correct. The single reference run scored 0.921, with state changes 7, 20, and 37 incorrect. The candidate spent $0.656 versus $0.464. It exported 114 PNGs and made eight archive lookups late in the session, including searches for the instructions behind earlier requests. Earlier questions were already strong on the reference, so the grade difference in this run came from completed state changes. The candidate issued 90 context-related commands compared with 49 in the reference. This supports both keeping the archive accessible and reducing unnecessary edits under low pressure.

The prose-handoff candidate (`26ad48db3f`) has a focused live analyst cell, `1217-083632-clm-prose-handoff`, and three focused coding cells, `1217-091342-clm-final-coding`. These runs measure the latest file with the smaller working limit and overflow-tail fix included.

The second GUI bulk-edit cell also scored 1.000. Mean cost across the two GUI runs was $0.629 versus $0.464 for the one reference run. The low-gain guidance follow-up averaged 0.804 and $0.129 on two analyst-s2 runs. The initial bulk-edit candidate averaged 0.798 and $0.163 on the same task over three runs. The follow-up deltas are based on the focused experiments.

The prose-handoff follow-up delivered every analyst-s1 operation and scored 0.533. Its cut from about 126K to 18K estimated tokens left a handoff with a pointer to a fraud list and a reference to later exchange-rate revisions. It did not carry the exact list and revised rates into the live handoff. The agent searched the archive before answering. Errors were concentrated after the cut. This exposes the cost of a coarse handoff even when all original text is recoverable in principle.

## Selected strategy and complete panel

`strategy.py` is the byte-for-byte recoverable-archive candidate from `8ce59ee172`. The `1217-072650-clm-recoverable` job completed all 24 cells. The paired mean score was 0.7617 versus 0.7509 for the reference. The difference was +0.0108 with a 95% interval of [-0.0323, +0.0535]. Mean cost was $0.4408 per task versus $0.4424. The interval spans zero and the costs are effectively equal.

| Panel task | Reference score | Selected score | Reference cost | Selected cost |
|---|---:|---:|---:|---:|
| analyst-s1 | 0.778 | 0.778 | $0.081 | $0.097 |
| analyst-s2 | 0.702 | 0.786 | $0.101 | $0.123 |
| maint-sqlglot-b | 0.615 | 0.667 | $0.584 | $0.621 |
| maint-tomlkit-b-ci | 0.921 | 0.866 | $0.282 | $0.143 |
| maint-sqlglot-b-long | 0.614 | 0.656 | $0.764 | $0.886 |
| maint-pint-backlog | 0.668 | 0.681 | $0.726 | $0.766 |
| maint-tomlkit-backlog | 0.882 | 0.856 | $0.708 | $0.672 |
| repo-session-boltons | 0.827 | 0.804 | $0.293 | $0.217 |

Both SQLGlot tasks improved on average at higher cost. The Boltons sessions spent less and scored slightly lower. Tomlkit CI had two runs around 0.93 and one 120-minute timeout scoring 0.73, so the average cost reduction accompanied a lower average score. The selected candidate has the broadest repeated evidence. The optional bulk-edit candidates demonstrated the usefulness of the archive for GUI work and exposed avoidable context-edit activity on text-heavy tasks.

The delivered version passed the 80-request strategy check, genuine Relay edit round trips with three codecs, legal-boundary overflow recovery, and the deterministic guard replay. On forced recovery, an unusually large latest tool exchange can be included only in the archive if it exceeds the usual recent-tail allowance. The replay-tested adjustment for that case remains in the follow-up commits.

The bulk-edit panel had 16 graded cells and all eight tasks represented when the selected panel finished. Its completed cells had cost $9.417 and the official cost calculation for its unfinished cells already showed another $3.745 in reported usage. Together that is at least $13.162 for the eventual 24-cell panel, compared with $10.617 for the complete reference panel. GUI diagnostics are outside this calculation.

In the focused SQLGlot long trial, the pacing follow-up delivered all nine operations and applied 46 context changes. The initial bulk-edit SQLGlot cell that exposed the problem reached eight operations before timing out with 155 context changes. Both scored 0.5625. The pacing run cost $0.789 versus $1.090 in that bulk-edit cell. This is a single-cell mechanism comparison.

At the end of the development window, 19 of the 24 bulk-edit panel cells had graded. Across the eight task means available then, the paired difference was -0.021 with a 95% interval of [-0.101, +0.049] and cost of $0.856 per task. Remaining follow-up cells continued in the lab. The complete 24-cell result above is for the file delivered.

## Follow-up research on cache invalidation

I checked whether removing stale listings of the mirror's own headers would materially reduce the bill. I counted complete `CTX_TURN` header lines in tool results in saved snapshots, including line-numbered search output, and excluded each snapshot's newest tool result. Under o200k tokenization the older headers occupied 0.39% of aggregate prompt tokens in selected SQLGlot long r3, 0.33% in selected Pint r3, and 1.10% in bulk-edit GUI r2. This checks the direct token savings available from removing header lines. It leaves out transcript body text, command latency, and cache effects. Header pruning alone has little leverage and would introduce another context mutation.

The larger effect was cache invalidation. I paired Relay's `compacted` flag on main requests with the provider input and cached-input counts in the same trace.

| Completed run | Requests with changes | Uncached input on changed requests | Uncached input on other requests | Share of all uncached input on changed requests |
|---|---:|---:|---:|---:|
| Selected SQLGlot long r3 | 95 of 662 | 81.4% | 3.8% | 84.6% |
| Selected Pint r3 | 68 of 782 | 81.4% | 4.0% | 72.5% |
| Bulk-edit Pint r3 | 477 of 1,088 | 86.7% | 4.0% | 95.7% |

In selected SQLGlot long r3, the snapshot count matched the trace request count. Pairing applied-edit receipts with those requests found 76 changes that each freed fewer than 2,000 estimated tokens, including changes that grew context. They freed just 529 tokens net and coincided with 6.62M uncached input tokens. Seventeen larger edits freed about 891K tokens in total and coincided with only 150K uncached input tokens. Edit position and the resulting prefix length can explain that difference. These counts associate the cost with the edited requests and do not measure the counterfactual bill for the same tasks.

The next isolated hypothesis is that posting progress updates as new blocks at the end of the mirror during roomy requests will preserve most of the cached prefix. Reserve in-place condensation for edits expected to free meaningful space. Preserve the model's ability to rewrite any block. Check the prefix effect with the recorded small-edit requests before paying for another panel. No score or cost conclusion was assigned to a new version in this round. The selected file stays at the completed 24-run candidate, whose score interval spans zero.

A second check compared the 76 low-yield edited snapshots with their immediately preceding snapshots after removing the per-request budget message. In 73 cases the first changed message was a mirrored working note at position 6 or 7, near the start of the prompt. None of the 76 were pure insertions that preserved all preceding content and added a new note. This identifies repeated rewrites of a running note as the mechanism to target. A prospective append-at-end workflow must handle updates to an existing notebook while making the current facts easy to identify.

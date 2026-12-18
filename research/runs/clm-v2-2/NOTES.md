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

## Append-only progress notes hypothesis before testing

The current strategy invites running-note rewrites and asks the agent to consider compaction at 50% occupancy. On a long active ticket this gives the agent a reason to revisit and rewrite its old notebook while most of that prompt could still be cached. Make the first two readouts informational. When a durable progress update needs to survive a later cut, show the model how to append a short block with the existing new-note syntax. Ask it to name the current decision or fact and what it supersedes when relevant. At high occupancy, use a single substantial edit that consolidates older notes and completed work while retaining exact live evidence. Keep the previous overflow-guard anchor for append-only edits so progress updates cannot keep moving the start of its archival scan forward.

I expect a deterministic replay of small working-note rewrites to show that the same updated text can enter the conversation after the intact prefix. On live SQLGlot long and analyst sessions, check how often the agent rewrites the early note, what fraction of input is uncached, whether definitions and verified progress remain findable after later edits, and whether scores and costs warrant a repeated panel. An appended update will occupy additional tokens until the next consolidation. It should be short enough to make the prefix savings worthwhile.

The local prefix replay in `research/check_append_prefix.py` uses Relay's real engine and includes a complete tool exchange and a newly arrived user message. Given the same updated fact, a rewrite preserved approximately 13 conversation tokens on Anthropic and Gemini, and 402 including the injected instruction on OpenAI Responses. Appending preserved approximately 46.9K–47.3K leading tokens across the three codecs. The update remained visible, the recent tool exchange was intact, and the guard anchor stayed at its pre-append position. These are unchanged wire-prefix estimates. Provider cache hits are measured separately in live runs. The 80-request loader check and existing three-codec rewrite replay passed.

## Recovery-only follow-up hypothesis before testing

The selected archive candidate omitted the live tool result in the two earlier forced-overflow cases documented above. The earlier branch's tail fix was mixed with a bulk-edit policy. Bring the recovery change over independently. With the normal 17% allowance exhausted by one indivisible group, keep that latest group up to 38% of the working limit if a legal earlier cut exists. Test the normal small tail, a larger legal latest exchange, and a failed summary. The recovery should retain the exact tool result and the task without additional summary requests.

The previously observed revision-number edit and stale document label on a newly authored note affect the append workflow as well. Recover the known valid edits by checking the mirror's document ID and binding only original blocks to it. Save invalid drafts before refreshing the mirror. A round trip with CRLF should leave untouched wire text intact, including an original message containing CRLF, so normalization of the edited file does not trigger unnecessary early rewrites.

The bounded Relay replay in `research/check_recovery.py` kept the original task, newest exact user instruction, and all parts of a large latest tool exchange after forced recovery. It passed with both a handoff and a rejected summary, making one stub summary request each time. A draft with CRLF, an incremented revision, and an old document label on a new note kept the original correction byte-for-byte. An incomplete block header and a foreign document ID were rejected and the drafts remained available.

The first live SQLGlot long append in `1218-003818-clm-append-prefix` received 57,344 cached input tokens out of 58,079 (98.7%) on the edited request. The receipt confirmed only a tail note was added. At the same early check the analyst cell had not edited yet. The earlier selected SQLGlot long run's numerous small rewrites had mostly invalidated the early prompt. This verifies provider cache reuse for one live edit, with the score and total cost still pending. The repeated panel uses the same append guidance and includes the tested recovery-only follow-up.

## Exact source copying hypothesis before testing

The focused analyst-s2 cell delivered all 34 operations, scored 0.7857 and cost $0.0738. The selected earlier candidate averaged 0.7857 and $0.1232 on three runs. At step 48, the focused agent reduced its working prompt estimate from 128,198 to 15,660. The handoff retained both revised exchange rates and the threshold that applied at the time. It transcribed all 80 entries in the first exclusion list and 59 of 60 in the second. The missing entry was present in the previous snapshot and absent in the later snapshots before Q026.

Replaying Q026's date, channel, quantity and internal-account filters with the source list returns 1,234. Substituting the handoff list returns 1,235, exactly the agent's answer. One June 15 app order belongs to the missing account. These are the same data and filters in both replays. The case demonstrates that a manually transcribed handoff can corrupt exact operational data even when it preserves the definition and mentions the list. The remote rebuild retry, `1218-004355-clm-append-rebuild`, again stopped with `RuntimeError` before any model usage and supplies no strategy measurement.

Test explicit guidance to preserve the source block or copy the complete relevant span into a note with a file tool, including the final line. This applies to requirements, tables, lists and logs across domains. Check the exact items in the first post-edit snapshots and Q026 before judging score. I expect it to cost less than retyping a large exact list or reconstructing it later. The existing panel measures the preceding guidance, so keep these focused trials separate.

## Guard revision overlap hypothesis before testing

In panel analyst-s1 run 3, the model drafted a compact handoff against document revision 0. The automatic guard archived two tool results before the draft arrived and published revision 1. Step 52 therefore rejected the draft. Its only block was a new note labelled `role=notes` with a descriptive ID. The agent did not succeed in applying the draft before forced recovery at step 54. Earlier validation fixes covered a changed revision number on the same document ID. This failure has a genuine document change caused by the guard between inspection and editing.

Track the preceding mirror's boundary when a guard-only change occurs. A draft consisting entirely of newly written notes can replace that earlier span while preserving the conversation appended since then. Accept a descriptive note ID when it has an explicit `role=notes` and no source block metadata. Keep the normal document binding for edits to existing blocks. I expect this to apply the exact saved draft from the run, keep current evidence received after the older mirror, and avoid a summary request when the handoff restores enough space.

The recorded analyst-s1 sequence through step 52 passes through bounded Relay with the original reasoning accounting and the actual rejected draft. The panel version rejected the draft and forwarded approximately 136.5K tokens. The follow-up applied the handoff and forwarded approximately 20.6K, retaining the exact tool result that arrived after the older mirror. The short regression replay in `research/check_recovery.py` also keeps newer user text and a complete tool exchange, skips summarization when the draft makes sufficient room, and rejects a stale edit to existing blocks.

| Candidate | Job | Coverage |
|---|---|---|
| `bc96ddc9f2` | `1218-003818-clm-append-prefix` | Focused analyst-s2 and long SQLGlot |
| `f10cbfd2c3` | `1218-004313-clm-append-recovery-panel`, `1218-004355-clm-append-gui`, `1218-004355-clm-append-rebuild` | Repeated eight-task panel, GUI diagnostic and remote rebuild attempt |
| `4dd7785624` | `1218-004813-clm-exact-source` | Two repeats each on analyst-s1 and analyst-s2 |
| `66053e0fe2` | `1218-005647-clm-guard-handoff` | Focused analyst and Tomlkit CI checks |

The six completed analyst panel cells all delivered 34 operations. Analyst-s1 averaged 0.7778 and $0.0869. Analyst-s2 averaged 0.8095 and $0.0874. The repeated start runs averaged 0.7778 and $0.0810 for analyst-s1, and 0.7024 and $0.1007 for analyst-s2. The same Q026 transcription failure recurred in panel analyst-s2 run 1. Its answer was 1,235 with 139 of 140 IDs visible when the question arrived. Runs 2 and 3 each had all 140 IDs visible and answered 1,234. These results cover the analyst tasks.

## Verbatim excerpts hypothesis before testing

In the first exact-source prompt trial, analyst-s2 again transcribed a long exclusion list by hand in the calculation and in its compaction note. The compacted context held 138 of 140 IDs and Q026 returned 1,236. The suggested use of a file tool was insufficient in that run. Give the model a short directive inside its edited note to copy consecutive text lines directly from a bound source block. The same tool action can write the note and request exact copying. Keep the directive optional and require a valid source ID and line range. Test exact text including the last line, literal header examples, and preservation of newer messages. In live runs, measure whether the model uses the directive and whether the complete list and table entries remain in the next calculation.

The Relay replay copied the four requested lines, including an apparent block header and the final value, into the replacement note. The original long message was out of the prompt, the new user follow-up stayed visible, and an out-of-range draft was preserved for repair. The 80-request check and three-codec append replay passed.

## Headroom before the budget wall hypothesis before testing

The guarded-handoff analyst-s1 diagnostic stopped at 26 of 34 operations and scored 0.600. It appended two notes after the urgent nudge, then the guard removed small tool results on successive requests while the prompt stayed near the hard limit. At step 50, Relay forwarded a 137.2K-token request. A summary cut the next request to 34.7K, but the session was already beyond its budget wall. The guard could reclaim little space because the large material was mostly old user messages.

Use proportional working headroom by default and a conservative backstop when archiving tool results cannot reach that working limit. Apply model edits first and use the existing legal-prefix recovery only when the request still exceeds the working limit after the guard. Preserve explicit reserve settings. I expect the recorded run to compact before its 137.2K request and to retain the current question and recent evidence. On live diagnostics, check completed operations, additional summary calls, exact fact retention, and total cost.

Replaying the recorded requests and both progress notes through step 50 reproduced the late 137.2K-token request with the earlier strategy. The new strategy used one stub summary at step 45, sending 36.3K tokens there and 43.6K at step 50. All replayed requests kept legal tool boundaries. A bounded unit replay with mostly user text verified that the backstop kept the task, current exact instruction, and latest complete tool exchange. The existing replays for edits, prefixes, archive recovery and exact source copying also passed.

The first headroom diagnostic in `1218-011014-clm-window-headroom` delivered all 34 analyst-s1 operations, scored 0.800 and cost $0.0808. The agent condensed the mirror manually on step 48, from about 132K to 17.7K estimated tokens before dispatch. There were no strategy model calls. This checks that early headroom leaves room for model-driven condensation. The actual backstop and tool retention were exercised in the replay above. The two longer headroom diagnostics are still in progress.

The Tomlkit CI portion of the append and recovery panel completed all 14 operations in each run. Its mean score was 0.9212, compared with 0.9207 for the repeated start. Mean cost was $0.1512 compared with $0.2824. The small exact-source prompt trial completed four analyst sessions. Analyst-s1 averaged 0.7833 and about $0.085, and analyst-s2 averaged 0.7857 and about $0.086. In the two analyst-s2 runs, Q026 was correct with the complete list and incorrect with missing IDs. The prompt-only trial did not establish a score gain. The separate exact-copy test job is `1218-010520-clm-copy-spans`.

The exact-copy directive trials completed all operations, scoring 0.7667 on analyst-s1 and 0.7857 on analyst-s2 at $0.0844 and $0.0851. Neither trajectory invoked the directive. The complete list was visible for Q026 in the analyst-s2 run, so that run does not establish a gain from the directive itself. Job `1218-012817-clm-headroom-panel` evaluates the headroom version `6fa616951b` across all eight panel tasks with three repeats each.

The screenshot diagnostic for `f10cbfd2c3` scored 0.9737 and cost $0.4323 versus 0.9211 and $0.4643 for the single start run. It completed all 27 state changes and answered 10 of 11 questions; the start run completed 24 changes and answered all 11. The candidate archived 100 PNGs. Its missed question asked for the assignee before request 5. The first cut's note preserved the new assignee. The archived screenshot at source item 251 preserved the original assignee, and the model answered without consulting it. Both saved views at source items 242 and 251 displayed the correct earlier value. The archive worked as expected, and locating and consulting historical evidence remained an agent action.

The first long SQLGlot append trial (`bc96ddc9f2`) timed out after five of nine operations. It scored 0.5938 and cost $0.6531. Its 15 append requests reused 98.7% of their input tokens, in aggregate, and there was one other edit freeing less than 2K tokens. This supplies live cache evidence even in a run that fell short on operation count. All three later append-and-recovery panel SQLGlot long cells delivered nine operations and averaged 0.6250 and $0.642, versus about 0.614 and $0.764 for the repeated start. The three SQLGlot maintainer cells averaged 0.7188 versus 0.6146 for the start. Against the earlier selected archive panel, tickets T11, T22 and T28 improved on average. The T28 failure in the earlier run occurred even with the requirement visible. Its test expected normalized DuckDB SQL, so that ticket difference alone supplies no evidence of improved context retention.

## Completed append and recovery panel

`1218-004313-clm-append-recovery-panel` completed all 24 cells with `f10cbfd2c3`. Its mean score was 0.7823 compared with 0.7509 for the start. `exp board` reported a paired gain of 0.031 with a 95% interval of [-0.005, +0.074]. The interval includes zero. Mean cost fell 17.4%, from $0.4424 to $0.3653 per task. Applying the same task-and-run bootstrap to cost gave a mean difference of -$0.0771 with a 95% interval of [-$0.1289, -$0.0312].

| Panel task | Start score | Append and recovery score | Start cost | Append and recovery cost |
|---|---:|---:|---:|---:|
| analyst-s1 | 0.778 | 0.778 | $0.081 | $0.087 |
| analyst-s2 | 0.702 | 0.810 | $0.101 | $0.087 |
| maint-sqlglot-b | 0.615 | 0.719 | $0.584 | $0.591 |
| maint-tomlkit-b-ci | 0.921 | 0.921 | $0.282 | $0.151 |
| maint-sqlglot-b-long | 0.614 | 0.625 | $0.764 | $0.642 |
| maint-pint-backlog | 0.668 | 0.715 | $0.726 | $0.572 |
| maint-tomlkit-backlog | 0.882 | 0.872 | $0.708 | $0.580 |
| repo-session-boltons | 0.827 | 0.819 | $0.293 | $0.212 |

The headroom follow-up's three diagnostic cells all completed their streams. They scored 0.8000 in analyst-s1, 0.8333 in Boltons and 0.6562 in long SQLGlot, at $0.0808, $0.1845 and $0.6933 respectively. This evidence is separate from the headroom version's repeated panel.

## Configured reserve hypothesis before testing

The live headroom panel revealed that the lab explicitly sets a 2,048-token reserve. The proportional default in `6fa616951b` therefore applied to the original replay but did not change the lab's working limit. Its pre-overflow backstop was active: Pint backlog run 1 reclaimed space at step 250 and kept the exact active T19 ticket. Treat a configured reserve as the minimum and still leave proportional room when it is larger. The reserve can remain larger if configured that way. Replay the recorded analyst budget-wall sequence with the same explicit reserve on both versions. I expect the corrected limit to move the backstop earlier even when settings already specify a reserve.

With the 2,048-token reserve specified in both replays, `6fa616951b` used its single summary at step 48 and peaked at 132.3K tokens. The corrected version used one summary at step 45 and peaked at 126.9K. Both kept legal tool boundaries. The regression check uses a small explicit reserve and verifies that the proportional margin still triggers a recovery with the current task and tool pair intact.

The reserve-floor version `4ae2f7640c` completed all four diagnostic streams in `1218-032026-clm-reserve-floor`. Analyst-s1 scored 0.8000 at $0.0727, analyst-s2 scored 0.7500 at $0.0864, Boltons scored 0.8019 at $0.2063, and gui-s1 scored 0.9737 at $0.4368. The analyst-s2 backstop ran at step 51. A later manual handoff again omitted the final exclusion ID and Q026 returned 1,235. In the GUI run, the agent searched the archive by request and ticket, opened the pre-change screenshot, and correctly answered the earlier-assignee question the previous run missed. A different incorrect answer kept the overall GUI score at 0.9737. The measurements provide cases of recovery and archival access for the reserve-floor version.

## Deliverable selection

`strategy.py` is byte-for-byte `f10cbfd2c3`, the append and recovery candidate. It had the highest mean score in the repeated panel comparisons available at selection. It completed all 24 streams with a mean cost 17.4% lower than the start. Its paired score interval includes zero. The later candidates supplied specific recovery and archive diagnostics, and their point estimates did not warrant replacing the selected file. The reserve-floor diagnostics also included a repeat of the exact-list transcription error.

The selected file passed `check-strategy` over 80 synthetic requests, the append and rewrite round trips through OpenAI Responses, Anthropic Messages and Gemini, and the bounded tests for draft repair and preserving a large latest tool exchange after an overflow. The `research/check_recovery.py` revisions after `f10cbfd2c3` include additional assertions for later candidates. The test script at `f10cbfd2c3` matches the delivered strategy.

At 04:29 UTC, the headroom panel had 22 of 24 graded cells with all eight tasks represented. Its provisional mean score was 0.7704 and its mean cost was $0.3611. Its paired difference from the selected version was -0.0119, with a 95% interval of [-0.0317, +0.0050]. The selected version's observed mean score was higher, with a comparable cost and all 24 streams completed. One Pint backlog and one SQLGlot maintainer repeat remained active in the headroom panel.

## Active user message retention diagnostic

Replayed the recorded analyst-s2 snapshots around manual edits that removed more than half the estimated prompt. `research/check_active_source.py` compares the exact tokens in the active source message before each cut with the resulting prompt. At the cut in the append-prefix, explicit-copy-guidance, and reserve-floor diagnostics, retaining the active message would have preserved the one, two, and one omitted exclusion IDs respectively. In the selected panel's first run the whole second list disappeared at the cut, then later reappeared with one missing ID. This establishes source retention at the cut. It does not establish whether a later answer would use the retained text correctly. One headroom run answered Q026 correctly even though the final ID was absent from the prompt when the question first arrived, so prompt presence at that step alone is an incomplete diagnostic.

The active source message would cost about 5.4K estimated tokens per request while retained. The exact 60-ID source span occupies eight lines and about 133 tokens. The other source list contains 80 IDs in ten lines and about 178 tokens, against about 5.4K for its complete message. This makes automatic short source excerpts at a major handoff a more economical hypothesis than keeping whole active turns. The previous explicit excerpt directive had no live uptake in its two diagnostics. A future mechanism check should retain general list or table spans verbatim on replay, measure incidental retained text and verify that rejected edits and deliberate structured deletions keep their existing behavior. This diagnostic changes no strategy behavior and provides no fresh score evidence. The selected 24-run candidate still has the strongest completed comparison on `exp board`.

At 04:34 UTC the headroom panel had 23 of 24 graded cells, with a mean score of 0.772 and mean cost of $0.364 per task in that panel. Including its separate focused runs, `exp board` reported +0.024 with a 95% interval of [-0.013, +0.068] against the start. The selected strategy's interval was [-0.005, +0.074], so this update does not establish a score difference. The remaining SQLGlot maintainer repeat was still active.

## Structured excerpt replay

The replay now extracts consecutive fixed-separator rows or Markdown table rows from the last user request in each recorded compaction. The extraction rule uses formatting rather than the benchmark's ID pattern. The ID pattern only measures the result. It recovered every missing active-source ID in the nine recorded cuts where such IDs disappeared. Each excerpt was about 159 estimated tokens including the preceding label, compared with about 5,393 tokens for the source message. This checks which bytes the mechanism can retain. The replay does not measure whether a model would use the excerpt or whether retaining other formatted material pays off. The full-panel strategy remains unchanged pending that evidence.

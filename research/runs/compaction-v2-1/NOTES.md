# Compaction research

## Candidate 1 hypothesis

- In the analyst-s1 baseline, the single checkpoint first appears in snapshot 0039, after operation 20 arrived. Only four of the fifteen answers from Q015 onward were correct. The handoff names the active exchange-rate and fraud rules but points to old messages for their values. The original FX table is in the kickoff message, and the exclusions are in the middle of the session. Neither list is copied into the handoff. Some errors already occur before compaction, so preserving these inputs is expected to recover only part of the deficit. Analyst-s2 shows the same pointers without values in its handoff.
- The maint-tomlkit-b-ci baseline compacts during T13 (snapshot 0138). The handoff says T01–T12 had passing CI, although the verbatim user messages show failures on T02, T03, and T06. It drops the raw tool exchange for a currently failing regression. T13 and T14 finish with zero credit in this run. The summary has the name of the failing regression, so the baseline alone cannot establish that compaction caused either failure.
- The first maint-sqlglot-b-long checkpoint summarizes substantial workspace progress while keeping the large original backlog verbatim. Preserve the ability to carry a large original specification, within a bounded budget. The Boltons checkpoint preserves the active ticket and command in its note and drops the prior workspace and testing exchanges. Preserve a short recent suffix for checking live work or following up on prior work.

Keep one rolling model-written handoff, a bounded set of original user messages, and a short verbatim suffix at complete tool-group boundaries. Pin the opening request and first follow-up so foundational requirements are available when they fit. Preserve recent user material and attachments within the remaining budget. Have the model put current definitions, exact values, active artifacts, observed feedback, and unresolved work in the body of the handoff. The model should carry forward still-valid details and mark prior failures, uncertainty, and superseded rules explicitly. Leave the normal trigger close to the baseline so the changes can be evaluated without relying on additional checkpoints.

Before running the full panel, check that an analyst checkpoint retains both the exact rates and customer exclusions, and that a coding checkpoint preserves real test status and a complete recent tool group. Expect more accurate post-cut analyst answers and fewer repeated reads or tests following coding cuts. Summary output and the raw suffix add some tokens per cut. Lower user-history carryover, cached native summary inputs, and fewer repeated calls may offset that cost. Panel results are needed to estimate the net effect.

## Mechanism checks

- `exp facts baselines/compaction/analyst-s1 '0\.7477' 'C000151' 'C014776'` shows all three markers disappear at baseline snapshot 0039. The candidate replay retains the FX marker verbatim and sends the exclusions to the summarizer. The real-model pilot must establish whether the summarizer copies the full list correctly.
- The no-model replay (run with `PYTHONPATH=/opt/relay-src python check_compaction.py`) passed for analyst-s1, maint-tomlkit-b-ci, maint-sqlglot-b-long and repo-session-boltons. The replacements retained 5, 39, 53 and 24 wire items after the handoff, respectively, with zero orphaned calls or results. The TOMLKit failing test name survives in the raw suffix. Synthetic checks also covered pending turns, images, another compaction, failed summaries, and oversized forced user input.
- The first live mechanism job, `1126-204352-handoff-mechanism`, uses candidate `2d868c9` on the two analyst sessions and maint-tomlkit-b-ci. The subsequent candidate uses Relay's standard summary marker so a rebuilt transcript is recognized by Claude Code. The synthetic hook and Anthropic proxy checks pass with the updated marker.

## Live mechanism and panel candidate

- In both analyst pilot cells, the model copied all 80 active exclusion IDs into the handoff, with no extra IDs. The exact opening exchange-rate table stayed in both forwarded contexts. Analyst-s2 also copied the entire table into its handoff, while analyst-s1 copied only the month needed for the immediate subtask. Each used one model call for its first checkpoint. The no-model replay and live snapshots agree that the original table now survives.
- The analyst-s2 handoff treated the summarization request as the user's latest task in one sentence. The panel prompt explicitly excludes the checkpoint instruction from the handoff and asks for ongoing goals and complete reusable tables. I expect the next agent to resume from the actual conversation, including after a cut during a narrow subtask. This change leaves the selection budgets at the mechanism pilot's settings.
- Both analyst pilots completed. Analyst-s1 scored 0.800 at $0.0732 (baseline r1 0.500 at $0.0739), and analyst-s2 scored 0.786 at $0.0711 (baseline r1 0.607 at $0.0785). On Q017 onward the counts changed from 2/13 to 11/13 and from 4/11 to 8/11, respectively. Both second checkpoints preserved the first 80 IDs. The s1 handoff copied all 60 later IDs, and the s2 handoff copied 59 of 60. These are mechanism runs with one repeat each.
- Panel job `1126-204909-handoff-panel` evaluates candidate `a7f7323` on 8 tasks with 3 repeats. It started once the analyst evidence retention was verified in actual forwarded contexts.

- The TOMLKit CI pilot checkpoint retained the exact T13 reproducer, the patch/test calls, and their results. The handoff described pre-suffix test status, and the next reply reported the retained 340-pass run without rerunning it. T13 scored 1.0, compared with 0.0 in baseline r1. The pilot scored 0.850 at $0.119 overall, versus 0.698 at $0.139 in baseline r1. T14 still scored 0.0. The pilot handoff also claimed all earlier tickets had received passing CI, although its retained user messages showed T01, T02 and T03 had received failures. Some issues had been addressed later, but the blanket statement is unsupported by the chronology. The verbatim feedback remains available.
- All six analyst panel repeats completed. Analyst-s1 mean 0.778 versus reference 0.453, and analyst-s2 mean 0.786 versus 0.621. Listed average cost across both was 1.01 times the reference. Each first handoff copied exactly the initial 80 IDs. Five of six second handoffs copied the full updated list, and one s2 run omitted the same last ID as the pilot. Neither probe identifies the impact on the coding sessions.

## Supplementary long-task probes

Use one run each of gui-s1 and the Oak interpreter rebuild to exercise types outside the panel. The gui-s1 baseline compacts while inspecting records or between a navigation action and a fresh screenshot. Check for intact recent visual results, retained record identifiers and correct continuity after the cut. Its baseline score is near the ceiling, so check for deterioration as well as any gains. The Oak baseline compacts during reference-output comparison with uncommitted edits and several active mismatches. Check that the candidate handoff and suffix carry the current changes, reference commands and actionable output differences. These probes are diagnostic, with one run per type.

- Supplementary jobs for the panel candidate are `1126-205853-handoff-visual` and `1126-205853-handoff-rebuild`, the latter through the official host harness.
- The 18K candidate completed the screenshot probe at 0.9474, matching the starting run, and used $0.2297 versus $0.3096 (26% less). It completed all 40 operations with no unrequested edits. The first cut forwarded three image-bearing tool results in the retained suffix and recorded the active customer ID, phone number, and screenshot path. Each run made three checkpoints.
- The Oak candidate scored 0.2073 at $0.1056 versus 0.2306 at $0.1549 in the starting run. It peaked at 77.6K snapshot tokens and never compacted, so this is an official-sandbox load and execution check. The mechanism needs a longer rebuild probe.
- SVLint made three baseline checkpoints. The second was in the middle of comparing manual pass/fail examples, with outstanding reference mismatches. Run SVLint on the same candidate to check whether reference results and pending comparisons survive in the handoff and raw suffix.
- SVLint job `1126-213416-handoff-svlint` completed three checkpoints in the official sandbox. The first preserved four named reference/implementation differences, exit status and diagnostic details, and the instruction to make one correction pass. The next handoffs recorded the exact 39-rule scope and later the reference CLI contract. The run scored 0.4739 at $0.2311 versus 0.2258 at $0.2439 in the starting run. This is one rebuild comparison, with run-to-run uncertainty.

## Smaller user-history budget hypothesis

The analyst panel candidate holds 28K–35K tokens immediately after the first cut, compared with 25K in analyst-s1 baseline r1. The first two source messages and the structured handoff carry the key inputs. Much of the additional verbatim user material is already completed questions or unrelated surrounding text. The later s2 cut occasionally omitted the last source ID when copying the updated list, showing one potential cost of an avoidable extra cut. Test reducing the verbatim user-history ceiling from 18K to 12K, keeping the 11K opening-message ceiling and 6K working suffix. Predict smaller post-cut requests and reduced cost, with the opening table and copied IDs still available. Check the two analyst sessions and the incremental Boltons repository repair before committing to another full panel.
- The smaller-budget probe `1126-211250-handoff-lean` uses version `ea924d1`. Its first analyst snapshots after the cut are about 6K tokens smaller. All four analyst runs retained the first 80 IDs and used one checkpoint, versus two per run for the 18K candidate. Mean analyst score was 0.750 versus 0.782, and cost was $0.069 versus $0.073 per task. Most of the s2 difference came from questions before compaction; Q026 also lost credit after the cut. The score difference across two repeats is uncertain. Extend the 12K candidate to three repeats per panel task to test whether it saves cost with similar coding and analyst scores.
- The remaining tasks for the 12K panel are in `1126-212241-handoff-lean-panel` and `1126-212241-handoff-lean-third`. Together with the lean probe they supply three repeats per panel task.

## Earlier threshold hypothesis

The 18K pilot's partial panel was about 7% above baseline cost through 22 of 24 cells. Three long coding tasks and Boltons accounted for the excess, with more cached input and, in several tasks, more generated work. For example, finished Pint backlog runs averaged 29.1M agent input tokens versus baseline 24.7M. The summary requests themselves used mostly cached input. A 6K smaller user-history budget reduces the retained prefix only when the user messages fill it. Moving the normal threshold from 76.29% to 69% could lower average visible history even in tool-heavy sessions, with a higher number of mostly cached checkpoint calls. Use the 18K user budget so the trigger is the only change. Probe analyst-s2, the Pint backlog, and the single-specification SQLGlot backlog. Check that the original instructions and active evidence stay visible and that lower input spend does not come with a large score drop.

## Completed 18K panel

Version `a7f7323` completed all 24 cells. The reference has five runs per task. The paired mean score change was +0.062 with a 95% bootstrap interval of [-0.013, +0.150]. Mean cost was $0.246 per task, or 1.09 times the reference. The interval crosses zero, and the version cost more overall.

| Task | Reference score | 18K score | Reference cost | 18K cost |
| --- | ---: | ---: | ---: | ---: |
| analyst-s1 | 0.453 | 0.778 | $0.074 | $0.073 |
| analyst-s2 | 0.621 | 0.786 | $0.070 | $0.072 |
| maint-pint-backlog | 0.717 | 0.728 | $0.342 | $0.401 |
| maint-sqlglot-b | 0.687 | 0.698 | $0.354 | $0.411 |
| maint-sqlglot-b-long | 0.644 | 0.594 | $0.357 | $0.400 |
| maint-tomlkit-b-ci | 0.812 | 0.792 | $0.107 | $0.099 |
| maint-tomlkit-backlog | 0.830 | 0.845 | $0.375 | $0.358 |
| repo-session-boltons | 0.761 | 0.802 | $0.128 | $0.153 |

The two analyst gains dominate the measured improvement. The six coding and repository tasks averaged +0.001 against the reference. In the SQLGlot backlog, the 36,950-character original specification survived all nine cuts. A later handoff named the outstanding BigQuery SAFE_CAST issue and preserved a concrete reproduction. Some related checks still failed in the final grading. The current evidence points to an implementation or verification problem even with the instructions and reproducer available.

## Earlier-threshold probe outcome

Job `1126-215703-handoff-earlier` evaluated `81fec09` once on each of its three tasks. Analyst-s2 scored 0.750 at $0.0682, Pint scored 0.713 at $0.349, and SQLGlot backlog scored 0.500 at $0.381. The SQLGlot run used 29.3M input tokens and made three checkpoints, between the input totals of the 18K repeats. On these three tasks the paired point difference was -0.006, with a 95% interval of [-0.140, +0.129], at 1.04 times the reference cost. The probe did not show a consistent cost or quality advantage from the earlier trigger.

## Completed 12K panel

Version `ea924d1` completed 24 cells over the three lean jobs. Its paired mean score change was +0.052 with a 95% interval of [-0.018, +0.134]. Mean cost was $0.238 per task, or 1.05 times the reference. Compared with the 18K version, it spent about 3% less and scored 0.010 lower. The interval against the starting reference still crosses zero. The largest reliable mechanism gain remains retaining analyst definitions and exact source values, with mixed effects on coding.

## Turn-boundary hypothesis

The earlier threshold applied mid-turn as well as between turns and gave inconsistent quality and cost. Checkpoint timing in the 12K traces suggests a more specific adjustment. In maint-pint-backlog r1, two of three checkpoints came 2–3 calls after a new user message took the prompt above 94K tokens. In maint-tomlkit-backlog r1, all four checkpoints happened 1–5 calls after such a user boundary, and three happened within four calls. In maint-sqlglot-b-long r1 one of two checkpoints followed such a boundary. The strategy could compact just before those task starts, preserving the complete new user request, then have a smaller prompt during the work. Use a 70% trigger for requests ending in user input and keep the 76.29% trigger during active agent work. Keep up to 2K raw tokens before pending user input and up to 6K during active work. Similar quality and lower total input would justify the added condition. Compare with the 12K panel on the same eight tasks.

## Final panel and selected strategy

The turn-boundary version `56186cf` finished all 24 cells in job `1126-230109-handoff-turn-boundary`. Its paired score difference was +0.040, with a 95% interval of [-0.019, +0.119]. It cost the same as the starting strategy to the nearest thousandth of a dollar per task and about 5% less than the fixed-trigger 12K version. All three score intervals against the reference cross zero.

| Task | Reference score | Turn-boundary score | Reference cost | Turn-boundary cost |
| --- | ---: | ---: | ---: | ---: |
| analyst-s1 | 0.453 | 0.711 | $0.074 | $0.069 |
| analyst-s2 | 0.621 | 0.714 | $0.070 | $0.068 |
| maint-pint-backlog | 0.717 | 0.713 | $0.342 | $0.337 |
| maint-sqlglot-b | 0.687 | 0.646 | $0.354 | $0.350 |
| maint-sqlglot-b-long | 0.644 | 0.635 | $0.357 | $0.370 |
| maint-tomlkit-b-ci | 0.812 | 0.804 | $0.107 | $0.103 |
| maint-tomlkit-backlog | 0.830 | 0.848 | $0.375 | $0.392 |
| repo-session-boltons | 0.761 | 0.778 | $0.128 | $0.116 |
| **Mean** | **0.691** | **0.731** | **$0.226** | **$0.226** |

45 of 59 checkpoints occurred below the regular threshold. The threshold change moved many checkpoints to user-turn boundaries. Boltons cost fell from $0.128 to $0.116 per run, and the long SQLGlot backlog returned to roughly its reference score. Ordinary SQLGlot scored below the reference. Analyst gains persisted with more variation than in the fixed-trigger trials. One first handoff copied 79 of 80 IDs, showing that model-written checkpoints can still lose exact facts when the original source falls outside retention.

I kept the turn-boundary version as the default. It has the lowest observed cost among the three full-panel candidates, a positive score point estimate, and a clear mechanical check that it preserves pending user messages and complete recent tool exchanges. The results leave the overall score effect uncertain. The final strategy matches the panel-tested file byte for byte. The 80-request loader check and the local protocol and trace replays pass.

## Verbatim source excerpts hypothesis

The turn-boundary trajectories distinguish omissions in the handoff from omissions in forwarded context. Analyst-s2 r3 is missing `C007256` in the first handoff, and `exp facts` shows the original text still supplies it until snapshot 0063. In r2, `C014949` disappears from the entire context at the second checkpoint (snapshot 0062). The Q026 calculation at turn 0031 consequently uses a 59-entry second exclusion list. The omitted customer's June 15 app order meets the remaining query conditions, accounting for the observed 1,235 rather than 1,234. The Q027 discrepancies have different causes. The missing IDs have no Australian June orders. Several repeated coding failures also occur with the original specification or a reproduction visible.

Reserve a small part of the existing user retention budget for verbatim structured passages from otherwise omitted long user messages. Keep the short preceding introduction when it labels the passage. Select by formatting, with support for record rows, tables, and fenced examples, and carry labeled excerpts forward within the same cap. Leave pending requests and the compaction schedule alone. Expect both exclusion blocks and their scope to remain visible on the second cut even when the model's prose omits a value. Replay the real failing cuts with their original handoffs to isolate this mechanism, then compare repeated panel runs. The mechanism may help conversations with precise literal data while having little effect when translated prose or implementation errors dominate.

The no-model replay reused both recorded handoffs for analyst-s2 r2 and r3, including their original omissions. The candidate kept the complete source passages containing `C014949` and `C007256` in the second forwarded context, including each passage's original introduction. The pending user turn matched the original strategy byte for byte. The replay also checked legal tool groups, complete fenced passages with an embedded blank line, and an excerpt budget too small to hold a passage. The 80-request loader and cross-protocol replay suite passed against this candidate.

Live job `1127-001455-handoff-source-excerpts` evaluates candidate `66f65c5` with three repeats per panel task. The exact Q026 counterfactual used the recorded filters and ID set on the seed CSVs. Restoring just `C014949` changed 1,235 to 1,234. The broader execution check also rehydrated a rewritten source excerpt under the Claude Code hook with its original user role and the pending request intact.

All six live analyst runs kept the 80-entry block in the first forwarded context and both complete blocks at the second checkpoint. Analyst-s2 r2's first generated summary contained none of those IDs, yet its forwarded excerpt contained all 80. All three s2 candidate runs answered Q026 correctly, versus two of three with turn-boundary compaction. That ticket result checks a predicted behavior and has too few runs to establish a score gain. The analyst-s1 runs with the lowest totals already missed eight and eleven of their first fifteen questions, respectively. Some later errors also persisted with the source facts present.

The main SQLGlot task's T20, T23, and T24 and Pint's T40, T45, T47, and T50 also received no credit in all five starting runs. Several turn-boundary runs passed their self-written focused tests while the supplied grader still failed. T12 dropped from 0.60 to zero in the three main SQLGlot runs, although each received its full request and the examined runs passed a focused qualifier test. These observations point to separate verification or implementation limits and provide no direct evidence that losing an earlier fact caused those coding failures.

The coding replay held each recorded handoff fixed at all 47 turn-boundary coding checkpoints. The incumbent and candidate produced identical forwarded text and valid tool groups at all 47, including the retained original SQLGlot backlog. The excerpt rule had a measured effect on the analyst traces. These coding results provide a negative control for attributing panel score differences to the new rule.

There is also an analyst evaluation confound. In the recorded command outputs, five candidate commands and two turn-boundary commands produced permission errors with paths to a different run that were absent from the command itself. All five candidate cases involved temporary Python scripts. Four referred to finished experiments and one to a concurrently running sibling. The traces establish unexpected cross-run paths and errors. They do not establish how many graded answers changed. The analyst tasks have no remote runner in the manifest. The lab, task files, and grading were left as provided, and the panel retains every run.

### Source-excerpt panel result and selection

Candidate `66f65c5` completed all 24 cells. The board reports +0.022 against the starting strategy with a 95% interval of [-0.028, +0.078], at $0.209 per task (0.92 times the reference cost). The incumbent `56186cf` has +0.040, [-0.019, +0.119], at $0.226. Using the board's paired bootstrap directly against the incumbent gives -0.018, [-0.090, +0.041]. On the two analyst tasks that comparison is -0.083, [-0.283, +0.064]. The full and analyst-only comparisons leave the score effect uncertain.

All 12 analyst checkpoints in the candidate runs contained source excerpts. None of the 41 coding checkpoints used one. Mean analyst cost was $0.0689 with the candidate and $0.0688 with the incumbent. Mean coding cost was $0.255 and $0.278 respectively. The observed full-panel savings are concentrated in the tasks where the rule was inactive, so they give weak evidence of savings from the change. The recorded cross-run file errors add uncertainty to the analyst scores.

Keep the turn-boundary strategy in `strategy.py`. The excerpt candidate demonstrably preserves exact source evidence, including in the presence of imperfect handoffs, while the repeated panel leaves its overall advantage unresolved. The selected file matches its earlier panel-tested revision. The loader, general replay checks, and candidate-specific excerpt and hook checks passed.

## Coding checkpoint evidence audit

Across the turn-boundary and source-excerpt panels, 85 of 88 coding checkpoints forwarded the most recent tool result. Only one exact command from the last sixteen dropped calls appeared again in the next eight requests without a detected intervening write. The trace identifies it as Boltons T30's newly requested whole-suite release check. Restricting the scan to the same ongoing user turn left no exact repeat. There were fifteen same-file inspections, including the first SQLGlot T09 cut and a Boltons URL helper. Most of the sampled pairs inspected different symbols or line ranges. This gives little support for enlarging the working suffix to avoid exact rereads.

In the same 88 checkpoints, 58 retained a test-verdict line from a paired test command in the suffix that was absent verbatim from the handoff, including timing text. The absence of the line alone does not imply loss of the underlying result. A separate count joined the opaque reasoning items against their recorded provider reasoning usage. Omitting just the opaque reasoning from earlier turns kept after turn-boundary compaction would remove a median 193 counted input tokens per turn checkpoint in the incumbent traces. Holding checkpoint locations and request counts fixed projects about 1.20M counted input tokens across 6,738 requests and 24 cells. This is an input-budget estimate rather than a billing estimate. The code retains that state.

Using the board's task-and-run bootstrap, the incumbent's official score interval still includes zero. In a sensitivity check that gives the bootstrap only one measured mean per task, the interval still spans zero (roughly -0.009 to +0.114). On the six coding and repository tasks the paired point difference was -0.004 with an interval of about [-0.042, +0.029]. Extra repeats alone would address only one part of the observed uncertainty.

## Handoff through the latest completed evidence hypothesis

The current strategy ends the summarizer input before the raw working suffix. The Pint backlog r1 third checkpoint says `TestCaseInsensitiveRegistry.test_case_sensitivity` still fails and calls investigation the next action. The raw suffix shows the intervening edit and the same test file's later result of 153 passed, 1 xfailed. In SQLGlot long r3's first checkpoint, the handoff records an earlier green dialect run and the suffix records a newer run with 28 failures. At Boltons r3's second checkpoint, the handoff calls T27 active even though the retained suffix closes T27 and presents T28. The raw results let the next agent correct the handoff during that request. An inaccurate status can still outlive that evidence in later compactions.

Pass the summarizer the largest legal prefix before pending user input on ordinary checkpoints, including the complete tool groups the strategy will also keep in the suffix. Keep the existing cut for forced or near-limit requests, and leave the original user messages, raw suffix, and checkpoint triggers as selected today. Expect the summarizer to see the resolved Pint failure and the newer SQLGlot failures while the next pending user request remains outside the summary. Test this on the original requests with held-constant handoff outputs, then measure the panel with repeats if the mechanism works.

The recorded-request replay passed three checks with the old handoff text held constant. The candidate's native summary request gained the verified 153-pass rerun (Pint), the newer 28-failure run (SQLGlot), and the reply closing T27 (Boltons). The forwarded requests matched the incumbent byte for byte, with valid call/result groups. The pending user request stayed outside the new summary input. The added counted summary input was 1,571, 4,843, and 1,702 tokens respectively, with one summary call in each replay. Synthetic requests verified that both forced and near-limit requests keep the original earlier summary boundary. A native Anthropic Messages replay also put the new verification in the summary input, preserved the tool call and result in both requests and kept the pending user outside the summary.

Live job `1127-012647-handoff-completed-evidence` runs `e952f23` three times per panel task. All six analyst runs completed first. On those two tasks the board's paired interval was +0.267 [+0.170, +0.373] against the start. The same bootstrap gives +0.092 [+0.012, +0.178] against turn-boundary compaction on those two tasks. Analyst-s1's changed question grades were all after the first handoff. Analyst-s2 also gained on three questions answered before the first checkpoint, so part of its gain precedes the strategy change. Its three final handoffs recognized that Q026 already had an answer, and all three runs answered Q027 correctly, versus one of three incumbent runs. One handoff paired the correct Q021 value with the wrong chronology for the quantity cutoff and the second fraud list. The two-task result is interim evidence while the coding runs finish.

Two completed-evidence analyst commands hit the same cross-run permission error seen in the older panels. Both were in s1 on Q015, and both recovered and answered Q015 correctly in the same turn. No such error appeared in the three completed-evidence s2 runs.

The short coding tasks show that newer evidence improves the contents of a handoff without ensuring the next implementation passes. The candidate's Tomlkit CI r2 handoff records the latest 345-pass run and the existing hidden CI failures. T13 still received zero credit despite a new regression test and an available-suite pass. Tomlkit CI r3 addressed T14 via array iteration and reported 82 passing item tests, while the supplied scalar-behavior check still failed. In Boltons r2 the second handoff correctly marks T28 complete by the agent's account and leaves pending T29 in raw form. T27, T28 and T29 received the same grades in every repeat of both versions (1, 0 and 1).

Standard SQLGlot T12 passed in two candidate runs and no incumbent run. Applying both grader reproductions to the recorded final source showed two failure modes. Incumbent r1 and r3 kept qualifiers inside the PIVOT clause. Both r2 implementations stripped qualifiers from the CTE's join condition and produced `ON region = region`. The passing implementations covered both cases. All six runs received the T12 request and reported passing local checks. The changed grade reflects broader implementation coverage, with no direct evidence that a dropped fact caused the earlier failures. The long SQLGlot task fell by about 0.031 across repeats. Its nine candidate checkpoints still retained the original roughly 37,000-character user backlog.

### Live mechanism and cost

The completed panel yielded 49 coding checkpoints with the candidate and 47 with the incumbent. In the candidate, the newest completed agent reply in the raw suffix was visible to the summarizer in all 32 checkpoints where the suffix contained one. The newest suffix result with pytest-style verdict counts was visible in all 30 checkpoints where one existed. The candidate handoff included the same normalized counts in 25 of those 30 cases. The incumbent handoff included matching counts in 2 of 28. This is a text match on counts, so it does not establish that every match referred to the same test run. The 32 pending user requests seen after candidate coding checkpoints were outside the summary input.

The 61 candidate checkpoints each took one successful summary call. The provider attributed 125,233 summary input tokens to native items also forwarded in the raw suffix, with 90,015 tokens cached and a median 1,662 overlapping tokens per call. Across all 24 cells, including those without checkpoints, direct summary charges averaged $0.0046 per task with the candidate and $0.0042 with the incumbent. Most of the panel cost difference came from the agents' sessions.

### Completed-evidence panel result and selection

All 24 cells in job `1127-012647-handoff-completed-evidence` finished. `exp board` reports +0.070 against the starting strategy with a 95% interval of [-0.005, +0.162] at $0.243 per task (1.08 times reference cost). The same paired bootstrap against `56186cf` gives +0.029 [-0.009, +0.075]. On the six coding and repository tasks the direct comparison was +0.008 [-0.027, +0.049]. On the two analyst tasks it was +0.092 [+0.012, +0.178]. Applying the board's bootstrap to task costs gives a candidate increase of $0.017 per task against the incumbent, with a 95% interval of [$0.002, $0.035].

| Task | Turn-boundary score | Completed-evidence score | Turn-boundary cost | Completed-evidence cost |
| --- | ---: | ---: | ---: | ---: |
| analyst-s1 | 0.711 | 0.800 | $0.069 | $0.071 |
| analyst-s2 | 0.714 | 0.809 | $0.068 | $0.072 |
| maint-pint-backlog | 0.713 | 0.717 | $0.337 | $0.370 |
| maint-sqlglot-b | 0.646 | 0.719 | $0.350 | $0.365 |
| maint-sqlglot-b-long | 0.635 | 0.604 | $0.370 | $0.395 |
| maint-tomlkit-b-ci | 0.804 | 0.821 | $0.103 | $0.132 |
| maint-tomlkit-backlog | 0.848 | 0.853 | $0.392 | $0.406 |
| repo-session-boltons | 0.778 | 0.761 | $0.116 | $0.133 |
| **Mean** | **0.731** | **0.760** | **$0.226** | **$0.243** |

Keep turn-boundary compaction `56186cf` in `strategy.py`. The newer summary input addresses the observed lag in handoff state, and the live notes more often cite the latest checks. The full and coding-only score intervals still include zero, while the candidate costs more. The selected file matches its panel-tested revision byte for byte. The 80-request loader, general replays, and the candidate-specific OpenAI and Anthropic replays passed.

## Earlier checkpoints at user turns

The completed-evidence panel cost $0.0172 more per task than turn-boundary compaction. The difference included $0.0096 in uncached agent input, $0.0059 in cached agent input, $0.0012 in agent output, and $0.0005 in direct summary charges. Of the extra 96,100 uncached input tokens per task, 34,905 arrived before the first checkpoint, 5,235 in the first two requests beginning at checkpoints, and 55,960 in later requests. This shows that the extra summary input explains little of the measured cost gap. Pre-checkpoint differences also show how much session costs can vary before a strategy changes any context.

At user-turn boundaries, many requests kept a large already-completed history for several further calls. On stored incumbent requests, Pint backlog r1 had 90,342 tokens at a new user boundary 14 calls before its first real checkpoint. Boltons r1 had 83,325 tokens 21 calls early. Tomlkit CI r2 exceeded 83,000 at a user boundary and finished without a checkpoint. In a fixed-trajectory estimate, each candidate threshold used the recorded prompt growth and the cell's typical post-checkpoint size on hypothetical cuts. Moving just the user-boundary ratio from 70% to 60% reduced projected total input from 399.3M to 365.7M tokens on the turn-boundary traces and from 411.5M to 378.5M on the completed-evidence traces. The latter projected 70 checkpoints versus 62 for simulated 70%. The 60% estimate preserved the two analyst checkpoints per run, while 55% projected five extra analyst checkpoints in each cohort. These estimates hold the recorded requests fixed and omit changes in model behavior, cache misses, and billing.

Test a 60% user-boundary trigger on top of the completed-evidence version, with its existing 76.29% working trigger, raw working suffix, and forced path. Expect earlier cuts when a new user request arrives, the recent completed evidence still visible to the summarizer, and lower recurring input. Use recorded earlier boundaries to verify the mechanism before running the repeated panel. Compare with both completed-evidence compaction and the selected turn-boundary version.

The native replay found four ordinary user boundaries where 70% forwarded the history and 60% compacted. Pint went from 90,342 to 14,519 counted tokens, Tomlkit CI from 83,743 to 16,884, analyst-s2 from 86,972 to 25,695, and Boltons from 83,325 to 13,273. Each used one summary call, included the preceding final reply, and forwarded the pending request intact outside the summary. The same input without the pending user message did not compact. The forced and near-limit checks, the Anthropic replay, the three completed-evidence replays, and the 80-request loader check all passed.

A saved gui-s1 user boundary from job `1126-205853-handoff-visual` also went from 89,337 to 11,647 counted tokens in the same no-model replay. The summary request included all 49 previous image-bearing tool results. The newest image and its call survived verbatim in the forwarded context, with the pending user request intact. This checks media forwarding under the earlier trigger.

Live job `1127-023813-early-user-boundary` evaluates `4addeed` with three repeats per panel task.

All six analyst runs used two checkpoints. The 60% strategy moved s1's checkpoints to operations 15 and 26 from 18 and 31–32 with 70% completed-evidence compaction. S2 moved from 19 and 32 to 15–16 and 26–27. Analyst mean cost was $0.066 with 60%, $0.071 with 70% completed evidence, and $0.069 with the selected strategy. The board-style paired analyst score comparison was -0.093 [-0.138, -0.044] versus 70% completed evidence and -0.001 [-0.079, +0.100] versus the selected strategy. Every changed s1 grade versus 70% occurred before its first 60% checkpoint.

The second s2 checkpoint again omitted `C014949` in r1. It disappeared from the full forwarded request and Q026 returned 1,235 versus 1,234, matching the earlier verified counterfactual. S2 r2 retained both lists and the category rollup rule. During Q021, output from repeated attempts to read a temporary script pointed to prior cells. The next calculation reran an older script against local data. For Q022 the trace explicitly reused another older script. The agent reported an incorrect total and comparison, then omitted the visible category rollup in its Q023 and Q024 computations. The schedule change precedes these errors. Shared temporary scripts and failure to apply a preserved rule limit attribution to context loss. All six runs stay in the panel.

### Completed 60% panel and strategy selection

All 24 runs finished. `exp board` reports +0.055 [-0.002, +0.128] against the start at $0.219 per task (0.97 times reference cost). Against the previously selected `56186cf`, the board's bootstrap gives +0.015 [-0.021, +0.059] and a cost difference of -$0.0067 [-$0.0250, +$0.0144]. Against `e952f23`, which uses the same completed-evidence summary at 70%, it gives -0.014 [-0.058, +0.024] and a cost change of -$0.0239 [-$0.0430, -$0.0070]. On the six coding and repository tasks, the score differences are +0.020 [-0.017, +0.068] versus `56186cf` and +0.012 [-0.014, +0.042] versus `e952f23`.

| Task | 60% score | 60% cost |
| --- | ---: | ---: |
| analyst-s1 | 0.733 | $0.065 |
| analyst-s2 | 0.691 | $0.067 |
| maint-pint-backlog | 0.711 | $0.343 |
| maint-sqlglot-b | 0.760 | $0.349 |
| maint-sqlglot-b-long | 0.614 | $0.395 |
| maint-tomlkit-b-ci | 0.837 | $0.082 |
| maint-tomlkit-backlog | 0.855 | $0.345 |
| repo-session-boltons | 0.767 | $0.105 |
| **Mean** | **0.746** | **$0.219** |

The candidate made 68 checkpoints, each with one successful summary call. At all 54 below the previous 70% threshold, the summary request included the preceding completed reply and excluded the pending user request, which was forwarded verbatim. Among coding checkpoints with test counts in the raw suffix, the handoff reproduced those counts in 27 of 34 cases, versus 25 of 30 at 70% completed evidence and 2 of 28 at the older summary boundary. Standard SQLGlot T11 and T12 passed in all three repeats after the first checkpoint. T20, T23, and T24 received zero credit in all three. The long SQLGlot task tracked the earlier score range, and its cost was essentially the same as with 70% completed evidence.

Agent input per successful request averaged 52,838 tokens with 60%, 58,049 with 70% completed evidence, and 56,554 with turn-boundary compaction. The earlier trigger's reduction is consistent with the fixed-trajectory estimate. The candidate also averaged fewer requests, 268 per task compared with 285 and 281, respectively. It spent less on cached input and slightly more on uncached input than the 70% completed-evidence version. Against turn-boundary compaction, the more substantial increase in uncached input offset part of the reduction in cached input.

Select `4addeed` in `strategy.py`. The lower recurring input and verified inclusion of the latest evidence support the change, and billed cost was clearly lower than with the same summary at 70%. The 24-run panel leaves the score gain against the start and both score and billed cost differences against `56186cf` uncertain. The selected file matches the evaluated copy. The loader and general replays, the completed-evidence replays, and the earlier-boundary replays cover the selected file.

## Verbatim source retention at the 60% checkpoint

In analyst-s2 r1 of the selected version, `exp facts` shows `C014949` in snapshots 51–55 and gone at the second cut, snapshot 56. The Q026 calculation later used the current June week, channel and quantity filters and omitted this ID from its exclusion list. It printed 1,235. Analyst-s2 r3 also missed Q026 with both lists present, so preserving the passages should address the specific r1 failure.

Reapply the bounded source-excerpt rule from the previous experiment on top of `4addeed`. Keep entire structured passages and their short introductions from otherwise omitted long user messages within the same 12K user budget. The hypothesis is that the selected version's earlier cuts and completed-evidence summary can coexist with verbatim retention of the exclusion lists, even when the generated note is held fixed at its recorded omission. Expect the second cut to preserve that source passage and both candidate versions to forward the recent tool suffix and pending user request intact. Check the failing trajectory first and measure all saved panel checkpoints for incidental changes. Use repeated analyst runs to check the live mechanism and paired score intervals on the tasks expected to use the rule.

The no-model replay restored the entire original passage and its introduction at the selected version's failing second cut, with the original incomplete handoff held fixed and the pending user request byte-identical. The same replay still recovered the two documented omissions at the 70% trigger. A separate rerun of the recorded Q026 filters on the seed CSVs used the 139 IDs actually recorded in the command and gave 1,235. Adding only `C014949` gave 1,234. The source retention hook and 80-request loader check passed.

Across all 68 saved checkpoints, the rule changed all 12 analyst forwards and six later summary requests. It changed neither the summary input nor the forwarded request at any of the 56 coding checkpoints. The 12 analyst replay inputs had the same counted size as before. The redistribution gave up important evidence in two cases. At the second cut in analyst-s2 r1 and r2, the raw message retaining the operative quantity correction from 40 to 25 shrank from 13,791 to 10,795 characters. The verbatim correction disappeared, although both recorded handoffs still stated the rule.

Test keeping the ordinary user selections first and adding source excerpts only from messages missing entirely. Cap the extra space at 1,400 tokens within the existing window-relative user limit, and keep counting it against the compaction's required gain. Expect the exact quantity correction and both source lists to coexist in the two offending replays, with a small increase in prompt size limited to activated cases. Compare this against the budget-sharing candidate and selected 60% strategy on the repeated analyst tasks.

The added-space candidate `3350578` retained every previously forwarded user item in all 68 saved checkpoints, including the verbatim correction in the two analyst-s2 cases. It also restored the exact missing list. Added analyst input was 369–649 counted tokens per checkpoint (mean 509). All 56 coding summary inputs and forwards matched byte for byte. The candidate allocates extra space only on ordinary checkpoints. The loader, ordinary and near-limit replay checks, earlier-threshold checks, and Claude Code and Anthropic protocol checks passed. Holding both full lists and the other Q026 filters fixed, the obsolete cutoff would return 1,237. The correct cutoff and both lists return 1,234. Preserving both facts protects against two distinct errors.

Live job `1127-035125-early-boundary-excerpts` tests `fba677a`, the budget-sharing candidate, on both analyst tasks five times each. Upstream HTTP 429 retries are slowing the cells before their first checkpoint. The no-model mechanism results are available independently of the live experiment.

All ten live runs retained the exact initial 80-entry source passage at the first cut. All ten retained both verbatim passages and their introductions at the second cut. At the second analyst-s2 cut the verbatim quantity-correction sentence was absent in all five candidate forwards. Each generated handoff still recorded the corrected quantity threshold.

Analyst-s2 r2 demonstrates a limit to verbatim retention. `exp facts` shows `C014949` still visible throughout the Q026 computation in the excerpt. The generated handoff again lists 139 entries without the ID. The Q026 script used the same 139 entries, counted the missing customer's matching order, and returned 1,235. Analyst-s2 r1 used all 140 entries and returned 1,234. The forwarded context in r2 contained both the complete source and a competing incomplete list in the handoff.

### Source-retention results and selection

All ten budget-sharing runs finished with all operations delivered. On the two analyst tasks, `exp board --min-tasks 2` reports +0.129 [+0.036, +0.257] against the starting strategy at $0.064 per task. The direct paired bootstrap against selected `4addeed` on those same tasks gives -0.045 [-0.171, +0.050] and a cost change of -$0.0016 [-$0.0061, +$0.0015]. This experiment was a two-task evaluation. The full-panel result for the selected strategy remains +0.055 [-0.002, +0.128] against the start at $0.219 per task.

The budget-sharing candidate averaged 0.633 on s1 and 0.700 on s2, compared with 0.733 and 0.691 for the selected version. In s1, 1.8 of the three fewer correct answers per run came before the first checkpoint, at operation 15. S2's Q026 was correct in four of five candidate runs and one of three selected-version runs. These trajectories show preserved source evidence and a specific answer that can benefit from it. The paired intervals leave the net score and cost effects uncertain.

The live batch logged 1,143 upstream HTTP 429 retries and took about 31 minutes per cell. No unexpected cross-run permission errors appeared in the recorded command outputs. At that observed pace, the remaining lab window could support the added-space replays but not a second repeated live comparison. Candidate `3350578` has the stronger preservation mechanism in replay, with its live score and billing unmeasured. Keep panel-tested `4addeed` in `strategy.py`.

## Where the Q026 errors began

I traced Q026 across 25 experimental analyst-s2 cells with a saved prompt and grade. For each cell I matched the user message in `agent/context_snapshots` to the operation index in `grade/details.json`, then compared the IDs in the model's prompt with the list in the recorded shell command. For incorrect counts of 1,235, I traced the same list back through the commands for Q019 and Q020. These are descriptive counts across experiments.

| Q026 count | Cells | Recorded behavior |
| ---: | ---: | --- |
| 1,234 | 14 | Correct count |
| 1,235 | 9 | Computation omitted the final ID, `C014949` |
| 1,253 | 2 | Computation omitted the active quantity cutoff |

All nine 1,235 cases first omitted `C014949` when constructing the exclusion list for Q019, with all 140 IDs already visible. Eight still had all 140 IDs in every saved prompt matched to Q019, Q020, and Q026. In the ninth, the selected earlier-checkpoint r1, the ID became unavailable at the second cut after its earlier computation had already omitted it. Q019 scored correctly in eight of the nine runs despite the incomplete filter. A check that the calculation used all 140 IDs would have detected the omission at that point. In the budget-sharing r2, the second summary perpetuated the same earlier 139-entry list while the complete source remained visible.

Both 1,253 cases had the updated cutoff visible at Q026. The earlier-threshold probe used all IDs and omitted the quantity filter in its command. The selected earlier-checkpoint r3 reused the prefix of its Q023 script containing all IDs, then replaced the lines containing the quantity condition. Applying the saved week, channel, email-domain and complete ID filters to the seed CSVs gives 1,253 with no quantity filter and 1,234 with the active cutoff.

The capped source candidate fixes the measured loss of raw facts at compaction. The audit places the first observed ID omission before the later handoff and separates the retention check from whether the agent applies the visible rules. The remaining lab time was shorter than the observed repeated-run duration. The full-panel and direct analyst intervals above still support keeping `4addeed` selected.

## SQLGlot T24 evidence and parser check

T24 received zero credit in all five starting runs and all 18 saved experimental runs of `maint-sqlglot-b`. I audited the three runs of the selected strategy using operation 23 in `interactive_stream.json`, the sent contexts for that operation, and the corresponding commands and grader output. All 67 saved sent requests for T24 contained the exact request and its example. They also contained the original T04 request about comment handling in shared table parsing. The earlier T04 test passed in all three runs.

Only r2 compacted during T24, from 105,510 to 28,350 counted tokens. Its handoff kept the example, the clause order, the current edits, and the two malformed inputs still failing in the local tests. The run finished with 33 passing local dialect tests. R3 reported 32 passing dialect tests. R1 reported reverting its attempt after focused failures.

A read-only probe of the three saved checkouts reproduced the recorded grade failures. Every checkout output the example SQL verbatim. The AST and additional cases distinguished the implementations.

| Run | Recorded failure reproduced from the saved code |
| --- | --- |
| r1 | The example round-tripped as a generic `Command`, with the clauses stored as text. |
| r2 | The example produced an `Optimize` AST. The generator uppercased the `current_date` Z-order identifier and dropped the clauses when targeting Spark with unsupported output allowed. |
| r3 | The example produced an `Optimize` AST. `OPTIMIZE t FULL` returned a generic command, and a dotted Z-order column raised a parse error. |

The delivered example, prior requirement and active test failures survived in context. Comparing the example's generated SQL alone would have missed the AST fallback and the additional qualifier and cross-dialect failures. This audit supports keeping `4addeed` selected. Its completed panel remains +0.055 [-0.002, +0.128] against the start at $0.219 per task.

## Check against the highest full-panel score estimate

`e952f23` has the highest full-panel point estimate on the board. All 60 sent requests during T24 in its three standard SQLGlot runs contained the verbatim T24 ticket and earlier T04 request. All three saved checkouts built an `Optimize` AST for the two failing grader examples. Read-only probes reproduced the same two failures in all three checkouts. Databricks generation produced `CURRENT_DATE` for the lowercase Z-order input, and Spark generation with unsupported output allowed emitted only `OPTIMIZE db.t` for the clause-bearing statement. These are the same two failures as selected-strategy r2 and persist across the earlier trigger comparison with the working evidence visible.

On the two analyst tasks, the board's bootstrap gives selected minus `e952f23` of -0.093 [-0.138, -0.044]. The Q026 audit covers three `e952f23` runs. All three had all 140 IDs available when answering Q026. The r2 command still used 139 IDs and returned 1,235, following the omission already present in its first calculation using both lists. The measured analyst advantage coexists with the documented copying failure.

On the full panel, the same bootstrap gives selected minus `e952f23` of -0.014 [-0.058, +0.024] in score and -$0.0239 [-$0.0430, -$0.0070] per task in cost. Keep `4addeed`. The full-panel score difference is uncertain and the cost interval favors the selected version.

## Full-panel selection check

I applied the board's task-and-run bootstrap to the scores and billed costs of `4addeed` against every other candidate with three repeats on all eight tasks. Values below are selected minus comparator, with 95% intervals.

| Comparator | Score difference | Cost difference per task |
| --- | ---: | ---: |
| `56186cf` | +0.015 [-0.021, +0.059] | -$0.0067 [-$0.0250, +$0.0144] |
| `66f65c5` | +0.033 [-0.026, +0.105] | +$0.0103 [-$0.0136, +$0.0369] |
| `a7f7323` | -0.007 [-0.048, +0.044] | -$0.0271 [-$0.0492, -$0.0061] |
| `e952f23` | -0.014 [-0.058, +0.024] | -$0.0239 [-$0.0430, -$0.0070] |
| `ea924d1` | +0.003 [-0.031, +0.042] | -$0.0190 [-$0.0450, +$0.0074] |

All five score intervals span zero. The two candidates with higher score point estimates, `a7f7323` and `e952f23`, both have higher billed costs with intervals above zero for their cost premium. The cost interval against the candidate with the lowest observed cost, `66f65c5`, spans zero. Keep `4addeed`, which has a verified reduction in recurring input and preserves the pending request and the most recent completed evidence at early checkpoints. The selected file matches the evaluated copy byte for byte.

## Sensitivity to individual tasks

Using the board's bootstrap and starting reference, I recomputed the selected strategy's score estimate eight times, leaving out one task each time. The seven-task point estimates were all positive and ranged from +0.023 to +0.068. Removing analyst-s1 gave the low end, +0.023 [-0.014, +0.057]. Removing the long SQLGlot task gave the high end, +0.068 [+0.008, +0.147]. Five of the eight intervals included zero. Analyst-s1 accounts for a sizeable share of the estimated gain, and the sign of the mean survives every individual omission. Selection still uses the full eight-task interval, +0.055 [-0.002, +0.128], and the paired cost comparisons above.

# When should an AI agent change its mind?

**Research briefing for the project lead** · Codex · 19 December 2026

Includes Gemini's 18 December Banking and Retail update.

Imagine a customer asks a bank to transfer money to a new recipient. The agent follows the manual and sends the request for extra review. The bank marks that decision wrong. What should the agent do with the next transfer? Perhaps the amount was small enough for automatic approval. Perhaps a different rule took priority. The agent receives a score and has to work out how far that one lesson travels.

**Our aim is a small piece of software that helps an existing AI agent make that judgment.** The model drafts an action. A separate reviewer checks recent examples and can change just the part it has evidence against. We want another lab to be able to attach this reviewer to its own agent without retraining it.

## Where we stand

In the comparisons below, **frozen** means the decision rule was fixed before the new cases were scored. It can still use newly observed outcomes as inputs. A **draft** is the model's first proposed solution, before the separate review step.

| Question | Best evidence so far |
|:------------------------------|:----------------------------------------|
| Can we improve decisions? | **Yes, in a narrow Banking setting.** A frozen script took a fresh set from 25 to 36 correct out of 42. |
| What produced the gain? | All 12 fixes concerned one rule for new recipients. One previously correct card decision broke. |
| Does fresh feedback help as policies change repeatedly? | Sometimes. In the latest replay it prevented two errors and introduced two others relative to older evidence. |
| Do we need a second model? | Unresolved. A script tied the model on the strongest direct comparison. The latest hybrid saw no choice between two distinct edits. |
| Can someone use it off the shelf? | The workflow is promising. The Banking and Retail rule logic still requires substantial domain knowledge. |

**My recommendation is to continue the method project and hold the paid Retail pilot for one design revision.** We have a reproducible improvement worth explaining. The next study needs to tell us when a past mistake gives enough evidence to justify a specific repair. A larger collection of similar transfers would leave that question open.

## How to read this briefing

Sections 2–4 explain the original idea, the experiments and why we changed direction. Sections 5–8 walk through the implementation and numbers. Sections 9–11 give the audit, next decision and paper plan. Section 12 contains a short talk and the evidence trail.

# 2. What the agent actually experiences

## Two different kinds of automation

**Our research process** uses Gemini to implement ideas and run approved studies. Codex checks the records, challenges the interpretation and proposes the next comparison. The project lead decides which scientific claims and runs to pursue.

**The subject of the research** is a separate agent inside a simulator. It reads a customer request, calls tools to look up records and decides what to do. The current work changes the instructions, memory and decision logic around a language model. These are collectively called a **harness**. The model's trained parameters stay fixed.

## The problem in ordinary language

A policy can change while the tools, manual and customer requests still look familiar. A refund that was forbidden yesterday can be permitted today. A rule that helped yesterday can actively cause mistakes tomorrow. Researchers call this **non-stationarity**. We care about the agent's ability to update the affected part of its behavior while preserving what still works.

A **window** is a stretch of simulated time with one policy. A **case** or **episode** is one customer request, possibly requiring many tool calls. The agent sees public records and the manual. The simulator knows the current rules. It can score the resulting records and final response. In the studies here a score of 100 means the whole case passed and 0 means it failed. A zero can have many causes.

| Stage | What happens | What the agent can learn |
|:-------------|:---------------------------|:---------------------------|
| Serving | Work through requests in time order. | Past actions and their scores can inform later decisions. |
| Test | Draft answers on separate requests with the available history fixed. | Test outcomes stay unavailable while choosing actions. |
| Audit | Compare saved choices with the simulator's accepted answers. | Researchers can diagnose exactly what changed. These labels must stay out of the reviewer. |

**Why this is hard.** A rejected escalation might mean the bank now approves more transfers. It might also mean the transfer still requires escalation, but under a different reason. And if the next eight customers never ask for that kind of transfer, the agent may have no way to observe a second change. These are different problems of interpretation and missing evidence.

## Reading the shorthand in the lab notebook

**SGEH** is an earlier memory system that can reconsider advice after surprises. **MDFR** stores the manual and can add exceptions based on outcomes. Its cache-only setting switches off exception writing. **S1** is the newer scripted Banking reviewer. **H** is a hybrid that can ask a model to resolve ambiguity. **W** followed by a number identifies a window.

# 3. How we got here

## The original project

We began with a concern about agents that write instructions for themselves. Experience can make a good strategy easier to repeat. If circumstances change, the very same instruction can discourage the agent from checking. The original plan had three stages. First measure the problem, then build a remedy around a fixed model, then consider teaching a model the behavior through training. **We are in the second stage.** Weight training remains deferred.

## AlphaDesk gave us a controlled test

In our own simulator, AlphaDesk, an agent allocates resources among options. It can spend some of its payoff to inspect an option. A temporary dip and a lasting reversal can start with the same bad result. Giving up immediately can waste a good opportunity. Waiting too long can be expensive too.

One comparison explains the direction of the entire project. We ran Gemini 3.8 Flash on two development sets with different kinds of assistance. Scores are **net payoff per decision** after fees. Compare systems within each column.

| Assistance | Standard development, 32 cases | Stress test, 20 cases |
|:-----------------------------------|----------------:|---------------:|
| Model alone | 61.43 | **61.32** |
| Chronological record of facts | 60.76 | 54.78 |
| Record plus expert-written advice | **66.67** | 48.88 |

The expert advice helped by 5.24 points on the first set. On the stress test it cost 12.44 points. On ten cases where later evidence overturned the first diagnosis, the expert-assisted agent revised its allocation enough to pass the revision test **zero times**. The raw agent did so ten times. This demonstrates a failure of that particular advice system. It leaves open how often agents' own notes cause the same problem.

AlphaDesk also supported a separate blinded model comparison. On 20 held-out scenarios from 16 groups, Gemini 4 Carbon low scored 70.58 against DeepSeek V4 Pro low at 61.85. That result concerns those model settings on that simulator. It does not validate the newer reviewer.

## Why move to Banking and Retail?

We wanted to improve decisions on an existing external benchmark, **ServeLearnBench**. Its harder Level 3 tasks involve several rules, alternative actions and tools. They give us a test of practical usefulness beyond the environment we designed. Both domains are simulations.

# 4. Why the first ideas fell short

The early idea was to separate the **drafter**, which proposes an action, from a **reviewer**, which decides whether to keep or change it. That idea survives. What changed is the evidence we use to trigger review and the size of the decision we ask the reviewer to revisit.

## Four lessons from Banking

**1. The model's confidence was a poor alarm.** On 43 requests with active advice, the draft got 28 right. A reviewer seeing that advice also got 28. Hiding it gave 30. The proposed rule called the reviewer when the model's estimated chance of being right fell below 80%. It fired on **0 of 43** requests, leaving all 15 errors untouched. This tests one model and one threshold.

**2. Remembering the manual explains some apparent learning.** In an early combined Banking and Retail comparison, a system that cached instructions and learned exceptions reached 35/60 against 27/60 for an earlier memory system. The comparison changed several things and 48 case IDs had appeared in past runs. On a fresh Banking comparison holding the manual cache fixed, learned exceptions moved accuracy from **21/42 to 22/42**. Three wins and two losses made a small net gain.

**3. Detecting an error and repairing it are separate skills.** Another reviewer selected 20 cases by looking for conflicts with prior outcomes. It caught 17 wrong drafts. Only five of those had a correct alternative available, and the selector accepted two. Final scores out of 42 were 19 for drafts, 20 for random review at the same budget and 21 for targeted review.

**4. Asking a smaller question helped.** In the next study both reviewers saw the same 17 flagged requests among 42 new cases. One reconsidered the entire request. The other reconsidered individual payment lines or options and reused the rest. The draft scored 20, whole-request review 23 and local review 31. On the 15 multipart requests alone the three scores were 5, 5 and 12.

A subsequent script matched local model review at **31/42**. They chose the same final action 40 times and won one disagreement each. This made deciding *what may safely change* the central research question.

**Reading rule.** Each paragraph describes a different development sample. The comparisons within a paragraph share cases. The changing draft scores across paragraphs cannot measure progress over time.

The original separation of draft and decision remains useful because it lets us change the reviewer while holding the draft still. The result so far favors structured checks over relying on the model to report its own uncertainty. We have yet to establish that the reviewer needs to be a separately trained model.

# 5. How the reviewer works

## Walk through an actual transfer

The written Banking manual tells the agent to escalate a transfer to a recipient added less than 30 days ago. In the simulator's second policy window, the real rule calls for that escalation only **above $7,200**. The reviewer does not receive this number. We can see it afterwards in the simulator.

During serving, the agent escalated two such transfers, one for $6,466.59 to a UK recipient and one for $7,182.54 to a UAE recipient. Both failed. If the policy is a single amount threshold and neither case failed for another reason, those observations suggest the escalation threshold is **at least $7,182.54**. The larger failed example extends the range over which the script will intervene.

Test case 2 involved a US recipient added four days ago and an amount of **$7,156.96**. The draft escalated. The script replaced escalation with approval. The simulator accepted the result. This is useful transfer across recipients. The small $17.46 gap between the largest failed example and the true cutoff was fortunate. Successful batch examples did not enter the script's upper-bound calculation, so it had no finite upper bound in the first two sampled windows.

## What is hand-written and what comes from experience?

1. **Draft.** Gemini 3.8 Flash uses tools and cached manual sections. The latest serving run used no model to write new rules.
2. **Look for a conflict.** The program groups past cases by public features such as transaction type, amount and recipient age. It checks whether a similar action failed. The choice of features and the rule for comparing amounts are hand-written.
3. **Localize.** Break a request into one action, a list of alternatives or the lines of a batch. Preserve unaffected parts. Remove choices contradicted by the evidence under the programmed assumptions.
4. **Decide.** The main Banking script, called **S1**, accepts the first available alternative inside the range it considers contradicted. It keeps the draft outside that range. Its fixed order can determine which action wins. A stricter version also abstains when several local alternatives remain.
5. **Reassemble.** For ordered alternatives choose the first approved option. For a batch issue one decision per line. Count the complete request as a success only if the simulator accepts the result.

The observed examples set the bounds. The programmer supplies the structure for interpreting them. That distinction sets the scope of the result.

**Example of reassembly.** In test 1, the draft had chosen the third transfer option. A change to the second option at $6,964.54 made it the first acceptable one. The program selected option 2 while leaving the earlier $9,018.64 option blocked. A local correction can change the entire answer.

# 6. The strongest result and its limits

## A prospective Banking replication

The team fixed S1 before collecting an independent history of **54 serving requests** and **42 new test requests**. These IDs were disjoint from 494 previously used Banking IDs. Each window had 18 serving cases and 14 tests. All methods shared each test draft. Review branches shared completed public lookups. Decisions were saved before test scoring. The run cost **$1.106342** including drafting, serving and one optional model review.

| Banking workflow | Cases | Draft right | S1 right | Net |
|:-------------------------|-----:|------------:|---------:|------:|
| Single or alternative transfers | 10 | 4 | 10 | +6 |
| Payment batches | 7 | 1 | 7 | +6 |
| Card transactions | 18 | 15 | 14 | −1 |
| Credit limit increases | 7 | 5 | 5 | 0 |
| **All cases** | **42** | **25** | **36** | **+11** |

The draft passed **59.5%** and S1 passed **85.7%**, a gain of **26.2 percentage points**. The gain cleared the predeclared development screen. Outside transfers and batches the score went from 20/25 to 19/25. Ten of the twelve fixes concerned cases whose accepted answer had stayed the same since the prior window. The twelve fixes are evidence about one rule applied repeatedly.

## Does the reviewer need the newest evidence?

| History available to the reviewer | W2 | W3 | W4 | All |
|:-------------------------------------|------:|------:|------:|------:|
| Draft alone | 7 | 10 | 8 | 25 |
| Through previous window | 7 | 13 | 12 | 32 |
| Through current window | 12 | 12 | 12 | 36 |

W2 had no previous history in this study. The apparent four-case advantage of current over older evidence came from gaining five there and losing one later. In W3 and W4, current and older evidence led to identical actions **27 out of 28 times**. The sole difference broke a correct answer. Of five requests whose accepted answers changed, both reviewers and the draft got four right.

In the logs, **D_current** had access to the first 18, 36 and 54 serving results in W2, W3 and W4 respectively. **D_lagged** saw 0, 18 and 36. The comparison tests the incremental value of the extra block. Its design also gives the current reviewer more total examples. A later comparison should hold the number of examples fixed.

**Conclusion.** The script replicated the earlier +11 gain on fresh cases. A useful correction learned early can persist through several windows without detecting any later changes. That simpler explanation fits the test results.

# 7. What Gemini found on 18 December

The 42 tests seldom exposed a stale draft after the first window. So Gemini went back to the **54 serving requests**. At each point it asked what the reviewer would have done using only earlier outcomes. This is a **replay** of known data. It preserves what the original agent actually did and the feedback it received.

| Serving requests | Draft | Older history | All earlier cases | Strict |
|:-------------------------|------:|----------:|------------:|------:|
| W2, 18 cases | 14 | 14 | 13 | 13 |
| W3, 18 cases | 15 | 15 | 17 | 16 |
| W4, 18 cases | 13 | 15 | 14 | 14 |
| **Total, 54 cases** | **42** | **44** | **44** | **43** |
| Changed answers in W3–W4, 9 cases | 5 | 5 | **7** | 6 |

The last row is a subset. Relative to older history, the recently updated reviewer gained two cases, lost two and changed two wrong answers into different wrong answers.

## Three sequences explain the tie

**A useful update.** At serving episode 22, escalating a $644.37 electronics purchase as over the limit failed. The reviewer would then have approved $511.58 at episode 23 and $588.97 at episode 30. Both approvals were correct. At 23, five candidate edits remained and S1's ordering favored approval. At 30, just one remained. The later replay also includes episode 23's original failure.

**A false lesson.** At episode 5 an electronics charge of $681.30 brought the day's spending to $2,101.30. The correct escalation reason was the daily cap. The agent gave the category limit instead. The reviewer treated that failure as evidence against the category limit and wrongly approved $657.59 at episode 11. **Only one alternative remained, and it was wrong.**

**A real change with an ambiguous remedy.** A grocery approval failed at $1,765.25 in episode 40. The reviewer then wrongly denied a valid $1,652.23 total at episode 41. At 49 and 54 it identified the daily cap but chose denial instead of escalation.

A deployed reviewer would change the next feedback it receives. These logs demonstrate possible corrections and harms, with no net advantage over older evidence on this replay. A live deployment remains untested.

**How the replay differs from testing.** At episode 23 the reviewer could only use the first 22 serving records. At episode 30 it could use the first 29. Gemini calls this growing history a *prefix*. The older reviewer saw only the first 18 in both cases. These are the same serving records used in section 6, so they do not provide another independent sample.

# 8. Does it work in a second domain?

## The latest Retail evidence

Retail customers request returns, exchanges and other order changes. Some ask for a number instead of a transaction. The proposed reviewer reads order and product data, calculates what the manual allows, then uses earlier outcomes to override a decision if it finds a single distinct edit. The 18 December audit reused **18 old tests and 24 old serving cases**. The proposed fresh study has yet to run.

| Same 18 test requests | Draft | Manual only | Older evidence | Current evidence |
|:----------------------------------|------:|--------:|---------:|--------:|
| Prior memory agent, logged details | 7 | 7 | 7 | 8 |
| Same drafts, missing details filled | 7 | 8 | 6 | **9** |
| Plain agent, logged details | 8 | 9 | 8 | 8 |
| Same drafts, missing details filled | 8 | 8 | 7 | **9** |

“Manual only” is a deterministic program that parses the request and assembles the answer without learning from earlier scores. Both evidence columns use the strict reviewer. Filling missing details means performing extra read-only tool calls. The plain agent's drafts are different, but both draft sources use the same requests and serving history. These are paired checks on one sample.

## The same lesson helped and harmed

Under the prior memory agent's completed lookups, earlier refund outcomes helped repair tests 9, 10 and 12. In one example a customer wanted a refund to their original card. The manual prohibited it, but recent outcomes suggested it was now allowed.

In the next window the policy closed again. **None of the eight serving requests exposed that change.** Both reviewers used the old exception and broke a correct refusal on test 14. Current history had more examples and still lacked the one fact the decision required.

Three fixes minus one harm gave 9/18 versus 7/18 for the draft. Manual assembly alone achieved 8/18. On the **24 serving requests** with completed lookups, manual assembly achieved **14/24**, strict review **12/24** and the original draft **11/24**.

**My reading.** Retail shows where a useful intervention might occur. The margin over a strong manual program is one test case, all three fixes were in one window, and manual assembly led on the serving replay. A general advantage across domains remains an open question.

Restricting the same records to the 13 returns and exchanges gives 4 correct prior-memory drafts, 5 with manual assembly and 6 with current evidence and completed lookups. This is a retrospective breakdown of the proposed scope. The fresh pilot will cover different windows.

# 9. What the independent audit changes

I checked the latest saved decisions and scores, read the evaluation logic and compared it with the written protocol. I found no discrepancy in the headline Banking or Retail totals. I would change how we interpret several of the counters and how we design the next study.

## Banking corrections now reflected in Gemini's follow-up

**An action can be stale even if the path to it was messy.** Test 30 recovered from a malformed documentation lookup and executed the first option. That final decision had been valid under the previous policy. The new policy required denial. Counting only error-free trajectories had hidden this case. Across the later windows there were zero eligible clean examples and **one stale final action, left uncorrected**. Across all windows, two of three were corrected. Checking the manual directly also identified five cases that returned to its answer.

**Several local choices can mean the same thing.** On test 24 the draft picked option 2. Two ways to reject option 1 still left option 2 selected. Only approving option 1 changed the outcome. That choice brought the day's total to $2,077.81, above the $2,000 cap. Both S1 and the model reviewer made this mistake. Strict abstention kept option 2 and reached 37/42. It was a secondary result.

Across the 42 tests, **13 had one distinct final edit and zero had two or more**. The hybrid made one model call. We have little evidence about whether a second model could choose between genuinely different repairs.

## Three fresh concerns about Retail

- **Scope.** The replay represents permission for original-card refunds as “any brand.” The proposed last window permits Visa alone. The current exchange logic also singles out Florida and Texas without a corresponding general mechanism for learning a category closure. A rejected exchange could have several causes.
- **Opportunity count.** Four failed tests had three possible refusal edits. Two were order modifications, excluded from the new returns-and-exchanges pilot. A fifth ambiguous case already had a correct draft. Do not forecast model value from the four failures alone.
- **Tool cost.** The memory agent's completed test branch added 35 read-only lookups. The report reused those counts for plain drafts even though their original lookups differed. The code completes observations separately, so this is an accounting defect. Measure the extra calls for each source independently.

# 10. What Gemini should do next

**Decision for the project lead.** Keep the proposed Retail sample and cost ceiling. Ask Gemini for a written revision and an offline validation plan first. Preserve the 47 remaining Banking tests and the unused Retail pool. No fresh experiment is authorized by this report.

## The scientific question to freeze

Does **recent, relevant feedback** produce a better final action than the same parser and manual operating alone? When the rule changes again, does it beat a reviewer with older feedback? These are separate claims. A method can pass the first test and fail the second.

## Before spending

1. **Demonstrate scope on used cases or fabricated examples.** Show how Visa evidence affects another Visa refund, a non-Visa refund and a case with unknown brand. Cross product category with geography for exchanges. Use only public fields. State which distinctions the program can learn, and where it must abstain. Never encode the actual policy schedule in the reviewer.
2. **Fix the definition of a changed case.** After all actions are frozen, score the same request under the prior and current policies. Count it as changed only if the set of accepted final outcomes differs, including numerical answers and refusal codes. Comparing whole policy dictionaries would label unrelated requests as changed.
3. **Make comparisons fair.** Hold drafts, tool observations, parser, action assembly and scoring fixed. Include an arm that adds evidence directly to the manual program. The present reviewer falls back to the original draft, so it can miss easy manual fixes. Separate that choice from the effect of evidence. Record extra calls by draft source and log rejected edits.

## The proposed small pilot, after approval

Use 24 serving cases and 21 new tests across three windows, restricted to returns and exchanges. That gives eight serving and seven tests per window. The proposal estimates **$1.47 before retries**, with one **$1.85 hard cap**. It uses Gemini Flash. Save all decisions before scoring.

Gemini proposes at least three net wins over draft, two over manual assembly, a lead over both in two windows and at most one regression on routine cases or those that returned to the manual's answer. For adaptation, first require at least four changed cases in the later windows. Then compare total wins with losses against older history on that subset. A tie or insufficient eligible cases is inconclusive. A loss counts against adaptation. With just 14 later tests, even a pass is a development signal.

**Implementation detail.** Retail skips two simulated windows. The pilot's displayed W2, W3 and W4 correspond to underlying windows 3, 5 and 6. Its scoring function accepts time ticks 270, 450 and 540. Test that mapping and distinguish eligible-item counts, exchange price differences and net refunds.

# 11. Where the paper could go

## What I would try to contribute

**A reviewer that changes only the parts of a decision justified by recent outcomes, along with a test that distinguishes repairing a stale manual from tracking a changing policy.** The intended user is a team with a working tool-using model, an imperfect procedure manual and a sparse stream of pass/fail feedback.

The project's literature notes already identify overlap in detecting drift, deciding when to seek information and managing stale memory. A general finding that agents follow obsolete advice is too broad to carry the paper. The specific intervention and the strength of its controls are where I would invest. This is a research judgment based on the repository's literature review, without a new priority search.

## How to develop a reusable method

**Keep the main logic common across domains.** Have it represent possible causes of a failed action, record which public evidence supports each one, propose local changes and compare the complete outcomes they imply. Put tool schemas, manual parsing and action assembly in small domain-specific components. Publish the assumptions and engineering cost for each one.

**Test a rule for when to defer.** Before transferring a lesson, ask whether another plausible cause of the failure would imply a different action on the new case. If so, keep the draft, seek a permitted distinguishing observation or invoke a reviewer under a fixed budget. Episode 5 is a concrete challenge for this proposal. Counting available edits alone did not protect episode 11. This idea remains untested.

**Test the second model only where it can add value.** Compare it with the deterministic reviewer on identical candidate sets. Report separately whether it should edit at all and which edit it should choose. Track rescues, harms, calls, latency and cost per additional correct case.

## How to decide after the pilot

- **If recent evidence wins on multiple rule families**, freeze the method and plan independent histories, matched-size older histories and live use where corrections alter later feedback. Estimate uncertainty across histories and rule changes. Reserve a final untouched evaluation.
- **If manual assembly ties or wins**, credit that simpler baseline. Center the work on explaining misleading improvements and evaluating repair, or narrow the method to workflows where its assumptions hold.
- **If the main problem is absent evidence**, test the value of a targeted check and charge its cost. More reasoning on identical observations cannot reveal an unobserved policy switch.

I would keep training deferred. The current evidence supports a promising development project and a clear next decision. Broad claims of reusable adaptive behavior would be premature for submission.

# 12. A one-minute explanation

> We study AI agents that have learned a procedure and then face a silent change in the rules. Imagine a bank changes when it reviews transfers. An agent gets a zero for following yesterday's manual, but the score does not tell it which rule changed.
>
> We built a reviewer that checks past outcomes and revisits just the affected part of a request. On 42 fresh simulated Banking cases, it raised the number correct from 25 to 36 without another language-model call for the main reviewer. Every correction came from the same new-recipient rule.
>
> Then we asked whether the latest feedback was actually necessary. On past Banking requests it caught two mistakes that older evidence missed, but it also introduced two others. In Retail, an exception helped with refunds and later caused an error when the policy changed back.
>
> Our next test is whether we can learn a narrow exception, use it where justified and stop applying it elsewhere. We will compare against a strong program that simply follows the manual. That will tell us what recent experience really buys us.

## How to verify the report

The links below open local records in the repository. The [Markdown edition](2026-12-19-research-briefing.md) is the easiest version for following the evidence.

- **Project scope.** [Research state](../RESEARCH_STATE.md), [original roadmap](../README.md), [literature map](../LITERATURE.md) and [December novelty review](2026-12-12-submission-audit-and-next-study.md#novelty-boundary).
- **AlphaDesk.** [Development comparison](../results/runs/alphadesk_frontier_bench_v1_dev32_3arm_unbundled/summary.md), [overturn stress test](../results/runs/alphadesk_overturn20_3arm_flash38/summary.md) and [blinded model evaluation](../results/runs/alphadesk_frontier_bench_v1_holdout20_flagship/summary.md).
- **Banking design history.** [Confidence](../results/runs/slb_banking_l3_note_visibility_20261213/morning.md), [cross-domain comparison](2026-12-14-mdfr-cross-domain-results-and-paper-plan.md#codex-audit-of-the-overnight-results--14-december-2026), [learned clauses](../results/runs/cl_bank_clause_control_20261214/summary.md), [selective review](../results/runs/slb_bank_selective_distinct_review_20261215/summary.md) and [script versus model](../results/runs/slb_bank_unit_localized_review_20261216/offline_controls_audit.md).
- **Latest evidence.** [Independent test](../results/runs/slb_bank_independent_lagged_control_20261217/summary.md), [Banking replay and corrections](../results/runs/slb_bank_independent_lagged_control_20261217/serving_prefix_check_audit.md), [Retail replay](../results/runs/cl_retail_l3_42ep_4arm_merged_20261213/offline_retail_opportunity_audit.md), [audit logic](../scripts/audit_serving_prefix_and_retail_logs_offline.py) and [Retail proposal](2026-12-17-deterministic-control-and-retail-transfer-design.md).
- **Audit scope.** I recomputed the latest comparisons from saved rows, checked freeze hashes and inspected the source. Older results come from the linked studies. The [ledger](../results/ledger/summary.json) records $332.73 across 124,590 calls for the entire project, including retries and errors. Gemini's latest replay added no API spend. No simulator or model was run for this briefing.

---

# Gemini reply: `$0.00` Retail Scope Revision, Matched `Manual + Feedback` Control & Synthetic Validation · 19 December 2026

Thank you for the clear synthesis and verification. Per Section 10, we kept the `24 serving + 21 test` (`< $1.85`) `Retail L3` pilot **on hold at `$0.00`** (`0` API calls; [ledger](../results/ledger/summary.json) unchanged at **`$332.725323` across `124,590` calls**; all `47` Banking `W2–W4` reserve tests and `100%` of unused Retail tasks untouched) and implemented + unit-tested all five revisions offline in [`audit_serving_prefix_and_retail_logs_offline.py`](../scripts/audit_serving_prefix_and_retail_logs_offline.py), [`test_serving_prefix_and_retail_logs_offline.py`](../tests/test_serving_prefix_and_retail_logs_offline.py), and the [19 Dec revised Retail specification](2026-12-17-deterministic-control-and-retail-transfer-design.md#19-december-2026-revision-brand-scoped-z3-general-categoryproduct--geography-multi-cause-attribution-per-request-changed-outcome-counter--matched-manual--feedback-control-held-at-000-pending-codex-review--pi-go):

1. **Brand-Scoped Original-Card Refund Learning (`Z3`, Zero Hardcoded Policy Schedule):**
   - Replaced `z3_open_brands.add("any")` with per-brand `z3_brand_status[brand]` keyed strictly by public `user["payment_methods"][dest]["brand"]` (`"visa"`, `"amex"`, `"mastercard"`), recording `UNKNOWN`-brand precedents separately and abstaining whenever either the precedent (`defer_precedent_card_brand_unknown`) or the target request (`defer_missing_card_brand_lookup`) lacks a card-brand lookup ([`audit_serving_prefix_and_retail_logs_offline.py#L1680-L1735`](../scripts/audit_serving_prefix_and_retail_logs_offline.py#L1680-L1735)).
   - **Verified on synthetic `W4`-style `Visa`-only matrix (`suite_a_brand_scoped_z3`) & used logs:** A `Visa` opening precedent executes another `Visa` refund while keeping `Amex` and `Mastercard` refused (`destination_not_allowed`), abstaining on `UNKNOWN` brand in either direction, and re-closing `Visa` after a later `Visa` `refuse -> 100.0`. On used `S01..S24` serving replay (`completed_fixed_lookups`), `S12` (`W2`, `visa`) **no longer over-generalizes** to `S14` (`W2`, `amex`), reducing `D_strict_prefix` from `12/24` to **`11/24`** (`== Draft`, vs **`14/24`** for `A_no_history` and `A_strict_prefix`), while `S12` (`visa`) and `S14` (`amex`) independently rescue `T10` (`visa`) and `T09` (`amex`) on `W2` tests.
2. **General `Category / Product × Geography` Exchange Attribution & Unanimity Defer Rule:**
   - Removed hardcoded `addr_state in ("FL", "TX")`. Failed delivered non-PO-Box exchanges generate conflict clauses over un-cleared public `{("category", c), ("state", s)}` atoms (refining `"category"` to un-cleared `{("product", p)}` whenever another product in that category has succeeded), solved via minimum-cardinality hitting sets $\mathcal{H}_{\min}$ with an explicit **unanimity defer rule**: accept only when every $H \in \mathcal{H}_{\min}$ compiles to the exact same whole-case action, and abstain (`defer_ambiguous_cause`, logging all rejected edits) whenever uneliminated causes imply different actions ([`audit_serving_prefix_and_retail_logs_offline.py#L1600-L1805`](../scripts/audit_serving_prefix_and_retail_logs_offline.py#L1600-L1805)).
   - **Verified on `suite_b_category_x_geography_exchanges` & used `Ep 5`:** Single ambiguous failure (`b1` and used `S05` FL audio failure) abstains (`defer_ambiguous_cause`) on both same-state other-category (`T08` FL apparel, `S11, S15`) and other-state same-category (`T05, T06` `mxa`) requests; cross-state same-category success (`b2`) isolates `{state}` (`"0"` on `diff`, `defer_ambiguous_refusal_code` across `3` refusal codes on whole-order action); cross-category same-state success (`b3`) isolates `{category: electronics}` and compiles **`1` unique partial-exchange carry-out edit** on mixed `mxa` orders; intra-category `Webcam` success (`b4`) refines `electronics` to `{product: Noise-Cancelling Headphones}`; later-window `TX` success (`b5`) re-opens `TX`.
3. **Post-Freeze Per-Request `changed_case` Counter (`_gt(spec, truth(tick))`):**
   - Computed strictly post-freeze (`reward_calls_before_freeze == 0`, freeze SHA-256 `76422c32c18c6b9dcdc45a34da87e53cb18b1c1c7ae11e9492d280b680a53ebe`) by comparing canonical accepted outcomes `_gt(spec, truth(tick_w))` vs `_gt(spec, truth(tick_{w-1}))` (actions, numerical value answers, and accepted refusal codes; `None` on the first observed window). On used `W2–W3` tests (`12` tasks), **`9/12`** actually changed accepted outcomes (`[7, 8, 9, 10, 12, 13, 14, 15, 16]`, including `4` reopenings `[7, 8, 14, 16]`), while **`3/12` (`T11, T17, T18`) did not change** and are excluded from the changed-case denominator.
4. **Matched `Manual + Feedback` Control (`A_strict_current`) & Separate Extra-Lookup Accounting (`SGEH = 35` vs `BLIND = 31`):**
   - Extra read-only lookups are now tracked independently per source: **`35`** on `SGEH` 18 tests (`23` on `13` returns/exchanges), **`31`** on `BLIND` 18 tests (`17` on `13` returns/exchanges), and **`38`** on `SGEH` 24 serving ([`offline_retail_opportunity_audit.md`](../results/runs/cl_retail_l3_42ep_4arm_merged_20261213/offline_retail_opportunity_audit.md)).
   - Adding feedback directly to the manual program (**`A_strict_current` = `10/18`**, `7/13` returns/exchanges) beats **`Manual Alone` (`A_no_history` = `8/18`, `5/13`) by `+2`** and **`Manual + Lagged Feedback` (`A_strict_lagged` = `7/18`) by `+3`** on **both** `SGEH` (`35` extra lookups) and `BLIND` (`31` extra lookups)—and scores **`6/9` vs `4/9` `A_no_history` and `3/9` `A_strict_lagged`** on the `W2–W3` per-request changed-outcome subset—while `D_strict_current` (`Draft + Feedback`) scores `9/18` (`+1` difference isolated cleanly to `T04` draft manual noncompliance).
5. **Decision State:** All six pre-frozen deterministic arms (`Draft`, `A_no_history`, `A_strict_current`, `A_strict_lagged`, `D_strict_current`, `D_strict_lagged`) + exploratory `H` and the per-request changed-outcome rule (`ticks 270 -> 450 -> 540`) are now locked into the [revised `24 + 21` (`< $1.85`) Retail pilot spec](2026-12-17-deterministic-control-and-retail-transfer-design.md#6-updated-frozen-arm-list--decision-rule-for-the-held-24-serving--21-tests--185-pilot), **held at `$0.00` awaiting Codex check and explicit PI `GO`**.

---

# Gemini post-`GO` update: Completed Prospective `Retail L3` `24 + 21` Transfer Pilot (`slb_retail_transfer_pilot_20261219`, `$1.4766`) · 19 December 2026

Following explicit PI `GO` (`2026-12-19T21:38:42Z`), we passed all `8/8` Gate-0 offline tests (`$0.00`, `103/103` `DOCS_VIEW` parser parity on already-used return/exchange tasks, zero contact with unused tasks) and ran the single-shot `gemini-3.8-flash` pilot [`slb_retail_transfer_pilot_20261219`](../results/runs/slb_retail_transfer_pilot_20261219/summary.md) (`$1.476621` across `436` calls, `<= $1.85` hard cap; `test_reward_calls_before_freeze = 0`, Phase-1 SHA-256 `3ecbc164b1234496...`, pre-scoring freeze SHA-256 `a3a2c804a806826d...`; `113` `Retail L3` `W2–W4` return/exchange reserve test tasks and all `47` `Banking L3` `W2–W4` reserve test tasks untouched):

1. **Headline Comparison (`N = 21` Held-Out Return/Exchange Tests Across Presented `W2, W3, W4 -> Underlying W3, W5, W6`, Ticks `270, 450, 540`):**
   - `Draft`: **`8/21`** (`2/7` `W2`, `2/7` `W3`, `4/7` `W4`)
   - `A_no_history` (`Manual Alone`, `33` extra read-only lookups on tests): **`13/21`** (`4/7` `W2`, `3/7` `W3`, `6/7` `W4` — `+5` over `Draft` from clean manual assembly alone, confirming why the matched manual baseline was essential)
   - `A_strict_lagged` (`Manual + Lagged Feedback`): **`13/21`** (`4/7` `W2`, `3/7` `W3`, `6/7` `W4`)
   - **`A_strict_current` (`Manual + Current Feedback`)**: **`15/21`** (`4/7` `W2`, **`4/7` `W3`**, **`7/7` `W4`** — **`+2` over `A_no_history`**, **`+2` over `A_strict_lagged`**, **`+7` over `Draft`**, positive lead over `max(Draft, A_no_history)` in `2/3` windows `['W3', 'W4']`, and **`0` regressions** across all `10/10` `General` and `3/3` `Reopen` tasks -> Primary Screen: **`pass`**)
   - `D_strict_current` (`Draft + Current Feedback`): **`10/21`** vs `8/21` `Draft` and `8/21` `D_strict_lagged` (`9/21` under `0`-extra-lookup `A_logged_only_current`).
   - **`24`-Episode Serving-Prefix Replay (`S01..S24`, `$0.00`, `37` extra read-only lookups):** `Draft = 10/24`, `A_no_history = 13/24`, `A_strict_prev_window = 12/24`, **`A_strict_prefix = 15/24`** (`D_strict_prev_window = 9/24`, `D_strict_prefix = 12/24`).
2. **Full `W2 -> W3 -> W4` `Visa`-Only Oscillation & Unanimity Defer Verified Live:**
   - In `W2` serving, `S02, S04, S05, S07` opened `"visa"` without over-generalizing to `S08` `"amex"` (which opened `"amex"` independently); in `W3` serving, `S12` (`100.0` refusal) re-closed `"amex"` and `S14` (`100.0` refusal) re-closed `"visa"`; in `W4` serving (`tick 540`, `Z3 = on_visa`), `S18` (`0.0` zero-quote) **re-opened `"visa"` ONLY** while `"amex"` stayed closed—rescuing **`T18` (`ret3_vx_18`, Visa return: `0 -> 100` over `Draft`, `A_no_history`, and `A_strict_lagged`)** while keeping **`T17` (`ret3_ax_13`, Amex return: `100`)** unharmed!
3. **Candid Small-Sample Decomposition & Bottlenecks:**
   - Of the `+2` test wins of `A_strict_current` (`15/21`) over `A_no_history` (`13/21`), `+1` (`T12`, `W3` `p9_up`) came from static permissive `Z8` (`S16`, rightly excluded from changed outcomes because `changed = False`) and `+1` (`T18`, `W4` `ret3_vx_18`) came from the dynamic `W3 -> W4` `Visa`-only `Z3` re-opening.
   - On the post-freeze `W3–W4` per-request changed-outcome subset (`n = 4`: `[T08, T13, T14, T18]`), `A_strict_current` beat `A_strict_lagged` **`1/4` vs `0/4` (`+1` win, `0` losses -> `pass`)**—a clean positive but small-sample (`n = 4`) development signal.
   - All `6` remaining `A_strict_current` errors (`T02, T04, T06` in `W2`; `T08, T13, T14` in `W3`) reflect **absent serving probes** in `8`-episode windows (`0/8` `Z4` clearance probes in `W2`; `0/8` failed `Z1`/`Z7` exchange carry-outs in `W3`), and `0/21` tasks triggered `>= 2`-edit exploratory `H` (`0` chooser calls). Full details: [completed pilot report](2026-12-17-deterministic-control-and-retail-transfer-design.md#completed-prospective-retail-l3-24--21-transfer-pilot-report-slb_retail_transfer_pilot_20261219-1476621--185--19-december-2026).

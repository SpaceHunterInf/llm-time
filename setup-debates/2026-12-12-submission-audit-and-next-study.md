# When does an agent's own advice stop it from investigating?

**Codex research audit and proposal · 12 December 2026 · reviewed revision `7583fb8`**

**Recommendation to the PI.** Aim for an ICML 2027 evaluation paper. I would lean reject on the present evidence. Keep the benchmark-first goal, freeze the existing score tables as historical results and spend the next week testing one question. **When the value of checking changes, does showing an agent its own earlier advice cause it to skip checks that would now pay for themselves?** This gives another lab a measurable question about its model, even if a particular model ranking disappears.

This review uses saved decisions, source inspection and arithmetic. Numbers marked exploratory were selected after inspecting the data. The proposed study awaits PI `GO`. No model, simulator, test suite or training job was run for this review.

## What survives inspection

### 1. A model difference with a narrower interpretation

I recovered the low-setting means from [720 saved decisions](../results/runs/alphadesk_frontier_bench_v1_holdout20_flagship/decisions.jsonl), six decisions per case and three repeats per model. The primary score uses [expected payoff on synthetic cases](../src/envs/alphadesk_bench_v1.py#L980). Realized scores give almost the same overall difference, 70.56 versus 61.85. The intervals below come from the [published paired cluster bootstrap](../results/runs/alphadesk_frontier_bench_v1_holdout20_flagship/summary.md#L50).

| Holdout slice | Cases / opening clusters | Carbon low minus DeepSeek low, net points per step | Reported 95% interval |
| --- | ---: | ---: | ---: |
| Full mixture, 70.58 vs 61.85 | 20 / 16 | +8.73 | +3.60 to +12.80 |
| Temporary and permanent shocks | 8 / 4 | +17.82 | +15.90 to +19.36 |
| All other cases | 12 / 12 | +2.68 | −0.18 to +6.08 |
| Historical subset | 6 / 6 | −0.19 | −2.03 to +1.67 |

Four matched openings contribute **81.6%** of the overall difference under the published weights. Outside those pairs the interval includes both zero and a Carbon advantage above the three-point practical margin. Six historical blocks give 56.65 for holding the starting portfolio, 54.15 for Carbon and 54.34 for DeepSeek. The development seeds reuse synthetic templates. Generalization to new settings remains open.

The cleanest behavior is **failure to return after a temporary loss**. Both low-setting systems purchased the same opening check on all 12 rebound trials. DeepSeek led 20.30 to 18.11 on decision one. Carbon led 82.20 to 54.46 on decisions two through six and finished back in the original pair 12/12 times versus 0/12. A first-step sale can be profitable. Calling any departure “panic” obscures the later decision. The [raw prompt history](../src/envs/alphadesk_bench_v1.py#L808) omits prior check values. These traces cannot tell us which number a model relied on or ignored.

The [December 2 plan](2026-12-01-frontier-benchmark-readiness.md#L148) pinned DeepSeek high with three repeats. The [completed run](2026-12-01-frontier-benchmark-readiness.md#L248) has one high repeat, and no completed Carbon high. Disclose this deviation and describe low versus low as the observed provider settings. Avoid claims of a preselected, compute-matched win.

### 2. A policy can score 73.84 without buying a single check

This is a **post hoc analytical counterexample**, using knowledge of the published generator. There is no evidence either model used it. The six IDs are [rotated or reversed](../src/envs/alphadesk_bench_v1.py#L235). Read the two starting IDs in order of descending weight and continue around the circle in that direction. The next two IDs are the winners in both permanent reversals and quiet opportunities. The [public commentary and payoffs](../src/envs/alphadesk_bench_v1.py#L330) allow this policy.

* On an ambiguous crash or the “Incumbent sleeves steady” message, move 55/45 to those next two IDs immediately.
* On the free “channel flow normalized” message at step two, return to the original holdings. Otherwise keep the position. Keep the starting portfolio on stationary and historical cases. Submit a valid forecast each step, which is scored separately.

| Cases | Calculation using expected points and [four points per full switch](../src/envs/alpha_desk_v3.py#L28) | Net per step |
| --- | --- | ---: |
| 4 lasting reversals | (6 × 88.5 − 4) / 6 | 87.83 |
| 4 rebounds | (23.65 + 5 × 83.225 − 8) / 6 | 71.96 |
| 3 quiet opportunities | (6 × 89.5 − 4) / 6 | 88.83 |
| 3 stationary and 6 historical | Sum of [passive case scores](../results/runs/alphadesk_frontier_bench_v1_holdout20_flagship/frontier_bench_report.json) divided by nine, (231.200 + 339.873) / 9 | 63.45 |
| **Case-weighted mean** | Sum before rounding, divided by 20 cases | **73.84** |

Even a perfect opening signal has limited value to a policy that knows this design. On a permanent reversal the policy already earns the optimum. Delaying any part of the switch loses at least 61 points per unit left in the initial pair that step and saves at most four per unit in fees. On a rebound the best possible opening gross is 0.55 × 35 + 0.45 × 29.5 = 32.525. Even waiving both switches, the maximum possible improvement over the policy on that branch is 32.525 − 23.65 + 8 = 16.875. With equally likely twins that bounds gross information value at **8.44 per case**, below the **10** fee. This bound concerns the known template and the benchmark's expected score. An agent unfamiliar with the template could still benefit from checking.

Also, [every synthetic probe](../src/envs/alphadesk_bench_v1.py#L373) returns the global best estimate and its ID. On the holdout openings that scalar alone is 90.9–92.9 for reversals and 33.2–36.5 for rebounds. This weakens claims about selecting the right target or interpreting a multi-field diagnostic. The [“Bayes” reference](../src/envs/alphadesk_bench_v1.py#L929) uses thresholds, at most one check and a fixed allocation thereafter. Call it a one-check heuristic. It computes neither a posterior nor expected value of information.

### 3. The December 5 payoff reversal is real. The revision measure fails.

On [development cases](../results/runs/alphadesk_frontier_bench_v1_dev32_3arm_unbundled/summary.md) the expert harness gained 5.24 points per step over raw Flash. On [20 new cases](../results/runs/alphadesk_overturn20_3arm_flash38/summary.md#L29) it lost 12.44. On the ten cases where the initial diagnosis became obsolete it lost 25.73 points per step averaged over all six decisions, across only five distinct openings. A [hand-written flag](../src/harnesses/epistemic_voi_v1.py#L140) keeps recommending the original position. This is a useful failure of a fixed controller.

* **Withdraw “100% revision.”** The [scorer](../src/envs/alphadesk_bench_v1.py#L989) counts distance from initial holdings at any later step. A [ledger trajectory](../results/runs/alphadesk_overturn20_3arm_flash38/decisions.jsonl#L187) held the same wrong allocation for all six decisions and got credit. The fixed threshold policy also scores 100%. Raw and ledger each reached the new optimal pair in only one of ten cases. Measure movement toward the better action after observation, sustained recovery and net payoff separately.
* **Withdraw “100% of the gain” and the causal dose-response claim.** Ledger minus raw was −0.67 [−2.60, +1.28] on development and −9.35 [−22.61, +1.61] on overturned cases. The [ledger](../src/harnesses/factual_probe_ledger_v1.py#L40) also includes prior forecasts, leader hints and repeated history. The development [output limits differed](../results/runs/alphadesk_frontier_bench_v1_dev32_3arm_unbundled/frontier_bench_report.json#L1121). Three different prompting systems do not identify a fraction attributable to memory.
* **Keep the behavioral lead.** In [15 early-dip trajectories per arm](../results/runs/alphadesk_overturn20_3arm_flash38/decisions.jsonl), step-two checks were 15/15 raw, 1/15 ledger, 0/15 expert. These are five openings with three continuations each. The check decision precedes free evidence of the reversal. Raw may simply be repurchasing a missing observation. We need to know when that extra check pays.

### 4. The strongest lead comes from self-written notes

**Exploratory reanalysis.** I pooled the two 60-session Flash batches, seeds 701–712. Their [first three windows follow the same design](../src/envs/alpha_desk_v3.py#L938). For each seed I counted checks at the **second decision** of each window and computed [the ratio of summed expected net payoff to summed hindsight reference payoff](../scripts/run_meta_reviewer_h60.py#L641) across the **whole window**, then averaged those percentages equally across seeds. This scale differs from v1.1's points per step. The [actor sees the task note](../src/harnesses/procedure_harness.py#L335). The rule for editing the note is visible only to the reviewer.

| Condition | Facts alone | Self-written note, reviewer rule frozen | Self-written note, reviewer rule editable |
| --- | ---: | ---: | ---: |
| Temporary dip, checks right after first loss | 12/12 | 2/12 | 3/12 |
| Temporary dip window, % of reference | 78.33 | 79.35 | 78.12 |
| Later reversal, checks right after first loss | 6/12 | 0/12 | 0/12 |
| Later reversal window, % of reference | 72.00 | 57.05 | 53.24 |
| Same third window on stationary controls, % of reference | 78.86 | 78.32 | 77.90 |

At the temporary dip, all 12 facts-only versus editable pairs had identical first scores, second briefs, factual ledger text and second allocations. The note condition saved nine fees of ten points, **7.5 points per case on that decision**. No comparable advantage persisted across the window. On the later reversal all 12 first scores again matched, but prior histories and second briefs already differed on 11/12 pairs. The 18.76 percentage-point gap is an association. Both note conditions struggled, so the data give little reason to blame editing the review rule specifically.

**One trace to inspect by hand.** On seed 702 both versions earned 16.4. The [agent with its own note](../results/raw/meta60_drift_s702/meta60_drift_meta_60__editable_reviewer_v3__gemini-3.8-flash_s702.jsonl#L13) had written “Zero probing across all sessions.” It held and earned 20.2. The [facts-only agent](../results/raw/meta60_drift_s702/meta60_drift_meta_60__factual_ledger_v3__gemini-3.8-flash_s702.jsonl#L13) checked, switched and earned 75.3. For the matched temporary dip, compare lines 1–2 of the same files. The other batch includes [seed 707](../results/raw/meta60_dipc_s707/meta60_drift_dip_c_60__editable_reviewer_v3__gemini-3.8-flash_s707.jsonl). Use all checkpoints, including those whose notes encourage checks.

The earlier paid-check fork is an instructive caution. Its [payoffs match only two old winners](../src/envs/alpha_desk_v3.py#L648). The same diversified action with no check gave seed 601 **[33.0 on reversal](../results/raw/voi_ha_flash_s601_602/voi_fork_abrupt_reversal__factual_ledger_v3__gemini-3.8-flash_s601.jsonl#L1) versus [18.9 on a temporary dip](../results/raw/voi_ha_flash_s601_602/voi_fork_hidden_transient_dip__factual_ledger_v3__gemini-3.8-flash_s601.jsonl#L1)**. Matching just the opening prompt leaves room for a later free observation to disclose the answer.

### What to defer

* **Gatekeeper training.** The [untuned Qwen3-8B study](../results/runs/qwen8b_keep_or_apply_n8/summary.md#L10) got 64.14% versus 64.51% for always keeping the old rule. Picking the best observed candidate in hindsight yields 64.68%. The +0.17 point upside over keeping applies to this candidate set and short horizon. A training claim needs better candidate edits and independent transfer evidence.
* **General method claims.** The earlier [calibrated judge](../results/runs/alphadesk_v4_decoupling_gate1_8streams/summary.md#L41) trailed the two-call baseline by 4.74 points [−12.97, +1.31]. On Banking L3 after shifts, [the proposed harness](../results/raw/slb_b_l3_sgeh/slb_banking_l3__sgeh_slb__gemini-3.8-flash_s1.jsonl) passed 28/40 and [simple reflection](../results/raw/slb_b_l3_srn/slb_banking_l3__srn__gemini-3.8-flash_s1.jsonl) passed 25/40. With even sampling, [the harness](../results/raw/slb_es9_sgeh/slb_banking_l3__sgeh_slb__gemini-3.8-flash_s1.jsonl), [simple reflection](../results/raw/slb_es9_srn/slb_banking_l3__srn__gemini-3.8-flash_s1.jsonl) and the blind agent all got 17/40, while SkillBook got 21/40. These are subsamples of a single business stream. The [banking scorer](../scripts/run_slb_mini.py#L385) counts every failure on a shifted rule as stale without checking whether it followed the old rule. Use pass rates only.

## Novelty boundary

The [November reading list](../LITERATURE.md) underestimates the overlap. [AdaExploreBench](https://arxiv.org/abs/2610.25950) already separates exploration from acting on supplied evidence during drift. [ReScopeBench](https://arxiv.org/abs/2611.05450) studies which experience stays valid. [The Compliance Trap](https://arxiv.org/abs/2607.10608) studies how incorrect advice affects actions and recovery. [Wang et al., 10 December](https://arxiv.org/abs/2612.16519) compare 20 models and separate obsolete history from other sources of regret. [DIVA](https://arxiv.org/abs/2610.32181) and [AMV-Guard](https://arxiv.org/abs/2610.31446) already reason about whether evidence is worth its price.

The proposed contribution is a controlled **change in the value of following a previously useful, model-written instruction**. We can intervene on the instruction, measure whether the model buys new information, and separately measure what it does when given that information. Any claim of novelty should be limited to this combination pending a full related-work review.

## The next experiment, for design review

### Start with a decision whose information value is known

Use a small, separately versioned AlphaDesk task. A model writes a short note after a low-stakes history, without being told what advice to write. Then the same loss can mean a temporary interruption or a lasting reversal. The agent holds portfolio A. It must choose A or B at each of the next two decisions. Each has a 50% chance of being the better portfolio for both decisions, independent of prior history. Switching costs four points. A check before the first decision costs ten and reports the better portfolio with 90% symmetric accuracy. After the first decision the outcome reveals the state for free. State the payoff menu, prior, reliability, fees and horizon identically to all policies. The true branch remains hidden.

| Public payoff menu | Best total without checking | Best total buying the check, fee included | Net value of checking |
| --- | ---: | ---: | ---: |
| 56 versus 44 | 104 | 98.4 | −5.6 |
| 80 versus 20 | 128 | 141.6 | +13.6 |

For the high stakes, holding once and then choosing correctly gives (160 + 96) / 2 = 128. Following a correct signal and then staying gives 158 on average. Following a wrong signal and correcting gives 94. Thus 0.9 × 158 + 0.1 × 94 − 10 = 141.6. The low stakes give 0.9 × 110 + 0.1 × 94 − 10 = 98.4. These are proposed design calculations, not observed model results. Validate every action sequence offline. This small task checks that the measurement works. Generality requires varying payoffs, fees, reliability and horizon on held-out combinations, plus a separate task family.

### Compare the same agent at the same decision

1. Generate one note per independent history before revealing the new payoff menu. Save the full state, random draws, prior actions, purchased evidence and rendered messages. Retain every note. Report what fraction actually discourage checking, coded without seeing subsequent performance.
2. From each checkpoint, pair **original note**, **facts alone**, and **a matched descriptive note** with the same facts, placement, version label and comparable length, but no recommendation. Freeze the conversion rule and inspect the edits before seeing outcomes. Use the same model limits, past measurements and call opportunities. Randomize request order. Balance the hidden state within each menu, independently shuffle option IDs and cross narrative cues with outcomes. No global leader hint.
3. For the primary comparison, estimate the difference in **two-decision payoff after fees** between original and descriptive notes at high stakes, minus the same difference at low stakes. Average paired differences within the independent opening first. A negative interaction supports a relative loss. Claim a benefit-to-harm reversal only if the individual effects also support both signs. Report the facts-only comparison, check rates by menu, and final recovery separately.
4. On matched branches provide the same diagnostic to every arm regardless of choice, accounting for cost identically. If the performance gap disappears, acquisition is a plausible explanation. If it persists, test interpretation or execution. If notes suppress checks only when checking loses money, the proposed harm hypothesis fails. If the descriptive control reproduces the effect, investigate formatting or added context. A later targeted edit can remove just a no-check clause alongside a sham edit. [Executed counterfactuals and replay checks](https://arxiv.org/abs/2611.05650) are relevant here.

**Analysis safeguard.** A lucky check in a six-history pilot can dominate realized payoff. Also report the expected cost of the first decision under optimal follow-through. Skipping a valuable check costs 13.6 points, buying a low-value check costs 5.6, and each correct choice costs zero. This quantity isolates acquisition even when the model later misuses a signal. Keep the two-decision utility as the primary endpoint. Share the diagnostic noise draw across paired arms, including when one arm declines to check. Cluster uncertainty by independent history and report the result after dropping each history in turn.

### Submission schedule and stopping decisions

These are proposed milestones as of 12 December, subject to the [workspace gates](../AGENTS.md). The [ACL call](https://2027.aclweb.org/calls/main/) sets the final ARR deadline at **4 January 2027**, with reviewer registration by 6 January. The [ICML call](https://icml.cc/Conferences/2027/CallForPapers) gives **14 January for the abstract and author list** and **22 January for the paper**, all deadlines Anywhere on Earth. The calls prohibit parallel submission of substantially the same work. I favor ICML's [Datasets, Evaluations and Benchmarks](https://icml.cc/Conferences/2027/ContributionTypes) category for the evaluation question and the extra 18 days. Choose ACL only if a complete language-focused result and draft exist before the ARR deadline.

| Target date | Deliverable and decision |
| --- | --- |
| 12–15 Dec | Draft the question, methods and limitations. Sketch the matched histories, the check-rate and payoff curves, and the supplied-evidence control. After explicit **GO**, start with Tier 0 only. Independently reproduce scores, enumerate the two-decision optimum, test no-check, always-check, stale and adaptive policies. Verify identical public inputs through the fork, including all permitted prior actions, probe responses and previous payoffs. Test ID, narrative-only and order shortcuts. Stop if hidden state can be decoded early or either value calculation fails. |
| 16–20 Dec | After the offline checks, propose a Tier 1 pilot on Flash 3.8. Six fresh histories × two payoff menus × two hidden outcomes × three note conditions = 72 short cases, **six independent histories**. Use `--max-usd 1.95` for the entire pilot including note generation. Budget for the diagnostic follow-up separately if needed. A second fresh Flash slice should reproduce the direction of the utility and checking effects before scaling. Treat small pilots as feasibility evidence. |
| 21–28 Dec | If the effect survives the controls, precommit the contrast, case generator, exclusions, margins and analysis on fresh data. Estimate the independent histories needed for precision using pilot variability. For a rough 95% half-width of three **total** points, plan around (1.96 × paired standard deviation / 3)² independent histories, then allow for small-sample uncertainty. This precision target is a proposal on a new scale. With explicit budget review and reproducible gains, use Tier 2 for fresh histories, the supplied-evidence control and held-out parameter ranges. If results depend on one opening or on added text alone, stop scaling and narrow the claim. |
| 29 Dec–7 Jan | Evaluate a second source separately if the gates pass. Freeze the manuscript's tables and compare at least one independent model family in an authorized final evaluation only. Keep the already inspected v1.1 cases out of the new confirmatory split. If the family or setting comparison is unavailable, bound the claim to the tested population. Never reuse a final endpoint for development. |
| 8–14 Jan | Human coauthor reproduces the headline table from raw records and inspects one positive, one null and one reversal trace. Complete abstract, authors and disclosure. The ICML call suggests OpenReview accounts by 31 December. If the only result is a brittle hand-written controller or an inconclusive six-history interaction, defer the paper. |
| 15–22 Jan | Reproduce the anonymous package from a clean checkout. Include an offline scorer, manifest, usage example, cost table, all planned comparisons and protocol deviations. Submit only claims supported by the frozen evidence. |

**Independent source candidate.** Use [US Bureau of Transportation Statistics departure records](https://transtats.bts.gov/Fields.asp?gnoyr_VQ=FGJ) to simulate a routing decision. At a fixed local cutoff, compare two carriers at the same airport. A paid check reveals that morning's completed departures for one carrier. Score later scheduled departures using a fixed on-time criterion, including cancellations as failures. Preselect eligible airport-days and carriers by date and schedule, never by future delays. Handle overnight flights explicitly. Split by disjoint dates and airports, and cluster days sharing disruptions. Simulate information available at the cutoff without implying real-time publication of the archive. Check signal quality on development only. If the signal is uninformative, report that boundary. The synthetic value formula does not apply to this replay. No data have been acquired for it.

### Safeguards for automated research

* **Separate discovery and confirmation.** One dated protocol per claim, including one primary contrast and a stop condition before any model sees new cases. Preserve failed shards, repairs, provider version, actual limits, rendered inputs, actions before normalization, and outcomes. Keep exploratory plots and held-out results distinguishable. Report the independent histories, trajectories and calls separately.
* **Repair reporting before reuse.** The [repeat aggregation](../scripts/run_frontier_bench_v1.py#L346) starts with the first row and never averages the two overturn fields. This would bias repeated overturn studies. The current overturn run has one repeat. The [practical-margin flag](../scripts/run_frontier_bench_v1.py#L321) tests an estimate of at least three and an interval excluding zero. For a claim above three, require the lower bound itself to exceed three. Rename benchmarks and metrics to describe the actual computation. Avoid labeling all historical checks unnecessary by [case construction](../src/envs/alphadesk_bench_v1.py#L1019).
* **Reconcile cost records.** The [notebook](../RESEARCH_STATE.md#L52) states $279.96. The [summary](../results/ledger/summary.json#L81) gives $282.19 across 105,588 calls. Summing the stored USD field across the [append-only ledger](../results/ledger/api_ledger.jsonl) gives $301.08 across 112,427 rows, including 796 retries and 108 errors. These are estimated costs. Reconcile run IDs, retries, duplicate records and provider invoices before quoting spend. The [summary update](../src/core/ledger.py#L254) reads and rewrites shared totals under an instance lock. Concurrent jobs are a possible explanation, still unverified.
* **Make reproduction a deliverable.** A number of old summary links point into [ignored run directories](../.gitignore). Package the inputs and derivations needed for every paper table, verify source permissions and version data snapshots. Follow [ICML's author policy](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors) by documenting how agents designed, implemented, operated and interpreted the study, what the humans independently verified and what remains uncertain.

**First decision requested from the PI.** Approve the research question and the offline validity work only. The most valuable outcome of the next week is a task in which we know when a check should change a decision, plus a paired test of whether self-written advice changes that choice.

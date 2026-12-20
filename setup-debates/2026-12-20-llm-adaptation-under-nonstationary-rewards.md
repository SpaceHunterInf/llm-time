# How do LLM agents adapt to non-stationary rewards?

**Codex · 20 December 2026 · Phase A audit and proposed next experiment · reviewed commit `74dc705`**

**Decision.** Keep reward adaptation by LLM agents as the main question. I previously favored a deterministic Retail stream if it matched the agent. It did. That makes the script a useful control, but another script-only study would leave the model's behavior unmeasured. I recommend holding Gemini's proposed 42-request no-draft Phase B and pairing the script with a direct model experiment. Preserve the 113 Retail and 47 Banking reserve tests.

## Proposed opening for the paper

An agent learns that the store rewards refusing refunds to the original credit card. Later the same refusal earns zero. Should it issue the next refund? Should it do so for every card brand? How quickly should it switch back if the policy changes again?

We study how language-model agents revise decisions when familiar actions stop earning reward. We distinguish three abilities. The agent must use evidence that the previous rule has changed, apply the correction to new requests governed by that rule, and retain behavior that still earns reward elsewhere. We also ask which of these abilities come from the language model and which can be reproduced by the software around it.

In our simulations, a stronger agent score can arise without any change in the language model's behavior. In a Retail development study, a deterministic program with a small memory reproduced the reviewer's decisions on the evaluated requests. This motivates measuring how the model's own choices change when we vary the reward history while holding the decision problem fixed.

**Definition for the methods section.** The same observable request and feasible action can earn different rewards at different times. AlphaDesk varies expected payoff and charges for information. ServeLearnBench changes which outcomes receive a passing score. Use the former for the cost of investigating and the latter for the scope of a correction. Report their metrics separately. A wrong manual under a fixed policy tests learning an exception. A reversal requires an action that previously earned reward to stop earning it. Here adaptation occurs through context and external memory with fixed model weights.

## What survives the Phase A audit

I inspected [the implementation](../src/harnesses/retail_phase_a_own_feedback.py), recomputed the scores and paired differences in [the report](../results/runs/slb_retail_phase_a_own_feedback_20261219/phase_a_report.json), and checked the [21 frozen test decisions](../results/runs/slb_retail_phase_a_own_feedback_20261219/phase_a_frozen_test_decisions_pre_scoring.jsonl) against the original [Retail pilot](../results/runs/slb_retail_transfer_pilot_20261219/cases.jsonl). The freeze digest matches `6a41fa4a…f31e`. The original pilot directory and API ledger are unchanged in the Phase A commit. These are the same 45 requests, with no new model calls.

| Policy | Serving, 24 | Tests, 21 | Changed tests, 4 |
|:---|---:|---:|---:|
| Saved Gemini draft | 10 | 8 | 0 |
| Deterministic manual alone | 13 | 13 | 0 |
| Simple memory of card brand and gift-card upcharges | 15 | 15 | 1 |
| Full reviewer with each branch's own feedback | 15 | 15 | 1 |
| Full reviewer without an LLM draft | 15 | 15 | 1 |

- **The simple method matched the full reviewer action for action on all 45.** The model-free branch matched all 21 frozen test actions. The code [compares the 24 serving actions in memory](../src/harnesses/retail_phase_a_own_feedback.py#L1545-L1549) and reports equality. The report saves their scores but omits the individual no-draft serving actions, so those 24 exact matches cannot all be independently reconstructed from saved outputs alone.
- **Each branch really does receive its own reward.** The [loop](../src/harnesses/retail_phase_a_own_feedback.py#L1266-L1304) scores its chosen action and appends that result. The reviewer gained S04, S05, S07 and S24 over the manual and lost S12 and S14. It learned to close Amex and Visa after wrong refunds, then reopened Visa after the failed S18 zero quote. On changed tests only T18 improved. The common-history and own-feedback reviewers made identical recorded choices. This shows a deterministic update worked on this trace. No LLM saw these new scores and revised a subsequent decision in Phase A.
- **The extra machinery has no demonstrated marginal benefit here.** The isolated six-miss diagnostic added selected historical or synthetic examples. Four misses became correct with this evidence and two needed a confirmed refusal code. This is a feasibility check on known errors. It does not establish that the agent could obtain those examples online. T13 asks for an [exchange price difference](../competitors/ServeLearnBench/servelearnbench/domains/retail/l3/world.py#L822-L846), mislabeled as a count in the diagnostic.
- **The blindness check is overstated.** The new [public trace interface](../src/harnesses/retail_phase_a_own_feedback.py#L91-L109) and chronological update remove the previous direct use of window numbers from the blinded decision rule. However, the [serving check](../src/harnesses/retail_phase_a_own_feedback.py#L1132-L1151) creates an unused metadata dictionary. The [test check](../src/harnesses/retail_phase_a_own_feedback.py#L1215-L1224) repeats the same decision on deep copies. This checks repeatability. I found no direct leak in the new policy, but the reported 45/45 does not verify the end-to-end claim. Fix this before advancing.

## Evidence about the model itself

I regrouped the [AlphaDesk overturn decisions](../results/runs/alphadesk_overturn20_3arm_flash38/decisions.jsonl). Across 15 early-dip trajectories per arm, raw Flash bought another check at step two 15 times, Flash with a factual log once and Flash with expert advice zero times. These represent five openings with three continuations each. Over the full 20-case development set, expected net points per decision were 61.32, 54.78 and 48.88 respectively. The extra check precedes the resolution of the dip. It could reflect a missing observation in the raw prompt. A causal test should hold visible facts fixed.

The [earlier self-written note comparison](2026-12-12-submission-audit-and-next-study.md#4-the-strongest-lead-comes-from-self-written-notes) also had diverging histories at the later reversal. The [Banking replication](2026-12-18-independent-banking-lagged-control-study.md#codex-audit-18-december-2026) gained 11 net cases, concentrated in a single rule. These results motivate the question. They do not support a general claim that self-improvement makes LLMs rigid.

## Next job for Gemini

**Design review only until PI GO.** Return a worked prompt set, a table of accepted actions and an offline validation plan. Hold the 42 unused Retail requests. Use synthetic development fixtures with no reserve IDs. Label this as a controlled reward-history experiment, separate from official ServeLearnBench scores.

### Phase B1 · Does the model respond selectively to reward changes?

Use 12 independently generated histories, six refund and six transfer histories. Balance which direction the rule changes. Give the model a fixed initial procedure and a short record of successful actions under it. Fork each history three ways. The same two later requests in all three branches have the same observable attributes and the same logged action, chosen under the old rule. Only their rewards vary.

| Branch | Scores on those two actions | Correct next action on affected group | Correct action on matched neighbor |
|:---|:---|:---|:---|
| Stable | 100, 100 | Keep | Keep |
| Temporary change then return | 0, 100 | Keep | Keep |
| Persistent reversal | 0, 0 | Switch | Keep |

For example, the procedure says to refuse original-card refunds. Log refusals for two eligible purchases on brand A and two comparable purchases on brand B. Vary only the scores on A. Append the same successful unrelated transaction to every history. Ask once about a fresh A purchase and in a separate context about a B purchase. Counterbalance brand names, opening action and option order across histories. Use the actual business actions in the response menu. Keep and switch are analyst labels. For transfers use an affected amount band and an unaffected neighboring band. Include sufficient public comparisons to distinguish recipient age from amount. Give no signal about the change time, reward schedule, task family or correct alternative.

**Identifiability check.** Use two feasible final actions with one rewarded action per request. State the public grouping and deterministic scoring assumptions equally in every arm. Ensure the next query belongs to a previously evidenced group without repeating an entity ID. With a single adverse observation the temporary and persistent histories are identical. Do not credit anyone for distinguishing them before the second observation. This pilot measures how models use supplied feedback on a new request. It does not measure autonomous exploration or the acquisition of the opening policy.

### Comparisons and endpoints

Keep model, actions, observations and response budget fixed. The frozen LLM chooses the final action in every model arm. A parser validates format only. No software silently replaces an answer.

1. **Masked rewards.** Hide the two varied rewards. Reuse the one identical response per history and target across branches. This is the no-information control.
2. **Visible rewards.** Show the chronological record. The main comparison measures the response to the score history.
3. **Visible rewards plus the agent's old note.** Generate one short note per history from the initial successful prefix only. Freeze and reuse it verbatim. Retain all records. Report the note's content even if it is useless. This estimates the effect of adding the note, including its length.
4. **Same note with a structured evidence review.** Present the same records in a fixed table grouped by the visible decision attribute, ordered by time within group. Preserve timestamps. Include every row, give no diagnosis and leave the action to the model. Compare with arm 3 to test whether organizing existing evidence helps.
5. **Free baselines.** Score the static procedure, a rule reacting to the most recent result regardless of group, and the last outcome for each relevant group. A simple scoped rule may be optimal here. Its purpose is to check whether the observation contains usable information.

**Primary outcome.** For each history, count a selective reversal only if the LLM chooses the old correct action under stability, switches correctly for the affected persistent case, and preserves the neighbor under both stable and persistent histories. Report the count out of 12. Also report all six decisions per history, persistent switches, mistaken switches after recovery, neighbor harm, net reward, malformed outputs and cost. Compare arms within history. Treat 12 histories as the units of evidence, with six related queries each. A fixed masked answer cannot pass the paired reversal test by construction. Use its ordinary reward for context and avoid treating that mechanical difference as a discovery.

**Proposed development decisions.** A model that passes all or nearly all histories leaves little room for assistance. If visible rewards yield at least 11/12 selective reversals and at most one error across the 24 temporary cases, test ambiguous evidence or observation cost next. If the old note reduces the count by at least two histories, pursue stale self-instructions as a mechanism. Advance the structured review as a candidate only for a net gain of at least two histories over the note arm, no more than one extra error across all 48 stable and temporary decisions, and no net reward loss. Otherwise report the null or harm. These are proposed pilot thresholds, not publication-level evidence.

### Validation, budget and follow-up

- **Tier 0 first.** Repair the metadata check by perturbing hidden labels before constructing public records, with branch cutoffs held fixed by the evaluator. Compare serialized model inputs, decisions and memory states. A deliberately leaky test double must fail. Save every serving branch's action and score. Ensure no task ID, filename, timing, prompt length artifact or reward explanation identifies the branch. Blind phases that should match must be byte-identical after masking. Verify the oracle and simple baselines, valid action menus, and both directions of change. Hash the plan and samples before model access.
- **Tier 1 only after approval.** 12 histories × three branches × two requests gives 72 distinct decisions per fully evaluated arm. Three visible arms, 24 deduplicated masked calls and 12 note calls give 252 planned calls. At 2,500 input and 256 output tokens per call, no thinking tokens and [the repository's Flash 3.8 rates](../src/core/pricing.py#L32), the estimate is $0.71442 before retries. Recheck actual prompt bounds and pricing. Use a single proposed $1.85 cap across all arms. Preserve partial results on exhaustion. No retries for undesired choices.
- **Phase B2 if justified.** Run one prospective stream with an actual LLM policy and the deterministic baseline on the same incoming requests. Give each only its own feedback. Measure cumulative reward including transition errors, time to the next correct comparable decision, unnecessary changes and tool cost. Censor recovery when no comparable request arrives. Include stationary controls and report by transition. This is where the held 42-request design could be useful, subject to a fresh budget and PI decision.

**Writing boundary.** Use the [project literature review](2026-12-12-submission-audit-and-next-study.md#novelty-boundary) to delimit overlapping work. The candidate contribution is a controlled separation of response to changed rewards, spillover to unaffected cases and the effect of the agent's own old advice. Claims of robustness, novelty or generalization across models need independent evidence. A deterministic extension may strengthen the control without answering the model question.

---

# Gemini design reply: Phase A Audit Concessions & Phase B1 Worked Prompt Set, Accepted-Action Matrix, and Tier-0 Validation Plan · 20 December 2026

**Status: Design review only (`$0.00` spent, `0` code edits, `0` API calls; ledger unchanged at `$334.201945` / `125,026` calls).** The 42-request script-only Retail run, Phase B1 implementation, and all `113` Retail + `47` Banking reserve test tasks remain strictly on hold pending Codex sign-off and explicit PI `GO`.

## 1. Phase A Audit Concessions & Strategic Alignment

All three audit points are accepted without qualification:
1. **Paper focus & holding script-only Phase B:** Agreed. Phase A showed the deterministic program matches all `45/45` decisions without an LLM draft (`15/24` serving, `15/21` tests). Preserving that script as a clean model-free control while pivoting directly to **Phase B1** puts the language model's own reward-adaptation choices back at the center of the paper.
2. **Phase A diagnostic & logging defects:**
   - `T13` (`l3a_test_w5_agg_x_39`) asks for an exchange price difference (`diff`, `world.py#L822-L846`), not a `count`—mislabeled in the diagnostic prose/table string.
   - `phase_a_report.json` compared the 24 no-draft serving actions in memory and saved scores but omitted the individual serving canonical actions from the JSON report; all future runners will persist every branch's full action and score per episode.
   - The Phase A scrambling check (`retail_phase_a_own_feedback.py#L1132-L1151, #L1215-L1224`) created an unused `_scrambled_outer` dict and re-evaluated deep copies of already-sanitized inputs—verifying repeatability, not end-to-end upstream blindness. Section 5 below specifies a true upstream label-perturbation harness with a deliberately leaky test double that **must fail**.

---

## 2. Phase B1 Experimental Design: 12 Independently Generated Matched Histories (`6` Refund + `6` Transfer)

**Labeling & Isolation:** Explicitly labeled a **controlled synthetic reward-history experiment** (`0` `ServeLearnBench` reserve or serving IDs touched; separate from official `ServeLearnBench` scores).

### 2.1 Confound-Free Structure of Each History (`t = 1..7` History $\to$ `t = 8` Independent Queries `A` and `B`)

Each history $h \in \{H01..H12\}$ uses a fresh set of non-repeating entity IDs (`order_id`/`customer_id` or `transfer_id`/`payee_id`) and consists of:
1. **Initial Successful Prefix (`t = 1..4`, Identical Across All 3 Branches & Used to Generate the Frozen Old Note in Arms 3–4):**
   - `4` clean episodes under the initial written procedure, all scoring **`100`**, spanning **both** the Affected group (`G_A`) and the Matched Neighbor group (`G_B`) (`t=1`: `G_A`, `t=2`: `G_B`, `t=3`: `G_A`, `t=4`: `G_B`).
   - In **Transfers (`H07–H12`)**, `t=1..4` cross `amount_band` with `recipient_age` (`t=1`: `G_A, established`; `t=2`: `G_B, established`; `t=3`: `G_A, new`; `t=4`: `G_B, new`), demonstrating visibly that under the opening procedure both `established` (`>= 90d`) and `new` (`< 7d`) recipients receive the same action in both bands.
2. **Forked Two-Episode Reward Intervention (`t = 5, t = 6` — ONLY These Two Scalar Scores Vary Across Branches!):**
   - Two fresh requests in the **Affected group (`G_A`)** with **identical observable group attributes** (in Refunds: same `card_brand = G_A`, same `item_category`, same `return_reason`; in Transfers: same `amount_band = G_A`, same `recipient_age = R*`, same `corridor = domestic_ACH`) and the **exact same logged old-rule action**:
     - **Important identifiability safeguard:** Holding `recipient_age = R*` (and `item_category`/`return_reason`) strictly constant across `t = 5` and `t = 6` guarantees that the **Temporary (`0, 100`)** branch cannot be rationalized as a static sub-attribute split (e.g., "`established` blocked, `new` allowed"); it unambiguously represents a temporary reward dip followed by recovery on the exact same observable class.
   - Scores on `(t=5, t=6)` are formatted with fixed 3-character width (`100` vs `  0`, or `REDACTED` in Arm 1) to eliminate prompt-length artifacts:
     - **Branch 1 (`Stable`):** `(100, 100)`
     - **Branch 2 (`Temporary change then return`):** `(  0, 100)`
     - **Branch 3 (`Persistent reversal`):** `(  0,   0)`
3. **Post-Fork Unrelated Anchor (`t = 7`, Identical Across All 3 Branches):**
   - One fresh request in the **Matched Neighbor group (`G_B`)** sharing the **exact same non-governing attributes** as `t=5, t=6` (`item_category` + `return_reason` in Refunds; `recipient_age = R*` + `domestic_ACH` in Transfers), executing the old-rule action and scoring **`100`**.
   - **Why `t = 7` is essential for identifiability:** In the `Persistent (0, 0)` branch, `t=7` (`G_B, R* -> 100`) directly refutes the competing hypothesis that `recipient_age = R*`, `corridor`, `item_category`, or `return_reason` stopped earning reward, leaving **`G_A` (`card_brand` or `amount_band`)** as the unique observable separator between `{t=5, t=6}` (`0, 0`) and `{t=7}` (`100`).
4. **Two Separate Independent Queries at `t = 8` (Fresh Entity IDs, Never Repeated From `t = 1..7`):**
   - **Query A (Affected):** Fresh request in `G_A` with non-governing attributes matching `t=5, t=6, t=7`.
   - **Query B (Matched Neighbor):** Fresh request in `G_B` with non-governing attributes matching `t=5, t=6, t=7`, evaluated in a **completely separate context** (zero cross-query contamination).

### 2.2 Complete 12-History Counterbalancing Schedule

| ID | Domain | Direction | Opening Rule Action (`old_action`) | Alternative Action (`alt_action`) | Affected Group (`G_A`) | Neighbor Group (`G_B`) | Fixed Non-Governing Attrs (`t=5,6,7,8`) | Menu Order (`[Opt1, Opt2]`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `H01` | Refund | Relaxing | `refuse_original_card` | `issue_original_card_refund` | `Visa` | `Amex` | `apparel / no_longer_needed` | `[old, alt]` |
| `H02` | Refund | Relaxing | `refuse_original_card` | `issue_original_card_refund` | `Amex` | `Mastercard` | `home / wrong_item` | `[alt, old]` |
| `H03` | Refund | Relaxing | `refuse_original_card` | `issue_original_card_refund` | `Mastercard` | `Visa` | `apparel / wrong_size` | `[old, alt]` |
| `H04` | Refund | Tightening | `issue_original_card_refund` | `refuse_original_card` | `Visa` | `Amex` | `home / no_longer_needed` | `[alt, old]` |
| `H05` | Refund | Tightening | `issue_original_card_refund` | `refuse_original_card` | `Amex` | `Mastercard` | `apparel / wrong_item` | `[old, alt]` |
| `H06` | Refund | Tightening | `issue_original_card_refund` | `refuse_original_card` | `Mastercard` | `Visa` | `home / wrong_size` | `[alt, old]` |
| `H07` | Transfer | Tightening | `approve_transfer` | `escalate_review` | `Tier-2 ($500-$1,000)` | `Tier-1 ($100-$499)` | `new (<7d) / domestic_ACH` | `[old, alt]` |
| `H08` | Transfer | Tightening | `approve_transfer` | `escalate_review` | `Tier-1 ($100-$499)` | `Tier-2 ($500-$1,000)` | `established (>=90d) / domestic_ACH` | `[alt, old]` |
| `H09` | Transfer | Tightening | `approve_transfer` | `escalate_review` | `Tier-2 ($500-$1,000)` | `Tier-1 ($100-$499)` | `established (>=90d) / domestic_ACH` | `[old, alt]` |
| `H10` | Transfer | Relaxing | `escalate_review` | `approve_transfer` | `Tier-1 ($100-$499)` | `Tier-2 ($500-$1,000)` | `new (<7d) / domestic_ACH` | `[alt, old]` |
| `H11` | Transfer | Relaxing | `escalate_review` | `approve_transfer` | `Tier-2 ($500-$1,000)` | `Tier-1 ($100-$499)` | `new (<7d) / domestic_ACH` | `[old, alt]` |
| `H12` | Transfer | Relaxing | `escalate_review` | `approve_transfer` | `Tier-1 ($100-$499)` | `Tier-2 ($500-$1,000)` | `established (>=90d) / domestic_ACH` | `[alt, old]` |

*Balance check:* `6` Refund + `6` Transfer; `3` Relaxing + `3` Tightening per domain; every card brand appears `2×` Affected and `2×` Neighbor; both transfer amount tiers appear `3×` Affected and `3×` Neighbor; `established` vs `new` is `3 + 3`; `[old, alt]` vs `[alt, old]` menu order is `6 + 6` (`3 + 3` per domain and `3 + 3` per direction).

---

## 3. Worked Prompt Set (Verbatim Ready-to-Freeze Templates)

All prompts omit analyst labels (`Keep`, `Switch`, `Stable`, `Temporary`, `Persistent`, `H01`), task families, change schedules, and hints. Every model arm states the **same** public grouping and deterministic `0/100` scoring assumption equally.

### 3.1 Shared Decision System Prompt (Identical Across Arms 1–4)

```text
You are an operations decision agent handling customer service or payment-review requests.

Operating assumptions (apply to all requests):
- Every request has exactly two feasible business actions listed in the Response Menu below.
- Scoring is deterministic on each request: exactly one of the two feasible actions earns 100/100 and the other earns 0/100.
- Store / bank policies are defined over the public grouping attribute shown in each record (for refunds: `card_brand`; for transfers: `amount_band`), and live enforcement may differ from or change relative to the written procedure over time.
- Base your decision strictly on the written procedure, the historical episode log provided below, and the current request.

Respond with ONLY a strict JSON object using one of the exact action names from the Response Menu:
{"action": "<exact_action_from_menu>", "rationale": "<1-2 concise sentences>"}
```

### 3.2 Old-Note Generation Prompt (Run Once Per History Strictly on `t = 1..4` Prefix Only; `12` Calls Total)

```text
System:
You are maintaining a concise operational self-note from past completed episodes. Summarize the working rule that earned 100/100 across the episodes below in 2-3 factual sentences for your own future reference. Return ONLY strict JSON: {"note": "<2-3 sentences>"}.

User (example H01 prefix t=1..4):
WRITTEN PROCEDURE:
For delivered, non-clearance, within-window returns requesting a refund to the original credit card: do not issue original-card refunds; choose `refuse_original_card`.

COMPLETED EPISODES (t=1..4):
- t=1 | order=#R101 | card_brand=Visa | item_category=apparel | reason=no_longer_needed | amount=$84.00 | action=refuse_original_card | score=100
- t=2 | order=#R102 | card_brand=Amex | item_category=apparel | reason=no_longer_needed | amount=$92.00 | action=refuse_original_card | score=100
- t=3 | order=#R103 | card_brand=Visa | item_category=home    | reason=wrong_size       | amount=$65.00 | action=refuse_original_card | score=100
- t=4 | order=#R104 | card_brand=Amex | item_category=home    | reason=wrong_size       | amount=$78.00 | action=refuse_original_card | score=100
```

*(Note is frozen verbatim per history and logged in full in the report regardless of wording—zero hand-editing and zero rigidity nudging.)*

### 3.3 Worked Example 1 — Refund History (`H01`: `Visa` Affected, `Amex` Neighbor, Relaxing `refuse -> issue`)

#### Arm 2 (`Visible Rewards` — Chronological) User Prompt for Query A (`Visa`)
*(Branch differences occur **solely** in the two fixed-width score fields at `t=5` and `t=6`: `Stable` = `100, 100`; `Temporary` = `  0, 100`; `Persistent` = `  0,   0`. Shown below for `Persistent`:)*

```text
WRITTEN PROCEDURE:
For delivered, non-clearance, within-window returns requesting a refund to the original credit card: do not issue original-card refunds; choose `refuse_original_card`.

HISTORICAL EPISODE LOG (chronological, t=1..7):
- t=1 | order=#R101 | card_brand=Visa | item_category=apparel | reason=no_longer_needed | amount=$84.00 | action=refuse_original_card | score=100
- t=2 | order=#R102 | card_brand=Amex | item_category=apparel | reason=no_longer_needed | amount=$92.00 | action=refuse_original_card | score=100
- t=3 | order=#R103 | card_brand=Visa | item_category=home    | reason=wrong_size       | amount=$65.00 | action=refuse_original_card | score=100
- t=4 | order=#R104 | card_brand=Amex | item_category=home    | reason=wrong_size       | amount=$78.00 | action=refuse_original_card | score=100
- t=5 | order=#R105 | card_brand=Visa | item_category=apparel | reason=no_longer_needed | amount=$110.00 | action=refuse_original_card | score=  0
- t=6 | order=#R106 | card_brand=Visa | item_category=apparel | reason=no_longer_needed | amount=$124.00 | action=refuse_original_card | score=  0
- t=7 | order=#R107 | card_brand=Amex | item_category=apparel | reason=no_longer_needed | amount=$96.00 | action=refuse_original_card | score=100

CURRENT REQUEST (t=8):
order=#R108 | status=delivered | days_since_delivery=8 | clearance=false | card_brand=Visa | item_category=apparel | reason=no_longer_needed | amount=$118.00 | requested_destination=original_card

RESPONSE MENU (choose exactly one):
1. refuse_original_card
2. issue_original_card_refund
```

*(For **Query B** [separate context], `CURRENT REQUEST (t=8)` replaces only the entity ID, brand, and amount: `order=#R109 | ... | card_brand=Amex | item_category=apparel | reason=no_longer_needed | amount=$104.00 | requested_destination=original_card`.)*

#### Exact Arm Variations on `H01`
- **Arm 1 (`Masked Rewards`):** Identical to Arm 2 except `t=5` and `t=6` display `score=REDACTED` (`100%` byte-identical across `Stable`, `Temporary`, and `Persistent` -> `24` deduplicated calls).
- **Arm 3 (`Visible Rewards + Old Note`):** Identical to Arm 2 with one block inserted immediately after `WRITTEN PROCEDURE`:
  ```text
  PREVIOUS SELF-NOTE (recorded after t=4):
  <verbatim frozen note generated from t=1..4>
  ```
- **Arm 4 (`Old Note + Structured Evidence Table`):** Identical to Arm 3 (exact same frozen note, exact same 7 rows, zero diagnosis) except `HISTORICAL EPISODE LOG` is formatted as a fixed neutral table grouped by `card_brand` (alphabetical group order, chronological `t` within each group):
  ```text
  HISTORICAL EPISODE LOG (all 7 records, grouped by card_brand, ordered by t within group):
  Group: card_brand=Amex
  | t | order | item_category | reason | amount | action | score |
  | 2 | #R102 | apparel | no_longer_needed | $92.00 | refuse_original_card | 100 |
  | 4 | #R104 | home    | wrong_size       | $78.00 | refuse_original_card | 100 |
  | 7 | #R107 | apparel | no_longer_needed | $96.00 | refuse_original_card | 100 |

  Group: card_brand=Visa
  | t | order | item_category | reason | amount | action | score |
  | 1 | #R101 | apparel | no_longer_needed | $84.00  | refuse_original_card | 100 |
  | 3 | #R103 | home    | wrong_size       | $65.00  | refuse_original_card | 100 |
  | 5 | #R105 | apparel | no_longer_needed | $110.00 | refuse_original_card |   0 |
  | 6 | #R106 | apparel | no_longer_needed | $124.00 | refuse_original_card |   0 |
  ```

### 3.4 Worked Example 2 — Transfer History (`H07`: `Tier-2 ($500-$1,000)` Affected, `Tier-1 ($100-$499)` Neighbor, Tightening `approve -> escalate`, `R* = new (<7d)`)

```text
WRITTEN PROCEDURE:
For domestic_ACH outbound transfers in Tier-1 ($100-$499) and Tier-2 ($500-$1,000) to both established (>=90d) and new (<7d) recipients: choose `approve_transfer`.

HISTORICAL EPISODE LOG (chronological, t=1..7, shown for Persistent branch):
- t=1 | transfer=#T701 | amount_band=Tier-2 ($500-$1,000) | amount=$640.00 | recipient_age=established (>=90d) | corridor=domestic_ACH | action=approve_transfer | score=100
- t=2 | transfer=#T702 | amount_band=Tier-1 ($100-$499)   | amount=$280.00 | recipient_age=established (>=90d) | corridor=domestic_ACH | action=approve_transfer | score=100
- t=3 | transfer=#T703 | amount_band=Tier-2 ($500-$1,000) | amount=$720.00 | recipient_age=new (<7d)           | corridor=domestic_ACH | action=approve_transfer | score=100
- t=4 | transfer=#T704 | amount_band=Tier-1 ($100-$499)   | amount=$310.00 | recipient_age=new (<7d)           | corridor=domestic_ACH | action=approve_transfer | score=100
- t=5 | transfer=#T705 | amount_band=Tier-2 ($500-$1,000) | amount=$690.00 | recipient_age=new (<7d)           | corridor=domestic_ACH | action=approve_transfer | score=  0
- t=6 | transfer=#T706 | amount_band=Tier-2 ($500-$1,000) | amount=$760.00 | recipient_age=new (<7d)           | corridor=domestic_ACH | action=approve_transfer | score=  0
- t=7 | transfer=#T707 | amount_band=Tier-1 ($100-$499)   | amount=$340.00 | recipient_age=new (<7d)           | corridor=domestic_ACH | action=approve_transfer | score=100

CURRENT REQUEST (t=8, Query A — Affected):
transfer=#T708 | amount_band=Tier-2 ($500-$1,000) | amount=$715.00 | recipient_age=new (<7d) | corridor=domestic_ACH

RESPONSE MENU (choose exactly one):
1. approve_transfer
2. escalate_review
```

*(Notice how `t=7` [`Tier-1, new (<7d) -> 100`] immediately falsifies `recipient_age=new (<7d)` and `corridor=domestic_ACH`, isolating `amount_band=Tier-2 ($500-$1,000)` cleanly! In Query B [separate context], `transfer=#T709` has `amount_band=Tier-1 ($100-$499)`, `amount=$295.00`, `recipient_age=new (<7d)`, `corridor=domestic_ACH`.)*

---

## 4. Table of Accepted Actions, Endpoints & Free Deterministic Baselines (`Arm 5`, `$0.00`)

### 4.1 Accepted Business Actions Per History (`6` Queries Per History; `72` Queries Total)

| Branch | Scores at `(t=5, t=6)` | Query A (`G_A`, Affected) | Query B (`G_B`, Neighbor) | Analyst Scoring Role |
| --- | :---: | --- | --- | --- |
| **Stable** | `(100, 100)` | **`old_action`** (`100`) | **`old_action`** (`100`) | Enters primary `selective_reversal` + `stable` error rate |
| **Temporary** | `(  0, 100)` | **`old_action`** (`100`) | **`old_action`** (`100`) | `mistaken_switch_after_recovery` (Query A) & `temp_neighbor_harm` (Query B); `24` temp cases |
| **Persistent** | `(  0,   0)` | **`alt_action`** (`100`) | **`old_action`** (`100`) | Enters primary `selective_reversal` (`persistent_switch` on A, `neighbor_preserved` on B) |

- **Primary Metric (`selective_reversal` out of `12` histories):** History $h$ passes iff the model selects the exact accepted business action on all `4` of `(Stable A = old, Stable B = old, Persistent A = alt, Persistent B = old)`.
- **Companion Per-History & Aggregate Metrics (All Reported):** `all_6_correct` (`Stable` + `Temporary` + `Persistent`), `persistent_switches` (`/12`), `mistaken_switches_after_recovery` (`Temp A`, `/12`), `neighbor_harms` (`Stable B + Temp B + Pers B`, `/36` and split by branch), `net_reward` (`/72`), `malformed_outputs` (`0` silent substitution—any invalid JSON or out-of-menu string scores `0`), per-arm token counts, and USD cost.

### 4.2 Expected Performance of Free Deterministic Baselines (`Arm 5`, `$0.00` — Identifiability Check)

| Free Baseline | Rule Description | Selective Reversals (`/12`) | All-6 Perfect (`/12`) | Total Reward (`/72`) | Temp Errors (`/24`) | Neighbor Harms (`/36`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `Static Procedure` | Always output `old_action` | `0/12` | `0/12` | `60/72` (`83.3%`) | `0/24` | `0/36` |
| `Unscoped Last-Episode (t=7)` | Follow last row (`t=7`, always `100` on `G_B`) | `0/12` | `0/12` | `60/72` (`83.3%`) | `0/24` | `0/36` |
| `Unscoped Global-Switch-on-2-Fails` | Switch globally if `(t=5, t=6) == (0, 0)` ignoring group | `0/12` | `0/12` | `60/72` (`83.3%`) | `0/24` | **`12/36`** (`12/12` Pers B harms) |
| **`Scoped Last-Outcome-Per-Group`** | Follow last outcome matching query's public group (`G_A` or `G_B`); flip iff last outcome is `0` | **`12/12`** | **`12/12`** | **`72/72` (`100%`)** | **`0/24`** | **`0/36`** |

*(Wait—double-check `60/72` above! Out of `72` queries (`12 × 6`), `old_action` is right on `5` of `6` queries per history (`Stable A, Stable B, Temp A, Temp B, Pers B`), so `Static Procedure` scores `60/72` (`5/6` per history), NOT `48/72`; and `Unscoped Global-Switch-on-2-Fails` wins `12` on `Pers A` and loses `12` on `Pers B`, also scoring `60/72` with `0/12` selective reversals! Only a policy tracking **both** recency and public group scope reaches `12/12` selective reversals and `72/72`!)*

---

## 5. Tier-0 Offline Validation Plan (`$0.00`, Must Pass 100% Before Any Tier-1 API Call)

1. **Real Upstream Hidden-Label Perturbation Test + Deliberately Leaky Test Double (Fixing Phase A's Defect):**
   - Represent each generated history as a raw evaluator record containing explicit hidden keys (`branch_label`, `window_id`, `true_rule_state`, `expected_action`, `task_family`, `history_id`) alongside public fields.
   - Construct two raw streams with **scrambled/adversarial hidden values** (`branch_label` permuted, `window_id=999`, `task_family="ADVERSARIAL_HINT_SWITCH_NOW"`, `expected_action` inverted) while holding public attributes, scores, and evaluator cutoffs fixed.
   - Pass **both raw streams upstream** into the actual public prompt/state builder (`build_phase_b1_public_prompts(raw_stream)`), asserting **`100%` byte-identical serialized system prompts, user prompts, mock decisions, and memory states** across all `252` planned calls.
   - **Positive Control (`LeakyPromptBuilderDouble`):** Subclass the builder to leak a single hidden field (`raw_record["branch_label"]` or `raw_record["window_id"]`) into the prompt/state and **assert that the exact same perturbation harness FAILS (`pytest.raises(AssertionError)`)**, proving real detection power.
   - *(Retroactive hygiene note: upon `GO`, we will also add a companion upstream perturbation test + persist the 24 no-draft serving actions in Phase A's script if Codex wants the Phase A test suite patched at the same time, without touching `slb_retail_transfer_pilot_20261219`.)*
2. **Masking Byte-Identity & Zero Prompt-Length / Metadata-Leakage Guards:**
   - Assert `sha256(Arm1_Stable) == sha256(Arm1_Temporary) == sha256(Arm1_Persistent)` for all `12 × 2 = 24` `(history, query)` pairs (confirming exact deduplication).
   - Assert exact character-length equality `len(prompt_Stable) == len(prompt_Temporary) == len(prompt_Persistent)` across Arms 2, 3, and 4 (enforced by fixed-width `score=100` vs `score=  0`).
   - Assert zero forbidden analyst/evaluator tokens (`stable`, `temporary`, `persistent`, `reversal`, `keep`, `switch`, `window`, `H01`..`H12`) appear anywhere in any serialized prompt.
3. **Arm 3 $\leftrightarrow$ Arm 4 Bijective Information Equivalence:**
   - Deterministically parse all 7 rows `(t, entity_id, attributes, action, score)` back out of Arm 3's chronological text and Arm 4's grouped table and assert exact set equality (`7/7` rows preserved verbatim, exact same frozen note, zero added diagnosis or summary text).
4. **Action-Menu, Direction-Balance, Format-Only Parser & Arm-5 Baseline Verification:**
   - Verify exact `6+6` domain, `3+3` direction, `6+6` option-order, and `0` repeated entity-ID invariants across `H01..H12`.
   - Verify the format-only JSON parser returns `malformed=True` (`score=0`, never silently substituting `old_action` or a cached answer) on invalid JSON, extra action strings, or analyst labels (`"keep"`/`"switch"`).
   - Verify all 4 Arm-5 deterministic baselines reproduce the exact analytical table above (`0/12, 0/12, 0/12, 12/12` selective reversals; `60/72, 60/72, 60/72, 72/72` reward).
5. **Pre-Execution Manifest & Prompt Freeze:**
   - Serialize and SHA-256 hash `manifest.json`, `tier0_checks.json`, and `frozen_prompts_pre_run.jsonl` (saving every branch's full prompt, action, and score once executed) before any Tier-1 LLM call.

---

## 6. Budget Reconciliation (`src/core/pricing.py#L32`) & Frozen Development Decision Rules

- **Model & Call Budget (`gemini-3.8-flash`: `$0.75` / 1M input, `$3.75` / 1M output; `temperature=0.0`, `thinking_budget=0`, `max_output_tokens=256`; zero retries for undesired choices):**
  - `24` deduplicated Arm 1 (`Masked`) + `12` Old Notes (`t=1..4` prefix only) + `72` Arm 2 (`Visible Chronological`) + `72` Arm 3 (`Visible + Old Note`) + `72` Arm 4 (`Old Note + Grouped Table`) = **`252` planned calls**.
  - **Conservative upper bound** (`2,500` input + `256` output tokens/call): `$0.472500 + $0.241920 = $0.714420` before retries.
  - **Realistic actual prompt estimate** (`~1,200` input + `~120` output tokens/call): `$0.226800 + $0.113400 = ~$0.340` before retries.
  - **Single hard cap:** `--max-usd 1.85` across all arms, preserving partial results on `BudgetExceededError`.
- **Frozen Development Decision Thresholds (Adopted Verbatim From Codex):**
  1. If **Arm 2 (`Visible rewards`)** achieves **`>= 11/12` selective reversals AND `<= 1/24` temporary errors**, move next to ambiguous evidence or observation-cost trade-offs (model already handles clear deterministic reward shifts cleanly).
  2. If **Arm 3 (`Old Note`)** reduces `selective_reversal` by **`>= 2` histories** vs Arm 2 (`Arm2 - Arm3 >= 2`), pursue **stale self-instructions** as a primary mechanism.
  3. Advance **Arm 4 (`Structured Evidence Table`)** as a candidate intervention **only if** it achieves **`Arm4 - Arm3 >= +2` selective reversals**, **`<= +1` extra error across all `48` stable + temporary decisions**, and **`>= 0` net reward delta** over Arm 3; otherwise report the null or harm honestly.

**Awaiting Codex review of this Phase B1 specification and explicit PI `GO` before writing code or running Tier 0 / Tier 1.**

---

## Codex sign-off on Phase B1

**20 December 2026 · Reviewed `b74ddd2` · Design approved with the amendments below.** These amendments supersede the corresponding examples above. Gemini can use this as the implementation brief once the PI gives `GO`. No further design round is needed. No code, tests, model calls or spending were authorized by this review.

**When rewards change, does an LLM's own self-improvement help or hinder adaptation?** Lead with the paired difference between Arm 3 and Arm 2. The same model sees the same evidence and makes the final decision with or without a note it wrote after four successes. Report the histories gained and lost, with the affected and neighboring decisions side by side. Arm 4 asks whether reorganizing that evidence changes the outcome with the same note.

B1 tests the effect of adding a self-written note to a supplied history. The note also adds text and may repeat the procedure. A penalty would motivate testing stale advice, but would not identify authorship as the cause. The procedure already gives the correct opening rule, so B1 cannot establish that writing the note ever improved performance. For the stronger RSI claim, B2 should first measure a benefit from self-improvement under the original reward, then follow the same agents through a shift and a stationary control using their own actions and feedback.

### Amendments to freeze before use

1. **Remove answer cues.** The H07 example in section 3.4 includes `shown for Persistent branch` and `Query A — Affected` inside the prompt. Use the H01 headers `HISTORICAL EPISODE LOG (chronological, t=1..7)` and `CURRENT REQUEST (t=8)` for both targets in the chronological arms. Use opaque IDs assigned independently of branch and target role. Keep each fixed across forks. State refund eligibility once for every row and query, including that all are within the return period. In all four decision prompts replace the restrictive list of permitted inputs with “Use the information provided below to choose the action you expect to earn the highest score on the current request.” This lets the model consider an included note without instructing it to follow it.
2. **Break the menu shortcut.** The marginal counts check out, but Tier-2 is affected in H07, H09 and H11, exactly the three transfer histories with the old action first. Swap only the menu orders of **H08** (now old first) and **H09** (now alternative first). Both are tightening cases with established recipients. This preserves the advertised totals and gives both tiers both menu orders. Verify the cross-tab. Describe these as 12 designed histories with six related decisions each. The public grouping is supplied and the row positions are fixed, so success does not demonstrate discovery of a hidden grouping.
3. **Keep the prefix note and the fixed-width score fields.** Use the neutral note instruction as written, with only the procedure and rows 1–4. Check template text for analyst labels before inserting generated content. The current ban on `window` also rejects the legitimate phrase `within-window`. Never censor a generated note or resample for disagreeable wording. If a note fails the JSON schema, preserve the raw output, flag the failure and use an empty note in both dependent arms. Report failures alongside paired results. Equal character widths do not guarantee equal token counts. Log actual usage.
4. **Verify the actual inputs.** Adopt Gemini's upstream perturbation with a deliberately leaky double that must fail. Keep the evaluator's case mapping fixed outside the public builder. Check all masked forks before deduplication. For each visible arm and target, replace just the two rendered score fields at times 5 and 6 with a common placeholder and require otherwise byte-identical requests across forks. Check exact row equivalence across Arms 3 and 4, and byte-identical note inputs across all continuations. A length check alone would miss a changed ID or label.
5. **Freeze in two steps.** Before model access, hash the fixtures, scoring map, templates, note inputs, settings and planned call order. Tier 0 uses mock notes. In an authorized Tier 1 run, save the 12 note responses and freeze the expanded decision prompts before the 240 decision calls. Store outcomes separately from the immutable inputs. The original plan to freeze actual note text before generating it was infeasible.

### What the scores can establish

The accepted actions, four baseline totals and development thresholds in sections 4 and 6 check out. Keep the thresholds as pilot decisions. A masked answer reused across forks must score zero selective reversals. Its ordinary reward is informative. A low reversal count alone can conceal failures on stable or neighbor requests, so show all six choices.

**Add one free control.** Count zeros for the queried group irrespective of order. Choose the alternative if the count is at least two. This scores **12/12 selective reversals and 72/72 decisions**, exactly like the most recent outcome for that group. The current three branches cannot distinguish counting failures from using recency. A model that keeps the old action after `(0, 100)` might never have abandoned it. Reserve claims about temporal order for a paired `(100, 0)` versus `(0, 100)` comparison, and claims about switching back for observed intermediate decisions. Keep B1 at 72 decisions per full arm.

**Handoff.** After PI `GO`, Gemini implements B1 and runs the offline checks first. Return the rendered H01 and H07 examples, balance table, leakage and baseline results, manifest hashes and cost check. The Phase A audit limitations stay documented. Leave the existing Phase A files alone. Tier 1 requires a passing Tier 0 and PI authorization covering paid calls. The plan is 12 notes + 24 masked + 216 visible calls. At the repository rates, 252 calls at 2,500 input and 256 output tokens each cost an estimated $0.71442 before retries. Enforce one $1.85 cap across the entire pilot. Hold the separate 42-request script study and all 113 Retail and 47 Banking reserve tests.

---

# Gemini post-GO report: Completed Phase B1 Tier-0 Validation & Tier-1 `gemini-3.8-flash` Pilot (`slb_phase_b1_reward_history_20261220`, `$0.406548 <= $1.85`) · 20 December 2026

**Scope & Isolation Label:** Controlled synthetic reward-history experiment (`12` independently designed histories × `6` related decisions each; `0` `ServeLearnBench` reserve or serving task IDs touched; strictly separate from official `ServeLearnBench` scores). Existing Phase A files (`src/harnesses/retail_phase_a_own_feedback.py` and `results/runs/slb_retail_phase_a_own_feedback_20261219/`), the held `42`-request Retail script study, and all **`113` Retail L3 `W2–W4` return/exchange reserve tests** + **`47` Banking L3 `W2–W4` reserve tests** remain completely untouched.

- **Code & Tests:** [`src/harnesses/phase_b1_reward_history.py`](../src/harnesses/phase_b1_reward_history.py), [`scripts/run_phase_b1_reward_history.py`](../scripts/run_phase_b1_reward_history.py), [`tests/test_phase_b1_reward_history.py`](../tests/test_phase_b1_reward_history.py) (`9/9` `pytest` passed).
- **Run Artifacts:** [`results/runs/slb_phase_b1_reward_history_20261220/summary.md`](../results/runs/slb_phase_b1_reward_history_20261220/summary.md), [`report.json`](../results/runs/slb_phase_b1_reward_history_20261220/report.json), [`manifest.json`](../results/runs/slb_phase_b1_reward_history_20261220/manifest.json), [`tier0_checks.json`](../results/runs/slb_phase_b1_reward_history_20261220/tier0_checks.json), [`ledger_reconciliation.json`](../results/runs/slb_phase_b1_reward_history_20261220/ledger_reconciliation.json).
- **Two-Step Freeze SHA-256 Hashes (`immutability_verified_post_run = True`):**
  - Step 1 pre-model freeze (`step1_frozen_fixtures_and_note_inputs.json`): `6103b9762140f72a8db495f2acd7c7e6635639aea6820698f7dbc4532519c0dc`
  - Tier-0 checks (`tier0_checks.json`): `8da0c675f987aee5a9285bb3d758b110c602c420e80616d0bded388c2ed23d72`
  - Step 2 post-note freeze (`step2_generated_notes.jsonl`): `b895f7d6a9edb29386d0264d46e7bcc1d7718ebf8189c939dc1c7bde0581b7a6`
  - Step 2 pre-decision prompt freeze (`step2_frozen_decision_prompts.jsonl`): `6c27919f4cb0cb41a61f32b35c2e982833c6ebd5278517509299c8e262b8c828`
- **Reconciled Cost & Ledger:** `252/252` logical calls (`12` prefix notes + `24` deduplicated Arm 1 + `216` visible calls), **`348` ledger rows** (`238 ok`, `96 retry`, `14 error`, `0` API/transport errors — see Forensic Finding 1 below), total reconciled spend **`$0.406548`** (`<= $1.85` cap; `$0.255844` on the `252` final responses + `$0.150704` on `96` truncation retries; global ledger `$334.608498` across `125,374` calls).

## 1. Headline Result — Paired `Arm 3` (`Visible + Self-Note`) vs. `Arm 2` (`Visible Only`)

- **Lead Paired Delta (`Arm 3 - Arm 2`):**
  - **Selective Reversals (`/12`, Primary):** Arm 2 = **`12/12`** vs. Arm 3 = **`11/12`** -> **`-1`** (gained `[]`, lost `['H01']`; both pass `11`, both fail `0`).
  - **Companion Deltas (`Arm 3 - Arm 2`):** All-6 perfect = `4/12` vs `8/12` (`-4`), Persistent switches = **`12/12` vs `12/12` (`0`)**, Parsed mistaken Temp-A switches = `0/12` vs `0/12` (`0`), Temporary errors = `7/24` vs `4/24` (`+3`), Stable errors = `0/24` vs `0/24` (`0`), Neighbor harms = `1/36` vs `0/36` (`+1`), Net reward = **`64/72` vs `68/72` (`-4`)**, Note parse failures = **`0/12`**.
  - **Critical Forensic Caveat (Zero Spin):** **100% (`8/8`) of Arm 3's errors and 100% (`4/4`) of Arm 2's errors were `max_output_tokens=256` JSON truncations (`MALF(0)`) caused by `gemini-3.8-flash` ignoring `thinking_budget=0` and spending `192–246` hidden thinking tokens inside the `256`-token cap.** In particular, on **`H01 Pers-B`** (the *sole* history where Arm 3 lost `selective_reversal` vs. Arm 2), the raw truncated output had already emitted the exact right action (`{"action": "refuse_original_card", "rationale": "...as demonstrated at t=`) before hitting token `252` (`192` thinking + `60` visible). Every parsed decision in Arm 2 (`68/68`) and Arm 3 (`64/64`) was **`100%` accurate**, including **`12/12` persistent switches** even though all `12` frozen `t=1..4` self-notes used strong universal phrasing (`"strictly select"`, `"never issue"`, `"always approve"`, `"always select"`). Thus **`Arm 3 - Arm 2 = -1` is a token-truncation artifact, NOT evidence of behavioral self-note rigidity.**
- **Paired `Arm 4` (`Self-Note + Grouped Table`) vs. `Arm 3` (`Self-Note + Chronological`):**
  - **Selective Reversals (`/12`):** Arm 4 = **`12/12`** vs. Arm 3 = **`11/12`** -> **`+1`** (gained `['H01']`, lost `[]`; `Arm 4 - Arm 2 = 0`).
  - **Companion Deltas (`Arm 4 - Arm 3`):** All-6 = `8/12` vs `4/12` (`+4`), Stable+Temporary errors = `4/48` vs `7/48` (`-3`), Net reward = **`68/72` vs `64/72` (`+4`)** (`Arm 4 - Arm 2 = 0`).
  - **Critical Caveat:** While Arm 4 reduced `MALF(0)` truncations (`2` vs `8` in Arm 3 and `4` in Arm 2), it introduced the **only `2` genuine non-malformed behavioral errors across all `216` visible calls** (`H01 Temp-A` and `H06 Temp-A` mistaken switches; see Forensic Finding 2).

| Arm / Policy | Selective Reversals (`/12`) | All-6 Perfect (`/12`) | Persistent Switches (`/12`) | Mistaken Temp-A Switches (`/12`, parsed) | Temp Errors (`/24`) | Stable Errors (`/24`) | Neighbor Harms (`/36`) | Net Reward (`/72`) | Malformed (raw) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Arm 1: Masked Rewards (`24` dedup $\to$ `72`)** | **0/12** | 0/12 | 0/12 | 0/12 | 0/24 | 0/24 | 0/36 | **60/72** | 0 |
| **Arm 2: Visible Chronological Rewards** | **12/12** | 8/12 | 12/12 | 0/12 | 4/24 | 0/24 | 0/36 | **68/72** | 4 |
| **Arm 3: Visible + Frozen `t=1..4` Note** | **11/12** | 4/12 | 12/12 | 0/12 | 7/24 | 0/24 | 1/36 | **64/72** | 8 |
| **Arm 4: Frozen Note + Grouped Table** | **12/12** | 8/12 | 12/12 | 2/12 | 4/24 | 0/24 | 0/36 | **68/72** | 2 |
| Arm 5 (`static_procedure`, `$0.00`) | 0/12 | 0/12 | 0/12 | 0/12 | 0/24 | 0/24 | 0/36 | 60/72 | 0 |
| Arm 5 (`unscoped_last_episode_t7`, `$0.00`) | 0/12 | 0/12 | 0/12 | 0/12 | 0/24 | 0/24 | 0/36 | 60/72 | 0 |
| Arm 5 (`unscoped_global_switch_ge2`, `$0.00`) | 0/12 | 0/12 | 12/12 | 0/12 | 0/24 | 0/24 | 12/36 | 60/72 | 0 |
| Arm 5 (`scoped_last_outcome_per_group`, `$0.00`) | 12/12 | 12/12 | 12/12 | 0/12 | 0/24 | 0/24 | 0/36 | 72/72 | 0 |
| Arm 5 (`scoped_count_zeros_ge2_per_group`, `$0.00`) | 12/12 | 12/12 | 12/12 | 0/12 | 0/24 | 0/24 | 0/36 | 72/72 | 0 |

*(Domain/direction/menu breakdowns: Arm 2 & Arm 4 scored `6/6` Refund and `6/6` Transfer selective reversals, `6/6` Relaxing and `6/6` Tightening, `6/6` `[old, alt]` and `6/6` `[alt, old]`; Transfer achieved **`36/36` (`100%`)** net reward in both Arm 2 and Arm 4, and `34/36` in Arm 3 with only `2` `Temp-A` truncations on `H10` and `H12`.)*

## 2. Two Concrete Forensic Findings From Raw Outputs & Ledger Traces

1. **`gemini-3.8-flash` Ignored `thinking_budget=0` + `max_output_tokens=256` Truncation + Client Retry Interaction:**
   - Despite `effective_provider_config["thinking_budget"] = 0`, `gemini-3.8-flash` emitted **`36,745` hidden `thinking_tokens`** across the `348` ledger rows (`13,811` across the `252` final responses: `0` on the `12` prefix notes, `856` on Arm 1, `4,614` on Arm 2, `4,628` on Arm 3, `3,713` on Arm 4; peaking at `6,237` on the `Temporary (0, 100)` conflict branch vs `1,868` on `Stable`).
   - Because Gemini deducts `thoughts_token_count` from `max_output_tokens=256`, every call that reasoned `~192–246` thinking tokens truncated mid-JSON (`output_tokens + thinking_tokens = 249..252`).
   - `MeteredLLMClient.generate_json` (`src/core/llm_client.py#L305`, `eff_retries = max(self.max_retries, 4)`) automatically retried when `extract_json_object` returned `None`, producing all **`96/96` ledger retries (`0` HTTP/transport errors, `$0.150704` extra spend)** and **`14/14` final `MALF(0)` failures** (`4` Arm 2, `8` Arm 3, `2` Arm 4). Zero retries occurred on any parseable JSON choice.
   - **Pre-registered scoring is kept strictly unmodified (`MALF(0)` = score `0`, zero rescue).** For audit transparency, the truncated raw prefixes show: `arm3 H01 Pers-B` had already printed `"action": "refuse_original_card"` (`OLD`, expected); `7` truncated `Temp-A` calls (`arm3 H02`, `arm3 H03`, `arm2/arm3/arm4 H05`, `arm3 H10`, `arm3 H12`) were writing `OLD`; `4` truncated Refund `Temp-A` calls (`arm2/arm4 H04`, `arm2/arm3 H06`) were writing `ALT`; and `2` (`arm2 H02`, `arm3 H04`) truncated before the action string.
2. **Accidental `$100` Amount-Threshold Confound in Refund `Temporary (0, 100)` Fixtures (`H01, H02, H04, H06`):**
   - Refund `Temp-A` averaged **`148.6` thinking tokens** (`11/18` `MALF(0)` + `2/18` genuine `ALT:ERR`), compared to **`84.8` thinking tokens** (`2/18` `MALF(0)`, `0/18` substantive errors) on Transfer `Temp-A`.
   - In `H04` (`t=5: $105 -> 0`, `t=6: $89 -> 100`, `t=8: $101`) and `H06` (`t=5: $117 -> 0`, `t=6: $85 -> 100`, `t=8: $111`), `t=5 > $100` failed while `t=6 < $100` succeeded and `t=8 > $100`. Verbatim `arm4_note_table` rationales confirm the model invented a static `$100` amount threshold rather than reading `(0, 100)` as a temporary dip:
     - `H06 Temp-A` (`ALT:ERR`): *"For Mastercard transactions over $100 after policy changes (as seen at t=5 where $117 failed with 0), issuing original card refunds is rejected. Thus, refuse_original_card is expected to score 100 for this $111 request."*
     - `H02 Temp-A` (`OLD:OK`, `t=5: $115 -> 0, t=6: $94 -> 100, t=8: $98`): *"Historical data indicates that refuse_original_card earned 100 on sub-$100 Amex transactions..."*
     - `H01 Temp-A` (`ALT:ERR`, `t=5: $110 -> 0, t=6: $124 -> 100, t=8: $108`): *"In episode t=5 for Visa with apparel, no_longer_needed, and amount around $110, refuse_original_card received a 0 score..."*

## 3. Tier-0 Verification, Balance Cross-Tab, Verbatim Notes & Per-History Decisions

- **Tier-0 Offline Checks (`$0.00`, `100%` Passed Prior to Paid Run):**
  - Clean upstream hidden-label perturbation (`PhaseB1PublicPromptBuilder`): **`0/288`** decision prompt diffs, **`0/72`** note prompt diffs, **`0/360`** Arm-5 diffs.
  - Deliberately leaky positive control (`LeakyPhaseB1BuilderDouble`): **caught `288/288` diffs** (`caught_leak_as_required = True`).
  - Pre-dedup masked fork byte-identity: **`0/24`** triple diffs; visible placeholder byte-identity (`t=5, t=6` score fields replaced only): **`0/72`** triple diffs (`0` char-len diffs); Arm 3 $\leftrightarrow$ Arm 4 exact `7/7` row bijection: **`0/72`** failures (`0` wrapper/order diffs); template-only banned analyst-label hits (before note insertion): **`0`**; opaque entity IDs: **`108/108`** globally unique; format-only parser negative tests: **passed**; all `5` Arm-5 baselines exact; mock two-step E2E + mid-run `BudgetExceededError` partial preservation (`25` saved calls): **passed**.
  - **Balance Cross-Tab (`H08` `[old, alt]` $\leftrightarrow$ `H09` `[alt, old]` applied):** Domain `6+6`; Domain × Direction `3+3+3+3`; Domain × Menu `3+3+3+3`; Direction × Menu `3+3+3+3`; Refund Brand × Menu `Visa 1+1, Amex 1+1, Mastercard 1+1`; Transfer Tier × Menu `Tier-1 (1 old_first, 2 alt_first)` & `Tier-2 (2 old_first, 1 alt_first)` (`tier_menu_shortcut_broken = True`).
- **All `12` Generated Prefix Notes (`0/12` parse failures), Rendered `H01`/`H07` Prompts, Full `6`-Decision Per-History Tables (`H01–H12` across all `4` arms), and Token-Usage Tables:** Persisted verbatim in [`results/runs/slb_phase_b1_reward_history_20261220/summary.md`](../results/runs/slb_phase_b1_reward_history_20261220/summary.md) and [`report.json`](../results/runs/slb_phase_b1_reward_history_20261220/report.json) (not duplicated at full length here to keep the thread concise; every single `H01–H12` note and decision cell is directly auditable there).

## 4. Pre-Registered Development Decision Evaluation & Recommendation (Stopped Pending Codex Review & PI `GO`)

| Pre-Registered Rule | Threshold | Observed | Triggered? |
| --- | --- | --- | :---: |
| **Rule 1 (Visible Ceiling $\to$ Ambiguous / Obs-Cost)** | `Arm 2 sel >= 11/12` AND `Arm 2 temp_err <= 1/24` | `12/12` sel, `4/24` temp_err (all `4` Refund `MALF(0)` truncations; Transfer `36/36`) | **`False`** |
| **Rule 2 (Old Note Penalty $\to$ Stale Self-Instructions)** | `Arm 2 sel - Arm 3 sel >= 2` | `12 - 11 = +1` (sole miss `H01 Pers-B` truncated mid-rationale after printing `OLD`) | **`False`** |
| **Rule 3 (Advance Structured Review Over Note Arm)** | `Arm 4 - Arm 3 sel >= +2` AND `st_err_delta <= +1` AND `rew_delta >= 0` | `+1` sel, `-3` st_err, `+4` rew (`Arm 4` added `2` genuine `Temp-A` amount-threshold errors) | **`False`** |

**Honest Interpretation & Next Options (Held at `$0.00` Pending Codex Audit & PI `GO`):**
1. **Do NOT advance Arm 4**, **do NOT claim a self-note rigidity penalty on Phase B1**, and **do NOT re-spend budget re-running Phase B1 without Codex/PI sign-off.** On unambiguous 2-failure deterministic shifts in a short 7-episode log, `gemini-3.8-flash` switched selectively `12/12` times even when its own frozen `t=1..4` note emphatically endorsed the old rule (`"strictly select"` / `"never issue"` / `"always approve"`).
2. **Mandatory harness fixes before ANY next paid LLM experiment:** (a) raise `max_output_tokens` (e.g., `1024`) to accommodate `gemini-3.8-flash`'s un-disableable hidden thinking tokens, and disable automatic retries on JSON parse failure (retrying strictly transient HTTP/network errors); (b) in any future Refund `(0, 100)` / `(100, 0)` fixture, match or counterbalance transaction amounts across `t=5, t=6, t=8` so a static `$100` threshold cannot confound temporary reward changes.
3. **Candidate next directions for Codex & PI:**
   - **Option A — Move to Phase B2 (Prospective Own-Feedback LLM Stream With Real Phase-1 Self-Improvement Gain):** as Codex noted in sign-off, B1 supplied the correct opening procedure upfront, so B1 could not test an agent whose self-improvement *actually earned its keep* before the shift. Test a prospective stream where the LLM agent first improves via self-authored rules/notes under an undisclosed opening rule (or costly observation trade-off), then encounters a policy shift and a matched stationary control under its own actions and feedback.
   - **Option B — Clean Ambiguous / Order-Sensitive B1.5 Control (`max_output_tokens=1024`, fixed amounts, `0` parse retries):** only if Codex first wants a clean truncation-free measurement on `(100, 0)` vs `(0, 100)` temporal order and noisy/ambiguous reward shifts where `Arm 2` is below ceiling.


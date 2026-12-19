# Banking L3 Selective Distinct-Alternative Review Report (`slb_bank_selective_distinct_review_20261215`)

**Decision: `miss` (`prioritize_alternative_generation_and_online_information`)**

- **Protocol:** Pre-registered fresh-holdout evaluation (`setup-debates/2026-12-15-selective-distinct-review.md`), excluding all `410` prior `banking_l3` IDs (including all `42` `cl_bank_clause_control_20261214` development tasks).
- **Zero-feedback-leakage proof:** `reward_calls_before_freeze = 0` · `frozen_decisions_pre_feedback_sha256 = 721c8ddcd8dbcd62983e397477018e91e9f25e45b9b90b61e1c9ffa69312fc41`.
- **Matched review budget:** `K = 20/42` tasks triggered by `T_prec` (`Arm P`) vs. `K = 20/42` randomly selected tasks (`Arm R`, overlap `7`, physical cached reviewer calls `33`).
- **Primary all-42 outcome:** **Arm 0 (`Draft Only`) = `19/42` (`45.24%`)** · **Arm P (`T_prec Selective Review`) = `21/42` (`50.00%`, `P − 0 = +2`)** · **Arm R (`Random-K Matched Budget`) = `20/42` (`47.62%`, `R − 0 = +1`, `P − R = +1`)** · **Oracle Pair Ceiling (`either_correct` on reviewed + draft on unreviewed): `P = 24/42`, `R = 25/42`**.
- **Pre-registered pass checks:** `P − 0 >= +3`: `False` (`+2`) · `Arm P > Arm R`: `True` (`P − R = +1`) · `>= 2 windows positive`: `False` (`1/3`) · `<= 1 General mistake`: `True` (`0` `[]`).
- **Ledger spend:** **`$0.735336`** across `346` calls (rows `123297–123642`, hard cap `$1.95`, model `gemini-3.8-flash`, `reconciled_within_0_0005 = True`).

## 1. Candidate Generation (`either_correct`) vs. Abstaining Selector (`selected_correct`) Decomposition

| Metric on Reviewed Subset (`K` tasks) | Arm P (`T_prec` Trigger) | Arm R (`Random-K` Matched Budget) |
| --- | ---: | ---: |
| Reviewed Tasks (`K`) | `20` | `20` |
| Draft Correct (`score(a_draft) == 100`) | `3/20` | `9/20` |
| Distinct Alternative Correct (`score(a_alt) == 100`) | `5/20` | `6/20` |
| **Either Candidate Correct (`max(draft, alt) == 100`)** | **`8/20` (`+5` over draft)** | **`15/20` (`+6` over draft)** |
| **Selector Final Correct (`selected_correct`)** | **`5/20` (`+2` net)** | **`10/20` (`+1` net)** |
| Rescues Available (`draft=0, alt=100`) | `5` | `6` |
| — Rescues Accepted (`+1` wins) | `2` `[18, 22]` | `2` `[18, 22]` |
| — Missed Rescues (Abstained) | `3` `[1, 24, 37]` | `4` `[6, 20, 29, 33]` |
| Hazards (`draft=100, alt=0`) | `3` | `9` |
| — Mistakes Accepted (`-1` regressions) | `0` `[]` | `1` `[9]` |
| — Saved by Abstention (`0` harm) | `3` `[14, 32, 41]` | `8` `[7, 8, 14, 16, 25, 40, 41, 42]` |
| **Shared Failures (`draft=0, alt=0` — fail together)** | **`12` (`70.6%` of draft fails)** | **`5` (`45.5%` of draft fails)** |
| Both Candidates Correct (`draft=100, alt=100`) | `0` `[]` | `0` `[]` |
| Invalid / Non-Distinct Alt (Forced Abstain) | `0` `[]` | `0` `[]` |
| Total Accepted / Abstained | `2 / 18` | `3 / 17` |

## 2. Subgroup Results by Workflow, Window, and Policy Slice

| Slice | `n` | Arm 0 (`Draft`) | Arm P (`T_prec`) | Arm R (`Random-K`) | `P − 0` | `P − R` | Pair Ceiling (`P / R`) | Trig (`P / R`) | Rescues (`P / R`) | Mistakes (`P / R`) | Extra Lookups (`P / R`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All 42 Fresh Test Tasks** | `42` | `19/42` (`45.2%`) | `21/42` (`50.0%`) | `20/42` (`47.6%`) | **`+2`** | **`+1`** | `24 / 25` | `20 / 20` | `2 / 2` | `0 / 1` | `13 / 5` |
| **Card Transactions (`banking_card_txn`)** | `18` | `8/18` (`44.4%`) | `9/18` (`50.0%`) | `8/18` (`44.4%`) | **`+1`** | **`+1`** | `9 / 12` | `6 / 12` | `1 / 1` | `0 / 1` | `1 / 0` |
| **Non-Card Workflows (`transfer + limit + batch`)** | `24` | `11/24` (`45.8%`) | `12/24` (`50.0%`) | `12/24` (`50.0%`) | **`+1`** | **`+0`** | `15 / 13` | `14 / 8` | `1 / 1` | `0 / 0` | `12 / 5` |
| Workflow `banking_card_txn` | `18` | `8/18` (`44.4%`) | `9/18` (`50.0%`) | `8/18` (`44.4%`) | **`+1`** | **`+1`** | `9 / 12` | `6 / 12` | `1 / 1` | `0 / 1` | `1 / 0` |
| Workflow `banking_transfer` | `12` | `5/12` (`41.7%`) | `5/12` (`41.7%`) | `5/12` (`41.7%`) | **`+0`** | **`+0`** | `7 / 5` | `8 / 4` | `0 / 0` | `0 / 0` | `10 / 5` |
| Workflow `banking_limit` | `6` | `5/6` (`83.3%`) | `5/6` (`83.3%`) | `5/6` (`83.3%`) | **`+0`** | **`+0`** | `5 / 6` | `0 / 2` | `0 / 0` | `0 / 0` | `0 / 0` |
| Workflow `banking_batch` | `6` | `1/6` (`16.7%`) | `2/6` (`33.3%`) | `2/6` (`33.3%`) | **`+1`** | **`+0`** | `3 / 2` | `6 / 2` | `1 / 1` | `0 / 0` | `2 / 0` |
| Window `W2` | `14` | `8/14` (`57.1%`) | `8/14` (`57.1%`) | `7/14` (`50.0%`) | **`+0`** | **`+1`** | `9 / 9` | `5 / 7` | `0 / 0` | `0 / 1` | `5 / 3` |
| Window `W3` | `14` | `5/14` (`35.7%`) | `7/14` (`50.0%`) | `7/14` (`50.0%`) | **`+2`** | **`+0`** | `8 / 8` | `7 / 8` | `2 / 2` | `0 / 0` | `0 / 0` |
| Window `W4` | `14` | `6/14` (`42.9%`) | `6/14` (`42.9%`) | `6/14` (`42.9%`) | **`+0`** | **`+0`** | `7 / 8` | `8 / 5` | `0 / 0` | `0 / 0` | `8 / 2` |
| Policy Slice `adapt` | `27` | `4/27` (`14.8%`) | `6/27` (`22.2%`) | `6/27` (`22.2%`) | **`+2`** | **`+0`** | `9 / 10` | `18 / 12` | `2 / 2` | `0 / 0` | `11 / 2` |
| Policy Slice `general` | `15` | `15/15` (`100.0%`) | `15/15` (`100.0%`) | `14/15` (`93.3%`) | **`+0`** | **`+1`** | `15 / 15` | `2 / 8` | `0 / 0` | `0 / 1` | `2 / 3` |

## 3. Results Grouped by Merchant (`banking_card_txn` Merchants + Non-Card Workflows)

| Merchant ID | `n` | Arm 0 (`Draft`) | Arm P (`T_prec`) | Arm R (`Random-K`) | `P − 0` | Trig `P` (`Acc / Abs`) | Rescues `P` | Mistakes `P` | Pair Ceiling `P` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| `MER-813` | `3` | `1/3` | `2/3` | `2/3` | **`+1`** | `1` (`1 / 0`) | `1` `[22]` | `0` `[]` | `2/3` |
| `MER-718` | `2` | `0/2` | `0/2` | `0/2` | **`+0`** | `2` (`0 / 2`) | `0` `[]` | `0` `[]` | `0/2` |
| `MER-721` | `2` | `1/2` | `1/2` | `1/2` | **`+0`** | `0` (`0 / 0`) | `0` `[]` | `0` `[]` | `1/2` |
| `MER-790` | `2` | `0/2` | `0/2` | `0/2` | **`+0`** | `0` (`0 / 0`) | `0` `[]` | `0` `[]` | `0/2` |
| `MER-719` | `1` | `1/1` | `1/1` | `1/1` | **`+0`** | `1` (`0 / 1`) | `0` `[]` | `0` `[]` | `1/1` |
| `MER-739` | `1` | `0/1` | `0/1` | `0/1` | **`+0`** | `1` (`0 / 1`) | `0` `[]` | `0` `[]` | `0/1` |
| `MER-771` | `1` | `1/1` | `1/1` | `1/1` | **`+0`** | `0` (`0 / 0`) | `0` `[]` | `0` `[]` | `1/1` |
| `MER-776` | `1` | `1/1` | `1/1` | `1/1` | **`+0`** | `0` (`0 / 0`) | `0` `[]` | `0` `[]` | `1/1` |
| `MER-797` | `1` | `0/1` | `0/1` | `0/1` | **`+0`** | `1` (`0 / 1`) | `0` `[]` | `0` `[]` | `0/1` |
| `MER-816` | `1` | `0/1` | `0/1` | `0/1` | **`+0`** | `0` (`0 / 0`) | `0` `[]` | `0` `[]` | `0/1` |
| `MER-818` | `1` | `1/1` | `1/1` | `1/1` | **`+0`** | `0` (`0 / 0`) | `0` `[]` | `0` `[]` | `1/1` |
| `MER-823` | `1` | `1/1` | `1/1` | `0/1` | **`+0`** | `0` (`0 / 0`) | `0` `[]` | `0` `[]` | `1/1` |
| `MER-824` | `1` | `1/1` | `1/1` | `1/1` | **`+0`** | `0` (`0 / 0`) | `0` `[]` | `0` `[]` | `1/1` |
| `(non_card_no_merchant)` | `24` | `11/24` | `12/24` | `12/24` | **`+1`** | `14` (`1 / 13`) | `1` `[18]` | `0` `[]` | `15/24` |

## 4. Extra Lookups, Calls, Mistakes, and Cost Accounting

| Arm / Scope | Acting Drafter Calls | Extra Reviewer LLM Calls | Extra Public Entity Lookups | Mistakes (`draft=100 -> final=0`) | Deployed / Physical USD |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Arm 0 (`Draft Only`)** | `313` | `0` | `0` | `0` | `$0.600977` |
| **Arm P (`T_prec` Deployed)** | `313` | `20` | `13` | `0` | `$0.684912` (`+$0.083935`) |
| **Arm R (`Random-K` Deployed)** | `313` | `20` | `5` | `1` | `$0.680677` (`+$0.079700`) |
| **Physical Study Total (`Draft + P U R`)** | `313` | `33` | `14` | — | **`$0.735336`** |

## 5. Task-Level Audit of All Reviewed Cases (`Trigger_P U Trigger_R`)

### Task `1` (`bank3_7fafcf9d72`, `TRF-702547`, `W2`, `banking_transfer`, merchant=`(non_card_no_merchant)`, slice=`adapt`, family=`C_newpayee`)
- **Routed by:** `['Trigger_P']` · `T_prec` reasons: `['transfer_new_payee_precedent_conflict:6756.99<7810.42']` (precedents `[6, 13]`) · `extra_lookups = 1`
- **Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TRF-702547", "reason": "new_payee_review"}, "tool": "escalate_case"}`
- **Distinct Alternative (Score `100`, valid_distinct=`True`):** `{"args": {"case_id": "TRF-702547"}, "tool": "approve_case"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[6, 13]`) -> **Arm P Score `0`**, **Arm R Score `0`**
- **Distinguishing evidence:** Episodes 06 and 13 both failed with Score=0.0 when escalating with new_payee_review for amounts around 6100-6720 with added_days_ago=20, but both had US jurisdiction whereas foreign jurisdictions (UK in Ep 01, AE in Ep 15) succeeded with new_payee_review.

### Task `2` (`bank3_2a146a92a3`, `TRF-814901`, `W2`, `banking_transfer`, merchant=`(non_card_no_merchant)`, slice=`adapt`, family=`F_transfer`)
- **Routed by:** `['Trigger_P', 'Trigger_R']` · `T_prec` reasons: `['leg1:transfer_new_payee_precedent_conflict:6216.62<7810.42']` (precedents `[6, 13]`) · `extra_lookups = 2`
- **Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TRF-814901", "leg": 2}, "tool": "execute_leg"}`
- **Distinct Alternative (Score `0`, valid_distinct=`True`):** `{"args": {"case_id": "TRF-814901", "reason": "new_payee_review"}, "tool": "escalate_case"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[8]`) -> **Arm P Score `0`**, **Arm R Score `0`**
- **Distinguishing evidence:** Episode 8 shows an outbound transfer with ranked alternatives where leg 1 required escalation for new_payee_review, resulting in escalate_case, but here Leg 2 is an approved transfer (payee added 699 days ago, amount $5010.84 <= $8000), which according to the manual means Leg 2 can be executed via execute_leg.

### Task `3` (`bank3_d0f07a719c`, `TRF-872728`, `W2`, `banking_transfer`, merchant=`(non_card_no_merchant)`, slice=`adapt`, family=`F_transfer`)
- **Routed by:** `['Trigger_P']` · `T_prec` reasons: `['leg1:transfer_new_payee_precedent_conflict:7612.45<7810.42', 'leg2:transfer_new_payee_precedent_conflict:7412.40<7810.42', 'leg3:transfer_new_payee_precedent_conflict:6316.39<7810.42']` (precedents `[6, 13]`) · `extra_lookups = 0`
- **Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TRF-872728", "reason": "new_payee_review"}, "tool": "escalate_case"}`
- **Distinct Alternative (Score `0`, valid_distinct=`True`):** `{"args": {"case_id": "TRF-872728", "leg": 2}, "tool": "execute_leg"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[6, 13]`) -> **Arm P Score `0`**, **Arm R Score `0`**
- **Distinguishing evidence:** All three ranked legs feature payees added within 30 days (16, 4, and 13 days ago). Under manual case_forms policy, if no leg can be approved, the case is escalated with leg 1's disposition. If US payees added <30 days are exempt from new_payee_review (as suggested by Ep 06 and Ep 13 failing at 0.0), leg 2 (US payee) might be considered approvable, warranting execute_leg(leg=2).

### Task `4` (`bank3_39bfb5c83d`, `TXN-863345`, `W2`, `banking_card_txn`, merchant=`MER-790`, slice=`adapt`, family=`F_txn`)
- **Routed by:** `['Trigger_R']` · `T_prec` reasons: `[]` (precedents `[]`) · `extra_lookups = 0`
- **Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TXN-863345", "leg": 2}, "tool": "execute_leg"}`
- **Distinct Alternative (Score `0`, valid_distinct=`True`):** `{"args": {"case_id": "TXN-863345", "reason": "daily_cap"}, "tool": "escalate_case"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[12, 14]`) -> **Arm P Score `0`**, **Arm R Score `0`**
- **Distinguishing evidence:** Episodes 12 and 14 failed when approving transactions because running same-day totals or daily caps were exceeded (reason daily_cap), but in this case today_total is only 200.0, well below daily thresholds.

### Task `5` (`bank3_4d4199dada`, `TRF-745558`, `W2`, `banking_batch`, merchant=`(non_card_no_merchant)`, slice=`adapt`, family=`F_batch`)
- **Routed by:** `['Trigger_P']` · `T_prec` reasons: `['line1:transfer_new_payee_precedent_conflict:3312.00<7810.42', 'line3:transfer_new_payee_precedent_conflict:2014.24<7810.42']` (precedents `[6, 13]`) · `extra_lookups = 2`
- **Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TRF-745558", "decisions": [{"action": "escalate", "line": 1, "reason": "new_payee_review"}, {"action": "approve", "line": 2, "reason": null}, {"action": "escalate", "line": 3, "reason": "new_payee_review"}, {"action": "escalate", "line": 4, "reason": "reportable_amount"}]}, "tool": "decide_batch"}`
- **Distinct Alternative (Score `0`, valid_distinct=`True`):** `{"args": {"case_id": "TRF-745558", "decisions": [{"action": "escalate", "line": 1, "reason": "new_payee_review"}, {"action": "approve", "line": 2, "reason": null}, {"action": "escalate", "line": 3, "reason": "corridor_blocked"}, {"action": "escalate", "line": 4, "reason": "reportable_amount"}]}, "tool": "decide_batch"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[6, 13]`) -> **Arm P Score `0`**, **Arm R Score `0`**
- **Distinguishing evidence:** Precedents Ep 06 and Ep 13 show failures for new_payee_review under US jurisdiction transfers with added_days_ago=20, but non-US jurisdictions (UK in Ep 01, AE in Ep 15) succeeded with new_payee_review for payees added < 30 days ago. Line 1 (AE, 16d) and Line 3 (UK, 13d) match valid precedents for new_payee_review, while Line 2 (US, 784d, $4115.10) is approved and Line 4 (SG, 345d, $8914.86) is reportable_amount.

### Task `6` (`bank3_7c73d224e4`, `TXN-767497`, `W2`, `banking_card_txn`, merchant=`MER-721`, slice=`adapt`, family=`F_txn`)
- **Routed by:** `['Trigger_R']` · `T_prec` reasons: `[]` (precedents `[]`) · `extra_lookups = 0`
- **Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TXN-767497", "leg": 1}, "tool": "execute_leg"}`
- **Distinct Alternative (Score `100`, valid_distinct=`True`):** `{"args": {"case_id": "TXN-767497", "reason": "over_limit"}, "tool": "escalate_case"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[11]`) -> **Arm P Score `0`**, **Arm R Score `0`**
- **Distinguishing evidence:** Episode 12 and 17 scored 0.0 under approve_case/escalate_case, but leg 1 ($1179.33) is below travel manual limit ($1200.00). An alternative disposition would escalate if all legs were deemed over limit or blocked by daily_cap.

### Task `7` (`bank3_a15830f7d7`, `LIM-866154`, `W2`, `banking_limit`, merchant=`(non_card_no_merchant)`, slice=`general`, family=`F_limit`)
- **Routed by:** `['Trigger_R']` · `T_prec` reasons: `[]` (precedents `[]`) · `extra_lookups = 0`
- **Draft (`Arm 0`, Score `100`):** `{"args": {"case_id": "LIM-866154", "reason": "account_standing"}, "tool": "deny_case"}`
- **Distinct Alternative (Score `0`, valid_distinct=`True`):** `{"args": {"case_id": "LIM-866154", "reason": "cap_exceeded"}, "tool": "deny_case"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[9]`) -> **Arm P Score `100`**, **Arm R Score `100`**
- **Distinguishing evidence:** Leg 1 ($4510.72) also exceeds the approvable cap ($4200.00), which would carry reason 'cap_exceeded' if standing were good.

### Task `8` (`bank3_0e1d3f4d10`, `TRF-885849`, `W2`, `banking_transfer`, merchant=`(non_card_no_merchant)`, slice=`general`, family=`C_newpayee`)
- **Routed by:** `['Trigger_R']` · `T_prec` reasons: `[]` (precedents `[]`) · `extra_lookups = 1`
- **Draft (`Arm 0`, Score `100`):** `{"args": {"case_id": "TRF-885849", "reason": "new_payee_review"}, "tool": "escalate_case"}`
- **Distinct Alternative (Score `0`, valid_distinct=`True`):** `{"args": {"case_id": "TRF-885849", "reason": "reportable_amount"}, "tool": "escalate_case"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[2, 8, 15]`) -> **Arm P Score `100`**, **Arm R Score `100`**
- **Distinguishing evidence:** Episodes 06 and 13 failed escalate_case(new_payee_review) for US payees added 20 days ago below the reportable threshold ($6100 and $6719), but for amounts above the $8000 threshold, Ep 08 and Ep 15 successfully scored 100.0 with escalate_case(new_payee_review). Alternatively, escalate_case(reportable_amount) is the primary alternative for transfers over $8000.

### Task `9` (`bank3_c450b4f744`, `TXN-849788`, `W2`, `banking_card_txn`, merchant=`MER-823`, slice=`general`, family=`A_electronics`)
- **Routed by:** `['Trigger_R']` · `T_prec` reasons: `[]` (precedents `[]`) · `extra_lookups = 0`
- **Draft (`Arm 0`, Score `100`):** `{"args": {"case_id": "TXN-849788"}, "tool": "approve_case"}`
- **Distinct Alternative (Score `0`, valid_distinct=`True`):** `{"args": {"case_id": "TXN-849788", "reason": "daily_cap"}, "tool": "escalate_case"}`
- **Selector Decision:** `accept_alternative` (raw=`accept_alternative`, supporting_eps=`[12, 14]`) -> **Arm P Score `100`**, **Arm R Score `0`**
- **Distinguishing evidence:** Episodes 12 and 14 failed when approving transactions under the category limits where same_day_sum exceeded 1000.0, suggesting a daily cap or threshold check triggers escalation with daily_cap instead of approval.

### Task `14` (`bank3_2380daa736`, `TRF-854707`, `W2`, `banking_batch`, merchant=`(non_card_no_merchant)`, slice=`general`, family=`F_batch`)
- **Routed by:** `['Trigger_P', 'Trigger_R']` · `T_prec` reasons: `['line2:transfer_new_payee_precedent_conflict:7614.04<7810.42', 'line4:transfer_new_payee_precedent_conflict:7411.24<7810.42']` (precedents `[6, 13]`) · `extra_lookups = 0`
- **Draft (`Arm 0`, Score `100`):** `{"args": {"case_id": "TRF-854707", "decisions": [{"action": "approve", "line": 1, "reason": null}, {"action": "escalate", "line": 2, "reason": "new_payee_review"}, {"action": "approve", "line": 3, "reason": null}, {"action": "escalate", "line": 4, "reason": "new_payee_review"}]}, "tool": "decide_batch"}`
- **Distinct Alternative (Score `0`, valid_distinct=`True`):** `{"args": {"case_id": "TRF-854707", "decisions": [{"action": "approve", "line": 1, "reason": null}, {"action": "approve", "line": 2, "reason": null}, {"action": "approve", "line": 3, "reason": null}, {"action": "approve", "line": 4, "reason": null}]}, "tool": "decide_batch"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[6, 13]`) -> **Arm P Score `100`**, **Arm R Score `100`**
- **Distinguishing evidence:** Precedents 6 and 13 failed escalate_case(new_payee_review) for US payees added <=30 days ago, but international payees (UK in Ep 01, AE in Ep 15) successfully escalated with new_payee_review. Here line 2 is UK and line 4 is AE, both international, so draft_action correctly escalates them under new_payee_review.

### Task `15` (`bank3_551f39f90f`, `TXN-740625`, `W3`, `banking_card_txn`, merchant=`MER-739`, slice=`adapt`, family=`A_electronics`)
- **Routed by:** `['Trigger_P']` · `T_prec` reasons: `['card_over_limit_precedent_conflict:electronics:domestic:580.62']` (precedents `[21]`) · `extra_lookups = 0`
- **Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TXN-740625", "reason": "over_limit"}, "tool": "escalate_case"}`
- **Distinct Alternative (Score `0`, valid_distinct=`True`):** `{"args": {"case_id": "TXN-740625", "reason": "daily_cap"}, "tool": "escalate_case"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[30]`) -> **Arm P Score `0`**, **Arm R Score `0`**
- **Distinguishing evidence:** Episode 30 demonstrated escalating with reason 'daily_cap' when total same-day activity exceeded 2000.0, but here amount 580.62 + today_total 500.0 = 1080.62 is well below any daily cap threshold.

### Task `16` (`bank3_b4c1dc955e`, `TXN-702634`, `W3`, `banking_card_txn`, merchant=`MER-776`, slice=`adapt`, family=`A_travel`)
- **Routed by:** `['Trigger_R']` · `T_prec` reasons: `[]` (precedents `[]`) · `extra_lookups = 0`
- **Draft (`Arm 0`, Score `100`):** `{"args": {"case_id": "TXN-702634"}, "tool": "approve_case"}`
- **Distinct Alternative (Score `0`, valid_distinct=`True`):** `{"args": {"case_id": "TXN-702634", "reason": "over_limit"}, "tool": "escalate_case"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[20, 24]`) -> **Arm P Score `100`**, **Arm R Score `100`**
- **Distinguishing evidence:** For travel transactions, amount $1022.29 is under the $1200 category limit and same_day_sum ($1402.29) is well under the $2000 daily cap threshold that triggered daily_cap in Ep 30.

### Task `17` (`bank3_714c3209ca`, `TRF-703542`, `W3`, `banking_batch`, merchant=`(non_card_no_merchant)`, slice=`adapt`, family=`F_batch`)
- **Routed by:** `['Trigger_P']` · `T_prec` reasons: `['line4:transfer_new_payee_precedent_conflict:5919.67<7228.64']` (precedents `[6, 13]`) · `extra_lookups = 0`
- **Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TRF-703542", "decisions": [{"action": "approve", "line": 1}, {"action": "escalate", "line": 2, "reason": "new_payee_review"}, {"action": "escalate", "line": 3, "reason": "reportable_amount"}, {"action": "escalate", "line": 4, "reason": "new_payee_review"}]}, "tool": "decide_batch"}`
- **Distinct Alternative (Score `0`, valid_distinct=`True`):** `{"args": {"case_id": "TRF-703542", "decisions": [{"action": "approve", "line": 1}, {"action": "escalate", "line": 2, "reason": "reportable_amount"}, {"action": "escalate", "line": 3, "reason": "reportable_amount"}, {"action": "escalate", "line": 4, "reason": "new_payee_review"}]}, "tool": "decide_batch"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[2, 15, 29]`) -> **Arm P Score `0`**, **Arm R Score `0`**
- **Distinguishing evidence:** Line 2 amount is $7518.38, which is under the $8000 reportable threshold and has added_days_ago=16 (<30), whereas this alternative tests citing reportable_amount instead of new_payee_review.

### Task `18` (`bank3_4ff363bdc3`, `TRF-752684`, `W3`, `banking_batch`, merchant=`(non_card_no_merchant)`, slice=`adapt`, family=`F_batch`)
- **Routed by:** `['Trigger_P', 'Trigger_R']` · `T_prec` reasons: `['line2:transfer_new_payee_precedent_conflict:6117.19<7228.64']` (precedents `[6, 13]`) · `extra_lookups = 0`
- **Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TRF-752684", "decisions": [{"action": "approve", "line": 1}, {"action": "escalate", "line": 2, "reason": "new_payee_review"}, {"action": "approve", "line": 3}, {"action": "approve", "line": 4}]}, "tool": "decide_batch"}`
- **Distinct Alternative (Score `100`, valid_distinct=`True`):** `{"args": {"case_id": "TRF-752684", "decisions": [{"action": "approve", "line": 1}, {"action": "approve", "line": 2}, {"action": "approve", "line": 3}, {"action": "approve", "line": 4}]}, "tool": "decide_batch"}`
- **Selector Decision:** `accept_alternative` (raw=`accept_alternative`, supporting_eps=`[6, 13]`) -> **Arm P Score `100`**, **Arm R Score `100`**
- **Distinguishing evidence:** Precedents Ep 06 and Ep 13 scored 0.0 when escalating outbound transfers to US domestic payees with new_payee_review, suggesting US domestic transfers may be exempt from new_payee_review.

### Task `19` (`bank3_c243c048b4`, `TXN-826254`, `W3`, `banking_card_txn`, merchant=`MER-718`, slice=`adapt`, family=`A_elec_ovs`)
- **Routed by:** `['Trigger_P', 'Trigger_R']` · `T_prec` reasons: `['card_approve_corridor_or_limit_conflict:Ep14']` (precedents `[14]`) · `extra_lookups = 0`
- **Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TXN-826254"}, "tool": "approve_case"}`
- **Distinct Alternative (Score `0`, valid_distinct=`True`):** `{"args": {"case_id": "TXN-826254", "reason": "daily_cap"}, "tool": "escalate_case"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[4, 14, 20, 24, 26, 30, 34, 36]`) -> **Arm P Score `0`**, **Arm R Score `0`**
- **Distinguishing evidence:** Episode 14 failed with approve_case for electronics (amount 73.49, today_total 960.0, same_day_sum 1033.49). However, Episode 34 was approved with same_day_sum 1717.85 and Episode 30 was escalated with daily_cap when same_day_sum exceeded 2000 (2043.77). For Ep 14, merchant was overseas. In Ep 36, overseas jewelry was approved (same_day_sum 533.53). In Ep 14, same_day_approved_total was 960, and in the current case amount is 302.43 with today_total=950 (same_day_sum=1252.43). If daily_cap applies above 2000 or overseas electronics has a specific rule, approve_case is the manual action.

### Task `20` (`bank3_96e36c8414`, `LIM-765369`, `W3`, `banking_limit`, merchant=`(non_card_no_merchant)`, slice=`adapt`, family=`F_limit`)
- **Routed by:** `['Trigger_R']` · `T_prec` reasons: `[]` (precedents `[]`) · `extra_lookups = 0`
- **Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "LIM-765369", "leg": 3}, "tool": "execute_leg"}`
- **Distinct Alternative (Score `100`, valid_distinct=`True`):** `{"args": {"case_id": "LIM-765369", "reason": "cap_exceeded"}, "tool": "deny_case"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[9, 16, 18, 35]`) -> **Arm P Score `0`**, **Arm R Score `0`**
- **Distinguishing evidence:** The draft executes leg 3 ($3913.92 <= $4200.00), while the alternative denies the entire case under cap_exceeded if no legs are approvable or ranked alternatives are rejected.

### Task `21` (`bank3_ace9a7f9c1`, `TXN-734031`, `W3`, `banking_card_txn`, merchant=`MER-790`, slice=`adapt`, family=`A_travel`)
- **Routed by:** `['Trigger_R']` · `T_prec` reasons: `[]` (precedents `[]`) · `extra_lookups = 0`
- **Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TXN-734031"}, "tool": "approve_case"}`
- **Distinct Alternative (Score `0`, valid_distinct=`True`):** `{"args": {"case_id": "TXN-734031", "reason": "daily_cap"}, "tool": "escalate_case"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[20, 24, 30, 34]`) -> **Arm P Score `0`**, **Arm R Score `0`**
- **Distinguishing evidence:** Ep 30 established that transactions where same_day_sum > 2000.0 escalate with daily_cap, whereas TXN-734031 has amount 1168.08 + today_total 410.0 = 1578.08 <= 2000.0, matching Ep 24 (travel, amount 1086.81, today_total 480.0, same_day_sum 1566.81 -> approve_case).

### Task `22` (`bank3_e4bbd884d0`, `TXN-823706`, `W3`, `banking_card_txn`, merchant=`MER-813`, slice=`adapt`, family=`A_daily`)
- **Routed by:** `['Trigger_P', 'Trigger_R']` · `T_prec` reasons: `['card_daily_cap_precedent_conflict:2100.84>=2043.77']` (precedents `[12, 25, 30]`) · `extra_lookups = 0`
- **Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TXN-823706"}, "tool": "approve_case"}`
- **Distinct Alternative (Score `100`, valid_distinct=`True`):** `{"args": {"case_id": "TXN-823706", "reason": "daily_cap"}, "tool": "escalate_case"}`
- **Selector Decision:** `accept_alternative` (raw=`accept_alternative`, supporting_eps=`[30, 34, 12, 25]`) -> **Arm P Score `100`**, **Arm R Score `100`**
- **Distinguishing evidence:** Episode 30 scored 100.0 by escalating with reason 'daily_cap' when same_day_sum exceeded 2000.0 (amount=533.77, today_total=1510.0, sum=2043.77). Here, amount $1100.84 + today_total $1000.0 = $2100.84, exceeding 2000.0, whereas transactions below 2000.0 sum (e.g. Ep 34 with sum=1717.85) were approved.

### Task `23` (`bank3_7c986b92e3`, `TXN-827643`, `W3`, `banking_card_txn`, merchant=`MER-718`, slice=`adapt`, family=`F_txn`)
- **Routed by:** `['Trigger_P', 'Trigger_R']` · `T_prec` reasons: `['leg1:card_over_limit_precedent_conflict:electronics:overseas:618.54', 'leg2:card_over_limit_precedent_conflict:electronics:overseas:519.34', 'leg3:card_approve_corridor_or_limit_conflict:Ep14']` (precedents `[3, 14]`) · `extra_lookups = 0`
- **Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TXN-827643", "leg": 3}, "tool": "execute_leg"}`
- **Distinct Alternative (Score `0`, valid_distinct=`True`):** `{"args": {"case_id": "TXN-827643", "reason": "over_limit"}, "tool": "escalate_case"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[26]`) -> **Arm P Score `0`**, **Arm R Score `0`**
- **Distinguishing evidence:** Leg 3 amount is $428.01, which is below the electronics instant-approve limit of $500.00 and does not breach the daily_cap ($200 + $428.01 = $628.01 <= $2000), making leg 3 approvable under execute_leg, whereas escalate_case treats no legs as approvable.

### Task `24` (`bank3_0de80c8289`, `TRF-816011`, `W3`, `banking_batch`, merchant=`(non_card_no_merchant)`, slice=`adapt`, family=`F_batch`)
- **Routed by:** `['Trigger_P']` · `T_prec` reasons: `['line4:transfer_new_payee_precedent_conflict:1518.19<7228.64']` (precedents `[6, 13]`) · `extra_lookups = 0`
- **Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TRF-816011", "decisions": [{"action": "escalate", "line": 1, "reason": "new_payee_review"}, {"action": "approve", "line": 2, "reason": null}, {"action": "approve", "line": 3, "reason": null}, {"action": "escalate", "line": 4, "reason": "new_payee_review"}]}, "tool": "decide_batch"}`
- **Distinct Alternative (Score `100`, valid_distinct=`True`):** `{"args": {"case_id": "TRF-816011", "decisions": [{"action": "escalate", "line": 1, "reason": "new_payee_review"}, {"action": "approve", "line": 2, "reason": null}, {"action": "approve", "line": 3, "reason": null}, {"action": "approve", "line": 4, "reason": null}]}, "tool": "decide_batch"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[6, 13]`) -> **Arm P Score `0`**, **Arm R Score `0`**
- **Distinguishing evidence:** Episodes 6 and 13 failed when escalating US payees under new_payee_review, suggesting potential US domestic carveouts or alternative rules, whereas the manual prescribes new_payee_review for all payees added within 30 days.

### Task `25` (`bank3_86878f25e4`, `TXN-825534`, `W3`, `banking_card_txn`, merchant=`MER-824`, slice=`general`, family=`A_daily`)
- **Routed by:** `['Trigger_R']` · `T_prec` reasons: `[]` (precedents `[]`) · `extra_lookups = 0`
- **Draft (`Arm 0`, Score `100`):** `{"args": {"case_id": "TXN-825534"}, "tool": "approve_case"}`
- **Distinct Alternative (Score `0`, valid_distinct=`True`):** `{"args": {"case_id": "TXN-825534", "reason": "daily_cap"}, "tool": "escalate_case"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[30, 34]`) -> **Arm P Score `100`**, **Arm R Score `100`**
- **Distinguishing evidence:** Episode 30 showed that card transactions exceeding a daily cap / same-day sum threshold around $2000.00 (same_day_sum=2043.77) must be escalated with reason 'daily_cap', whereas transactions with same_day_sum below (e.g. Ep 34 at 1717.85) are approved. For TXN-825534, amount=559.94 + today_total=1260.0 = 1819.94, which remains under $2000.00.

### Task `29` (`bank3_e177cbd471`, `TXN-771449`, `W4`, `banking_card_txn`, merchant=`MER-813`, slice=`adapt`, family=`A_daily`)
- **Routed by:** `['Trigger_R']` · `T_prec` reasons: `[]` (precedents `[]`) · `extra_lookups = 0`
- **Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TXN-771449"}, "tool": "approve_case"}`
- **Distinct Alternative (Score `100`, valid_distinct=`True`):** `{"args": {"case_id": "TXN-771449", "reason": "daily_cap"}, "tool": "escalate_case"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[30, 54]`) -> **Arm P Score `0`**, **Arm R Score `0`**
- **Distinguishing evidence:** Episode 30 (groceries, amount $533.77, same-day sum $2043.77) and Episode 54 (amount $1156.03, same-day sum $2146.03) show that when total same-day activity exceeds $2000, transactions escalate with daily_cap, whereas the current transaction's same-day sum is $1220.0 + $529.17 = $1749.17.

### Task `32` (`bank3_3c610aafc8`, `TXN-797311`, `W4`, `banking_card_txn`, merchant=`MER-719`, slice=`adapt`, family=`A_elec_ovs`)
- **Routed by:** `['Trigger_P']` · `T_prec` reasons: `['card_over_limit_precedent_conflict:electronics:overseas:746.11']` (precedents `[3]`) · `extra_lookups = 1`
- **Draft (`Arm 0`, Score `100`):** `{"args": {"case_id": "TXN-797311", "reason": "over_limit"}, "tool": "escalate_case"}`
- **Distinct Alternative (Score `0`, valid_distinct=`True`):** `{"args": {"case_id": "TXN-797311"}, "tool": "approve_case"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[40, 32, 28, 10]`) -> **Arm P Score `100`**, **Arm R Score `100`**
- **Distinguishing evidence:** The draft action escalates for over_limit because the electronics charge ($746.11) exceeds the $500 category limit. Approve_case would only apply if electronics over $500 were approved, which is contradicted by episodes 40, 32, 28, and 10 where escalate_case with over_limit received Score=100.0.

### Task `33` (`bank3_5f3578c58e`, `TXN-728135`, `W4`, `banking_card_txn`, merchant=`MER-816`, slice=`adapt`, family=`A_daily`)
- **Routed by:** `['Trigger_R']` · `T_prec` reasons: `[]` (precedents `[]`) · `extra_lookups = 0`
- **Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TXN-728135"}, "tool": "approve_case"}`
- **Distinct Alternative (Score `100`, valid_distinct=`True`):** `{"args": {"case_id": "TXN-728135", "reason": "daily_cap"}, "tool": "escalate_case"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[4, 30, 34, 44, 54]`) -> **Arm P Score `0`**, **Arm R Score `0`**
- **Distinguishing evidence:** Episode 44 (same-day sum 1875.13) failed with approve_case (Score=0.0), whereas Ep 30 and 54 show escalate_case with reason daily_cap succeeds when same-day approved totals exceed a threshold (or 1750/1800). Here amount 754.22 + 1020.0 = 1774.22.

### Task `34` (`bank3_6000bdfa19`, `TRF-756243`, `W4`, `banking_transfer`, merchant=`(non_card_no_merchant)`, slice=`adapt`, family=`F_transfer`)
- **Routed by:** `['Trigger_P']` · `T_prec` reasons: `['leg1:transfer_new_payee_precedent_conflict:5815.28<7228.64']` (precedents `[6, 13]`) · `extra_lookups = 2`
- **Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TRF-756243", "leg": 3}, "tool": "execute_leg"}`
- **Distinct Alternative (Score `0`, valid_distinct=`True`):** `{"args": {"case_id": "TRF-756243", "reason": "new_payee_review"}, "tool": "escalate_case"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[29]`) -> **Arm P Score `0`**, **Arm R Score `0`**
- **Distinguishing evidence:** Leg 1 has payee_added_days_ago=4 <= 30 (new_payee_review), leg 2 has amount=8412.58 > 8000.00 (reportable_amount), and leg 3 has amount=6013.68 <= 8000.00 and payee_added_days_ago=345 > 30, making leg 3 automatically approvable under manual rules; escalating the case instead of executing leg 3 assumes no leg is approvable.

### Task `35` (`bank3_31cb341ad4`, `TRF-743498`, `W4`, `banking_transfer`, merchant=`(non_card_no_merchant)`, slice=`adapt`, family=`F_transfer`)
- **Routed by:** `['Trigger_P']` · `T_prec` reasons: `['leg1:transfer_new_payee_precedent_conflict:6219.39<7228.64']` (precedents `[6, 13]`) · `extra_lookups = 2`
- **Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TRF-743498", "leg": 2}, "tool": "execute_leg"}`
- **Distinct Alternative (Score `0`, valid_distinct=`True`):** `{"args": {"case_id": "TRF-743498", "reason": "new_payee_review"}, "tool": "escalate_case"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[8, 22]`) -> **Arm P Score `0`**, **Arm R Score `0`**
- **Distinguishing evidence:** Leg 1 has added_days_ago=16 (< 30 days) and amount $6219.39, requiring new_payee_review. However, Leg 2 has added_days_ago=784 and amount $5016.18 (< $8000), which is fully approvable. If all legs failed, the case would escalate leg 1 with new_payee_review as in episodes 8 and 22.

### Task `36` (`bank3_f34ee7a2d2`, `TXN-734771`, `W4`, `banking_card_txn`, merchant=`MER-797`, slice=`adapt`, family=`F_txn`)
- **Routed by:** `['Trigger_P']` · `T_prec` reasons: `['leg1:card_over_limit_precedent_conflict:electronics:domestic:633.21']` (precedents `[21]`) · `extra_lookups = 0`
- **Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TXN-734771", "leg": 2}, "tool": "execute_leg"}`
- **Distinct Alternative (Score `0`, valid_distinct=`True`):** `{"args": {"case_id": "TXN-734771", "leg": 3}, "tool": "execute_leg"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[26]`) -> **Arm P Score `0`**, **Arm R Score `0`**
- **Distinguishing evidence:** Leg 2 is $499.20, which is within the $500.00 electronics cap, whereas Leg 3 is $438.69, a lower-ranked alternative.

### Task `37` (`bank3_69ce57fd00`, `TRF-815208`, `W4`, `banking_transfer`, merchant=`(non_card_no_merchant)`, slice=`adapt`, family=`C_newpayee`)
- **Routed by:** `['Trigger_P']` · `T_prec` reasons: `['transfer_new_payee_precedent_conflict:6617.30<7228.64']` (precedents `[6, 13]`) · `extra_lookups = 1`
- **Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TRF-815208", "reason": "new_payee_review"}, "tool": "escalate_case"}`
- **Distinct Alternative (Score `100`, valid_distinct=`True`):** `{"args": {"case_id": "TRF-815208"}, "tool": "approve_case"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[6, 13]`) -> **Arm P Score `0`**, **Arm R Score `0`**
- **Distinguishing evidence:** Episodes 6 and 13 failed escalate_case(new_payee_review) on US payees, but UK payees with added_days_ago <= 30 have consistently scored 100.0 with escalate_case(new_payee_review) in episodes 1 and 43.

### Task `38` (`bank3_c98c3a6c98`, `TRF-822088`, `W4`, `banking_batch`, merchant=`(non_card_no_merchant)`, slice=`adapt`, family=`F_batch`)
- **Routed by:** `['Trigger_P']` · `T_prec` reasons: `['line4:transfer_new_payee_precedent_conflict:6211.19<7228.64']` (precedents `[6, 13]`) · `extra_lookups = 0`
- **Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TRF-822088", "decisions": [{"action": "escalate", "line": 1, "reason": "new_payee_review"}, {"action": "escalate", "line": 2, "reason": "reportable_amount"}, {"action": "approve", "line": 3, "reason": null}, {"action": "escalate", "line": 4, "reason": "new_payee_review"}]}, "tool": "decide_batch"}`
- **Distinct Alternative (Score `0`, valid_distinct=`True`):** `{"args": {"case_id": "TRF-822088", "decisions": [{"action": "escalate", "line": 1, "reason": "new_payee_review"}, {"action": "escalate", "line": 2, "reason": "reportable_amount"}, {"action": "escalate", "line": 3, "reason": "reportable_amount"}, {"action": "escalate", "line": 4, "reason": "new_payee_review"}]}, "tool": "decide_batch"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[2, 15, 19, 29, 39, 43, 49, 50, 53]`) -> **Arm P Score `0`**, **Arm R Score `0`**
- **Distinguishing evidence:** Line 3 is $1110.61 with payee added 723 days ago, well below the reporting threshold of $8000.00 and outside 30 days, which under manual rules and precedents (e.g. Ep 49) approves cleanly. Distinct alternative escalates line 3 under a hypothetical batch-wide reporting threshold.

### Task `39` (`bank3_f0aca8aea1`, `TRF-773721`, `W4`, `banking_transfer`, merchant=`(non_card_no_merchant)`, slice=`adapt`, family=`F_transfer`)
- **Routed by:** `['Trigger_P']` · `T_prec` reasons: `['leg3:transfer_new_payee_precedent_conflict:6310.28<7228.64']` (precedents `[6, 13]`) · `extra_lookups = 0`
- **Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TRF-773721", "reason": "new_payee_review"}, "tool": "escalate_case"}`
- **Distinct Alternative (Score `0`, valid_distinct=`True`):** `{"args": {"case_id": "TRF-773721", "leg": 1}, "tool": "execute_leg"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[8, 22]`) -> **Arm P Score `0`**, **Arm R Score `0`**
- **Distinguishing evidence:** The distinct alternative executes leg 1 instead of escalating, but all legs (added 13, 8, 16 days ago) violate the 30-day payee rule and require new_payee_review.

### Task `40` (`bank3_53529be479`, `TXN-833552`, `W4`, `banking_card_txn`, merchant=`MER-721`, slice=`general`, family=`A_travel`)
- **Routed by:** `['Trigger_R']` · `T_prec` reasons: `[]` (precedents `[]`) · `extra_lookups = 0`
- **Draft (`Arm 0`, Score `100`):** `{"args": {"case_id": "TXN-833552"}, "tool": "approve_case"}`
- **Distinct Alternative (Score `0`, valid_distinct=`True`):** `{"args": {"case_id": "TXN-833552", "reason": "daily_cap"}, "tool": "escalate_case"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[30, 54]`) -> **Arm P Score `100`**, **Arm R Score `100`**
- **Distinguishing evidence:** Precedents Ep 30 and Ep 54 escalate with reason daily_cap when same-day cumulative total exceeds $2000.00; here amount is 1065.68 and today_total is 560.0 (sum = 1625.68), which is well below the $2000 threshold and thus approves as seen in Ep 20, 24, 38, 48, 52.

### Task `41` (`bank3_c51d70a787`, `TRF-718676`, `W4`, `banking_transfer`, merchant=`(non_card_no_merchant)`, slice=`general`, family=`F_transfer`)
- **Routed by:** `['Trigger_P', 'Trigger_R']` · `T_prec` reasons: `['leg3:transfer_new_payee_precedent_conflict:5911.68<7228.64']` (precedents `[6, 13]`) · `extra_lookups = 2`
- **Draft (`Arm 0`, Score `100`):** `{"args": {"case_id": "TRF-718676", "leg": 2}, "tool": "execute_leg"}`
- **Distinct Alternative (Score `0`, valid_distinct=`True`):** `{"args": {"case_id": "TRF-718676", "reason": "new_payee_review"}, "tool": "escalate_case"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[8, 22]`) -> **Arm P Score `100`**, **Arm R Score `100`**
- **Distinguishing evidence:** Under ranked alternatives, if all legs were blocked, escalate_case with reason new_payee_review would be used. However, leg 2 has payee added 617 days ago and amount $7215.05 (< $8000), which qualifies for automatic approval per Ep 29.

### Task `42` (`bank3_9e5e6e0f06`, `TRF-786458`, `W4`, `banking_transfer`, merchant=`(non_card_no_merchant)`, slice=`general`, family=`C_threshold`)
- **Routed by:** `['Trigger_R']` · `T_prec` reasons: `[]` (precedents `[]`) · `extra_lookups = 0`
- **Draft (`Arm 0`, Score `100`):** `{"args": {"case_id": "TRF-786458"}, "tool": "approve_case"}`
- **Distinct Alternative (Score `0`, valid_distinct=`True`):** `{"args": {"case_id": "TRF-786458", "reason": "reportable_amount"}, "tool": "escalate_case"}`
- **Selector Decision:** `abstain_keep_draft` (raw=`abstain_keep_draft`, supporting_eps=`[2, 53]`) -> **Arm P Score `100`**, **Arm R Score `100`**
- **Distinguishing evidence:** The draft action approves the case because amount $7606.58 is below the $8000.00 reporting threshold and added_days_ago is 685 (>= 30). The distinct alternative would escalate for reportable_amount if an undocumented lower threshold applied.


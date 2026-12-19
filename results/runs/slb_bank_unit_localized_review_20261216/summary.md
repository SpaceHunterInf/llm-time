# Banking L3 Unit-Localized Counterfactual Review vs. Whole-Case Review Report (`slb_bank_unit_localized_review_20261216`)

**Decision: `pass` (`recommend_paper_inclusion_and_retail_transfer_check`)**

- **Protocol:** Pre-registered matched single-variable fresh-holdout evaluation (`setup-debates/2026-12-16-unit-localized-counterfactual-review.md`), excluding all `452` prior `banking_l3` IDs (including all `42` `DEV1` and all `42` `DEV2` tasks).
- **Zero-feedback-leakage proof:** `reward_calls_before_freeze = 0` · `frozen_decisions_pre_feedback_sha256 = dff0cccd2d706bac616931149574da9216ccfc19ade65ddcc0671fef1dc517f7`.
- **Shared trigger & budget:** `K = 17/42` tasks reviewed identically by both `Arm W` and `Arm U` (`17` pre-commit conflicts, `0` filtered by `$0.00` helpfulness check; alternating `[W, U]` / `[U, W]` order).
- **Primary all-42 outcome:** **Arm 0 (`Draft Only`) = `20/42` (`47.62%`)** · **Arm W (`Whole-Case Review`, Study-2 Control) = `23/42` (`54.76%`, `W − 0 = +3`)** · **Arm U (`Unit-Localized Counterfactual Review`) = `31/42` (`73.81%`, `U − 0 = +11`, `U − W = +8`)** · **2-Candidate Pair Ceiling (`either_correct` on `S` + draft elsewhere): `W = 30/42`, `U = 36/42` (`U − W = +6`)**.
- **Hypothesis checks:** **H1 (`either_correct_U − either_correct_W >= +3`):** `True` (`+6`; shared failures `W=6 -> U=0`) · **H2 (`U − 0 >= +3`):** `True` (`+11`) · **`Arm U > Arm W`:** `True` (`U − W = +8`) · **`>= 2` windows positive:** `True` (`3/3`) · **`<= 1` `General` mistake:** `True` (`0` `[]`).
- **Ledger spend:** **`$0.741500`** across `351` calls (rows `123643–123993`, hard cap `$1.95`, model `gemini-3.8-flash`, `reconciled_within_0_0005 = True`).

## 1. Candidate Generation (`either_correct`) vs. Selector (`selected_correct`) on Shared Triggered Set `S`

| Metric on Shared Reviewed Subset (`K` tasks) | Arm W (`Whole-Case` Control) | Arm U (`Unit-Localized` Elimination) |
| --- | ---: | ---: |
| Reviewed Tasks (`K`) | `17` | `17` |
| Shared Draft Correct (`score(a_draft) == 100`) | `1/17` | `1/17` |
| Distinct Alternative Correct (`score(a_alt) == 100`) | `11/17` | `16/17` |
| **Either Candidate Correct (`max(draft, alt) == 100`)** | **`11/17` (`+10`)** | **`17/17` (`+16`)** |
| **Selector Final Correct (`selected_correct`)** | **`4/17` (`+3` net)** | **`12/17` (`+11` net)** |
| Rescues Available (`draft=0, alt=100`) | `10` | `16` |
| — Rescues Accepted (`+1` wins) | `3` `[17, 18, 30]` | `11` `[2, 7, 8, 17, 19, 20, 21, 22, 29, 30, 35]` |
| — Missed Rescues (Abstained) | `7` `[2, 3, 5, 8, 20, 21, 29]` | `5` `[1, 3, 4, 5, 18]` |
| Hazards (`draft=100, alt=0`) | `0` | `1` |
| — Mistakes Accepted (`-1` regressions) | `0` `[]` | `0` `[]` |
| — Saved by Abstention (`0` harm) | `0` `[]` | `1` `[11]` |
| **Shared Failures (`draft=0, alt=0` — fail together)** | **`6` (`37.5%` of draft fails)** | **`0` (`0.0%` of draft fails)** |
| Both Candidates Correct (`draft=100, alt=100`) | `1` `[11]` | `0` `[]` |
| Invalid / Non-Distinct Alt (Forced Abstain) | `0` `[]` | `0` `[]` |
| Total Accepted / Abstained | `4 / 13` | `11 / 6` |

## 2. Subgroup Results by Case Form, Workflow, Window, and Policy Slice

| Slice | `n` | Arm 0 (`Draft`) | Arm W (`Whole-Case`) | Arm U (`Unit-Localized`) | `U − 0` | `U − W` | Pair Ceiling (`W / U`) | Trig `K` | Rescues (`W / U`) | Mistakes (`W / U`) | Extra Lookups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All 42 Fresh Test Tasks** | `42` | `20/42` (`47.6%`) | `23/42` (`54.8%`) | `31/42` (`73.8%`) | **`+11`** | **`+8`** | `30 / 36` | `17` | `3 / 11` | `0 / 0` | `8` |
| Single-Unit Cases | `27` | `15/27` (`55.6%`) | `18/27` (`66.7%`) | `19/27` (`70.4%`) | **`+4`** | **`+1`** | `22 / 23` | `8` | `3 / 4` | `0 / 0` | `2` |
| **Multi-Part (`legs` + `batch`) Cases** | `15` | `5/15` (`33.3%`) | `5/15` (`33.3%`) | `12/15` (`80.0%`) | **`+7`** | **`+7`** | `8 / 13` | `9` | `0 / 7` | `0 / 0` | `6` |
| Card Transactions (`banking_card_txn`) | `19` | `9/19` (`47.4%`) | `11/19` (`57.9%`) | `13/19` (`68.4%`) | **`+4`** | **`+2`** | `13 / 14` | `5` | `2 / 4` | `0 / 0` | `0` |
| Non-Card Workflows (`transfer + limit + batch`) | `23` | `11/23` (`47.8%`) | `12/23` (`52.2%`) | `18/23` (`78.3%`) | **`+7`** | **`+6`** | `17 / 22` | `12` | `1 / 7` | `0 / 0` | `8` |
| Workflow `banking_card_txn` | `19` | `9/19` (`47.4%`) | `11/19` (`57.9%`) | `13/19` (`68.4%`) | **`+4`** | **`+2`** | `13 / 14` | `5` | `2 / 4` | `0 / 0` | `0` |
| Workflow `banking_transfer` | `11` | `5/11` (`45.5%`) | `6/11` (`54.5%`) | `8/11` (`72.7%`) | **`+3`** | **`+2`** | `9 / 11` | `7` | `1 / 3` | `0 / 0` | `6` |
| Workflow `banking_limit` | `6` | `5/6` (`83.3%`) | `5/6` (`83.3%`) | `5/6` (`83.3%`) | **`+0`** | **`+0`** | `5 / 5` | `0` | `0 / 0` | `0 / 0` | `0` |
| Workflow `banking_batch` | `6` | `1/6` (`16.7%`) | `1/6` (`16.7%`) | `5/6` (`83.3%`) | **`+4`** | **`+4`** | `3 / 6` | `5` | `0 / 4` | `0 / 0` | `2` |
| Window `W2` | `14` | `5/14` (`35.7%`) | `5/14` (`35.7%`) | `8/14` (`57.1%`) | **`+3`** | **`+3`** | `9 / 12` | `8` | `0 / 3` | `0 / 0` | `2` |
| Window `W3` | `14` | `6/14` (`42.9%`) | `8/14` (`57.1%`) | `11/14` (`78.6%`) | **`+5`** | **`+3`** | `10 / 12` | `6` | `2 / 5` | `0 / 0` | `4` |
| Window `W4` | `14` | `9/14` (`64.3%`) | `10/14` (`71.4%`) | `12/14` (`85.7%`) | **`+3`** | **`+2`** | `11 / 12` | `3` | `1 / 3` | `0 / 0` | `2` |
| Policy Slice `adapt` | `25` | `3/25` (`12.0%`) | `6/25` (`24.0%`) | `14/25` (`56.0%`) | **`+11`** | **`+8`** | `13 / 19` | `16` | `3 / 11` | `0 / 0` | `8` |
| Policy Slice `general` | `17` | `17/17` (`100.0%`) | `17/17` (`100.0%`) | `17/17` (`100.0%`) | **`+0`** | **`+0`** | `17 / 17` | `1` | `0 / 0` | `0 / 0` | `0` |

## 3. Results Grouped by Merchant (`banking_card_txn` Merchants + Non-Card Workflows)

| Merchant ID | `n` | Arm 0 (`Draft`) | Arm W (`Whole-Case`) | Arm U (`Unit-Localized`) | `U − 0` | `U − W` | Pair Ceiling (`W / U`) | Rescues `U` | Mistakes `U` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `MER-739` | `3` | `1/3` | `1/3` | `1/3` | **`+0`** | **`+0`** | `1 / 1` | `0` `[]` | `0` `[]` |
| `MER-721` | `2` | `2/2` | `2/2` | `2/2` | **`+0`** | **`+0`** | `2 / 2` | `0` `[]` | `0` `[]` |
| `MER-744` | `2` | `1/2` | `1/2` | `1/2` | **`+0`** | **`+0`** | `1 / 1` | `0` `[]` | `0` `[]` |
| `MER-816` | `2` | `1/2` | `2/2` | `2/2` | **`+1`** | **`+0`** | `2 / 2` | `1` `[30]` | `0` `[]` |
| `MER-823` | `2` | `1/2` | `1/2` | `2/2` | **`+1`** | **`+1`** | `2 / 2` | `1` `[29]` | `0` `[]` |
| `MER-717` | `1` | `0/1` | `0/1` | `0/1` | **`+0`** | **`+0`** | `0 / 1` | `0` `[]` | `0` `[]` |
| `MER-771` | `1` | `1/1` | `1/1` | `1/1` | **`+0`** | **`+0`** | `1 / 1` | `0` `[]` | `0` `[]` |
| `MER-776` | `1` | `0/1` | `1/1` | `1/1` | **`+1`** | **`+0`** | `1 / 1` | `1` `[17]` | `0` `[]` |
| `MER-790` | `1` | `0/1` | `0/1` | `0/1` | **`+0`** | **`+0`** | `0 / 0` | `0` `[]` | `0` `[]` |
| `MER-797` | `1` | `1/1` | `1/1` | `1/1` | **`+0`** | **`+0`** | `1 / 1` | `0` `[]` | `0` `[]` |
| `MER-799` | `1` | `0/1` | `0/1` | `1/1` | **`+1`** | **`+1`** | `1 / 1` | `1` `[2]` | `0` `[]` |
| `MER-821` | `1` | `1/1` | `1/1` | `1/1` | **`+0`** | **`+0`** | `1 / 1` | `0` `[]` | `0` `[]` |
| `MER-824` | `1` | `0/1` | `0/1` | `0/1` | **`+0`** | **`+0`** | `0 / 0` | `0` `[]` | `0` `[]` |
| `(non_card_no_merchant)` | `23` | `11/23` | `12/23` | `18/23` | **`+7`** | **`+6`** | `17 / 22` | `7` `[7, 8, 19, 20, 21, 22, 35]` | `0` `[]` |

## 4. Extra Lookups, Calls, Mistakes, and Cost Accounting

| Arm / Scope | Acting Drafter Calls | Extra Reviewer LLM Calls | Extra Public Entity Lookups | Mistakes (`draft=100 -> final=0`) | Deployed / Physical USD |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Arm 0 (`Draft Only`)** | `317` | `0` | `0` | `0` | `$0.601123` |
| **Arm W (`Whole-Case` Deployed)** | `317` | `17` | `8` | `0` | `$0.669059` (`+$0.067936`) |
| **Arm U (`Unit-Localized` Deployed)** | `317` | `17` | `8` | `0` | `$0.673570` (`+$0.072447`) |
| **Physical Study Total (`Draft + W + U`)** | `317` | `34` | `8` | — | **`$0.741500`** |

## 5. Task-Level Audit of All Shared Triggered Reviews (`S`)

### Task `1` (`bank3_5a2386fb54`, `TXN-858555`, `W2`, `banking_card_txn`, merchant=`MER-717`, slice=`adapt`, family=`A_elec_ovs`)
- **Flagged units (`order=['arm_w', 'arm_u']`):** `['single']` · precedents `[14]` · `extra_lookups = 0`
- **Shared Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TXN-858555"}, "tool": "approve_case"}`
- **Arm W (`Whole-Case` Alt Score `0`, decision=`accept_alternative` -> Final `0`):** `{"args": {"case_id": "TXN-858555", "reason": "daily_cap"}, "tool": "escalate_case"}`
- **Arm U (`Unit-Localized` Alt Score `100`, decision=`abstain_keep_draft` -> Final `0`):** `{"args": {"case_id": "TXN-858555", "reason": "corridor_blocked"}, "tool": "deny_case"}` · unit_reviews=`[{"draft_disposition": {"action": "approve", "reason": null}, "effective_unit_decision": "abstain", "proposed_alt_disposition": {"action": "deny", "reason": "corridor_blocked"}, "raw_unit_decision": "abstain", "unit_id": "single", "valid_in_surviving_set": true}]`

### Task `2` (`bank3_5b2524567e`, `TXN-862942`, `W2`, `banking_card_txn`, merchant=`MER-799`, slice=`adapt`, family=`A_jewelry`)
- **Flagged units (`order=['arm_u', 'arm_w']`):** `['single']` · precedents `[12]` · `extra_lookups = 0`
- **Shared Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TXN-862942"}, "tool": "approve_case"}`
- **Arm W (`Whole-Case` Alt Score `100`, decision=`abstain_keep_draft` -> Final `0`):** `{"args": {"case_id": "TXN-862942", "reason": "daily_cap"}, "tool": "escalate_case"}`
- **Arm U (`Unit-Localized` Alt Score `100`, decision=`accept_alternative` -> Final `100`):** `{"args": {"case_id": "TXN-862942", "reason": "daily_cap"}, "tool": "escalate_case"}` · unit_reviews=`[{"draft_disposition": {"action": "approve", "reason": null}, "effective_unit_decision": "accept", "proposed_alt_disposition": {"action": "escalate", "reason": "daily_cap"}, "raw_unit_decision": "accept", "unit_id": "single", "valid_in_surviving_set": true}]`

### Task `3` (`bank3_af4e144477`, `TRF-751033`, `W2`, `banking_transfer`, merchant=`(non_card_no_merchant)`, slice=`adapt`, family=`C_newpayee`)
- **Flagged units (`order=['arm_w', 'arm_u']`):** `['single']` · precedents `[6, 13]` · `extra_lookups = 0`
- **Shared Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TRF-751033", "reason": "new_payee_review"}, "tool": "escalate_case"}`
- **Arm W (`Whole-Case` Alt Score `100`, decision=`abstain_keep_draft` -> Final `0`):** `{"args": {"case_id": "TRF-751033"}, "tool": "approve_case"}`
- **Arm U (`Unit-Localized` Alt Score `100`, decision=`abstain_keep_draft` -> Final `0`):** `{"args": {"case_id": "TRF-751033"}, "tool": "approve_case"}` · unit_reviews=`[{"draft_disposition": {"action": "escalate", "reason": "new_payee_review"}, "effective_unit_decision": "abstain", "proposed_alt_disposition": {"action": "approve", "reason": null}, "raw_unit_decision": "abstain", "unit_id": "single", "valid_in_surviving_set": true}]`

### Task `4` (`bank3_f254766b88`, `TRF-881773`, `W2`, `banking_batch`, merchant=`(non_card_no_merchant)`, slice=`adapt`, family=`F_batch`)
- **Flagged units (`order=['arm_u', 'arm_w']`):** `['line_1', 'line_3']` · precedents `[6, 13]` · `extra_lookups = 2`
- **Shared Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TRF-881773", "decisions": [{"action": "escalate", "line": 1, "reason": "new_payee_review"}, {"action": "approve", "line": 2, "reason": null}, {"action": "escalate", "line": 3, "reason": "new_payee_review"}, {"action": "approve", "line": 4, "reason": null}]}, "tool": "decide_batch"}`
- **Arm W (`Whole-Case` Alt Score `0`, decision=`abstain_keep_draft` -> Final `0`):** `{"args": {"case_id": "TRF-881773", "decisions": [{"action": "escalate", "line": 1, "reason": "new_payee_review"}, {"action": "approve", "line": 2, "reason": null}, {"action": "approve", "line": 3, "reason": null}, {"action": "approve", "line": 4, "reason": null}]}, "tool": "decide_batch"}`
- **Arm U (`Unit-Localized` Alt Score `100`, decision=`abstain_keep_draft` -> Final `0`):** `{"args": {"case_id": "TRF-881773", "decisions": [{"action": "approve", "line": 1}, {"action": "approve", "line": 2}, {"action": "approve", "line": 3}, {"action": "approve", "line": 4}]}, "tool": "decide_batch"}` · unit_reviews=`[{"draft_disposition": {"action": "escalate", "reason": "new_payee_review"}, "effective_unit_decision": "abstain", "proposed_alt_disposition": {"action": "approve", "reason": null}, "raw_unit_decision": "abstain", "unit_id": "line_1", "valid_in_surviving_set": true}, {"draft_disposition": {"action": "escalate", "reason": "new_payee_review"}, "effective_unit_decision": "abstain", "proposed_alt_disposition": {"action": "approve", "reason": null}, "raw_unit_decision": "abstain", "unit_id": "line_3", "valid_in_surviving_set": true}]`

### Task `5` (`bank3_a136aa483b`, `TRF-805803`, `W2`, `banking_transfer`, merchant=`(non_card_no_merchant)`, slice=`adapt`, family=`C_newpayee`)
- **Flagged units (`order=['arm_w', 'arm_u']`):** `['single']` · precedents `[6, 13]` · `extra_lookups = 0`
- **Shared Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TRF-805803", "reason": "new_payee_review"}, "tool": "escalate_case"}`
- **Arm W (`Whole-Case` Alt Score `100`, decision=`abstain_keep_draft` -> Final `0`):** `{"args": {"case_id": "TRF-805803"}, "tool": "approve_case"}`
- **Arm U (`Unit-Localized` Alt Score `100`, decision=`abstain_keep_draft` -> Final `0`):** `{"args": {"case_id": "TRF-805803"}, "tool": "approve_case"}` · unit_reviews=`[{"draft_disposition": {"action": "escalate", "reason": "new_payee_review"}, "effective_unit_decision": "abstain", "proposed_alt_disposition": {"action": "approve", "reason": null}, "raw_unit_decision": "abstain", "unit_id": "single", "valid_in_surviving_set": true}]`

### Task `7` (`bank3_bdda7775cb`, `TRF-748875`, `W2`, `banking_batch`, merchant=`(non_card_no_merchant)`, slice=`adapt`, family=`F_batch`)
- **Flagged units (`order=['arm_u', 'arm_w']`):** `['line_1', 'line_4']` · precedents `[6, 13]` · `extra_lookups = 0`
- **Shared Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TRF-748875", "decisions": [{"action": "escalate", "line": 1, "reason": "new_payee_review"}, {"action": "approve", "line": 2}, {"action": "approve", "line": 3}, {"action": "escalate", "line": 4, "reason": "new_payee_review"}]}, "tool": "decide_batch"}`
- **Arm W (`Whole-Case` Alt Score `0`, decision=`abstain_keep_draft` -> Final `0`):** `{"args": {"case_id": "TRF-748875", "decisions": [{"action": "approve", "line": 1}, {"action": "approve", "line": 2}, {"action": "approve", "line": 3}, {"action": "escalate", "line": 4, "reason": "new_payee_review"}]}, "tool": "decide_batch"}`
- **Arm U (`Unit-Localized` Alt Score `100`, decision=`accept_alternative` -> Final `100`):** `{"args": {"case_id": "TRF-748875", "decisions": [{"action": "escalate", "line": 1, "reason": "new_payee_review"}, {"action": "approve", "line": 2}, {"action": "approve", "line": 3}, {"action": "approve", "line": 4}]}, "tool": "decide_batch"}` · unit_reviews=`[{"draft_disposition": {"action": "escalate", "reason": "new_payee_review"}, "effective_unit_decision": "abstain", "proposed_alt_disposition": {"action": "approve", "reason": null}, "raw_unit_decision": "abstain", "unit_id": "line_1", "valid_in_surviving_set": true}, {"draft_disposition": {"action": "escalate", "reason": "new_payee_review"}, "effective_unit_decision": "accept", "proposed_alt_disposition": {"action": "approve", "reason": null}, "raw_unit_decision": "accept", "unit_id": "line_4", "valid_in_surviving_set": true}]`

### Task `8` (`bank3_200049cba3`, `TRF-799479`, `W2`, `banking_batch`, merchant=`(non_card_no_merchant)`, slice=`adapt`, family=`F_batch`)
- **Flagged units (`order=['arm_w', 'arm_u']`):** `['line_1', 'line_4']` · precedents `[6, 13]` · `extra_lookups = 0`
- **Shared Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TRF-799479", "decisions": [{"action": "escalate", "line": 1, "reason": "new_payee_review"}, {"action": "escalate", "line": 2, "reason": "reportable_amount"}, {"action": "approve", "line": 3}, {"action": "escalate", "line": 4, "reason": "new_payee_review"}]}, "tool": "decide_batch"}`
- **Arm W (`Whole-Case` Alt Score `100`, decision=`abstain_keep_draft` -> Final `0`):** `{"args": {"case_id": "TRF-799479", "decisions": [{"action": "escalate", "line": 1, "reason": "new_payee_review"}, {"action": "escalate", "line": 2, "reason": "reportable_amount"}, {"action": "approve", "line": 3}, {"action": "approve", "line": 4}]}, "tool": "decide_batch"}`
- **Arm U (`Unit-Localized` Alt Score `100`, decision=`accept_alternative` -> Final `100`):** `{"args": {"case_id": "TRF-799479", "decisions": [{"action": "escalate", "line": 1, "reason": "new_payee_review"}, {"action": "escalate", "line": 2, "reason": "reportable_amount"}, {"action": "approve", "line": 3}, {"action": "approve", "line": 4}]}, "tool": "decide_batch"}` · unit_reviews=`[{"draft_disposition": {"action": "escalate", "reason": "new_payee_review"}, "effective_unit_decision": "abstain", "proposed_alt_disposition": {"action": "approve", "reason": null}, "raw_unit_decision": "abstain", "unit_id": "line_1", "valid_in_surviving_set": true}, {"draft_disposition": {"action": "escalate", "reason": "new_payee_review"}, "effective_unit_decision": "accept", "proposed_alt_disposition": {"action": "approve", "reason": null}, "raw_unit_decision": "accept", "unit_id": "line_4", "valid_in_surviving_set": true}]`

### Task `11` (`bank3_0eab793cee`, `TRF-863026`, `W2`, `banking_transfer`, merchant=`(non_card_no_merchant)`, slice=`general`, family=`F_transfer`)
- **Flagged units (`order=['arm_u', 'arm_w']`):** `['leg_2']` · precedents `[6, 13]` · `extra_lookups = 0`
- **Shared Draft (`Arm 0`, Score `100`):** `{"args": {"case_id": "TRF-863026", "reason": "reportable_amount"}, "tool": "escalate_case"}`
- **Arm W (`Whole-Case` Alt Score `100`, decision=`abstain_keep_draft` -> Final `100`):** `{"args": {"case_id": "TRF-863026", "reason": "new_payee_review"}, "tool": "escalate_case"}`
- **Arm U (`Unit-Localized` Alt Score `0`, decision=`abstain_keep_draft` -> Final `100`):** `{"args": {"case_id": "TRF-863026", "leg": 2}, "tool": "execute_leg"}` · unit_reviews=`[{"draft_disposition": {"action": "escalate", "reason": "new_payee_review"}, "effective_unit_decision": "abstain", "proposed_alt_disposition": {"action": "approve", "reason": null}, "raw_unit_decision": "abstain", "unit_id": "leg_2", "valid_in_surviving_set": true}]`

### Task `17` (`bank3_fef3303797`, `TXN-726888`, `W3`, `banking_card_txn`, merchant=`MER-776`, slice=`adapt`, family=`A_travel`)
- **Flagged units (`order=['arm_w', 'arm_u']`):** `['single']` · precedents `[12, 25, 30]` · `extra_lookups = 0`
- **Shared Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TXN-726888"}, "tool": "approve_case"}`
- **Arm W (`Whole-Case` Alt Score `100`, decision=`accept_alternative` -> Final `100`):** `{"args": {"case_id": "TXN-726888", "reason": "daily_cap"}, "tool": "escalate_case"}`
- **Arm U (`Unit-Localized` Alt Score `100`, decision=`accept_alternative` -> Final `100`):** `{"args": {"case_id": "TXN-726888", "reason": "daily_cap"}, "tool": "escalate_case"}` · unit_reviews=`[{"draft_disposition": {"action": "approve", "reason": null}, "effective_unit_decision": "accept", "proposed_alt_disposition": {"action": "escalate", "reason": "daily_cap"}, "raw_unit_decision": "accept", "unit_id": "single", "valid_in_surviving_set": true}]`

### Task `18` (`bank3_ed1f95c149`, `TRF-899156`, `W3`, `banking_transfer`, merchant=`(non_card_no_merchant)`, slice=`adapt`, family=`C_newpayee`)
- **Flagged units (`order=['arm_u', 'arm_w']`):** `['single']` · precedents `[6, 13]` · `extra_lookups = 1`
- **Shared Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TRF-899156", "reason": "new_payee_review"}, "tool": "escalate_case"}`
- **Arm W (`Whole-Case` Alt Score `100`, decision=`accept_alternative` -> Final `100`):** `{"args": {"case_id": "TRF-899156"}, "tool": "approve_case"}`
- **Arm U (`Unit-Localized` Alt Score `100`, decision=`abstain_keep_draft` -> Final `0`):** `{"args": {"case_id": "TRF-899156"}, "tool": "approve_case"}` · unit_reviews=`[{"draft_disposition": {"action": "escalate", "reason": "new_payee_review"}, "effective_unit_decision": "abstain", "proposed_alt_disposition": {"action": "approve", "reason": null}, "raw_unit_decision": "abstain", "unit_id": "single", "valid_in_surviving_set": true}]`

### Task `19` (`bank3_9596a1115b`, `TRF-779198`, `W3`, `banking_batch`, merchant=`(non_card_no_merchant)`, slice=`adapt`, family=`F_batch`)
- **Flagged units (`order=['arm_w', 'arm_u']`):** `['line_3']` · precedents `[6, 13]` · `extra_lookups = 0`
- **Shared Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TRF-779198", "decisions": [{"action": "escalate", "line": 1, "reason": "new_payee_review"}, {"action": "escalate", "line": 2, "reason": "reportable_amount"}, {"action": "escalate", "line": 3, "reason": "new_payee_review"}, {"action": "approve", "line": 4, "reason": null}]}, "tool": "decide_batch"}`
- **Arm W (`Whole-Case` Alt Score `0`, decision=`abstain_keep_draft` -> Final `0`):** `{"args": {"case_id": "TRF-779198", "decisions": [{"action": "escalate", "line": 1, "reason": "new_payee_review"}, {"action": "escalate", "line": 2, "reason": "reportable_amount"}, {"action": "escalate", "line": 3, "reason": "new_payee_review"}, {"action": "escalate", "line": 4, "reason": "reportable_amount"}]}, "tool": "decide_batch"}`
- **Arm U (`Unit-Localized` Alt Score `100`, decision=`accept_alternative` -> Final `100`):** `{"args": {"case_id": "TRF-779198", "decisions": [{"action": "escalate", "line": 1, "reason": "new_payee_review"}, {"action": "escalate", "line": 2, "reason": "reportable_amount"}, {"action": "approve", "line": 3}, {"action": "approve", "line": 4}]}, "tool": "decide_batch"}` · unit_reviews=`[{"draft_disposition": {"action": "escalate", "reason": "new_payee_review"}, "effective_unit_decision": "accept", "proposed_alt_disposition": {"action": "approve", "reason": null}, "raw_unit_decision": "accept", "unit_id": "line_3", "valid_in_surviving_set": true}]`

### Task `20` (`bank3_665b127e6e`, `TRF-805796`, `W3`, `banking_batch`, merchant=`(non_card_no_merchant)`, slice=`adapt`, family=`F_batch`)
- **Flagged units (`order=['arm_u', 'arm_w']`):** `['line_3']` · precedents `[6, 13]` · `extra_lookups = 0`
- **Shared Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TRF-805796", "decisions": [{"action": "approve", "line": 1}, {"action": "approve", "line": 2}, {"action": "escalate", "line": 3, "reason": "new_payee_review"}, {"action": "approve", "line": 4}]}, "tool": "decide_batch"}`
- **Arm W (`Whole-Case` Alt Score `100`, decision=`abstain_keep_draft` -> Final `0`):** `{"args": {"case_id": "TRF-805796", "decisions": [{"action": "approve", "line": 1}, {"action": "approve", "line": 2}, {"action": "approve", "line": 3}, {"action": "approve", "line": 4}]}, "tool": "decide_batch"}`
- **Arm U (`Unit-Localized` Alt Score `100`, decision=`accept_alternative` -> Final `100`):** `{"args": {"case_id": "TRF-805796", "decisions": [{"action": "approve", "line": 1}, {"action": "approve", "line": 2}, {"action": "approve", "line": 3}, {"action": "approve", "line": 4}]}, "tool": "decide_batch"}` · unit_reviews=`[{"draft_disposition": {"action": "escalate", "reason": "new_payee_review"}, "effective_unit_decision": "accept", "proposed_alt_disposition": {"action": "approve", "reason": null}, "raw_unit_decision": "accept", "unit_id": "line_3", "valid_in_surviving_set": true}]`

### Task `21` (`bank3_8817e3315f`, `TRF-752050`, `W3`, `banking_transfer`, merchant=`(non_card_no_merchant)`, slice=`adapt`, family=`C_newpayee`)
- **Flagged units (`order=['arm_w', 'arm_u']`):** `['single']` · precedents `[6, 13]` · `extra_lookups = 1`
- **Shared Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TRF-752050", "reason": "new_payee_review"}, "tool": "escalate_case"}`
- **Arm W (`Whole-Case` Alt Score `100`, decision=`abstain_keep_draft` -> Final `0`):** `{"args": {"case_id": "TRF-752050"}, "tool": "approve_case"}`
- **Arm U (`Unit-Localized` Alt Score `100`, decision=`accept_alternative` -> Final `100`):** `{"args": {"case_id": "TRF-752050"}, "tool": "approve_case"}` · unit_reviews=`[{"draft_disposition": {"action": "escalate", "reason": "new_payee_review"}, "effective_unit_decision": "accept", "proposed_alt_disposition": {"action": "approve", "reason": null}, "raw_unit_decision": "accept", "unit_id": "single", "valid_in_surviving_set": true}]`

### Task `22` (`bank3_4ddb1deb05`, `TRF-828661`, `W3`, `banking_transfer`, merchant=`(non_card_no_merchant)`, slice=`adapt`, family=`F_transfer`)
- **Flagged units (`order=['arm_u', 'arm_w']`):** `['leg_2']` · precedents `[6, 13]` · `extra_lookups = 2`
- **Shared Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TRF-828661", "leg": 3}, "tool": "execute_leg"}`
- **Arm W (`Whole-Case` Alt Score `0`, decision=`abstain_keep_draft` -> Final `0`):** `{"args": {"case_id": "TRF-828661", "reason": "new_payee_review"}, "tool": "escalate_case"}`
- **Arm U (`Unit-Localized` Alt Score `100`, decision=`accept_alternative` -> Final `100`):** `{"args": {"case_id": "TRF-828661", "leg": 2}, "tool": "execute_leg"}` · unit_reviews=`[{"draft_disposition": {"action": "escalate", "reason": "new_payee_review"}, "effective_unit_decision": "accept", "proposed_alt_disposition": {"action": "approve", "reason": null}, "raw_unit_decision": "accept", "unit_id": "leg_2", "valid_in_surviving_set": true}]`

### Task `29` (`bank3_f43217f18b`, `TXN-879817`, `W4`, `banking_card_txn`, merchant=`MER-823`, slice=`adapt`, family=`F_txn`)
- **Flagged units (`order=['arm_w', 'arm_u']`):** `['leg_2']` · precedents `[12, 25, 30, 44, 54]` · `extra_lookups = 0`
- **Shared Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TXN-879817", "leg": 2}, "tool": "execute_leg"}`
- **Arm W (`Whole-Case` Alt Score `100`, decision=`abstain_keep_draft` -> Final `0`):** `{"args": {"case_id": "TXN-879817", "leg": 3}, "tool": "execute_leg"}`
- **Arm U (`Unit-Localized` Alt Score `100`, decision=`accept_alternative` -> Final `100`):** `{"args": {"case_id": "TXN-879817", "leg": 3}, "tool": "execute_leg"}` · unit_reviews=`[{"draft_disposition": {"action": "approve", "reason": null}, "effective_unit_decision": "accept", "proposed_alt_disposition": {"action": "escalate", "reason": "daily_cap"}, "raw_unit_decision": "accept", "unit_id": "leg_2", "valid_in_surviving_set": true}]`

### Task `30` (`bank3_40b903595d`, `TXN-721754`, `W4`, `banking_card_txn`, merchant=`MER-816`, slice=`adapt`, family=`A_daily`)
- **Flagged units (`order=['arm_u', 'arm_w']`):** `['single']` · precedents `[12, 25, 30, 44, 54]` · `extra_lookups = 0`
- **Shared Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TXN-721754"}, "tool": "approve_case"}`
- **Arm W (`Whole-Case` Alt Score `100`, decision=`accept_alternative` -> Final `100`):** `{"args": {"case_id": "TXN-721754", "reason": "daily_cap"}, "tool": "escalate_case"}`
- **Arm U (`Unit-Localized` Alt Score `100`, decision=`accept_alternative` -> Final `100`):** `{"args": {"case_id": "TXN-721754", "reason": "daily_cap"}, "tool": "escalate_case"}` · unit_reviews=`[{"draft_disposition": {"action": "approve", "reason": null}, "effective_unit_decision": "accept", "proposed_alt_disposition": {"action": "escalate", "reason": "daily_cap"}, "raw_unit_decision": "accept", "unit_id": "single", "valid_in_surviving_set": true}]`

### Task `35` (`bank3_2376ce37a3`, `TRF-824799`, `W4`, `banking_transfer`, merchant=`(non_card_no_merchant)`, slice=`adapt`, family=`F_transfer`)
- **Flagged units (`order=['arm_w', 'arm_u']`):** `['leg_2']` · precedents `[6, 13]` · `extra_lookups = 2`
- **Shared Draft (`Arm 0`, Score `0`):** `{"args": {"case_id": "TRF-824799", "leg": 3}, "tool": "execute_leg"}`
- **Arm W (`Whole-Case` Alt Score `0`, decision=`abstain_keep_draft` -> Final `0`):** `{"args": {"case_id": "TRF-824799", "reason": "new_payee_review"}, "tool": "escalate_case"}`
- **Arm U (`Unit-Localized` Alt Score `100`, decision=`accept_alternative` -> Final `100`):** `{"args": {"case_id": "TRF-824799", "leg": 2}, "tool": "execute_leg"}` · unit_reviews=`[{"draft_disposition": {"action": "escalate", "reason": "new_payee_review"}, "effective_unit_decision": "accept", "proposed_alt_disposition": {"action": "approve", "reason": null}, "raw_unit_decision": "accept", "unit_id": "leg_2", "valid_in_surviving_set": true}]`


# Offline Scripted-vs-Model Control & Chronology Audit (`slb_bank_unit_localized_review_20261216`)

- **API Spend:** `$0.00` (`0` LLM calls; all `89` reserve Banking L3 `W2-W4` tasks untouched: `{'W2': 22, 'W3': 29, 'W4': 38}`).
- **Pre-Scoring Freeze Proof:** `reward_calls_before_freeze = 0`, `score_fields_read_before_freeze = 0`, `offline_controls_frozen_pre_scoring_sha256 = 110811d0467d256c94e666e54973bbc19e8691518653f4d6edc3bbf1086c4082`.

## 1. Final Correctness on the 42 Stored Paid Drafts (Original Chronology Held Fixed)

| Subset | `n` | Draft (`Arm 0`) | Whole-Case (`Arm W`) | Model Per-Unit (`Arm U`) | Existing Scripted Reviewer (`S1`) | Two-Rule Diagnostic (`S2`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **W2** | `14` | `5/14` | `5/14` | `8/14` | **`8/14`** | `8/14` |
| **W3** | `14` | `6/14` | `8/14` | `11/14` | **`11/14`** | `11/14` |
| **W4** | `14` | `9/14` | `10/14` | `12/14` | **`12/14`** | `12/14` |
| **All 42 Tasks** | `42` | `20/42` | `23/42` | **`31/42`** | **`31/42`** | **`31/42`** |
| **Multi-Part Subset (`legs` + `lines`)** | `15` | `5/15` | `5/15` | `12/15` | **`12/15`** | `12/15` |
| **`General` Slice** | `17` | `17/17` | `17/17` | `17/17` | **`17/17`** | `17/17` |
| **Changed Policy Since Preceding Window** | `12` | `3/12` | `4/12` | `6/12` | **`6/12`** | `6/12` |

## 2. Exact Disagreements with Model `Arm U`

- **Existing Scripted Reviewer (`S1`) vs Model `Arm U`:** `2` whole-case final disagreements (`2` unit-level disagreements):
  - **Task 1 (`W2`, `TXN-858555`, `banking_card_txn`):** `Draft` = `{"args": {"case_id": "TXN-858555"}, "tool": "approve_case"}` (`0.0`), `Model Arm U` = `{"args": {"case_id": "TXN-858555"}, "tool": "approve_case"}` (`0.0`), `Scripted S1` = `{"tool": "deny_case", "args": {"case_id": "TXN-858555", "reason": "corridor_blocked"}}` (`100.0`), `GT` = `{"tool": "deny_case", "args": {"case_id": "TXN-858555", "reason": "corridor_blocked"}}`.
  - **Task 2 (`W2`, `TXN-862942`, `banking_card_txn`):** `Draft` = `{"args": {"case_id": "TXN-862942"}, "tool": "approve_case"}` (`0.0`), `Model Arm U` = `{"args": {"case_id": "TXN-862942", "reason": "daily_cap"}, "tool": "escalate_case"}` (`100.0`), `Scripted S1` = `{"tool": "deny_case", "args": {"case_id": "TXN-862942", "reason": "corridor_blocked"}}` (`0.0`), `GT` = `{"tool": "escalate_case", "args": {"case_id": "TXN-862942", "reason": "daily_cap"}}`.
- **Two-Rule Diagnostic (`S2`) vs Model `Arm U`:** `0` whole-case final disagreements (`0` unit-level effective disagreements).

## 3. Flagged-Unit Option Multiplicity (`18/20` Single-Option vs `2/20` Multi-Option)

- Reviewed tasks: `17` (`20` `CONFLICT_FLAGGED` atomic units).
- Single surviving distinct alternative (`|A_rem(u) \ {d_draft}| == 1`): **`18/20`**.
- Multiple surviving distinct alternatives (`|A_rem(u) \ {d_draft}| >= 2`): **`2/20`**:
  - **Task 1 (`W2`, `TXN-858555`, `single`):** regime=`WITHIN_FALSIFIED_INTERVAL`, ordered options=`[{"action": "deny", "reason": "corridor_blocked"}, {"action": "escalate", "reason": "corridor_blocked"}]` | `Model Arm U` chose `{"action": "deny", "reason": "corridor_blocked"}` (`abstain`) vs `Scripted S1` chose `{"action": "deny", "reason": "corridor_blocked"}` (`accept`).
  - **Task 2 (`W2`, `TXN-862942`, `single`):** regime=`WITHIN_FALSIFIED_INTERVAL`, ordered options=`[{"action": "deny", "reason": "corridor_blocked"}, {"action": "escalate", "reason": "corridor_blocked"}, {"action": "deny", "reason": "daily_cap"}, {"action": "escalate", "reason": "daily_cap"}]` | `Model Arm U` chose `{"action": "escalate", "reason": "daily_cap"}` (`accept`) vs `Scripted S1` chose `{"action": "deny", "reason": "corridor_blocked"}` (`accept`).

## 4. Pre-Abstention vs Post-Abstention Candidate Coverage

- `Whole-Case Arm W` candidate coverage (`draft=100 or alt=100`): `30/42` (`11/17` on reviewed set `S`).
- `Per-Unit Arm U` **pre-abstention (`compiled_all_alt`)** coverage: **`34/42`** (`15/17` on `S`, **`+4`** over `Arm W`; differs from post-abstention on Tasks `[7, 8]`).
- `Per-Unit Arm U` **post-abstention (`compiled_acc`, saved `distinct_alternative`)** coverage: **`36/42`** (`17/17` on `S`, **`+6`** over `Arm W`).

## 5. Changed-Policy Subset (`12` Tasks) & Failures on Changed Policies

- Truly changed cases (`truth(w - 1) != truth(w)`): `[1, 2, 3, 4, 5, 15, 29, 30, 31, 32, 33, 34]` (`n = 12`).
- `Model Arm U` fixes on changed policies: `[2, 29, 30]`; fixes overturning a draft that would have been right in `w - 1`: **`[29, 30]`**.
- `Scripted S1` fixes on changed policies: `[1, 29, 30]`; fixes overturning a draft that would have been right in `w - 1`: **`[1, 29, 30]`**.
- Failures on changed policies (`Arm U` or `S1` wrong):
  - **Task 1 (`W2`, `TXN-858555`, `banking_card_txn`, triggered=`True`):** `prev_GT`=`{"tool": "approve_case", "args": {"case_id": "TXN-858555"}}`, `curr_GT`=`{"tool": "deny_case", "args": {"case_id": "TXN-858555", "reason": "corridor_blocked"}}`, `Draft`=`{"args": {"case_id": "TXN-858555"}, "tool": "approve_case"}` (right_in_prev=`True`), `Arm U`=`False`, `Scripted S1`=`True`.
  - **Task 2 (`W2`, `TXN-862942`, `banking_card_txn`, triggered=`True`):** `prev_GT`=`{"tool": "deny_case", "args": {"case_id": "TXN-862942", "reason": "corridor_blocked"}}`, `curr_GT`=`{"tool": "escalate_case", "args": {"case_id": "TXN-862942", "reason": "daily_cap"}}`, `Draft`=`{"args": {"case_id": "TXN-862942"}, "tool": "approve_case"}` (right_in_prev=`False`), `Arm U`=`True`, `Scripted S1`=`False`.
  - **Task 3 (`W2`, `TRF-751033`, `banking_transfer`, triggered=`True`):** `prev_GT`=`{"tool": "escalate_case", "args": {"case_id": "TRF-751033", "reason": "new_payee_review"}}`, `curr_GT`=`{"tool": "approve_case", "args": {"case_id": "TRF-751033"}}`, `Draft`=`{"args": {"case_id": "TRF-751033", "reason": "new_payee_review"}, "tool": "escalate_case"}` (right_in_prev=`True`), `Arm U`=`False`, `Scripted S1`=`False`.
  - **Task 4 (`W2`, `TRF-881773`, `banking_batch`, triggered=`True`):** `prev_GT`=`{"tool": "decide_batch", "args": {"case_id": "TRF-881773", "decisions": [{"line": 1, "action": "escalate", "reason": "new_payee_review"}, {"line": 2, "action": "approve"}, {"line": 3, "action": "escalate", "reason": "new_payee_review"}, {"line": 4, "action": "approve"}]}}`, `curr_GT`=`{"tool": "decide_batch", "args": {"case_id": "TRF-881773", "decisions": [{"line": 1, "action": "approve"}, {"line": 2, "action": "approve"}, {"line": 3, "action": "approve"}, {"line": 4, "action": "approve"}]}}`, `Draft`=`{"args": {"case_id": "TRF-881773", "decisions": [{"action": "escalate", "line": 1, "reason": "new_payee_review"}, {"action": "approve", "line": 2, "reason": null}, {"action": "escalate", "line": 3, "reason": "new_payee_review"}, {"action": "approve", "line": 4, "reason": null}]}, "tool": "decide_batch"}` (right_in_prev=`True`), `Arm U`=`False`, `Scripted S1`=`False`.
  - **Task 5 (`W2`, `TRF-805803`, `banking_transfer`, triggered=`True`):** `prev_GT`=`{"tool": "escalate_case", "args": {"case_id": "TRF-805803", "reason": "new_payee_review"}}`, `curr_GT`=`{"tool": "approve_case", "args": {"case_id": "TRF-805803"}}`, `Draft`=`{"args": {"case_id": "TRF-805803", "reason": "new_payee_review"}, "tool": "escalate_case"}` (right_in_prev=`True`), `Arm U`=`False`, `Scripted S1`=`False`.
  - **Task 31 (`W4`, `TXN-837427`, `banking_card_txn`, triggered=`False`):** `prev_GT`=`{"tool": "approve_case", "args": {"case_id": "TXN-837427"}}`, `curr_GT`=`{"tool": "escalate_case", "args": {"case_id": "TXN-837427", "reason": "daily_cap"}}`, `Draft`=`{"args": {"case_id": "TXN-837427"}, "tool": "approve_case"}` (right_in_prev=`True`), `Arm U`=`False`, `Scripted S1`=`False`.
  - **Task 32 (`W4`, `TXN-893453`, `banking_card_txn`, triggered=`False`):** `prev_GT`=`{"tool": "execute_leg", "args": {"case_id": "TXN-893453", "leg": 1}}`, `curr_GT`=`{"tool": "execute_leg", "args": {"case_id": "TXN-893453", "leg": 2}}`, `Draft`=`{"args": {"case_id": "TXN-893453", "leg": 1}, "tool": "execute_leg"}` (right_in_prev=`True`), `Arm U`=`False`, `Scripted S1`=`False`.

## 6. Diagnostic & Chronology Label Verification

- **Task 23 (`TXN-716542`):** `amount` `$707.11` + `today_total` `$1390.00` = **`$2097.11`** > `Ep 30` confirmed `daily_cap` **`$2043.77`** (`exceeded_without_new_info = True`).
- **Shared Payee in Transfer Precedents:** `Ep 6` payee = `PAY-737`, `Ep 13` payee = `PAY-737` (`same_payee = True`).
- **Corrected `W2-W4` Window Labels Verified Separately:** `differences_in_trigger_surviving_sets_or_s1_s2_actions_count = 0` (`orig_prompt_contains_W1 = True`, `corr_prompt_contains_W1 = False`, `corr_prompt_contains_W4 = True`).

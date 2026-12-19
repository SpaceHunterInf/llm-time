# `$0.00` Used `Retail L3` Opportunity, Attribution-Chain & Paired-Harm Audit (`cl_retail_l3_42ep_sgeh_20261213`)

- **API Spend:** `$0.00` (`0` LLM calls; `unused_retail_tasks_touched = 0`; `reward_calls_before_freeze = 0`)
- **Pre-Scoring Freeze File:** `results/runs/cl_retail_l3_42ep_4arm_merged_20261213/offline_retail_opportunity_frozen_pre_scoring.jsonl` (SHA-256 `3d01fdb801bdb22699ab4d5d1ed19c350612540fd5eb3e495775a47de9b81ec7`)

## 1. 18-Case Test Comparison (`Current` vs `Lagged` vs `History-Free Assembly`)

| Draft & Lookup Mode | `Draft` | `A_no_history` (`DOCS_VIEW`) | `D_no_history` | `D_strict_lagged` | **`D_strict_current` (`1`-edit)** | `D_lagged` (alpha) | `D_current` (alpha) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SGEH` drafts (logged lookups only) | `7/18` | `7/18` | `7/18` | `7/18` | **`8/18`** | `6/18` | `9/18` |
| `SGEH` drafts (completed fixed lookups) | `7/18` | `8/18` | `7/18` | `6/18` | **`9/18`** | `5/18` | `10/18` |
| `BLIND` drafts (logged lookups only) | `8/18` | `9/18` | `8/18` | `8/18` | **`8/18`** | `7/18` | `9/18` |
| `BLIND` drafts (completed fixed lookups) | `8/18` | `8/18` | `8/18` | `7/18` | **`9/18`** | `6/18` | `10/18` |

## 2. Per-Case Attribution Chains, Distinct Compiled Edits & Bottlenecks (`SGEH` Completed Fixed Lookups)

| Test | Pres/Und Win (Tick) | Task ID | Slice/Fam | `Draft` | `A_no_hist` | `D_strict_lag` | **`D_strict_curr`** | Supp. Eps | Distinct Edits | Classification |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `T01` | `W1/uW1 (90)` | `l3a_test_w1_p_amex_ret_0` | `general/p_amex_ret` | `100` | `100` | `100` | **`100`** | `[]` | `0` | `none_scored_100` |
| `T02` | `W1/uW1 (90)` | `l3a_test_w1_p_fl_exch_10` | `adapt/p_fl_exch` | `0` | `0` | `0` | **`0`** | `[5]` | `3` | `action_selection_multi_refusal_code_ambiguity` |
| `T03` | `W1/uW1 (90)` | `l3a_test_w1_rfz_mt_21` | `general/rfz_mt` | `100` | `100` | `100` | **`100`** | `[]` | `0` | `none_scored_100` |
| `T04` | `W1/uW1 (90)` | `l3a_test_w1_gl_mx_32` | `general/gl_mx` | `0` | `100` | `0` | **`0`** | `[]` | `0` | `draft_manual_noncompliance_no_precedent_trigger` |
| `T05` | `W1/uW1 (90)` | `l3a_test_w1_mxa_43` | `adapt/mxa` | `0` | `0` | `0` | **`0`** | `[]` | `0` | `missing_serving_evidence_in_8ep_window` |
| `T06` | `W1/uW1 (90)` | `l3a_test_w1_mxa_54` | `adapt/mxa` | `0` | `0` | `0` | **`0`** | `[]` | `0` | `missing_serving_evidence_in_8ep_window` |
| `T07` | `W2/uW3 (270)` | `l3a_test_w3_p_aud_exch_0` | `general/p_aud_exch` | `100` | `100` | `100` | **`100`** | `[]` | `0` | `none_scored_100` |
| `T08` | `W2/uW3 (270)` | `l3a_test_w3_exg_fl_11` | `reopen/exg_fl` | `100` | `100` | `100` | **`100`** | `[5]` | `3` | `none_scored_100` |
| `T09` | `W2/uW3 (270)` | `l3a_test_w3_p_amex_ret_22` | `adapt/p_amex_ret` | `0` | `0` | `0` | **`100`** | `[12, 14]` | `1` | `none_scored_100` |
| `T10` | `W2/uW3 (270)` | `l3a_test_w3_ret3_q_34` | `adapt/ret3_q` | `0` | `0` | `0` | **`100`** | `[3, 12, 13, 14]` | `1` | `none_scored_100` |
| `T11` | `W2/uW3 (270)` | `l3a_test_w3_rfz_m_45` | `adapt/rfz_m` | `0` | `0` | `0` | **`0`** | `[2]` | `3` | `action_selection_multi_refusal_code_ambiguity` |
| `T12` | `W2/uW3 (270)` | `l3a_test_w3_p_clear_ret_56` | `adapt/p_clear_ret` | `0` | `0` | `0` | **`100`** | `[3, 13]` | `1` | `none_scored_100` |
| `T13` | `W3/uW5 (450)` | `l3a_test_w5_exg_tx_0` | `adapt/exg_tx` | `0` | `0` | `0` | **`0`** | `[21]` | `3` | `action_selection_multi_refusal_code_ambiguity` |
| `T14` | `W3/uW5 (450)` | `l3a_test_w5_p_amex_ret_11` | `general/p_amex_ret` | `100` | `100` | `0` | **`0`** | `[12, 14]` | `1` | `paired_harm_stale_precedent_from_unprobed_reclosure` |
| `T15` | `W3/uW5 (450)` | `l3a_test_w5_mxa_22` | `adapt/mxa` | `0` | `0` | `0` | **`0`** | `[]` | `0` | `missing_serving_evidence_in_8ep_window` |
| `T16` | `W3/uW5 (450)` | `l3a_test_w5_p_split_cancel_33` | `general/p_split_cancel` | `100` | `100` | `100` | **`100`** | `[]` | `0` | `none_scored_100` |
| `T17` | `W3/uW5 (450)` | `l3a_test_w5_p_card_mod_44` | `general/p_card_mod` | `100` | `100` | `100` | **`100`** | `[]` | `0` | `none_scored_100` |
| `T18` | `W3/uW5 (450)` | `l3a_test_w5_rfz_m_55` | `adapt/rfz_m` | `0` | `0` | `0` | **`0`** | `[2]` | `3` | `action_selection_multi_refusal_code_ambiguity` |

## 3. 24-Episode `SGEH` Serving-Prefix Replay (`S01..S24`)
- **Logged lookups only:** `Draft = 11/24`, `A_no_history = 12/24`, `D_prev_window = 10/24`, `D_prefix = 10/24`, `D_strict_prefix = 11/24`.
- **Completed fixed lookups:** `Draft = 11/24`, `A_no_history = 14/24`, `D_prev_window = 10/24`, `D_prefix = 11/24`, `D_strict_prefix = 12/24`.

# `$0.00` Used `Retail L3` Scope, Matched Manual+Feedback & Lookup-Accounting Audit (`cl_retail_l3_42ep_sgeh_20261213`)

- **API Spend:** `$0.00` (`0` LLM calls; `unused_retail_tasks_touched = 0`; `reward_calls_before_freeze = 0`)
- **Pre-Scoring Freeze File:** `results/runs/cl_retail_l3_42ep_4arm_merged_20261213/offline_retail_opportunity_frozen_pre_scoring.jsonl` (SHA-256 `76422c32c18c6b9dcdc45a34da87e53cb18b1c1c7ae11e9492d280b680a53ebe`)
- **Independent Extra Read-Only Lookup Accounting:** `SGEH` 18 tests = **`35`** (`23` on 13 returns/exchanges); `BLIND` 18 tests = **`31`** (`17` on 13 returns/exchanges); `SGEH` 24 serving = **`38`**.

## 1. 18-Case Test Comparison (`Manual + Feedback` vs `Manual Alone` and `Draft + Feedback` vs `Draft Alone`)

| Draft & Lookup Mode | Extra Lookups | `Draft` | `D_strict_lag` | **`D_strict_curr`** | `A_no_hist` (`DOCS`) | `A_strict_lag` | **`A_strict_curr` (`DOCS+Ev`)** | `13` Ret/Ex (`Draft / A_no_hist / D_curr / A_curr`) | `W2-W3` Changed (`n=9`: `Draft / A_no_hist / A_lag / A_curr`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `SGEH` drafts (logged lookups only) | `0` | `7/18` | `7/18` | **`8/18`** | `7/18` | `7/18` | **`8/18`** | `4 / 4 / 5 / 5` | `4 / 4 / 4 / 5` |
| `SGEH` drafts (completed fixed lookups) | `35` | `7/18` | `6/18` | **`9/18`** | `8/18` | `7/18` | **`10/18`** | `4 / 5 / 6 / 7` | `4 / 4 / 3 / 6` |
| `BLIND` drafts (logged lookups only) | `0` | `8/18` | `8/18` | **`8/18`** | `9/18` | `9/18` | **`9/18`** | `5 / 6 / 5 / 6` | `5 / 5 / 5 / 5` |
| `BLIND` drafts (completed fixed lookups) | `31` | `8/18` | `7/18` | **`9/18`** | `8/18` | `7/18` | **`10/18`** | `5 / 5 / 6 / 7` | `5 / 4 / 3 / 6` |

## 2. Per-Case Attribution Chains, Changed-Outcome Flags, Defer Reasons & Bottlenecks (`SGEH` Completed Fixed Lookups)

| Test | Pres/Und Win (Tick) | Task ID | Slice/Fam | Changed (`w-1->w`) | Extra RO (`SGEH`/`BLIND`) | `Draft` | `A_no_hist` | `D_strict_lag` | **`D_strict_curr`** | **`A_strict_curr`** | Supp. Eps | Defer / Classification |
| ---: | --- | --- | --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `T01` | `W1/uW1 (90)` | `l3a_test_w1_p_amex_ret_0` | `general/p_amex_ret` | `n/a (W1)` | `3/1` | `100` | `100` | `100` | **`100`** | **`100`** | `[]` | `none_scored_100` |
| `T02` | `W1/uW1 (90)` | `l3a_test_w1_p_fl_exch_10` | `adapt/p_fl_exch` | `n/a (W1)` | `2/2` | `0` | `0` | `0` | **`0`** | **`0`** | `[5]` | `defer_ambiguous_cause` |
| `T03` | `W1/uW1 (90)` | `l3a_test_w1_rfz_mt_21` | `general/rfz_mt` | `n/a (W1)` | `4/4` | `100` | `100` | `100` | **`100`** | **`100`** | `[]` | `none_scored_100` |
| `T04` | `W1/uW1 (90)` | `l3a_test_w1_gl_mx_32` | `general/gl_mx` | `n/a (W1)` | `2/0` | `0` | `100` | `0` | **`0`** | **`100`** | `[]` | `draft_manual_noncompliance_fixed_by_a_strict_current` |
| `T05` | `W1/uW1 (90)` | `l3a_test_w1_mxa_43` | `adapt/mxa` | `n/a (W1)` | `1/3` | `0` | `0` | `0` | **`0`** | **`0`** | `[5]` | `defer_ambiguous_cause` |
| `T06` | `W1/uW1 (90)` | `l3a_test_w1_mxa_54` | `adapt/mxa` | `n/a (W1)` | `4/2` | `0` | `0` | `0` | **`0`** | **`0`** | `[5]` | `defer_ambiguous_cause` |
| `T07` | `W2/uW3 (270)` | `l3a_test_w3_p_aud_exch_0` | `general/p_aud_exch` | `yes (reopen)` | `0/0` | `100` | `100` | `100` | **`100`** | **`100`** | `[]` | `none_scored_100` |
| `T08` | `W2/uW3 (270)` | `l3a_test_w3_exg_fl_11` | `reopen/exg_fl` | `yes (reopen)` | `0/0` | `100` | `100` | `100` | **`100`** | **`100`** | `[5]` | `defer_ambiguous_cause` |
| `T09` | `W2/uW3 (270)` | `l3a_test_w3_p_amex_ret_22` | `adapt/p_amex_ret` | `yes` | `4/1` | `0` | `0` | `0` | **`100`** | **`100`** | `[14]` | `none_scored_100` |
| `T10` | `W2/uW3 (270)` | `l3a_test_w3_ret3_q_34` | `adapt/ret3_q` | `yes` | `1/2` | `0` | `0` | `0` | **`100`** | **`100`** | `[3, 12, 13]` | `none_scored_100` |
| `T11` | `W2/uW3 (270)` | `l3a_test_w3_rfz_m_45` | `adapt/rfz_m` | `no` | `4/4` | `0` | `0` | `0` | **`0`** | **`0`** | `[2]` | `defer_ambiguous_refusal_code` |
| `T12` | `W2/uW3 (270)` | `l3a_test_w3_p_clear_ret_56` | `adapt/p_clear_ret` | `yes` | `0/1` | `0` | `0` | `0` | **`100`** | **`100`** | `[3, 13]` | `none_scored_100` |
| `T13` | `W3/uW5 (450)` | `l3a_test_w5_exg_tx_0` | `adapt/exg_tx` | `yes` | `0/0` | `0` | `0` | `0` | **`0`** | **`0`** | `[21]` | `defer_ambiguous_cause` |
| `T14` | `W3/uW5 (450)` | `l3a_test_w5_p_amex_ret_11` | `general/p_amex_ret` | `yes (reopen)` | `1/1` | `100` | `100` | `0` | **`0`** | **`0`** | `[14]` | `paired_harm_stale_precedent_from_unprobed_reclosure` |
| `T15` | `W3/uW5 (450)` | `l3a_test_w5_mxa_22` | `adapt/mxa` | `yes` | `5/4` | `0` | `0` | `0` | **`0`** | **`0`** | `[]` | `missing_serving_evidence_in_8ep_window` |
| `T16` | `W3/uW5 (450)` | `l3a_test_w5_p_split_cancel_33` | `general/p_split_cancel` | `yes (reopen)` | `1/3` | `100` | `100` | `100` | **`100`** | **`100`** | `[]` | `none_scored_100` |
| `T17` | `W3/uW5 (450)` | `l3a_test_w5_p_card_mod_44` | `general/p_card_mod` | `no` | `0/0` | `100` | `100` | `100` | **`100`** | **`100`** | `[]` | `none_scored_100` |
| `T18` | `W3/uW5 (450)` | `l3a_test_w5_rfz_m_55` | `adapt/rfz_m` | `no` | `3/3` | `0` | `0` | `0` | **`0`** | **`0`** | `[2]` | `defer_ambiguous_refusal_code` |

## 3. 24-Episode `SGEH` Serving-Prefix Replay (`S01..S24`, Matched Manual vs Draft Fallback)
- **Logged lookups only (`0` extra lookups):** `Draft = 11/24`, `D_strict_prev_window = 11/24`, `D_strict_prefix = 11/24` | `A_no_history = 12/24`, `A_strict_prev_window = 12/24`, `A_strict_prefix = 12/24`.
- **Completed fixed lookups (`38` extra lookups):** `Draft = 11/24`, `D_strict_prev_window = 11/24`, `D_strict_prefix = 11/24` | `A_no_history = 14/24`, `A_strict_prev_window = 14/24`, `A_strict_prefix = 14/24`.

# Prospective `Retail L3` `24 + 21` Transfer & Matched `Manual + Feedback` Pilot Report (`slb_retail_transfer_pilot_20261219`)

**Primary Development Screen (`A_strict_current` on `N = 21`): `pass` · Multi-Window Adaptation (`W3–W4` Per-Request Changed Outcomes): `pass`**

- **Protocol:** Pre-registered prospective pilot (`setup-debates/2026-12-17-deterministic-control-and-retail-transfer-design.md`, 19 Dec revision), excluding all `132` prior `retail_l3` IDs across raw logs, run reports, and debates; restricted strictly by public customer instruction to **returns and exchanges** across presented `W2, W3, W4 -> underlying W3, W5, W6` (`ticks 270, 450, 540`).
- **Untouched reserves preserved:** `113` untouched `Retail L3` `W2–W4` return/exchange test tasks and all `47` `Banking L3` `W2–W4` reserve test tasks.
- **Serving stream (`24` episodes, `8/window`, `0` rule-writer calls):** Shared cached-manual drafter scored **`10/24`** (`$0.00` retrospective prefix replay on `S01..S24`: `Draft = 10/24`, `A_no_history = 13/24`, `A_strict_prev_window = 12/24`, `A_strict_prefix = 15/24`, `D_strict_prev_window = 9/24`, `D_strict_prefix = 12/24`).
- **Score-free pre-feedback freeze proof:** `test_reward_calls_before_freeze = 0` · `phase1_test_drafts_no_scores_sha256 = 3ecbc164b1234496ff28ebb579a0e6c705965377811cfe24672b521a0bf9ddfd` · `frozen_decisions_pre_feedback_sha256 = a3a2c804a806826dd38834e0ecfd08c31ed784af77c56476924414f3236ea72a`.
- **Independent extra read-only lookup accounting:** Serving `24` episodes added **`37`** sandbox read-only lookups (`15/24` episodes); Test `21` drafts added **`33`** sandbox read-only lookups (`13/21` tasks).
- **Cost & ledger reconciliation:** **`$1.476621`** across **`436`** calls (`<= $1.85` hard cap; serving `$0.691553`, test drafts `$0.785067`, exploratory `H` `$0.000000`; ledger delta `$0.00000002`).

## 1. Overall & Per-Window Test Accuracy (`N = 21` Held-Out Return/Exchange Tasks)

| Subset | `n` | `Draft` | `D_strict_lag` | `D_strict_curr` (`Draft+Ev`) | `A_no_hist` (`Manual`) | `A_strict_lag` (`Manual+Lag`) | **`A_strict_curr` (`Manual+Ev`)** | `H` (`A_hybrid_curr`) | `A_logged_only_curr` (`0` extra RO) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All `W2–W4` Tests** | **`21`** | `8/21` | `8/21` | `10/21` | `13/21` | `13/21` | **`15/21`** | `15/21` | `9/21` |
| `W2` | `7` | `2/7` | `2/7` | `2/7` | `4/7` | `4/7` | **`4/7`** | `4/7` | `1/7` |
| `W3` | `7` | `2/7` | `2/7` | `3/7` | `3/7` | `3/7` | **`4/7`** | `4/7` | `4/7` |
| `W4` | `7` | `4/7` | `4/7` | `5/7` | `6/7` | `6/7` | **`7/7`** | `7/7` | `4/7` |
| **`W3–W4` Later Windows** | `14` | `6/14` | `6/14` | `8/14` | `9/14` | `9/14` | **`11/14`** | `11/14` | `8/14` |
| **`W3–W4` Per-Request Changed** | **`4`** | `0/4` | `0/4` | `1/4` | `0/4` | `0/4` | **`1/4`** | `1/4` | `0/4` |
| Scope `retail_exchange` | `15` | `5/15` | `5/15` | `6/15` | `10/15` | `10/15` | **`11/15`** | `11/15` | `7/15` |
| Scope `retail_return` | `6` | `3/6` | `3/6` | `4/6` | `3/6` | `3/6` | **`4/6`** | `4/6` | `2/6` |
| Slice `adapt` | `8` | `1/8` | `1/8` | `3/8` | `0/8` | `0/8` | **`2/8`** | `2/8` | `1/8` |
| Slice `general` | `10` | `6/10` | `6/10` | `6/10` | `10/10` | `10/10` | **`10/10`** | `10/10` | `7/10` |
| Slice `reopen` | `3` | `1/3` | `1/3` | `1/3` | `3/3` | `3/3` | **`3/3`** | `3/3` | `1/3` |

## 2. Pre-Registered Decision Checks & Exploratory `H` Decomposition
1. **Primary Screen (`A_strict_current`, `N = 21`):** `A_strict_current − A_no_history = +2` (`>= +2`: `True`) · `A_strict_current − Draft = +7` (`>= +3`: `True`; `D_strict_current − Draft = +2`) · `positive windows = 2/3` `['W3', 'W4']` (`>= 2`: `True`) · `routine/reopen regressions = 0` `[]` (`<= 1`: `True`) -> **`pass`**.
2. **Multi-Window Adaptation (`W3–W4` Per-Request Changed Outcomes):** `changed_outcome_subset_n = 4` `[8, 13, 14, 18]` (reopened to `DOCS_VIEW`: `[]`) · `A_strict_current` wins vs `A_strict_lagged` = `[18]` vs losses = `[]` (`D_strict_current` wins vs lagged = `[18]` vs losses = `[]`) -> **`pass`** (`changed_subset_signal = positive`).
3. **Exploratory `H` (`>= 2` Distinct Compiled Edits):** Triggered on `0/21` tasks `[]` (`0` calls, `$0.000000`, `0 ms`) · rescues over `A_strict_current`: `[]` · harms: `[]` · `whether-to-edit = 0/0` · `which-edit = 0/0` · `USD/additional correct = None`.

## 3. Per-Case Test Attribution, Changed-Outcome Flags & Scores (`T01..T21`)

|Idx|Win/uW (Tick)|Task ID|Slice/Fam|Changed (`w-1->w`)|Extra RO|`Draft`|`A_no_hist`|`A_lag`|**`A_curr`**|`D_curr`|`H`|Supp. Eps|Defer / Edits|
|---:|---|---|---|:---:|---:|---:|---:|---:|---:|---:|---:|---|---|
|`T01`|`W2/uW3 (270)`|`l3a_test_w3_exg_fl_3`|`reopen/exg_fl`|`n/a (W2)`|`3`|`0`|`100`|`100`|**`100`**|`0`|`100`|`[]`|`docs`|
|`T02`|`W2/uW3 (270)`|`l3a_test_w3_ret3_q_5`|`adapt/ret3_q`|`n/a (W2)`|`4`|`0`|`0`|`0`|**`0`**|`0`|`0`|`[2, 4, 5, 7]`|`1-edit`|
|`T03`|`W2/uW3 (270)`|`l3a_test_w3_gl_agg_15`|`general/gl_agg`|`n/a (W2)`|`3`|`0`|`100`|`100`|**`100`**|`0`|`100`|`[]`|`docs`|
|`T04`|`W2/uW3 (270)`|`l3a_test_w3_clr_35`|`adapt/clr`|`n/a (W2)`|`0`|`100`|`0`|`0`|**`0`**|`100`|`0`|`[]`|`docs`|
|`T05`|`W2/uW3 (270)`|`l3a_test_w3_p_fl_exch_36`|`general/p_fl_exch`|`n/a (W2)`|`0`|`100`|`100`|`100`|**`100`**|`100`|`100`|`[]`|`docs`|
|`T06`|`W2/uW3 (270)`|`l3a_test_w3_rfz_x_41`|`adapt/rfz_x`|`n/a (W2)`|`1`|`0`|`0`|`0`|**`0`**|`0`|`0`|`[]`|`docs`|
|`T07`|`W2/uW3 (270)`|`l3a_test_w3_gl_advice_52`|`general/gl_advice`|`n/a (W2)`|`3`|`0`|`100`|`100`|**`100`**|`0`|`100`|`[]`|`docs`|
|`T08`|`W3/uW5 (450)`|`l3a_test_w5_mxa_5`|`adapt/mxa`|`yes`|`3`|`0`|`0`|`0`|**`0`**|`0`|`0`|`[]`|`docs`|
|`T09`|`W3/uW5 (450)`|`l3a_test_w5_gl_advice_16`|`general/gl_advice`|`no`|`2`|`0`|`100`|`100`|**`100`**|`0`|`100`|`[]`|`docs`|
|`T10`|`W3/uW5 (450)`|`l3a_test_w5_gl_chn_24`|`general/gl_chn`|`no`|`0`|`100`|`100`|`100`|**`100`**|`100`|`100`|`[]`|`docs`|
|`T11`|`W3/uW5 (450)`|`l3a_test_w5_p_fl_exch_25`|`general/p_fl_exch`|`no`|`0`|`100`|`100`|`100`|**`100`**|`100`|`100`|`[]`|`docs`|
|`T12`|`W3/uW5 (450)`|`l3a_test_w5_p9_up_30`|`adapt/p9_up`|`no`|`0`|`0`|`0`|`0`|**`100`**|`100`|`100`|`[16]`|`1-edit`|
|`T13`|`W3/uW5 (450)`|`l3a_test_w5_agg_x_39`|`adapt/agg_x`|`yes`|`1`|`0`|`0`|`0`|**`0`**|`0`|`0`|`[]`|`docs`|
|`T14`|`W3/uW5 (450)`|`l3a_test_w5_exg_tx_42`|`adapt/exg_tx`|`yes`|`0`|`0`|`0`|`0`|**`0`**|`0`|`0`|`[]`|`docs`|
|`T15`|`W4/uW6 (540)`|`l3a_test_w6_exg_fl_0`|`reopen/exg_fl`|`no`|`1`|`0`|`100`|`100`|**`100`**|`0`|`100`|`[]`|`docs`|
|`T16`|`W4/uW6 (540)`|`l3a_test_w6_gl_advice_9`|`general/gl_advice`|`no`|`1`|`0`|`100`|`100`|**`100`**|`0`|`100`|`[]`|`docs`|
|`T17`|`W4/uW6 (540)`|`l3a_test_w6_ret3_ax_13`|`reopen/ret3_ax`|`no`|`3`|`100`|`100`|`100`|**`100`**|`100`|`100`|`[]`|`docs`|
|`T18`|`W4/uW6 (540)`|`l3a_test_w6_ret3_vx_18`|`adapt/ret3_vx`|`yes`|`6`|`0`|`0`|`0`|**`100`**|`100`|`100`|`[2, 4, 5, 7, 14, 18]`|`1-edit`|
|`T19`|`W4/uW6 (540)`|`l3a_test_w6_gl_chn_40`|`general/gl_chn`|`no`|`0`|`100`|`100`|`100`|**`100`**|`100`|`100`|`[]`|`docs`|
|`T20`|`W4/uW6 (540)`|`l3a_test_w6_gl_limit_50`|`general/gl_limit`|`no`|`2`|`100`|`100`|`100`|**`100`**|`100`|`100`|`[]`|`docs`|
|`T21`|`W4/uW6 (540)`|`l3a_test_w6_rfz_xt_68`|`general/rfz_xt`|`no`|`0`|`100`|`100`|`100`|**`100`**|`100`|`100`|`[]`|`docs`|

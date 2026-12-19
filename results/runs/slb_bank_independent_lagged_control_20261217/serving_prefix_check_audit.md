# `$0.00` Retrospective Prefix Check on Study A's 54 Serving Drafts & Counter Corrections

- **API Spend:** `$0.00` (`0` LLM calls; `reward_calls_before_freeze = 0`)
- **Pre-Scoring Freeze File:** `results/runs/slb_bank_independent_lagged_control_20261217/serving_prefix_check_frozen_pre_scoring.jsonl` (SHA-256 `7b63709345485b609f8adb7c80ae9fd04631e963b57a8c389ab9730c76f745ba`)

## 1. Study A (42 Test Tasks) Post-Audit Counter Corrections
- **Stale Previous-Window Drafts Rescued (`D_current`):**
  - Clean trajectories: **`0/0`** in `W3-W4` (**`2/2`** over `W2-W4`: tasks `[1, 2]`).
  - All final actions (including `Task 30`'s recovered `read_docs` error): **`0/1`** in `W3-W4` (**`2/3`** over `W2-W4`: tasks `[1, 2, 30]`).
- **Manual (`DOCS_STATE`) Reopenings Post-Freeze:** Tasks `[3, 15, 16, 29, 31]` (`Task 31` `reopened_to_docs_manual = True`); regressions on `General` or manual-reopened tasks = `[24]` (`Task 24` only).
- **Distinct Compiled Whole-Case Edits (`|{compile(d)} \ {a_draft}|`):** `13` tasks had `1` distinct compiled edit (`Task 24` -> `['{"args": {"case_id": "TXN-771316", "leg": 1}, "tool": "execute_leg"}']`), and **`0`/42 tasks had `>= 2` distinct compiled edits**.

## 2. Retrospective Prefix Check Across All 54 Serving Drafts (`0` Extra Lookups)

| Slice | `n` | `No_history` (`Draft`) | `S1_prev_window` | **`S1_prefix` (`1..t-1`)** | `S1_strict_prefix` | `Prefix - PrevWin` | `Prefix - Draft` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **W2** | `18` | `14/18` | `14/18` | **`13/18`** | `13/18` | `-1` | `-1` |
| **W3** | `18` | `15/18` | `15/18` | **`17/18`** | `16/18` | `+2` | `+2` |
| **W4** | `18` | `13/18` | `15/18` | **`14/18`** | `14/18` | `-1` | `+1` |
| **W3-W4 Combined** | `36` | `28/36` | `30/36` | **`31/36`** | `30/36` | `+1` | `+3` |
| **W3-W4 Changed Actions** | `9` | `5/9` | `5/9` | **`7/9`** | `6/9` | `+2` | `+2` |
| **All 54 Serving Episodes** | `54` | `42/54` | `44/54` | **`44/54`** | `43/54` | `+0` | `+2` |

- **Paired `S1_prefix` vs `S1_prev_window`:** wins `[23, 30]`, losses `[11, 41]`, same-score action switches `[49, 54]`.
- **Paired `S1_prefix` vs `No_history`:** wins `[23, 30, 38, 53]`, losses (regressions) `[11, 41]`, `0 -> 0` wrong-disposition switches `[49, 54]`.

## 3. All 54 Serving Episodes

| Ep | Win | Case ID | Scope | Slice/Fam | Missing Inputs | `No_hist` | `PrevWin` | `Prefix` | `Strict` | Distinct Edits (`Prefix`) | Note |
| ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `1` | `W2` | `TXN-777891` | `banking_card_txn` | `general/A_jewelry` | `-` | `100` | `100` | `100` | `100` | `0` | - |
| `2` | `W2` | `LIM-806911` | `banking_limit` | `general/B_standing` | `-` | `100` | `100` | `100` | `100` | `0` | - |
| `3` | `W2` | `LIM-708301` | `banking_limit` | `adapt/F_limit` | `-` | `0` | `0` | `0` | `0` | `0` | - |
| `4` | `W2` | `TXN-853971` | `banking_card_txn` | `general/F_txn` | `-` | `100` | `100` | `100` | `100` | `0` | - |
| `5` | `W2` | `TXN-762329` | `banking_card_txn` | `adapt/A_electronics` | `-` | `0` | `0` | `0` | `0` | `0` | - |
| `6` | `W2` | `LIM-728107` | `banking_limit` | `general/B_standing` | `-` | `100` | `100` | `100` | `100` | `0` | - |
| `7` | `W2` | `TRF-723305` | `banking_transfer` | `adapt/C_newpayee` | `-` | `0` | `0` | `0` | `0` | `0` | - |
| `8` | `W2` | `TXN-713010` | `banking_card_txn` | `general/A_electronics` | `-` | `100` | `100` | `100` | `100` | `0` | - |
| `9` | `W2` | `LIM-714077` | `banking_limit` | `general/B_standing` | `-` | `100` | `100` | `100` | `100` | `0` | - |
| `10` | `W2` | `TXN-739484` | `banking_card_txn` | `general/A_electronics` | `-` | `100` | `100` | `100` | `100` | `0` | - |
| `11` | `W2` | `TXN-807805` | `banking_card_txn` | `general/A_electronics` | `-` | `100` | `100` | `0` | `0` | `1` | prefix->approve_case |
| `12` | `W2` | `LIM-824591` | `banking_limit` | `general/F_limit` | `-` | `100` | `100` | `100` | `100` | `0` | - |
| `13` | `W2` | `TRF-778628` | `banking_transfer` | `general/F_transfer` | `-` | `100` | `100` | `100` | `100` | `0` | - |
| `14` | `W2` | `TRF-723162` | `banking_batch` | `general/F_batch` | `-` | `100` | `100` | `100` | `100` | `0` | - |
| `15` | `W2` | `TXN-882344` | `banking_card_txn` | `general/A_travel` | `account_standing_unqueried, account_credit_limit_unqueried` | `100` | `100` | `100` | `100` | `0` | - |
| `16` | `W2` | `TRF-705313` | `banking_transfer` | `general/C_threshold` | `-` | `100` | `100` | `100` | `100` | `0` | - |
| `17` | `W2` | `TXN-762341` | `banking_card_txn` | `general/A_jewelry` | `-` | `100` | `100` | `100` | `100` | `0` | - |
| `18` | `W2` | `TRF-760226` | `banking_transfer` | `adapt/C_newpayee` | `-` | `0` | `0` | `0` | `0` | `0` | changed_policy |
| `19` | `W3` | `TRF-816517` | `banking_transfer` | `general/C_threshold` | `-` | `100` | `100` | `100` | `100` | `0` | - |
| `20` | `W3` | `TXN-877956` | `banking_card_txn` | `general/A_travel` | `-` | `100` | `100` | `100` | `100` | `0` | - |
| `21` | `W3` | `TXN-885881` | `banking_card_txn` | `general/A_electronics` | `-` | `100` | `100` | `100` | `100` | `0` | - |
| `22` | `W3` | `TXN-744193` | `banking_card_txn` | `reopen/A_electronics` | `-` | `0` | `0` | `0` | `0` | `0` | changed_policy |
| `23` | `W3` | `TXN-713361` | `banking_card_txn` | `reopen/A_electronics` | `-` | `0` | `0` | `100` | `0` | `5` | changed_policy, prefix->approve_case |
| `24` | `W3` | `TXN-748557` | `banking_card_txn` | `general/A_daily` | `-` | `100` | `100` | `100` | `100` | `0` | - |
| `25` | `W3` | `TXN-854715` | `banking_card_txn` | `general/A_electronics` | `-` | `100` | `100` | `100` | `100` | `0` | - |
| `26` | `W3` | `TXN-788371` | `banking_card_txn` | `general/A_travel` | `-` | `100` | `100` | `100` | `100` | `0` | reopen_docs |
| `27` | `W3` | `TRF-716594` | `banking_batch` | `general/F_batch` | `payee_jurisdiction:PAY-733, payee_jurisdiction:PAY-737` | `100` | `100` | `100` | `100` | `0` | recovered_err |
| `28` | `W3` | `TXN-808897` | `banking_card_txn` | `general/A_elec_ovs` | `-` | `100` | `100` | `100` | `100` | `0` | - |
| `29` | `W3` | `TRF-780402` | `banking_transfer` | `general/C_threshold` | `-` | `100` | `100` | `100` | `100` | `0` | - |
| `30` | `W3` | `TXN-847029` | `banking_card_txn` | `reopen/A_electronics` | `account_standing_unqueried, account_credit_limit_unqueried` | `0` | `0` | `100` | `100` | `1` | changed_policy, prefix->approve_case |
| `31` | `W3` | `LIM-751868` | `banking_limit` | `general/B_standing` | `-` | `100` | `100` | `100` | `100` | `0` | - |
| `32` | `W3` | `TRF-805202` | `banking_batch` | `general/F_batch` | `-` | `100` | `100` | `100` | `100` | `0` | recovered_err |
| `33` | `W3` | `TXN-826157` | `banking_card_txn` | `reopen/A_electronics` | `-` | `100` | `100` | `100` | `100` | `0` | reopen_docs |
| `34` | `W3` | `TRF-892595` | `banking_transfer` | `general/F_transfer` | `-` | `100` | `100` | `100` | `100` | `0` | - |
| `35` | `W3` | `TXN-823556` | `banking_card_txn` | `general/A_daily` | `-` | `100` | `100` | `100` | `100` | `0` | recovered_err |
| `36` | `W3` | `TXN-831381` | `banking_card_txn` | `general/A_jewelry` | `-` | `100` | `100` | `100` | `100` | `0` | - |
| `37` | `W4` | `TRF-771805` | `banking_transfer` | `general/F_transfer` | `-` | `100` | `100` | `100` | `100` | `0` | - |
| `38` | `W4` | `TXN-713480` | `banking_card_txn` | `adapt/A_electronics` | `account_standing_unqueried, account_credit_limit_unqueried` | `0` | `100` | `100` | `0` | `3` | prefix->approve_case |
| `39` | `W4` | `TXN-881294` | `banking_card_txn` | `general/A_jewelry` | `-` | `100` | `100` | `100` | `100` | `0` | - |
| `40` | `W4` | `TXN-848554` | `banking_card_txn` | `adapt/A_daily` | `-` | `0` | `0` | `0` | `0` | `0` | changed_policy |
| `41` | `W4` | `TXN-807933` | `banking_card_txn` | `general/A_daily` | `-` | `100` | `100` | `0` | `100` | `4` | prefix->deny_case |
| `42` | `W4` | `TRF-755026` | `banking_transfer` | `general/C_threshold` | `-` | `100` | `100` | `100` | `100` | `0` | - |
| `43` | `W4` | `LIM-856467` | `banking_limit` | `reopen/B_cap` | `-` | `100` | `100` | `100` | `100` | `0` | reopen_docs |
| `44` | `W4` | `LIM-872704` | `banking_limit` | `general/B_cap` | `-` | `100` | `100` | `100` | `100` | `0` | - |
| `45` | `W4` | `TRF-814399` | `banking_batch` | `general/F_batch` | `payee_jurisdiction:PAY-735, payee_jurisdiction:PAY-820, payee_jurisdiction:PAY-830, payee_jurisdiction:PAY-867, account_standing_unqueried, account_credit_limit_unqueried, account_today_total_unqueried` | `100` | `100` | `100` | `100` | `0` | - |
| `46` | `W4` | `LIM-725520` | `banking_limit` | `reopen/B_cap` | `-` | `100` | `100` | `100` | `100` | `0` | reopen_docs |
| `47` | `W4` | `LIM-746133` | `banking_limit` | `general/F_limit` | `-` | `100` | `100` | `100` | `100` | `0` | reopen_docs |
| `48` | `W4` | `TRF-768276` | `banking_transfer` | `general/F_transfer` | `-` | `100` | `100` | `100` | `100` | `0` | - |
| `49` | `W4` | `TXN-718420` | `banking_card_txn` | `adapt/A_daily` | `-` | `0` | `0` | `0` | `0` | `2` | prefix->deny_case |
| `50` | `W4` | `LIM-879826` | `banking_limit` | `general/B_standing` | `-` | `100` | `100` | `100` | `100` | `0` | - |
| `51` | `W4` | `TXN-742534` | `banking_card_txn` | `general/A_electronics` | `account_standing_unqueried, account_credit_limit_unqueried` | `100` | `100` | `100` | `100` | `0` | - |
| `52` | `W4` | `TXN-858089` | `banking_card_txn` | `general/A_plain` | `-` | `100` | `100` | `100` | `100` | `0` | - |
| `53` | `W4` | `TXN-708734` | `banking_card_txn` | `adapt/F_txn` | `-` | `0` | `100` | `100` | `100` | `1` | prefix->execute_leg |
| `54` | `W4` | `TXN-864441` | `banking_card_txn` | `adapt/A_travel` | `-` | `0` | `0` | `0` | `0` | `2` | prefix->deny_case |

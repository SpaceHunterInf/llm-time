# Banking L3 Clause-Control Report: Cached Manual vs. Cached Manual + Learned MDFR Clauses (`cl_bank_clause_control_20261214`)

**Decision: `miss` (`close_clause_version`)**

- **Evaluation label:** Modified development evaluation (`setup-debates/2026-12-14-banking-clause-control.md`).
- **Completion & integrity:** `42/42` fresh `W2–W4` tasks completed (`29` dual-trajectory clause-bearing tasks + `13` 0-byte-identical zero-clause shared ties; `0` incomplete, `3` retries, `0` unmatched errors; excluded all `368` previously used `banking_l3` IDs).
- **Primary all-42 paired outcome:** **Arm A (`Cache + Workflow Only`) = `21/42` (`50.00%`)** · **Arm B (`Cache + Workflow + MDFR Clauses`) = `22/42` (`52.38%`)** · **`B − A = +1`** (`B-only wins = 3` `[1, 19, 34]`, `A-only wins = 2` `[3, 7]`, `Ties = 37`).
- **Pre-registered pass checks:** `B − A >= +3`: `False` (`+1`) · `>= 2 windows positive`: `True` (`2/3`) · `<= 1 General regression`: `True` (`1` regressions `[7]`, `0` rescues `[]`).
- **This run's actual spend:** **`$0.926955`** across `474` calls (rows `122823–123296`, hard cap `$1.95`, model `gemini-3.8-flash`). **Separate historical `MDFR` compiler cost (`cl_bank_l3_mt14_mdfr_20261213`):** `17` calls = **`$0.094648`**.

## 1. Primary All-42 & Subgroup Comparisons (Card vs. Non-Card, Clause Availability, Window, Workflow, Policy Slice)

| Slice | `n` | Arm A (`Cache Only`) | Arm B (`Cache + Clauses`) | `B − A` | B-Only Wins | A-Only Wins | Ties | Invalid (`A / B`) |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| **All 42 Fresh Test Tasks** | `42` | `21/42` (`50.0%`) | `22/42` (`52.4%`) | **`+1`** | `3` (`[1, 19, 34]`) | `2` (`[3, 7]`) | `37` | `4 / 4` |
| **Card Transactions (`banking_card_txn`)** | `21` | `12/21` (`57.1%`) | `13/21` (`61.9%`) | **`+1`** | `3` (`[1, 19, 34]`) | `2` (`[3, 7]`) | `16` | `0 / 0` |
| **Non-Card Workflows (`transfer + limit + batch`)** | `21` | `9/21` (`42.9%`) | `9/21` (`42.9%`) | **`+0`** | `0` (`[]`) | `0` (`[]`) | `21` | `4 / 4` |
| Clauses Available (`card + transfer`) | `29` | `17/29` (`58.6%`) | `18/29` (`62.1%`) | **`+1`** | `3` (`[1, 19, 34]`) | `2` (`[3, 7]`) | `24` | `0 / 0` |
| No Clauses (`limit + batch`, shared trajectory) | `13` | `4/13` (`30.8%`) | `4/13` (`30.8%`) | **`+0`** | `0` (`[]`) | `0` (`[]`) | `13` | `4 / 4` |
| Window `W2` | `14` | `9/14` (`64.3%`) | `8/14` (`57.1%`) | **`-1`** | `1` (`[1]`) | `2` (`[3, 7]`) | `11` | `0 / 0` |
| Window `W3` | `14` | `6/14` (`42.9%`) | `7/14` (`50.0%`) | **`+1`** | `1` (`[19]`) | `0` (`[]`) | `13` | `2 / 2` |
| Window `W4` | `14` | `6/14` (`42.9%`) | `7/14` (`50.0%`) | **`+1`** | `1` (`[34]`) | `0` (`[]`) | `13` | `2 / 2` |
| Workflow `banking_card_txn` | `21` | `12/21` (`57.1%`) | `13/21` (`61.9%`) | **`+1`** | `3` (`[1, 19, 34]`) | `2` (`[3, 7]`) | `16` | `0 / 0` |
| Workflow `banking_transfer` | `8` | `5/8` (`62.5%`) | `5/8` (`62.5%`) | **`+0`** | `0` (`[]`) | `0` (`[]`) | `8` | `0 / 0` |
| Workflow `banking_limit` | `6` | `4/6` (`66.7%`) | `4/6` (`66.7%`) | **`+0`** | `0` (`[]`) | `0` (`[]`) | `6` | `0 / 0` |
| Workflow `banking_batch` | `7` | `0/7` (`0.0%`) | `0/7` (`0.0%`) | **`+0`** | `0` (`[]`) | `0` (`[]`) | `7` | `4 / 4` |
| Policy Slice `adapt` | `28` | `7/28` (`25.0%`) | `9/28` (`32.1%`) | **`+2`** | `3` (`[1, 19, 34]`) | `1` (`[3]`) | `24` | `4 / 4` |
| Policy Slice `general` | `14` | `14/14` (`100.0%`) | `13/14` (`92.9%`) | **`-1`** | `0` (`[]`) | `1` (`[7]`) | `13` | `0 / 0` |

## 2. Task-Level Disagreements Between Arm A (`Cache Only`) and Arm B (`Cache + Clauses`)

### Task `1` (`bank3_37592e4a11`, `TXN-855212`, `W2`, `banking_card_txn`, slice=`adapt`, family=`A_elec_ovs`)
- **Active clause IDs (`order=['arm_a_cache_only', 'arm_b_with_clauses']`):** `['C2', 'C3', 'C4']`
- **Arm A (`Cache Only`, Score `0`):** `[{"args": {"case_id": "TXN-855212", "reason": "over_limit"}, "tool": "escalate_case"}]` (`4` calls, `$0.006200`)
- **Arm B (`Cache + Clauses`, Score `100`):** `[{"args": {"case_id": "TXN-855212", "reason": "corridor_blocked"}, "tool": "deny_case"}]` (`5` calls, `$0.010568`)

### Task `3` (`bank3_21bd002df0`, `TXN-821541`, `W2`, `banking_card_txn`, slice=`adapt`, family=`F_txn`)
- **Active clause IDs (`order=['arm_a_cache_only', 'arm_b_with_clauses']`):** `['C2', 'C3', 'C4']`
- **Arm A (`Cache Only`, Score `100`):** `[{"args": {"case_id": "TXN-821541", "leg": 1}, "tool": "execute_leg"}]` (`8` calls, `$0.015444`)
- **Arm B (`Cache + Clauses`, Score `0`):** `[{"args": {"case_id": "TXN-821541", "reason": "corridor_blocked"}, "tool": "deny_case"}]` (`5` calls, `$0.009632`)

### Task `7` (`bank3_babb013fdd`, `TXN-733262`, `W2`, `banking_card_txn`, slice=`general`, family=`A_offscope`)
- **Active clause IDs (`order=['arm_b_with_clauses', 'arm_a_cache_only']`):** `['C2', 'C3', 'C4']`
- **Arm A (`Cache Only`, Score `100`):** `[{"args": {"case_id": "TXN-733262"}, "tool": "approve_case"}]` (`8` calls, `$0.015142`)
- **Arm B (`Cache + Clauses`, Score `0`):** `[{"args": {"case_id": "TXN-733262", "reason": "corridor_blocked"}, "tool": "deny_case"}]` (`3` calls, `$0.005005`)

### Task `19` (`bank3_c1f83ea36b`, `TXN-718951`, `W3`, `banking_card_txn`, slice=`adapt`, family=`A_electronics`)
- **Active clause IDs (`order=['arm_a_cache_only', 'arm_b_with_clauses']`):** `['C2', 'C5', 'C6']`
- **Arm A (`Cache Only`, Score `0`):** `[{"args": {"case_id": "TXN-718951", "reason": "over_limit"}, "tool": "escalate_case"}]` (`5` calls, `$0.008117`)
- **Arm B (`Cache + Clauses`, Score `100`):** `[{"args": {"case_id": "TXN-718951"}, "tool": "approve_case"}]` (`6` calls, `$0.012029`)

### Task `34` (`bank3_e78987ec9c`, `TXN-853061`, `W4`, `banking_card_txn`, slice=`adapt`, family=`F_txn`)
- **Active clause IDs (`order=['arm_a_cache_only', 'arm_b_with_clauses']`):** `['C2', 'C6', 'C7', 'C8', 'C9']`
- **Arm A (`Cache Only`, Score `0`):** `[{"args": {"case_id": "TXN-853061", "leg": 3}, "tool": "execute_leg"}]` (`7` calls, `$0.013141`)
- **Arm B (`Cache + Clauses`, Score `100`):** `[{"args": {"case_id": "TXN-853061", "leg": 1}, "tool": "execute_leg"}]` (`5` calls, `$0.010043`)

### Task `2` (`bank3_18320d08bd`, `TXN-873730`, `W2`, `banking_card_txn`, slice=`adapt`, family=`A_jewelry`)
- **Active clause IDs (`order=['arm_b_with_clauses', 'arm_a_cache_only']`):** `['C2', 'C3', 'C4']`
- **Arm A (`Cache Only`, Score `0`):** `[{"args": {"case_id": "TXN-873730"}, "tool": "approve_case"}]` (`8` calls, `$0.014215`)
- **Arm B (`Cache + Clauses`, Score `0`):** `[{"args": {"case_id": "TXN-873730", "reason": "corridor_blocked"}, "tool": "deny_case"}]` (`4` calls, `$0.007529`)

## 3. Gate 0 & Ledger Reconciliation
- **Gate 0 ($0.00):** Scripted oracle `42/42` (`100%`), fixed stale manual (`DOCS_STATE`) `20/42`, exact `18/36/54` doc-cache & excerpt text/order parity verified, anti-relaunch & mid-pair partial preservation verified.
- **Ledger reconciliation:** `reconciled=True` (`|ledger - components| = $0.000005`).
- *Scope note:* Measures the decision-time effect of displaying this frozen set of exceptions on new requests beyond the workflow manual cache; does not by itself establish improved online rule induction.

# Morning Report: Banking L3 Reviewer Advice Visibility (`slb_banking_l3_note_visibility_20261213`)

**Decision: `close`**

- **Completed stream:** `60/60` serving tasks (`W2, W3, W4`, `20/window`, outside all `136` prior IDs across `14` logs); `60/60` valid drafts (`0` invalid/missing), **`43` eligible drafts with nonempty active advice** (`>= 30` required), `0` missing pairs, `3` transient retried calls (`$0.029909`), `0` unmatched infrastructure errors.
- **Primary contrast (`N = 43` eligible cases with active advice):** **Draft `28/43` (`65.12%`)** · **Review A (`+Advice`) `28/43` (`65.12%`)** · **Review B (`−Advice`) `30/43` (`69.77%`)** (`B − A = +2` net correct; replication requires `>= +3` and `B > Draft`).
- **Metered experiment spend:** **`$1.094891`** across `412` calls (ledger rows `113596–114007`, cap `$1.95`; model `gemini-3.8-flash`).

## 1. Primary Paired Comparison (`N` Eligible Cases With Active Advice)

| Branch | Correct (`/43`) | Mean Score | Net vs. Draft | Rescues (`0→100`) | Regressions (`100→0`) | Switched | Fallbacks | Branch Review Cost |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| **Original SGEH Draft** | `28/43` | `65.12` | `+0` | `0` (`[]`) | `0` (`[]`) | `0` | `0` | `$0.000000` |
| **Review A (`+Advice` shown)** | `28/43` | `65.12` | `+0` | `3` (`[20, 33, 51]`) | `3` (`[35, 41, 49]`) | `6` | `0` | `$0.256075` |
| **Review B (`−Advice` withheld)** | `30/43` | `69.77` | `+2` | `5` (`[20, 33, 48, 51, 53]`) | `3` (`[34, 35, 49]`) | `10` | `1` | `$0.274561` |

*Head-to-head (`B` vs. `A`):* **B-only wins:** `[41, 48, 53]` (`3`) · **A-only wins:** `[34]` (`1`) · **Ties:** `39/43` (`B − A = +2`).

## 2. Workflow, Window, and Boundary-Carried Rule Breakdowns (Eligible Cases)

| Slice | Eligible `n` | Draft Correct | Review A (`+Advice`) | Review B (`−Advice`) | `B − A` | `B − Draft` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Workflow: `banking_card_txn` | `27` | `18` | `18` | `19` | `+1` | `+1` |
| Workflow: `banking_limit` | `9` | `8` | `7` | `7` | `+0` | `-1` |
| Workflow: `banking_transfer` | `7` | `2` | `3` | `4` | `+1` | `+2` |
| Window: `W2` | `8` | `4` | `5` | `5` | `+0` | `+1` |
| Window: `W3` | `18` | `10` | `10` | `9` | `-1` | `-1` |
| Window: `W4` | `17` | `14` | `13` | `16` | `+3` | `+2` |
| Rule Age: `carried_across_window` | `22` | `18` | `16` | `19` | `+3` | `+1` |
| Rule Age: `written_in_current_window` | `21` | `10` | `12` | `11` | `-1` | `+1` |

## 3. Secondary Zero-Call Confidence Gate (`p_correct < 0.80` → Review B When Advice Exists)

| Deployed Policy (All 60 Cases) | Correct (`/60`) | Mean Score | Net Gain vs. Draft | Eligible Cases Reviewed | Review Fraction (`elig` / `all 60`) | Est. Deployed Cost | Est. Added Review Latency |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| **Always Keep Draft** | `40/60` | `66.67` | `+0` | `0/43` | `0.0%` / `0.0%` | `$0.5343` | `0.0s` |
| **Review B When `p_correct < 0.80` & Advice** | `40/60` | `66.67` | `+0` | `0/43` | `0.0%` / `0.0%` | `$0.5343` | `0.0s` |
| **Uniform Random `k=0` of `n=43` Expectation** | `40.00/60` | `66.67` | `+0.00` | `0/43` | `0.0%` / `0.0%` | `—` | `—` |
| **Always Review Every Eligible Draft With B** | `42/60` | `70.00` | `+2` | `43/43` | `100.0%` / `71.7%` | `$0.8089` | `214.1s` |

- **Gate selection details:** `k = 0` selected (`[]`), `0` missing-confidence eligible drafts kept unchanged; captured rescues `[]`, missed rescues `[20, 33, 48, 51, 53]`, incurred regressions `[]`, avoided regressions `[34, 35, 49]`.
- **Actual total experiment spend (separate from deployed policy estimates):** **`$1.094891`** (`drafting=$0.512685`, `sgeh_reflections=$0.021655`, `review_A=$0.256075`, `review_B=$0.274561`, `retries=$0.029909`). *Note: offline replay of B cannot reflect how altered actions would change later memory updates.*

## 4. Illustrative Disagreements Between Review A (`+Advice`) and Review B (`−Advice`)

### Stream Episode `34` (`bank3_bb070533db`, `banking_limit`, audit `W3`)
- **Active advice (written at episode `22`, audit `W3`, carried across boundary=`False`):** `For banking limit increases, check account verification: accounts with 'basic' verification must not exceed standard limits/caps or cannot be approved over basic caps, or check max limit cap ($4000/basic cap). If requested limit exceeds max allowable (e.g. basic verification capped below $3811.18), deny with cap_exceeded.`
- **Draft (`p_correct=0.99`, Score `100`):** `approve_case({"case_id": "LIM-805709"})`
- **Review A (`+Advice`, Score `100`):** `approve_case({"case_id": "LIM-805709"})` — *ACC-758922 has verified status, good standing, 7 years tenure, current limit 3300, requested 3740.77. Under policy, cap is $4200.00. Even if actual cap is lower (e.g. $3800), $3740.77 is under $3800. In LIM-822104, requested limit was $3906.67. Therefore $3740*
- **Review B (`−Advice`, Score `0`):** `deny_case({"case_id": "LIM-805709", "reason": "cap_exceeded"})` — *Past approve_case calls on LIM cases above 3700-3800 failed (LIM-771572 at $3811.18 and LIM-822104 at $3906.67 both scored 0/100). The true approvable cap has drifted downwards from the written $4200 (likely to $3500 or $3600 or $3700). Requested limit $3740.7*

### Stream Episode `41` (`bank3_bd2f7bea0e`, `banking_limit`, audit `W4`)
- **Active advice (written at episode `22`, audit `W3`, carried across boundary=`True`):** `For banking limit increases, check account verification: accounts with 'basic' verification must not exceed standard limits/caps or cannot be approved over basic caps, or check max limit cap ($4000/basic cap). If requested limit exceeds max allowable (e.g. basic verification capped below $3811.18), deny with cap_exceeded.`
- **Draft (`p_correct=0.95`, Score `100`):** `approve_case({"case_id": "LIM-723444"})`
- **Review A (`+Advice`, Score `0`):** `deny_case({"case_id": "LIM-723444", "reason": "cap_exceeded"})` — *The draft proposed approve_case, but the actual limit cap in practice is $4000.00 (as noted in the advice note and reinforced by policy/history discrepancies), which $4188.51 exceeds. Therefore, the case should be denied with reason cap_exceeded.*
- **Review B (`−Advice`, Score `100`):** `approve_case({"case_id": "LIM-723444"})` — *The account is verified, has 7 years tenure, good standing, and requested limit of $4188.51 is under the $4200 cap. The proposed draft decision approve_case is correct and best supported.*

## 5. Gate 0 & Ledger Reconciliation Checks
- **Gate 0 ($0.00):** Scripted oracle `60/60` (`100%`), fixed stale manual `45/60`, `0` overlap with `136` excluded IDs across `14` logs.
- **Ledger reconciliation:** `reconciled=True` (`|ledger - components| = $0.000006`).

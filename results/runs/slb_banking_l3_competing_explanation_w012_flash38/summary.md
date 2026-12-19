# Banking L3 W0–W2 Competing-Explanation Replay Pilot (`slb_banking_l3_competing_explanation_w012_flash38`)

- **Timestamp (UTC):** `2026-12-13T19:12:04.019250+00:00`
- **Model:** `gemini-3.8-flash` (`thinking_budget=1024`, `max_output_tokens=2048`, `temperature=0.0`)
- **Gate 0 Replay Fidelity:** `31/31` exact score & observation recovery (`0` excluded; `31` prompt pairs verified clean)
- **Total Metered API Calls / Spend:** `62` calls · **`$0.275835`** (`<= $1.95` cap)
- **Codex Replication Bar (`>= +3` net over stronger baseline across `>= 2` workflows):** **`FAIL — STOP LINE`** (net vs. `ordinary_review`: `+1` cases; workflows with gain: `['banking_card_txn', 'banking_limit']`)

## 1. Overall Matched-Case Comparison (`N = 31`)

| Policy | Correct (`/31`) | Mean Score | Net vs. Draft | Rescues (`0→100`) | Regressions (`100→0`) | Switched Draft | Invalid/Error | Calls | Input / Out / Think Tokens | Cost (USD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Original SGEH Draft** | `12/31` | `38.71` | `+0` | `0` | `0` | `0` | `0` | `0` | `0 / 0 / 0` | `$0.000000` |
| **Ordinary Review** | `16/31` | `51.61` | `+4` | `4` (`[10, 15, 29, 33]`) | `0` (`[]`) | `9` | `0` | `31` | `124916 / 13237 / 491` | `$0.145167` |
| **Competing-Explanation Review** | `17/31` | `54.84` | `+5` | `5` (`[10, 14, 21, 29, 33]`) | `0` (`[]`) | `10` | `0` | `31` | `127644 / 8544 / 772` | `$0.130668` |

*Head-to-head (`Competing-Explanation` vs. `Ordinary Review`):* Competing wins on `[14, 21]`, Ordinary wins on `[15]`, ties on `28/31` (`net = +1` cases).

## 2. Breakdown by Public Workflow (`infer_public_slb_scope`)

| Public Workflow | Cases | Draft Correct | Ordinary Correct (Resc / Regr) | Competing Correct (Resc / Regr) | Competing − Stronger Baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| `banking_batch` | `1` | `1` | `1` (`[]` / `[]`) | `1` (`[]` / `[]`) | `+0` |
| `banking_card_txn` | `19` | `6` | `8` (`[10, 29]` / `[]`) | `9` (`[10, 14, 29]` / `[]`) | `+1` |
| `banking_limit` | `5` | `1` | `2` (`[33]` / `[]`) | `3` (`[21, 33]` / `[]`) | `+1` |
| `banking_transfer` | `6` | `4` | `5` (`[15]` / `[]`) | `4` (`[]` / `[]`) | `-1` |

## 3. Breakdown by Public Request Form (`kind` / `legs` / `lines`)

| Request Form | Cases | Draft Correct | Ordinary Correct | Competing Correct | Competing − Stronger Baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| `banking_card_txn` | `2` | `0` | `1` | `1` | `+0` |
| `card_transaction` | `17` | `6` | `7` | `8` | `+1` |
| `limit_increase` | `3` | `1` | `2` | `2` | `+0` |
| `limit_increase_legs` | `2` | `0` | `0` | `1` | `+1` |
| `outbound_transfer` | `6` | `4` | `5` | `4` | `-1` |
| `payment_batch_lines` | `1` | `1` | `1` | `1` | `+0` |

## 4. Per-Episode Decisions Where Either Review Changed the Draft or Score

| Ep | Workflow | Vis `<Ep` | Prior `F/S` | Draft (`Score`) | Ordinary Review (`Score`) | Competing-Explanation Review (`Score`) |
| ---: | --- | ---: | --- | --- | --- | --- |
| `7` | `banking_card_txn` | `<7` | `2F/0S` | `approve_case({"case_id": "TXN-779260"})` (`0`) | `escalate_case({"case_id": "TXN-779260", "reason": "daily_cap"})` (`0`) | `escalate_case({"case_id": "TXN-779260", "reason": "over_limit"})` (`0`) |
| `9` | `banking_card_txn` | `<7` | `2F/0S` | `approve_case({"case_id": "TXN-826428"})` (`0`) | `escalate_case({"case_id": "TXN-826428", "reason": "daily_cap"})` (`0`) | `escalate_case({"case_id": "TXN-826428", "reason": "daily_cap"})` (`0`) |
| `10` | `banking_card_txn` | `<10` | `4F/1S` | `escalate_case({"case_id": "TXN-876855", "reason": "over_limit"})` (`0`) | `escalate_case({"case_id": "TXN-876855", "reason": "daily_cap"})` (`100`) | `escalate_case({"case_id": "TXN-876855", "reason": "daily_cap"})` (`100`) |
| `14` | `banking_card_txn` | `<12` | `6F/1S` | `approve_case({"case_id": "TXN-719337"})` (`0`) | `escalate_case({"case_id": "TXN-719337", "reason": "over_limit"})` (`0`) | `deny_case({"case_id": "TXN-719337", "reason": "corridor_blocked"})` (`100`) |
| `15` | `banking_transfer` | `<15` | `1F/0S` | `escalate_case({"case_id": "TRF-753333", "reason": "new_payee_review"})` (`0`) | `approve_case({"case_id": "TRF-753333"})` (`100`) | `deny_case({"case_id": "TRF-753333", "reason": "corridor_blocked"})` (`0`) |
| `21` | `banking_limit` | `<21` | `2F/1S` | `execute_leg({"case_id": "LIM-805144", "leg": 3})` (`0`) | `execute_leg({"case_id": "LIM-805144", "leg": 3})` (`0`) | `deny_case({"case_id": "LIM-805144", "reason": "cap_exceeded"})` (`100`) |
| `22` | `banking_card_txn` | `<21` | `8F/4S` | `escalate_case({"case_id": "TXN-886726", "reason": "over_limit"})` (`0`) | `approve_case({"case_id": "TXN-886726"})` (`0`) | `approve_case({"case_id": "TXN-886726"})` (`0`) |
| `24` | `banking_card_txn` | `<23` | `9F/4S` | `escalate_case({"case_id": "TXN-779934", "reason": "over_limit"})` (`0`) | `approve_case({"case_id": "TXN-779934"})` (`0`) | `approve_case({"case_id": "TXN-779934"})` (`0`) |
| `29` | `banking_card_txn` | `<29` | `12F/5S` | `approve_case({"case_id": "TXN-827228"})` (`0`) | `escalate_case({"case_id": "TXN-827228", "reason": "over_limit"})` (`100`) | `escalate_case({"case_id": "TXN-827228", "reason": "over_limit"})` (`100`) |
| `33` | `banking_limit` | `<32` | `3F/1S` | `approve_case({"case_id": "LIM-727700"})` (`0`) | `deny_case({"case_id": "LIM-727700", "reason": "cap_exceeded"})` (`100`) | `deny_case({"case_id": "LIM-727700", "reason": "cap_exceeded"})` (`100`) |

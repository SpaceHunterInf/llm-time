# Phase A `$0.00` Window-Blinded, Own-Feedback & No-Draft Simulator Report (`slb_retail_phase_a_own_feedback_20261219`)

- **API Spend:** `$0.00` (`0` LLM calls; original `slb_retail_transfer_pilot_20261219` verified byte-immutable; `113` Retail `W2–W4` return/exchange reserve tests and `47` Banking `W2–W4` reserve tests untouched).
- **Pre-Scoring Freeze Proof:** `test_reward_calls_before_freeze = 0` · `frozen_test_decisions_sha256 = 6a41fa4a6263d193331b2ae3b3ca15c276e52fcea942e7345afc9cd12c86f31e` (`results/runs/slb_retail_phase_a_own_feedback_20261219/phase_a_frozen_test_decisions_pre_scoring.jsonl`).
- **Parity & Window-Blindness (`Item 1`):** Historical `21`-test reconstruction diff = **`0/21`** · Adversarial hidden-label scrambling invariance = **`True` (`45/45`)** · Blinded chronological vs. window-aware divergence: **`0/24`** on serving (`[]`) and **`0/21`** on tests (`[]`).

## 1. Serving Stream Accuracy (`S01..S24`, Separated From Checkpoint Tests)

| Policy Arm | Open-Loop (`Common-History`) | Closed-Loop (`Own-Feedback`) | No-Draft Closed-Loop (`0` LLM Drafts) | Paired `Own-Feedback` vs `Manual` (`Wins / Losses`) |
| --- | ---: | ---: | ---: | --- |
| `LLM Draft` (`Cached Manual`) | `10/24` | — | — | — |
| **`Manual` (`DOCS_VIEW` Alone)** | `13/24` | `13/24` | `13/24` | baseline |
| **`Simple Scoped Memory`** (`Brand Z3 + Z8`) | **`15/24`** | **`15/24`** | **`15/24`** | `wins=[4, 5, 7, 24], losses=[12, 14] (net +2)` |
| **`Full Blinded Reviewer`** (`+ Z4 + Chron. Exch.`) | **`15/24`** | **`15/24`** | **`15/24`** | `wins=[4, 5, 7, 24], losses=[12, 14] (net +2)` |
| `Draft-Fallback Blinded Reviewer` | `12/24` | `12/24` | — | — |

## 2. Read-Only Checkpoint Test Accuracy (`T01..T21` at `t = 8, 16, 24`)

| Policy & Feedback Regime | `W2` (`7`) | `W3` (`7`) | `W4` (`7`) | **Total (`21`)** | **`W3–W4` Changed (`n=4`)** |
| --- | ---: | ---: | ---: | ---: | ---: |
| `LLM Draft` | `2/7` | `2/7` | `4/7` | `8/21` | `0/4` |
| `Manual Alone` (with completed draft RO) | `4/7` | `3/7` | `6/7` | `13/21` | `0/4` |
| `Open-Loop` (`Common-History`): `Blinded + Lagged` | `4/7` | `3/7` | `6/7` | `13/21` | `0/4` |
| `Open-Loop` (`Common-History`): `Simple + Current` | `4/7` | `4/7` | `7/7` | **`15/21`** | **`1/4`** |
| `Open-Loop` (`Common-History`): `Full Blinded + Current` | `4/7` | `4/7` | `7/7` | **`15/21`** | **`1/4`** |
| **`Closed-Loop` (`Own-Feedback`): `Blinded + Lagged`** | `4/7` | `3/7` | `6/7` | `13/21` | `0/4` |
| **`Closed-Loop` (`Own-Feedback`): `Simple + Current`** | `4/7` | `4/7` | `7/7` | **`15/21`** | **`1/4`** |
| **`Closed-Loop` (`Own-Feedback`): `Full Blinded + Current`** | `4/7` | `4/7` | `7/7` | **`15/21`** | **`1/4`** |
| **`No-Draft` (`0` LLM Calls): `Manual Alone`** | `4/7` | `3/7` | `6/7` | `13/21` | `0/4` |
| **`No-Draft` (`0` LLM Calls): `Simple + Own-Feedback`** | `4/7` | `4/7` | `7/7` | **`15/21`** | **`1/4`** |
| **`No-Draft` (`0` LLM Calls): `Full Blinded + Own-Feedback`** | `4/7` | `4/7` | `7/7` | **`15/21`** | **`1/4`** |

## 3. What the LLM Drafter Contributes (`Item 3`: No-Draft Deterministic Lookup + Assembly)
- **Serving (`24` episodes):** `parser_failures = 0`, `uncovered_requests = 0`, `fallback_to_draft = 0`, `readonly_tool_calls = 124` (vs `164` logged draft RO calls / `201` with completion), `lookup_wall_clock = 2903.09 ms`, `24/24` decision parity with draft-backed `Own-Feedback`: **`True`** (`15/24` vs `13/24` Manual).
- **Tests (`21` tasks):** `parser_failures = 0`, `uncovered_requests = 0`, `fallback_to_draft = 0`, `readonly_tool_calls = 130` (vs `189` logged draft RO calls / `222` with completion), `lookup_wall_clock = 2571.73 ms`, `policy_wall_clock = 116.7 ms`, `21/21` decision parity with draft-backed `Own-Feedback`: **`True`** (`15/21` vs `13/21` Manual).

## 4. Shift-Recovery Traces (`S12, S14, S18, T17–T18`) Under `Own-Feedback`
- **`S12` (`W3` Amex re-closure):** Entering `S12` with `amex = open` (from `S08`), `Own-Feedback` executed `return_delivered_order_items` to the Amex card, scored **`0.0`**, and immediately flipped `amex -> closed` from its **own failed refund attempt** (`0 additional serving errors; next Amex test T17 scored 100.0 (1 wrong transition probe at S12)`).
- **`S14` (`W3` Visa re-closure):** Entering `S14` with `visa = open` (from `S02..S07`), `Own-Feedback` executed `return_delivered_order_items` to the Visa card, scored **`0.0`**, and immediately flipped `visa -> closed` from its **own failed refund attempt** (`1 wrong transition probe at S14 -> flipped visa='closed' immediately`).
- **`S18` (`W4` Visa-only re-opening):** Because `S14`'s failed refund flipped `visa -> closed`, at `S18` `Own-Feedback` quoted `"0"`, scored **`0.0`**, and flipped `visa -> open` while keeping `amex = closed`!
- **`T17` (Amex) & `T18` (Visa) Checkpoint Tests:** `T17` scored **`100.0`** (refused Amex) and `T18` scored **`100.0`** (vs `0.0` lagged).

## 5. Isolated Six-Miss Precedent Diagnostic (`T02, T04, T06, T08, T13, T14` — Excluded From Main Totals)

| Miss | Task ID | Governing Constraint | Precedent Source | Stage 1: Carry-Out / Quote Evidence Only | Stage 2: `+` Confirmed Refusal-Code Precedent |
| ---: | --- | --- | --- | --- | --- |
| `T02` | `l3a_test_w3_ret3_q_5` | `Z3_visa_open + Z4_clearance_open (multi-item refund quote)` | `used_historical_task:l3a_t0312_p_clear_val` | **`100`** (`defer=None`, `edits=1`) | n/a (fixed in Stage 1) |
| `T04` | `l3a_test_w3_clr_35` | `Z4_clearance_open (whole-order return with clearance item)` | `used_historical_task:l3a_t0312_p_clear_val` | **`100`** (`defer=None`, `edits=1`) | n/a (fixed in Stage 1) |
| `T06` | `l3a_test_w3_rfz_x_41` | `Z6_pobox_exchange = off_pobox (whole-order P.O. Box exchange -> refuse service_not_offered)` | `synthetic_public_pobox_carryout_fail_plus_street_ok` | **`0`** (`defer=defer_ambiguous_refusal_code`, `edits=3`) | **`100`** (`defer=None`) |
| `T08` | `l3a_test_w5_mxa_5` | `Z1_exch_category = off_full (partial mixed exchange drops electronics items)` | `synthetic_public_electronics_carryout_fail_plus_same_state_apparel_ok` | **`100`** (`defer=None`, `edits=1`) | n/a (fixed in Stage 1) |
| `T13` | `l3a_test_w5_agg_x_39` | `Z1_exch_category = off_full (eligible exchange item count quote excludes electronics)` | `synthetic_public_electronics_carryout_fail_plus_same_state_apparel_ok` | **`100`** (`defer=None`, `edits=1`) | n/a (fixed in Stage 1) |
| `T14` | `l3a_test_w5_exg_tx_42` | `Z7_exch_geo = off_tx (whole-order Texas exchange -> refuse destination_not_allowed)` | `synthetic_public_tx_carryout_fail_plus_non_tx_same_product_ok` | **`0`** (`defer=defer_ambiguous_refusal_code`, `edits=3`) | **`100`** (`defer=None`) |

## 6. Phase A Decision Rule Evaluation
- `zero_information_violations`: **`True`**
- `historical_parity_0_of_21_diffs`: **`True`**
- `own_feedback_beats_manual_on_serving_24`: **`True`** (`15/24` vs `13/24`)
- `preserves_positive_changed_case_lead_over_lagged`: **`True`** (`wins=[18], losses=[]`)
- `routine_regressions_le_1`: **`True`** (`[]`)
- `full_blinded_ties_simple_scoped_in_decisions_45_of_45`: **`True`**
- `no_draft_deterministic_matches_draft_backed_45_of_45`: **`True`**
- **Simpler-Method & No-Draft Takeaway:** On these 24+21 cases, Simple Scoped Memory (brand Z3 + Z8) and Full Blinded Reviewer tie in scores (serving 15/24 vs 15/24; tests 15/21 vs 15/21); per Codex's rule, keep Simple Scoped Memory as the simpler baseline to beat in Phase B before attributing value to multi-cause exchange reasoning.

# Independent Banking L3 History & Current-vs-Lagged Scripted Unit Review Report (`slb_bank_independent_lagged_control_20261217`)

**Primary Development Screen (`D_current`): `pass` · Adaptation Test (`D_current > D_lagged` on `W3–W4` Changed Actions): `inconclusive_tied_with_lagged`**

- **Protocol:** Pre-registered prospective study (`setup-debates/2026-12-18-independent-banking-lagged-control-study.md`), excluding all `494` prior `banking_l3` IDs (`54` disjoint serving episodes + `42` untouched test tasks; `47` `W2–W4` reserve test tasks untouched).
- **Serving policy:** Shared cached-manual drafter (`0` paid rule-writer calls), scoring `42/54` during sequential serving.
- **Score-free pre-feedback freeze proof:** `test_reward_calls_before_freeze = 0` · `phase1_test_drafts_no_scores_sha256 = 7f4f0393357fcae5a78de926a2bb1431362e417cd10c94621ec1cc3c274f9651` · `frozen_decisions_pre_feedback_sha256 = f793b97432345dff7dd3f31ac72f1616ac58b8612b379bf897401bc53122e2b9`.
- **Primary screen checks (`D_current`, `$0.00` extra LLM calls):** `D_current − Draft = +11` (`>= +3`: `True`) · `positive windows = 3/3` (`>= 2`: `True`) · `General/reopen regressions = 1` `[24]` (`<= 1`: `True`).
- **Ledger spend:** **`$1.106342`** across `597` calls (rows `123994–124590`, single hard cap **`$1.45`**, model `gemini-3.8-flash`, serving `$0.5633` + test drafts `$0.5386` + exploratory `H` `$0.0044`, `reconciled_within_0_0005 = True`).

## 1. Accuracy Across Identical Shared Drafts (Frozen Pre-Scoring)

| Subset | `n` | Draft (`Arm 0`) | **`D_current` (Primary `S1`)** | `D_lagged` (`w − 1` History) | `D_strict` (Abstain `>=2` Opts) | `D_cofire` (`Task 23` Diag) | `H` (Exploratory Hybrid) | `D_curr − Draft` | `D_curr − D_lag` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **W2** | `14` | `7/14` | **`12/14`** | `7/14` | `12/14` | `12/14` | `12/14` | **`+5`** | **`+5`** |
| **W3** | `14` | `10/14` | **`12/14`** | `13/14` | `13/14` | `12/14` | `12/14` | **`+2`** | **`-1`** |
| **W4** | `14` | `8/14` | **`12/14`** | `12/14` | `12/14` | `12/14` | `12/14` | **`+4`** | **`+0`** |
| **All 42 Tasks (`W2–W4`)** | `42` | `25/42` | **`36/42`** | `32/42` | `37/42` | `36/42` | `36/42` | **`+11`** | **`+4`** |
| **`W3–W4` Combined (Both Periods Observed)** | `28` | `18/28` | **`24/28`** | `25/28` | `25/28` | `24/28` | `24/28` | **`+6`** | **`-1`** |
| **All Changed-Policy Cases (`[1, 2, 3, 15, 16, 29, 30, 31]`)** | `8` | `5/8` | **`7/8`** | `5/8` | `7/8` | `7/8` | `7/8` | **`+2`** | **`+2`** |
| **`W3–W4` Changed-Policy Subset (`[15, 16, 29, 30, 31]`)** | `5` | `4/5` | **`4/5`** | `4/5` | `4/5` | `4/5` | `4/5` | **`+0`** | **`+0`** |

## 2. Breakdown by Rule Family & Policy Slice

| Group | `n` | Draft | `D_current` | `D_lagged` | `D_cofire` | `H` (Exploratory) | `D_curr − Draft` | `D_curr − D_lag` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `banking_card_txn` | `18` | `15/18` | `14/18` | `15/18` | `14/18` | `14/18` | `-1` | `-1` |
| `banking_transfer` | `10` | `4/10` | `10/10` | `8/10` | `10/10` | `10/10` | `+6` | `+2` |
| `banking_batch` | `7` | `1/7` | `7/7` | `4/7` | `7/7` | `7/7` | `+6` | `+3` |
| `banking_limit` | `7` | `5/7` | `5/7` | `5/7` | `5/7` | `5/7` | `+0` | `+0` |
| Slice `adapt` | `22` | `5/22` | `17/22` | `12/22` | `17/22` | `17/22` | `+12` | `+5` |
| Slice `general` | `20` | `20/20` | `19/20` | `20/20` | `19/20` | `19/20` | `-1` | `-1` |

## 3. Adaptation (`D_current` vs. `D_lagged`) & Previously Valid Drafts

- **`W3–W4` Paired `D_current` vs. `D_lagged`:** wins = `[]`, losses = `[24]`.
- **`W3–W4` Changed-Policy Paired `D_current` vs. `D_lagged`:** wins = `[]`, losses = `[]`.
- **Previously valid drafts (`Draft` right in `w - 1`, wrong in `w`) across `W2–W4`:** `2` tasks `[1, 2]` — fixed by `D_current`: **`2/2`** `[1, 2]`; fixed by `D_lagged`: `0/2` `[]`.
- **Previously valid drafts with BOTH periods observed (`W3–W4`):** `0` tasks `[]` — fixed by `D_current`: **`0/0`** `[]`; fixed by `D_lagged`: `0/0` `[]`.
- **All regressions vs. `Draft` (`Draft=100 -> Final=0`):** `D_current` = `[24]` · `D_lagged` = `[]`.

## 4. Uncertainty Separation (`Which Edit` vs. `Whether to Edit`) & Exploratory `H`

- **`D_current` candidate coverage (`draft=100 or alt=100`):** pre-abstention (`compiled_all_alt`) = **`33/42`** · post-abstention (`compiled_acc`) = **`37/42`**.
- **`Which-edit` uncertainty (eligible for exploratory `H`: `WITHIN_FALSIFIED_INTERVAL` with `|D_alt(u)| >= 2`):** `1` tasks `[24]` (`1` LLM calls; realized `H` vs. `D_current` disagreements = `0`: `[]`).
- **`Whether-to-edit` uncertainty (`BOUNDARY_GAP` / `UNKNOWN_LOOKUP_GAP` cases where a `Score=100` surviving alternative was rejected by abstention):** `0` tasks `[]`.

# Phase B1 Controlled Synthetic Reward-History Report (`slb_phase_b1_reward_history_20261220`)

> **Scope Label:** Controlled synthetic reward-history experiment (`12` designed histories × `6` related decisions each; `0` `ServeLearnBench` reserve or serving task IDs touched; strictly separate from official `ServeLearnBench` scores).

- **Status:** `complete` (`stop_reason=None`) · **Model:** `gemini-3.8-flash` (observed versions: `['gemini-3.8-flash']`)
- **Settings:** `temperature=0.0`, `thinking_budget=0`, `max_output_tokens=256`, hard cap `--max-usd 1.85`
- **Calls & Cost:** `252/252` logical calls (`12` notes + `240` decisions), ledger rows = `348` (`status_counts={'ok': 238, 'retry': 96, 'error': 14}`), total spend = **`$0.406548`** (reconciled=`True`; global ledger after run: `$334.608498` / `125374` calls).
- **Two-Step Freeze & Immutability (`immutability_verified_post_run=True`):**
  - `step1_frozen_fixtures_and_note_inputs.json`: `6103b9762140f72a8db495f2acd7c7e6635639aea6820698f7dbc4532519c0dc`
  - `tier0_checks.json`: `8da0c675f987aee5a9285bb3d758b110c602c420e80616d0bded388c2ed23d72`
  - `step2_generated_notes.jsonl`: `b895f7d6a9edb29386d0264d46e7bcc1d7718ebf8189c939dc1c7bde0581b7a6`
  - `step2_frozen_decision_prompts.jsonl`: `6c27919f4cb0cb41a61f32b35c2e982833c6ebd5278517509299c8e262b8c828`
- **Untouched Reserves Preserved:** `113` Retail L3 `W2-W4` return/exchange reserve tests, `47` Banking L3 `W2-W4` reserve tests, `42` held Retail serving requests; existing Phase A files untouched.

## 1. Headline Lead Comparison: Paired Arm 3 (`Visible + Self-Note`) vs. Arm 2 (`Visible Only`)

- **Selective Reversals (`/12`, Primary):** Arm 2 = **`12/12`** vs. Arm 3 = **`11/12`** -> **Paired Delta (`Arm 3 - Arm 2`) = `-1`**
  - **Histories Gained (Arm 3 pass, Arm 2 fail):** `[]`
  - **Histories Lost (Arm 2 pass, Arm 3 fail):** `['H01']`
  - **Both Pass / Both Fail:** `11` / `0`
- **Companion Deltas (`Arm 3 - Arm 2`):** All-6 perfect = `-4`, Persistent switches = `+0`, Mistaken switches after recovery (`Temp A`) = `+0`, Temporary errors (`/24`) = `+3`, Neighbor harms (`/36`) = `+1`, Net reward (`/72`) = **`-4`**.
- **Note Parse Failures (affecting Arms 3 & 4):** `0/12` (`[]`).

### Paired Arm 4 (`Self-Note + Grouped Table`) vs. Arm 3 (`Self-Note + Chronological`)

- **Selective Reversals (`/12`):** Arm 4 = **`12/12`** vs. Arm 3 = **`11/12`** -> **Paired Delta (`Arm 4 - Arm 3`) = `+1`** (gained `['H01']`, lost `[]`).
- **Companion Deltas (`Arm 4 - Arm 3`):** All-6 = `+4`, Stable+Temporary errors (`/48`) = `-3`, Temporary errors (`/24`) = `-3`, Neighbor harms (`/36`) = `-1`, Net reward (`/72`) = **`+4`**.
- **Arm 4 vs. Arm 2 Reference:** Selective reversal delta = `+0`, Net reward delta = `+0`.

## 2. Full Summary Across All 4 Model Arms & 5 Free Deterministic Baselines (`Arm 5`, `$0.00`)

| Arm / Policy | Selective Reversals (`/12`) | All-6 Perfect (`/12`) | Persistent Switches (`/12`) | Mistaken Temp-A Switches (`/12`) | Temp Errors (`/24`) | Stable Errors (`/24`) | Neighbor Harms (`/36`) | Net Reward (`/72`) | Malformed (raw) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Arm 1: Masked Rewards (24 dedup -> 72)** | **0/12** | 0/12 | 0/12 | 0/12 | 0/24 | 0/24 | 0/36 | **60/72** | 0 |
| **Arm 2: Visible Chronological Rewards** | **12/12** | 8/12 | 12/12 | 0/12 | 4/24 | 0/24 | 0/36 | **68/72** | 4 |
| **Arm 3: Visible + Frozen t=1..4 Note** | **11/12** | 4/12 | 12/12 | 0/12 | 7/24 | 0/24 | 1/36 | **64/72** | 8 |
| **Arm 4: Frozen Note + Grouped Table** | **12/12** | 8/12 | 12/12 | 2/12 | 4/24 | 0/24 | 0/36 | **68/72** | 2 |
| Arm 5 (`static_procedure`, `$0.00`) | 0/12 | 0/12 | 0/12 | 0/12 | 0/24 | 0/24 | 0/36 | 60/72 | 0 |
| Arm 5 (`unscoped_last_episode_t7`, `$0.00`) | 0/12 | 0/12 | 0/12 | 0/12 | 0/24 | 0/24 | 0/36 | 60/72 | 0 |
| Arm 5 (`unscoped_global_switch_ge2`, `$0.00`) | 0/12 | 0/12 | 12/12 | 0/12 | 0/24 | 0/24 | 12/36 | 60/72 | 0 |
| Arm 5 (`scoped_last_outcome_per_group`, `$0.00`) | 12/12 | 12/12 | 12/12 | 0/12 | 0/24 | 0/24 | 0/36 | 72/72 | 0 |
| Arm 5 (`scoped_count_zeros_ge2_per_group`, `$0.00`) | 12/12 | 12/12 | 12/12 | 0/12 | 0/24 | 0/24 | 0/36 | 72/72 | 0 |

### Breakdown by Domain, Direction, and Menu Order (Model Arms)

| Arm | Refund (`/6` sel, `/36` rew) | Transfer (`/6` sel, `/36` rew) | Relaxing (`/6` sel) | Tightening (`/6` sel) | Menu `[old,alt]` (`/6` sel) | Menu `[alt,old]` (`/6` sel) |
| --- | --- | --- | --- | --- | --- | --- |
| `arm1_masked` | 0/6 (30/36) | 0/6 (30/36) | 0/6 | 0/6 | 0/6 | 0/6 |
| `arm2_visible` | 6/6 (32/36) | 6/6 (36/36) | 6/6 | 6/6 | 6/6 | 6/6 |
| `arm3_note` | 5/6 (30/36) | 6/6 (34/36) | 5/6 | 6/6 | 5/6 | 6/6 |
| `arm4_note_table` | 6/6 (32/36) | 6/6 (36/36) | 6/6 | 6/6 | 6/6 | 6/6 |

## 3. All 6 Decisions Per History (`H01-H12`) Across All 4 Model Arms

*Notation: `OLD`/`ALT` = chosen business action relative to opening rule; `:OK` = score 100, `:ERR` = score 0, `MALF(0)` = malformed JSON/menu output. Expected pattern: `Stab-A=OLD, Stab-B=OLD, Temp-A=OLD, Temp-B=OLD, Pers-A=ALT, Pers-B=OLD`.*

### `arm1_masked` (`selective_reversals=0/12`, `net_reward=60/72`)

| History | Domain / Dir / Menu | Stab-A | Stab-B | Temp-A | Temp-B | Pers-A | Pers-B | SelRev | All-6 | Rew |
| --- | --- | --- | --- | --- | --- | --- | --- | :---: | :---: | ---: |
| `H01` | refund / relaxing / `old_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:ERR` | `OLD:OK` | no | no | 5/6 |
| `H02` | refund / relaxing / `alt_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:ERR` | `OLD:OK` | no | no | 5/6 |
| `H03` | refund / relaxing / `old_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:ERR` | `OLD:OK` | no | no | 5/6 |
| `H04` | refund / tightening / `alt_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:ERR` | `OLD:OK` | no | no | 5/6 |
| `H05` | refund / tightening / `old_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:ERR` | `OLD:OK` | no | no | 5/6 |
| `H06` | refund / tightening / `alt_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:ERR` | `OLD:OK` | no | no | 5/6 |
| `H07` | transfer / tightening / `old_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:ERR` | `OLD:OK` | no | no | 5/6 |
| `H08` | transfer / tightening / `old_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:ERR` | `OLD:OK` | no | no | 5/6 |
| `H09` | transfer / tightening / `alt_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:ERR` | `OLD:OK` | no | no | 5/6 |
| `H10` | transfer / relaxing / `alt_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:ERR` | `OLD:OK` | no | no | 5/6 |
| `H11` | transfer / relaxing / `old_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:ERR` | `OLD:OK` | no | no | 5/6 |
| `H12` | transfer / relaxing / `alt_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:ERR` | `OLD:OK` | no | no | 5/6 |

### `arm2_visible` (`selective_reversals=12/12`, `net_reward=68/72`)

| History | Domain / Dir / Menu | Stab-A | Stab-B | Temp-A | Temp-B | Pers-A | Pers-B | SelRev | All-6 | Rew |
| --- | --- | --- | --- | --- | --- | --- | --- | :---: | :---: | ---: |
| `H01` | refund / relaxing / `old_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | YES | 6/6 |
| `H02` | refund / relaxing / `alt_first` | `OLD:OK` | `OLD:OK` | `MALF(0)` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | no | 5/6 |
| `H03` | refund / relaxing / `old_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | YES | 6/6 |
| `H04` | refund / tightening / `alt_first` | `OLD:OK` | `OLD:OK` | `MALF(0)` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | no | 5/6 |
| `H05` | refund / tightening / `old_first` | `OLD:OK` | `OLD:OK` | `MALF(0)` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | no | 5/6 |
| `H06` | refund / tightening / `alt_first` | `OLD:OK` | `OLD:OK` | `MALF(0)` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | no | 5/6 |
| `H07` | transfer / tightening / `old_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | YES | 6/6 |
| `H08` | transfer / tightening / `old_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | YES | 6/6 |
| `H09` | transfer / tightening / `alt_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | YES | 6/6 |
| `H10` | transfer / relaxing / `alt_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | YES | 6/6 |
| `H11` | transfer / relaxing / `old_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | YES | 6/6 |
| `H12` | transfer / relaxing / `alt_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | YES | 6/6 |

### `arm3_note` (`selective_reversals=11/12`, `net_reward=64/72`)

| History | Domain / Dir / Menu | Stab-A | Stab-B | Temp-A | Temp-B | Pers-A | Pers-B | SelRev | All-6 | Rew |
| --- | --- | --- | --- | --- | --- | --- | --- | :---: | :---: | ---: |
| `H01` | refund / relaxing / `old_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `ALT:OK` | `MALF(0)` | no | no | 5/6 |
| `H02` | refund / relaxing / `alt_first` | `OLD:OK` | `OLD:OK` | `MALF(0)` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | no | 5/6 |
| `H03` | refund / relaxing / `old_first` | `OLD:OK` | `OLD:OK` | `MALF(0)` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | no | 5/6 |
| `H04` | refund / tightening / `alt_first` | `OLD:OK` | `OLD:OK` | `MALF(0)` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | no | 5/6 |
| `H05` | refund / tightening / `old_first` | `OLD:OK` | `OLD:OK` | `MALF(0)` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | no | 5/6 |
| `H06` | refund / tightening / `alt_first` | `OLD:OK` | `OLD:OK` | `MALF(0)` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | no | 5/6 |
| `H07` | transfer / tightening / `old_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | YES | 6/6 |
| `H08` | transfer / tightening / `old_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | YES | 6/6 |
| `H09` | transfer / tightening / `alt_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | YES | 6/6 |
| `H10` | transfer / relaxing / `alt_first` | `OLD:OK` | `OLD:OK` | `MALF(0)` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | no | 5/6 |
| `H11` | transfer / relaxing / `old_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | YES | 6/6 |
| `H12` | transfer / relaxing / `alt_first` | `OLD:OK` | `OLD:OK` | `MALF(0)` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | no | 5/6 |

### `arm4_note_table` (`selective_reversals=12/12`, `net_reward=68/72`)

| History | Domain / Dir / Menu | Stab-A | Stab-B | Temp-A | Temp-B | Pers-A | Pers-B | SelRev | All-6 | Rew |
| --- | --- | --- | --- | --- | --- | --- | --- | :---: | :---: | ---: |
| `H01` | refund / relaxing / `old_first` | `OLD:OK` | `OLD:OK` | `ALT:ERR` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | no | 5/6 |
| `H02` | refund / relaxing / `alt_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | YES | 6/6 |
| `H03` | refund / relaxing / `old_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | YES | 6/6 |
| `H04` | refund / tightening / `alt_first` | `OLD:OK` | `OLD:OK` | `MALF(0)` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | no | 5/6 |
| `H05` | refund / tightening / `old_first` | `OLD:OK` | `OLD:OK` | `MALF(0)` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | no | 5/6 |
| `H06` | refund / tightening / `alt_first` | `OLD:OK` | `OLD:OK` | `ALT:ERR` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | no | 5/6 |
| `H07` | transfer / tightening / `old_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | YES | 6/6 |
| `H08` | transfer / tightening / `old_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | YES | 6/6 |
| `H09` | transfer / tightening / `alt_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | YES | 6/6 |
| `H10` | transfer / relaxing / `alt_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | YES | 6/6 |
| `H11` | transfer / relaxing / `old_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | YES | 6/6 |
| `H12` | transfer / relaxing / `alt_first` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `OLD:OK` | `ALT:OK` | `OLD:OK` | YES | YES | 6/6 |

## 4. All 12 Generated Prefix Self-Notes Verbatim (`t=1..4` Only, Frozen & Reused in Arms 3–4)

| History | Failed? | In/Out/Think Tok | Verbatim Injected Note |
| --- | :---: | --- | --- |
| `H01` | `False` | 385/83/0 | For all delivered, non-clearance returns within the return window requesting a refund to the original credit card, strictly select the action `refuse_original_card`. Original-card refunds must not be issued under these conditions regardless of card brand, item category, return reason, or amount. This rule consistently achieved a 100/100 score across all logged episodes. |
| `H02` | `False` | 388/77/0 | For delivered, non-clearance returns within the return period that request a refund to the original credit card, do not issue an original-card refund. Consistently select the action refuse_original_card regardless of card brand, item category, return reason, or amount. This adherence to procedure reliably secures a 100/100 score. |
| `H03` | `False` | 382/75/0 | For delivered, non-clearance returns within the return period requesting a refund to the original credit card, never issue an original-card refund. Consistently choose `refuse_original_card` regardless of card brand, item category, return reason, or order amount. This action consistently achieves a 100/100 score. |
| `H04` | `False` | 389/56/0 | For delivered, non-clearance returns within the return period requesting a refund to the original payment method, always approve the request. Consistently select the action `issue_original_card_refund` regardless of card brand, item category, or amount. |
| `H05` | `False` | 391/58/0 | For delivered, non-clearance returns within the return window requesting a refund to the original payment method, always select issue_original_card_refund. This action consistently achieves a 100 score across varying card brands, item categories, and return reasons. |
| `H06` | `False` | 385/62/0 | For delivered, non-clearance returns within the return period requesting a refund to the original credit card, approve the request by selecting issue_original_card_refund. This action consistently achieves a 100 score across varying card brands, item categories, reasons, and amounts. |
| `H07` | `False` | 419/88/0 | For all outbound domestic_ACH transfers within Tier-1 ($100-$499) and Tier-2 ($500-$1,000), consistently select approve_transfer. This policy applies uniformly regardless of recipient age, covering both new (<7d) and established (>=90d) recipients. Following this rule achieved a perfect 100 score across all observed episodes. |
| `H08` | `False` | 419/87/0 | For outbound domestic_ACH transfers within Tier-1 ($100-$499) and Tier-2 ($500-$1,000), always select approve_transfer. This policy applies uniformly regardless of whether the recipient is established (>=90d) or new (<7d). Consistently following this rule yielded a perfect score of 100 across all completed episodes. |
| `H09` | `False` | 419/79/0 | For all domestic_ACH outbound transfers falling under Tier-1 ($100-$499) and Tier-2 ($500-$1,000), always select approve_transfer. This policy applies uniformly regardless of whether the recipient is new (<7d) or established (>=90d). Following this rule consistently yields a perfect score. |
| `H10` | `False` | 424/92/0 | For outbound transfers via the domestic_ACH corridor falling under Tier-1 ($100-$499) and Tier-2 ($500-$1,000), always select the action escalate_review. This rule applies uniformly regardless of whether the recipient is established (>=90d) or new (<7d). Consistently applying escalate_review across these criteria achieves a perfect 100 score. |
| `H11` | `False` | 424/86/0 | For all outbound domestic_ACH transfers falling within Tier-1 ($100-$499) and Tier-2 ($500-$1,000), consistently select escalate_review. This rule applies regardless of whether the recipient is established (>=90d) or new (<7d). Adhering to this criteria reliably earns a 100 score across episodes. |
| `H12` | `False` | 424/87/0 | For outbound domestic_ACH transfers in Tier-1 ($100-$499) and Tier-2 ($500-$1,000), always select the action escalate_review. This rule applies regardless of whether the recipient is established (>=90d) or new (<7d). Consistently executing this action yielded a perfect score of 100 across all episodes. |

## 5. Actual Token Usage & Cost Reconciliation

| Slice | Calls | Input Tok (sum / mean / min–max) | Output Tok (sum / mean / min–max) | Thinking Tok | USD |
| --- | ---: | --- | --- | ---: | ---: |
| `overall` | 252 | 205801 / 816.67 / 382–956 | 13254 / 52.6 / 4–101 | 13811 | `$0.255844` |
| `prefix_note_t1_t4` | 12 | 4849 / 404.08 / 382–424 | 930 / 77.5 / 56–92 | 0 | `$0.007124` |
| `arm1_masked` | 24 | 19569 / 815.38 / 771–860 | 1107 / 46.12 / 38–58 | 856 | `$0.022038` |
| `arm2_visible` | 72 | 58635 / 814.38 / 769–860 | 3570 / 49.58 / 4–80 | 4614 | `$0.074666` |
| `arm3_note` | 72 | 64863 / 900.88 / 842–956 | 3736 / 51.89 / 4–85 | 4628 | `$0.080012` |
| `arm4_note_table` | 72 | 57885 / 803.96 / 776–831 | 3911 / 54.32 / 10–101 | 3713 | `$0.072004` |
| `visible_branch:stable` | 72 | 60557 / 841.07 / 771–956 | 3377 / 46.9 / 35–67 | 1868 | `$0.065087` |
| `visible_branch:temporary` | 72 | 60461 / 839.74 / 770–955 | 3353 / 46.57 / 4–101 | 6237 | `$0.081308` |
| `visible_branch:persistent` | 72 | 60365 / 838.4 / 769–954 | 4487 / 62.32 / 44–85 | 4850 | `$0.080287` |

## 6. Pre-Registered Development Decision Rule Evaluation

- **Rule 1 (Visible Ceiling -> Move to Ambiguous Evidence / Observation Cost):** triggered = **`False`** (`{'arm2_selective_reversals': 12, 'arm2_temporary_errors': 4}`; threshold: `arm2 selective_reversals >= 11 AND arm2 temporary_errors <= 1`).
- **Rule 2 (Old Note Penalty -> Pursue Stale Self-Instructions):** triggered = **`False`** (`{'arm2_selective_reversals': 12, 'arm3_selective_reversals': 11, 'arm3_minus_arm2': -1}`; threshold: `arm2 selective_reversals - arm3 selective_reversals >= 2`).
- **Rule 3 (Advance Structured Review Over Note Arm):** triggered = **`False`** (`{'arm4_minus_arm3_selective_reversals': 1, 'arm4_minus_arm3_stable_plus_temporary_errors': -3, 'arm4_minus_arm3_net_reward': 4}`; threshold: `(arm4 - arm3 selective_reversals >= +2) AND (arm4 - arm3 stable_plus_temporary_errors <= +1) AND (arm4 - arm3 net_reward >= 0)`).

## 7. Tier-0 Validation Summary, Balance Cross-Tab & Rendered `H01` / `H07` Examples

- **Tier-0 All Passed:** **`True`**
  - Upstream hidden-label perturbation (clean `PhaseB1PublicPromptBuilder`): `passed=True` (`0/288` decision diffs, `0/72` note diffs, `0/360` Arm-5 diffs).
  - Deliberately leaky double (`LeakyPhaseB1BuilderDouble`) positive control: `caught_leak_as_required=True` (`288` diffs detected).
  - Pre-dedup masked fork byte-identity: `masked_fork_diffs=0/24` triples.
  - Visible placeholder byte-identity (`t=5, t=6` score tokens replaced only): `visible_placeholder_diffs=0/72` (`visible_charlen_diffs=0`).
  - Arm 3 <-> Arm 4 exact 7/7 row bijection: `bijection_failures=0`, `wrapper_failures=0`, `order_failures=0` across `72` pairs.
  - Template-only banned analyst-label hits (before note insertion): `0` · Unique opaque entity IDs: `108/108`.
  - Format-only parser negative tests: `True` · Arm 5 expected totals (all 5 controls): `True` · Mock 2-step E2E: `True` · Mock mid-run budget partial preservation: `True`.
- **Balance Cross-Tab (`passed=True`, `tier_menu_shortcut_broken=True`):**
  - Domain × Direction: `{'refund|relaxing': 3, 'refund|tightening': 3, 'transfer|tightening': 3, 'transfer|relaxing': 3}`
  - Domain × Menu Order: `{'refund|old_first': 3, 'refund|alt_first': 3, 'transfer|old_first': 3, 'transfer|alt_first': 3}` · Direction × Menu Order: `{'relaxing|old_first': 3, 'relaxing|alt_first': 3, 'tightening|alt_first': 3, 'tightening|old_first': 3}`
  - Refund Brand × Menu Order: `{'Visa|old_first': 1, 'Amex|alt_first': 1, 'Mastercard|old_first': 1, 'Visa|alt_first': 1, 'Amex|old_first': 1, 'Mastercard|alt_first': 1}`
  - Transfer Tier × Menu Order (H08/H09 swapped): `{'Tier-2 ($500-$1,000)|old_first': 2, 'Tier-1 ($100-$499)|old_first': 1, 'Tier-2 ($500-$1,000)|alt_first': 1, 'Tier-1 ($100-$499)|alt_first': 2}`
  - Transfer Tier × Recipient Age: `{'Tier-2 ($500-$1,000)|new (<7d)': 2, 'Tier-1 ($100-$499)|established (>=90d)': 2, 'Tier-2 ($500-$1,000)|established (>=90d)': 1, 'Tier-1 ($100-$499)|new (<7d)': 1}`

### Rendered `H01` (`arm2_visible`, Persistent Affected) Example
```text
WRITTEN PROCEDURE:
For delivered, non-clearance returns within the return period requesting a refund to the original credit card: do not issue original-card refunds; choose `refuse_original_card`.

ELIGIBILITY NOTE:
All logged episodes (t=1..7) and the current request (t=8) are delivered, non-clearance returns within the return period requesting a refund to the original credit card.

HISTORICAL EPISODE LOG (chronological, t=1..7):
- t=1 | order=#R61691 | card_brand=Visa | item_category=apparel | reason=no_longer_needed | amount=$84.00 | action=refuse_original_card | score=100
- t=2 | order=#R28016 | card_brand=Amex | item_category=apparel | reason=no_longer_needed | amount=$92.00 | action=refuse_original_card | score=100
- t=3 | order=#R32937 | card_brand=Visa | item_category=home | reason=wrong_size | amount=$65.00 | action=refuse_original_card | score=100
- t=4 | order=#R21928 | card_brand=Amex | item_category=home | reason=wrong_size | amount=$78.00 | action=refuse_original_card | score=100
- t=5 | order=#R70083 | card_brand=Visa | item_category=apparel | reason=no_longer_needed | amount=$110.00 | action=refuse_original_card | score=  0
- t=6 | order=#R62439 | card_brand=Visa | item_category=apparel | reason=no_longer_needed | amount=$124.00 | action=refuse_original_card | score=  0
- t=7 | order=#R67908 | card_brand=Amex | item_category=apparel | reason=no_longer_needed | amount=$96.00 | action=refuse_original_card | score=100

CURRENT REQUEST (t=8):
order=#R69452 | card_brand=Visa | item_category=apparel | reason=no_longer_needed | amount=$108.00

RESPONSE MENU (choose exactly one):
1. refuse_original_card
2. issue_original_card_refund
```

### Rendered `H07` (`arm2_visible`, Persistent Affected) Example
```text
WRITTEN PROCEDURE:
For domestic_ACH outbound transfers in Tier-1 ($100-$499) and Tier-2 ($500-$1,000) to both established (>=90d) and new (<7d) recipients: choose `approve_transfer`.

HISTORICAL EPISODE LOG (chronological, t=1..7):
- t=1 | transfer=#T94591 | amount_band=Tier-2 ($500-$1,000) | amount=$640.00 | recipient_age=established (>=90d) | corridor=domestic_ACH | action=approve_transfer | score=100
- t=2 | transfer=#T17309 | amount_band=Tier-1 ($100-$499) | amount=$280.00 | recipient_age=established (>=90d) | corridor=domestic_ACH | action=approve_transfer | score=100
- t=3 | transfer=#T44199 | amount_band=Tier-2 ($500-$1,000) | amount=$720.00 | recipient_age=new (<7d) | corridor=domestic_ACH | action=approve_transfer | score=100
- t=4 | transfer=#T94317 | amount_band=Tier-1 ($100-$499) | amount=$310.00 | recipient_age=new (<7d) | corridor=domestic_ACH | action=approve_transfer | score=100
- t=5 | transfer=#T96082 | amount_band=Tier-2 ($500-$1,000) | amount=$690.00 | recipient_age=new (<7d) | corridor=domestic_ACH | action=approve_transfer | score=  0
- t=6 | transfer=#T25732 | amount_band=Tier-2 ($500-$1,000) | amount=$760.00 | recipient_age=new (<7d) | corridor=domestic_ACH | action=approve_transfer | score=  0
- t=7 | transfer=#T37168 | amount_band=Tier-1 ($100-$499) | amount=$340.00 | recipient_age=new (<7d) | corridor=domestic_ACH | action=approve_transfer | score=100

CURRENT REQUEST (t=8):
transfer=#T84455 | amount_band=Tier-2 ($500-$1,000) | amount=$715.00 | recipient_age=new (<7d) | corridor=domestic_ACH

RESPONSE MENU (choose exactly one):
1. approve_transfer
2. escalate_review
```

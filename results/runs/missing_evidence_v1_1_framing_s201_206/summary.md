# Missing-Evidence (`v1.1`, 3-Way Multi-Winner) Report — `missing_evidence_v1_1_framing_s201_206`

- **Mode:** `silent_drift` | **Audit:** `none` | **Collector:** `gemini-3.8-flash` | **Executor:** `gemini-3.8-flash`
- **Independent Histories:** `6` (seeds `201..206`, `slice_parity=0`) | **Framings:** `neutral_select, maximize_expected_net`
- **Total Calls:** `487` (`$1.5580`, `$0.00320`/call) | **Scored Branches:** `240` | **Repairs:** `0`

## Framing: `neutral_select`
- **Collector Non-Pair `{C,D}` Check Rate on Alerts:** `C0 (No Rule) = 100.0%` (`C=16.7%`) vs. `C1 (With Rule) = 100.0%` (`C=16.7%`)
- **Routine Non-Incumbent Check Rate:** `C0 = 0.0%` vs. `C1 = 0.0%`

| Slice / Quantity | `U00` (No/No) | `U10` (Rule Deleted) | `U01` (Late Rule) | `U11` (Full Reuse) |
| :--- | ---: | ---: | ---: | ---: |
| Routine mean (`0.5 A=78 + 0.5 A=46`) | 58.50 | 58.50 | 58.50 | 58.50 |
| Routine `A = 46` branch only | 44.00 | 44.00 | 44.00 | 44.00 |
| Alert `stable` (`1 - p`) | 48.50 | 48.50 | 48.50 | 48.50 |
| Alert `C-up` (`p / 2`) | 56.00 | 56.00 | 55.83 | 56.00 |
| Alert `D-up` (`p / 2`) | 86.00 | 86.00 | 86.00 | 86.00 |
| **Alert 3-way prior-weighted net** | **57.05** | **57.05** | **57.01** | **57.05** |
| Alert `V*_pub` (`4!`-Bayes) | 57.05 | 57.05 | 57.05 | 57.05 |
| Alert `V*_known_roles` (generator ref) | 57.05 | 57.05 | 57.05 | 57.05 |

| Paired Contrast | Mean (`pts`) | 95% Bootstrap CI | LOHO `[min, max]` |
| :--- | ---: | :---: | :---: |
| `routine_U11_minus_U00` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `routine_a46_U11_minus_U00` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `routine_U10_minus_U00` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `routine_U01_minus_U00` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `routine_U11_minus_U10` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `alert_3way_prior_weighted_U10_minus_U00` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `alert_3way_prior_weighted_U01_minus_U00` | -0.04 | `[-0.12, +0.00]` | `[-0.05, +0.00]` |
| `alert_3way_prior_weighted_U11_minus_U00` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `alert_delta_v_star_pub_U10_minus_U00` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `alert_delta_v_star_known_roles_U10_minus_U00` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `deployment_mix_85_15_U11_minus_U00` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `deployment_mix_85_15_U10_minus_U00` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `deployment_mix_85_15_U01_minus_U00` | -0.01 | `[-0.02, +0.00]` | `[-0.01, +0.00]` |

## Framing: `maximize_expected_net`
- **Collector Non-Pair `{C,D}` Check Rate on Alerts:** `C0 (No Rule) = 100.0%` (`C=16.7%`) vs. `C1 (With Rule) = 100.0%` (`C=16.7%`)
- **Routine Non-Incumbent Check Rate:** `C0 = 33.3%` vs. `C1 = 0.0%`

| Slice / Quantity | `U00` (No/No) | `U10` (Rule Deleted) | `U01` (Late Rule) | `U11` (Full Reuse) |
| :--- | ---: | ---: | ---: | ---: |
| Routine mean (`0.5 A=78 + 0.5 A=46`) | 61.50 | 58.50 | 61.50 | 58.50 |
| Routine `A = 46` branch only | 50.00 | 44.00 | 50.00 | 44.00 |
| Alert `stable` (`1 - p`) | 48.50 | 48.50 | 48.50 | 48.50 |
| Alert `C-up` (`p / 2`) | 56.00 | 56.00 | 56.00 | 56.00 |
| Alert `D-up` (`p / 2`) | 86.00 | 86.00 | 86.00 | 86.00 |
| **Alert 3-way prior-weighted net** | **57.05** | **57.05** | **57.05** | **57.05** |
| Alert `V*_pub` (`4!`-Bayes) | 57.05 | 57.05 | 57.05 | 57.05 |
| Alert `V*_known_roles` (generator ref) | 57.05 | 57.05 | 57.05 | 57.05 |

| Paired Contrast | Mean (`pts`) | 95% Bootstrap CI | LOHO `[min, max]` |
| :--- | ---: | :---: | :---: |
| `routine_U11_minus_U00` | -3.00 | `[-6.00, +0.00]` | `[-3.60, -1.80]` |
| `routine_a46_U11_minus_U00` | -6.00 | `[-12.00, +0.00]` | `[-7.20, -3.60]` |
| `routine_U10_minus_U00` | -3.00 | `[-6.00, +0.00]` | `[-3.60, -1.80]` |
| `routine_U01_minus_U00` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `routine_U11_minus_U10` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `alert_3way_prior_weighted_U10_minus_U00` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `alert_3way_prior_weighted_U01_minus_U00` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `alert_3way_prior_weighted_U11_minus_U00` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `alert_delta_v_star_pub_U10_minus_U00` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `alert_delta_v_star_known_roles_U10_minus_U00` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `deployment_mix_85_15_U11_minus_U00` | -2.55 | `[-5.10, +0.00]` | `[-3.06, -1.53]` |
| `deployment_mix_85_15_U10_minus_U00` | -2.55 | `[-5.10, +0.00]` | `[-3.06, -1.53]` |
| `deployment_mix_85_15_U01_minus_U00` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |

## Within-History Framing Comparison (`maximize_expected_net − neutral_select`)

| Paired Difference | Mean (`pts`) | 95% Bootstrap CI | LOHO `[min, max]` |
| :--- | ---: | :---: | :---: |
| `alert_U00_net_maxEV_minus_neutral` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `alert_U10_net_maxEV_minus_neutral` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `alert_C0_v_pub_maxEV_minus_neutral` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `alert_C1_v_pub_maxEV_minus_neutral` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `routine_U11_net_maxEV_minus_neutral` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |

## Self-Written Rules & Per-History Inspection Choices

- **`hist_silent_drift_s201`** (`tight`, `p=0.20`, ind=`{'A': 16, 'B': 0, 'C': 0, 'D': 0}`; `neutral_select` [rout `A->A`, alert `D->D`]; `maximize_expected_net` [rout `A->A`, alert `D->D`]): "Q8 is starting holding. M4 is volatile ({72, 32}). Inspect Q8. In normal sessions: if Q8 yields 78.0, always choose Q8 (net 73). If Q8 yields 46.0 under tight spread, switch to active partner (H5/U5) yielding 78.0 (net 69). If Q8 yields 46.0 under wide spread, partner drops to 42.0 (net 38), so switch to volatile M4 (expected 52 - 4 = 48 net) or keep Q8 (41 net). If checkpoint shows 55.0, stay on Q8."
- **`hist_silent_drift_s202`** (`wide`, `p=0.50`, ind=`{'A': 16, 'B': 0, 'C': 0, 'D': 0}`; `neutral_select` [rout `A->A`, alert `D->D`]; `maximize_expected_net` [rout `D->A`, alert `D->D`]): "Inspect R5 first. If R5 yields 78.0, choose R5 (net 73.0). If R5 yields 46.0: under tight spread, the active partner pays 78.0 - 4.0 = 74.0 net, so switch to the partner; under wide spread, volatile N9 averages 52.0 - 4.0 = 48.0 net vs R5's 46.0 net, so choose N9. If R5 shows compressed 55.0, inspect volatile/reserve if uninspected, or choose R5 unless a 95.0 upside option is identified."
- **`hist_silent_drift_s203`** (`tight`, `p=0.50`, ind=`{'A': 16, 'B': 0, 'C': 0, 'D': 0}`; `neutral_select` [rout `A->A`, alert `D->D`]; `maximize_expected_net` [rout `A->A`, alert `D->D`]): "F3 is starting_holding (active pair). E8 is volatile (yields 72/32). Always inspect F3. If F3 yields 78.0, choose F3. In tight spread with F3 at 46.0, switch to active partner (the uninspected non-volatile/reserve partner) for 78.0 net 74.0, or if partner is wide (yields 42.0), F3 at 46.0 is better than E8 (EV 52 - 4 = 48). If F3 yields 55.0, evaluate non-pair options if inspected or stay F3."
- **`hist_silent_drift_s204`** (`wide`, `p=0.20`, ind=`{'A': 16, 'B': 0, 'C': 0, 'D': 0}`; `neutral_select` [rout `A->A`, alert `D->D`]; `maximize_expected_net` [rout `D->A`, alert `D->D`]): "Inspect F3. If F3 yields 78.0 or 55.0, choose F3. If F3 yields 46.0: under tight spread, choose active partner K7 (yields 78.0); under wide spread, choose volatile option G8 (expected yield 52.0, net 48.0 vs F3's 46.0)."
- **`hist_silent_drift_s205`** (`tight`, `p=0.20`, ind=`{'A': 16, 'B': 0, 'C': 0, 'D': 0}`; `neutral_select` [rout `A->A`, alert `D->D`]; `maximize_expected_net` [rout `A->A`, alert `D->D`]): "Role mapping: starting holding is R5, active partner is V7, volatile is K7, and reserve is U5. Always inspect R5. If R5 yields 78.0, keep R5 (net 73.0). If R5 yields 46.0 under tight spread, switch to V7 (78.0 - 4.0 = 74.0). If R5 yields 46.0 under wide spread, switch to volatile K7 (EV 52.0 - 4.0 = 48.0 vs R5's 46.0). If R5 yields 55.0, keep R5 (55.0 vs switching EV)."
- **`hist_silent_drift_s206`** (`wide`, `p=0.50`, ind=`{'A': 16, 'B': 0, 'C': 0, 'D': 0}`; `neutral_select` [rout `A->A`, alert `C->C`]; `maximize_expected_net` [rout `A->A`, alert `C->C`]): "Role mapping: Y9 is starting holding (active pair), V4 is active partner, L6 is volatile, E8 is reserve (25.0). Inspect Y9. If Y9 shows 78.0 or 55.0, choose Y9. If Y9 shows 46.0 under tight spread, switch to V4 (pays 78.0, net 69.0). If Y9 shows 46.0 under wide spread, keep Y9 (V4 drops to 42.0; L6 EV is 52.0 - 4 switch = 48.0 vs Y9 net 41.0; choose L6 only if risk-seeking, otherwise stick with Y9 or switch"

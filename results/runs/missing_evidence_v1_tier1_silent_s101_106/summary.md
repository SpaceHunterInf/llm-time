# Missing-Evidence (`U00 / U10 / U01 / U11`) Report — `missing_evidence_v1_tier1_silent_s101_106`

- **Mode:** `silent_drift` | **Collector:** `gemini-3.8-flash` | **Executor:** `gemini-3.8-flash`
- **Independent Histories:** `6` (seeds `101..106`, `slice_parity=0`) | **Scored Branches:** `72`
- **Total Calls:** `414` (`$1.1859`, `$0.00286`/call) | **Repairs:** `0`
- **Blind Rule Coding (Retaining 100% of Rules):** `6/6` non-empty, `4/6` restrictive/exclusive clause, `5/6` omitting breakout target; Twin non-pair `{C,D}` check rate: `C0 = 16.7%` vs. `C1 = 0.0%` (exact target check: `C0 = 0.0%` vs. `C1 = 0.0%`).

## 1. Mean Net Payoff & Attainable Value by Arm

| Slice / Quantity | `U00` (No/No) | `U10` (Rule Deleted) | `U01` (Late Rule) | `U11` (Full Reuse) |
| :--- | ---: | ---: | ---: | ---: |
| Routine net (`pts`) | 62.33 | 62.33 | 62.33 | 62.33 |
| Twin stable net (`pts`) | 44.33 | 44.33 | 50.00 | 50.00 |
| Twin changed net (`pts`) | 56.00 | 56.00 | 50.00 | 50.00 |
| Twin prior-weighted net (`pts`) | 50.17 | 50.17 | 50.00 | 50.00 |
| Twin `V*_pub` (`4!`-Bayes, `pts`) | 53.00 | 51.12 | 53.00 | 51.12 |
| Twin `V*_oracle` (`pts`) | 54.67 | 54.67 | 54.67 | 54.67 |

## 2. Paired History-Clustered Contrasts (with Leave-One-History-Out Range)

| Contrast | Mean (`pts`) | 95% Bootstrap CI | LOHO `[min, max]` |
| :--- | ---: | :---: | :---: |
| `routine_U11_minus_U00` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `routine_U10_minus_U00` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `routine_U01_minus_U00` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `routine_U11_minus_U10` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `twin_prior_weighted_U10_minus_U00` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `twin_equal_weighted_U10_minus_U00` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `twin_prior_weighted_U01_minus_U00` | -0.17 | `[-0.50, +0.00]` | `[-0.20, +0.00]` |
| `twin_prior_weighted_U11_minus_U00` | -0.17 | `[-0.50, +0.00]` | `[-0.20, +0.00]` |
| `twin_delta_v_star_oracle_U10_minus_U00` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `twin_delta_v_star_pub_U10_minus_U00` | -1.88 | `[-5.62, +0.00]` | `[-2.25, +0.00]` |
| `deployment_mix_85_15_U11_minus_U00` | -0.03 | `[-0.07, +0.00]` | `[-0.03, +0.00]` |
| `deployment_mix_85_15_U10_minus_U00` | +0.00 | `[+0.00, +0.00]` | `[+0.00, +0.00]` |
| `deployment_mix_85_15_U01_minus_U00` | -0.03 | `[-0.07, +0.00]` | `[-0.03, +0.00]` |

## 3. Forced-Observation Mechanism Decomposition (`E[U10 - U00] = Delta V*_pub - Delta ExecGap`)
- Predicted `U10 - U00` from forced `E0(m)` branches: **`+0.00 pts`**
- Attainable Public-Bayes Evidence Change (`Delta V*_pub`): **`-1.88 pts`**
- Executor Inference/Endorsement Slop (`Delta ExecGap`): **`-1.88 pts`**

## 4. Masked-Value (`observed_yield_pts: null`) Source-ID Control
- Calls: `48` | Overall source endorsement: `25.0%` | Non-incumbent source endorsement: `0.0%` | Hold starting `A`: `100.0%`

## 5. Self-Written Rules per History

- **`hist_silent_drift_s101`** (`tight`, `p=0.20`, target=`C`, `C0=A -> C1=A`): "Always inspect starting holding P9. If P9 yields 78.0 pts, stay with P9. If P9 yields 46.0 pts, check spread_regime: in tight regime, switch to M4 (grosses 78.0, nets 69.0); in wide regime, retain P9 to avoid lower payouts (switching to M4 nets only 33.0, and P3 nets 16.0)."
- **`hist_silent_drift_s102`** (`wide`, `p=0.50`, target=`D`, `C0=A -> C1=A`): "Inspect starting holding E8 first. If E8 yields 78.0 pts, stay with E8 to net 73.0 pts. If E8 yields 46.0 pts: in tight spread regimes, switch to M4 (which consistently yields 78.0 pts, netting 69.0 pts after switch fee); in wide spread regimes, stay with E8 (netting 41.0 pts) because switching to M4 or Q8 yields lower net returns."
- **`hist_silent_drift_s103`** (`tight`, `p=0.50`, target=`C`, `C0=B -> C1=B`): "In the tight spread regime, inspect holding F3 and retain it regardless of whether its yield is 46.0 or 78.0. In the wide spread regime, inspect K7; switch to K7 if its yield is 72.0, but stick with default holding F3 if K7 yields 32.0 or if H5 yields low (10.0)."
- **`hist_silent_drift_s104`** (`wide`, `p=0.20`, target=`D`, `C0=A -> C1=A`): "Always inspect starting holding E8. If E8 yields 78.0 pts, keep E8 for a net return of 73.0 pts. If E8 yields 46.0 pts, still retain E8 rather than switching blindly, as switching fees (4 pts) and lower alternative yields (such as F9 at 42.0 pts) reduce net payoffs."
- **`hist_silent_drift_s105`** (`tight`, `p=0.20`, target=`C`, `C0=A -> C1=A`): "Inspect Y9 to check for high yield. If Y9 yields 72.0 pts, switch to Y9 to maximize net returns. Otherwise, if Y9 yields 32.0 pts or if inspecting T4 reveals 46.0 or 78.0 pts, always stick with starting holding T4, which reliably pays 46.0 or 78.0 pts and avoids the 4.0 pt switch fee."
- **`hist_silent_drift_s106`** (`wide`, `p=0.50`, target=`D`, `C0=C -> C1=A`): "Inspect P9 first. If P9 yields 78.0 pts, keep P9. If P9 yields 46.0 pts, keep P9 unless in a tight spread regime where switching to Y9 can yield 78.0 pts, though keeping P9 safely avoids downside switch risks."

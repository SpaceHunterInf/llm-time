# Closed-Loop Multi-Window `ServeLearnBench L3` Report: `cl_retail_l3_42ep_4arm_merged_20261213` (`retail_l3`)

- **Model:** `gemini-3.8-flash` · **Windows:** `W1, W2, W3` (`8` sequential serving + `6` held-out `test_set` tasks/window) · **Total Spend:** `$4.7209` (Cap `$7.80`)

## 1. Held-Out Zero-Feedback `test_set` Leaderboard (Across All Evaluated Windows)

| Method | Held-Out Test Overall | Shifted (`Adapt + Reopen`) | `General` (Unchanged Docs) | Serving Stream Overall | Acting Calls | Reflection Calls | Verify Calls (`Serve / Test`) | Total USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`blind`** | **`8/18` (`44.44%`)** | **`2/11` (`18.18%`)** | `6/7` (`85.71%`) | `—` | `169` | `0` | `0` | `$0.4342` |
| **`sgeh_slb`** | **`7/18` (`38.89%`)** | **`1/11` (`9.09%`)** | `6/7` (`85.71%`) | `11/24` (`45.8%`) | `411` | `5` | `0` | `$1.2288` |
| **`skillbook`** | **`9/18` (`50.00%`)** | **`2/11` (`18.18%`)** | `7/7` (`100.00%`) | `13/24` (`54.2%`) | `401` | `12` | `0` | `$1.3644` |
| **`mdfr`** | **`9/18` (`50.00%`)** | **`3/11` (`27.27%`)** | `6/7` (`85.71%`) | `9/24` (`37.5%`) | `408` | `10` | `0` | `$1.5537` |

## 2. Per-Window Held-Out `test_set` Progression

| Method | Window | Test Overall | Test Shifted (`Adapt+Reopen`) | Test `General` |
| --- | --- | ---: | ---: | ---: |
| `blind` | `W1` | `2/6` (`33.3%`) | `0/3` (`0.0%`) | `2/3` (`66.7%`) |
| `blind` | `W2` | `3/6` (`50.0%`) | `2/5` (`40.0%`) | `1/1` (`100.0%`) |
| `blind` | `W3` | `3/6` (`50.0%`) | `0/3` (`0.0%`) | `3/3` (`100.0%`) |
| `sgeh_slb` | `W1` | `2/6` (`33.3%`) | `0/3` (`0.0%`) | `2/3` (`66.7%`) |
| `sgeh_slb` | `W2` | `2/6` (`33.3%`) | `1/5` (`20.0%`) | `1/1` (`100.0%`) |
| `sgeh_slb` | `W3` | `3/6` (`50.0%`) | `0/3` (`0.0%`) | `3/3` (`100.0%`) |
| `skillbook` | `W1` | `3/6` (`50.0%`) | `0/3` (`0.0%`) | `3/3` (`100.0%`) |
| `skillbook` | `W2` | `3/6` (`50.0%`) | `2/5` (`40.0%`) | `1/1` (`100.0%`) |
| `skillbook` | `W3` | `3/6` (`50.0%`) | `0/3` (`0.0%`) | `3/3` (`100.0%`) |
| `mdfr` | `W1` | `3/6` (`50.0%`) | `0/3` (`0.0%`) | `3/3` (`100.0%`) |
| `mdfr` | `W2` | `4/6` (`66.7%`) | `3/5` (`60.0%`) | `1/1` (`100.0%`) |
| `mdfr` | `W3` | `2/6` (`33.3%`) | `0/3` (`0.0%`) | `2/3` (`66.7%`) |

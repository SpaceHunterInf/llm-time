# Closed-Loop Multi-Window `ServeLearnBench L3` Report: `cl_retail_l3_w123_blind_20261213` (`retail_l3`)

- **Model:** `gemini-3.8-flash` · **Windows:** `W1, W2, W3` (`18` sequential serving + `14` held-out `test_set` tasks/window) · **Total Spend:** `$1.2705` (Cap `$1.95`)

## 1. Held-Out Zero-Feedback `test_set` Leaderboard (Across All Evaluated Windows)

| Method | Held-Out Test Overall | Shifted (`Adapt + Reopen`) | `General` (Unchanged Docs) | Serving Stream Overall | Acting Calls | Reflection Calls | Verify Calls (`Serve / Test`) | Total USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`blind`** | **`20/42` (`47.62%`)** | **`1/17` (`5.88%`)** | `19/25` (`76.00%`) | `—` | `427` | `0` | `0` | `$1.2458` |

## 2. Per-Window Held-Out `test_set` Progression

| Method | Window | Test Overall | Test Shifted (`Adapt+Reopen`) | Test `General` |
| --- | --- | ---: | ---: | ---: |
| `blind` | `W1` | `6/14` (`42.9%`) | `0/5` (`0.0%`) | `6/9` (`66.7%`) |
| `blind` | `W2` | `8/14` (`57.1%`) | `1/5` (`20.0%`) | `7/9` (`77.8%`) |
| `blind` | `W3` | `6/14` (`42.9%`) | `0/7` (`0.0%`) | `6/7` (`85.7%`) |

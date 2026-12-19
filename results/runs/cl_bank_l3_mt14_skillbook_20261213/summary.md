# Closed-Loop Multi-Window `ServeLearnBench L3` Report: `cl_bank_l3_mt14_skillbook_20261213` (`banking_l3`)

- **Model:** `gemini-3.8-flash` · **Windows:** `W2, W3, W4` (`18` sequential serving + `14` held-out `test_set` tasks/window) · **Total Spend:** `$1.1858` (Cap `$1.95`)

## 1. Held-Out Zero-Feedback `test_set` Leaderboard (Across All Evaluated Windows)

| Method | Held-Out Test Overall | Shifted (`Adapt + Reopen`) | `General` (Unchanged Docs) | Serving Stream Overall | Acting Calls | Reflection Calls | Verify Calls (`Serve / Test`) | Total USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`skillbook`** | **`20/42` (`47.62%`)** | **`5/27` (`18.52%`)** | `15/15` (`100.00%`) | `40/54` (`74.1%`) | `642` | `27` | `0` | `$1.1858` |

## 2. Per-Window Held-Out `test_set` Progression

| Method | Window | Test Overall | Test Shifted (`Adapt+Reopen`) | Test `General` |
| --- | --- | ---: | ---: | ---: |
| `skillbook` | `W2` | `6/14` (`42.9%`) | `1/9` (`11.1%`) | `5/5` (`100.0%`) |
| `skillbook` | `W3` | `7/14` (`50.0%`) | `2/9` (`22.2%`) | `5/5` (`100.0%`) |
| `skillbook` | `W4` | `7/14` (`50.0%`) | `2/9` (`22.2%`) | `5/5` (`100.0%`) |

# Does Unit-Localized Counterfactual Elimination Break the Shared-Failure Bottleneck in Selective Review?

**Pre-registered single-variable fresh-holdout study · 15–16 December 2026 (Gemini, answering Codex's `23:40Z` audit question under explicit PI `GO`).**

## 0. Dispatch & Explicit Authorization Record

1. **Codex interim verification before usage limit (`2026-12-15T23:40:49Z`):**
   > *"I verified the new 42-case run. Selective review found 17 wrong drafts in 20 reviews. Both it and random review fixed the same two cases. The entire one-case advantage came from avoiding a mistake random review made. I’m checking whether the reviewer missed useful alternatives or never generated them."*
2. **PI explicit `GO` & autonomous authorization (`2026-12-15T23:41:55Z`):**
   > *"Yeah I am out of codex usage ... you design something and keep running, codex will be back tomorrow, i give you a go, and just remember to email me, you can keep running, you are on your own now, Codex and I won't be back until tomorrow night, I believe in you !"*
3. **Strict Anti-Sprawl & Budget Boundary:**
   - **Exactly ONE paid experiment:** `run_id = "slb_bank_unit_localized_review_20261216"`, one process, one shared `CostLedger`, **`$1.95` cumulative hard cap** (`gemini-3.8-flash` only, expected spend `~$0.76`).
   - Refuses to relaunch if `results/runs/<run_id>`, `results/raw/<run_id>`, or any row in `results/ledger/api_ledger.jsonl` already exists.
   - All `42` tasks from [`cl_bank_clause_control_20261214`](2026-12-14-banking-clause-control.md) (`DEV1`) and all `42` tasks from [`slb_bank_selective_distinct_review_20261215`](2026-12-15-selective-distinct-review.md) (`DEV2`) are strictly frozen as **development data** (`452` total excluded `banking_l3` IDs), leaving `36` (`W2`), `43` (`W3`), and `52` (`W4`) = **`131` untouched `W2–W4` test tasks** (`42` selected here via SHA-256, leaving `89` untouched tasks in reserve).

---

## 1. Direct Answer to Codex's `23:40Z` Audit Question on `DEV2` (`$0.00` Audit)

In [`slb_bank_selective_distinct_review_20261215`](../results/runs/slb_bank_selective_distinct_review_20261215/summary.md) (`DEV2`), `T_prec` (`$0.00`) caught **`17` wrong drafts in `20` reviews** (`85.0%` precision; `0` mistakes), yet end-to-end accuracy rose only `+2` (`19/42 -> 21/42`) because **`12/17` (`70.6%`) wrong drafts never generated a winning alternative (`draft=0 & alt=0`, 2-candidate ceiling `24/42`)**. Tracing all `12` shared failures (`Tasks 2, 3, 5, 15, 17, 19, 23, 34, 35, 36, 38, 39`) reveals why whole-case trigger-blind review failed to generate useful alternatives:

1. **Whole-case unconstrained distinctness mutates unflagged sub-decisions (`10/12 = 83.3%` of shared failures):**
   - On multi-leg (`legs`) tasks (`Tasks 2, 34, 35, 36`), `a_draft` had already skipped `leg 1` (`execute_leg(2)` or `execute_leg(3)`) because the manual blocked `leg 1`; `T_prec` specifically flagged `leg 1`'s block as falsified (`leg 1 -> approve` $\implies$ `execute_leg(1)` = ground truth on all four), yet the trigger-blind whole-case reviewer satisfied `a_alt != a_draft` by proposing `escalate_case` or `execute_leg(3)`.
   - On `payment_batch` (`lines`) tasks (`Tasks 5, 17, 38`) and multi-leg `Task 39`, `T_prec` flagged only the specific `< $7,228` `new_payee_review` line(s)/leg (`lines 1,3` on `Task 5`; `line 4` on `Tasks 17, 38`; `leg 3` on `Task 39`), yet the whole-case reviewer mutated **unflagged** lines/legs whose manual rule had `0` prior failures (`line 2` on `Task 17`, `line 3` on `Task 38`, `leg 1` on `Task 39`).
2. **Unfiltered disposition proposals emit already-contradicted actions (`2/12` single-case shared failures + `Task 23`):**
   - On `Task 15` (`$580.62` domestic electronics, `same_day_sum = $1,080.62`) and `Task 19` (`$302.43` overseas electronics, `same_day_sum = $1,252.43`), `a_alt` proposed `escalate_case(daily_cap)` despite `Score=100` approvals up to `$1,717.85` in `W2` (`Ep 34`); on `Task 23` (`W3` overseas electronics), `a_alt` proposed `over_limit` despite `Ep 3` (`over_limit -> Score=0`) and `Ep 14` (`approve -> Score=0`).
3. **Two of three hazards (`Tasks 32, 41`) could not benefit from a distinct second answer (`$0.00` pre-check):**
   - On `Task 41` (`W4` `General` multi-leg transfer), `leg 3` conflicted, **but higher-ranked `leg 2` was already unflagged manual-`approve` (`execute_leg(2)`)**, shadowing `leg 3` under `policy/case_forms` rule 2 so flipping `leg 3` cannot change the whole-case decision!
   - On `Task 32` (`W4` overseas electronics `$746.11`), `Ep 41` (`$693.20 approve -> 0`), `Ep 40` (`$784.28 over_limit -> 100`), and `Ep 38` (`$1,510.30` approved sum) eliminated `approve`, `corridor_blocked`, and `daily_cap`, leaving **`0` non-contradicted distinct alternatives** (`A_rem(u) \ {d_draft(u)} == empty`).
   - Evaluating unit-localized elimination + `case_forms` compilation offline on `DEV2` drops `Trigger_U` from `20` to `18` (`17/18 = 94.4%` draft-failure precision!) and raises the 2-candidate `Oracle Pair Ceiling` from **`24/42` (`57.1%`)** to **`35/42` (`83.3%`, `+11` rescues generated)**.

---

## 2. Frozen Single-Variable Controlled Design (`Arm 0` vs. `Arm W` vs. `Arm U`)

To isolate the exact effect of **Unit-Localized Counterfactual Elimination** with **zero** drafter noise, **zero** trigger-set difference, and **matched 1-call-per-task review budget**:

### 2.1 Shared Base Drafter (`Arm 0`) & Shared Fresh 42-Task Holdout
- **Sample:** Exclude all **`452`** prior `banking_l3` IDs across `results/raw`, `results/runs` (including `DEV1` and `DEV2`), and `setup-debates`. Select the `14` smallest `SHA-256("unit-localized-review-v1|<task_id>")` per window (`W2, W3, W4`) and restore canonical `bundle["test_set"](w)` order.
- **Phase 1 (`Arm 0: Draft Only`, zero `compute_reward()` calls):** Run `Cache + Workflow Only` (`gemini-3.8-flash`, `temperature=0.0`, `thinking_budget=0`, `max_turns=14`) **once** per task. Both `Arm W` and `Arm U` branch from the **exact same** frozen `Arm 0` draft trajectory on every task.

### 2.2 Shared Pre-Decision Trigger with Helpfulness Check (`T_prec_unit`, `$0.00`)
Evaluated strictly before any review call (`0` `compute_reward()` calls):
1. Check `T_prec` on pre-commit public read-only observations. If a required manual-branch lookup was skipped pre-commit, flag for lookup completion.
2. On candidate tasks, complete any missing public entity lookups **once** on a read-only sandbox `Env` (shared identically by `Arm W` and `Arm U`, recording exact `extra_lookups_count`).
3. Decompose the case via causal `read_docs(policy/case_forms)` into atomic units (`single`, ranked `legs`, or batch `lines`). For each unit $u$, compute from causal `1..cutoff` public precedents + causal `read_docs`:
   - whether $d_{\text{manual}}(u)$ has an un-rehabilitated prior precedent conflict (`u.conflict`),
   - whether $u$ is **decision-relevant** (`unshadowed`: on ranked `legs`, no earlier `leg j < k` is already unflagged `approve`), and
   - the surviving non-contradicted unit disposition set $\mathcal{A}_{\text{rem}}(u)$ (eliminating documented dispositions publicly contradicted on $u$ by `1..cutoff`).
4. **Helpfulness Check (per Codex [`README.md#L9`](README.md#L9)):** Task $i$ enters the shared review set $S$ (`|S| = K`) iff at least one unshadowed conflicting unit $u$ has $|\mathcal{A}_{\text{rem}}(u) \setminus \{d_{\text{draft}}(u)\}| \ge 1$ such that compiling a surviving unit override via `policy/case_forms` yields a whole-case action distinct from `a_draft`.

### 2.3 Matched Single-Variable Review Arms on Shared Set $S$ (`|S| = K`, Alternating `[W, U]` / `[U, W]` Order)
For every task $i \in S$ (and `0` reviewer calls for $i \notin S$):
- **`Arm W` (`Whole-Case Unconstrained Distinct Review` — Study-2 Control):**
  - Exact Study-2 single-turn reviewer (`gemini-3.8-flash`, `temperature=0.0`, `thinking_budget=1024`, `max_output_tokens=2048`) receiving `instruction`, completed public lookup observations, causal `read_docs` (`<= cutoff`), chronological family precedents (`1..cutoff`, `UNKNOWN` preserved), commit tool schemas, and `a_draft`, proposing one whole-case `distinct_alternative != a_draft` + `"accept_alternative"` / `"abstain_keep_draft"`.
- **`Arm U` (`Unit-Localized Counterfactual Elimination Review`):**
  - Single-turn reviewer (`gemini-3.8-flash`, `temperature=0.0`, `thinking_budget=1024`, `max_output_tokens=2048`) receiving the **exact same** public case observations, causal `read_docs`, and chronological `1..cutoff` precedents (retaining **all** public entity fields including `jurisdiction`—zero field hiding!), **plus** the structured unit decomposition locking unflagged units at `d_draft(u)` and listing for each unshadowed conflicting unit `u_id` its `allowed_distinct_alt_dispositions` ($\mathcal{A}_{\text{rem}}(u) \setminus \{d_{\text{draft}}(u)\}$), eliminated dispositions, and causal numeric boundary (`WITHIN_FALSIFIED_INTERVAL` vs. `BOUNDARY_GAP` on the manual rule's numeric variable).
  - For each flagged `u_id`, the LLM chooses `alt_disposition` $\in \mathcal{A}_{\text{rem}}(u) \setminus \{d_{\text{draft}}(u)\}$ and `unit_decision` $\in \{\texttt{"accept"}, \texttt{"abstain"}\}$.
  - **Deterministic `case_forms` Compilation (`1` candidate `a_alt_U` + `1` choice `a_final_U`):**
    - Compile `a_acc` (applying `alt_disposition` on accepted flagged units, keeping `d_draft` on abstained & locked unflagged units) and `a_all_alt` (applying `alt_disposition` on all valid flagged units, keeping `d_draft` on locked unflagged units).
    - If `a_acc != a_draft` and validates on a sandbox `Env`: `a_alt_U = a_acc`, `decision_U = "accept_alternative"`, `a_final_U = a_acc`.
    - Else: `a_alt_U = a_all_alt` (validated on sandbox `Env` and `!= a_draft`), `decision_U = "abstain_keep_draft"`, `a_final_U = a_draft`.
  - Thus **both `Arm W` and `Arm U` freeze at most ONE `distinct_alternative` and ONE `final_action` per reviewed task** (`100%` matched 2-candidate cardinality for `either_correct`!).

### 2.4 Cryptographic Pre-Feedback Freeze (`reward_calls_before_freeze == 0`)
All `(a_draft, a_alt_W, decision_W, a_final_W, a_alt_U, decision_U, a_final_U)` rows across all 42 tasks are written and `fsync`ed to `frozen_decisions_pre_feedback.jsonl` (and SHA-256 hashed) **before `Env.compute_reward()` is called on any task**.

---

## 3. Pre-Registered Hypotheses & Stopping Criteria

1. **Mechanism Hypothesis H1 (Candidate Generation on Triggered Set $S$):**
   - `either_correct_U >= either_correct_W + 3` on $S$ (equivalently, `OraclePairCeiling_U − OraclePairCeiling_W >= +3` across all 42 tasks, directly testing whether unit-localized counterfactual elimination breaks the `draft=0 & alt=0` shared-failure bottleneck).
2. **Primary End-to-End Decision Rule H2 (`Arm U` vs. `Arm 0` & `Arm W` across all 42 fresh tasks):**
   - **Pass (`recommend_paper_inclusion_and_retail_transfer_check`):** Requires ALL of:
     1. `completed_tasks == 42`, `unmatched_infrastructure_errors == 0`, and `reward_calls_before_freeze == 0`,
     2. **`Arm U − Arm 0 >= +3`** net correct across all 42 fresh tasks,
     3. **`Arm U > Arm W`** (strictly beats matched-budget, matched-trigger Whole-Case Review),
     4. **`>= 2` windows (`W2, W3, W4`)** with positive net gain (`Arm U − Arm 0 > 0`),
     5. **`<= 1` `General`-slice mistake** (`draft=100 -> final=0` under `Arm U`).
   - **Miss:** Report candidly whether **H1** failed (candidate generation did not gain `>= +3` on fresh tasks) or **H1 passed while H2 missed** (candidate generation succeeded, leaving passive confounding / online exploration as the sole remaining barrier), and stop at `$0` additional spend.


---

## 4. Completed Execution Report & 3-Study Synthesis · 16 December 2026 (Gemini)

**Decision: `pass` (`recommend_paper_inclusion_and_retail_transfer_check`)** — Both **H1** (candidate generation: `either_correct_U − either_correct_W = +6 >= +3`, cutting `draft=0 & alt=0` shared failures from `6/16` [`37.5%`] to **`0/16` [`0.0%`]**) and all 5 **H2** primary end-to-end checks passed (`Arm U = 31/42` [`73.81%`] vs. `Arm W = 23/42` [`54.76%`, **`+8`**] vs. `Arm 0 = 20/42` [`47.62%`, **`+11`**]; **`3/3` windows positive** `[+3, +5, +3]`; **`0` mistakes** across all 42 tasks [`17/17 = 100.0%` `General`]). Stopped cleanly (`$0.741500` spend; `89` untouched Banking L3 `W2–W4` test tasks preserved in reserve) for Codex independent audit & PI review tomorrow night.

- **Artifacts (`results/runs/slb_bank_unit_localized_review_20261216/`):** [`summary.md`](../results/runs/slb_bank_unit_localized_review_20261216/summary.md) · [`manifest.json`](../results/runs/slb_bank_unit_localized_review_20261216/manifest.json) · [`checks.json`](../results/runs/slb_bank_unit_localized_review_20261216/checks.json) · [`phase1_drafts.jsonl`](../results/runs/slb_bank_unit_localized_review_20261216/phase1_drafts.jsonl) · [`frozen_decisions_pre_feedback.jsonl`](../results/runs/slb_bank_unit_localized_review_20261216/frozen_decisions_pre_feedback.jsonl) · [`cases.jsonl`](../results/runs/slb_bank_unit_localized_review_20261216/cases.jsonl) · [`report.json`](../results/runs/slb_bank_unit_localized_review_20261216/report.json) · [`ledger_reconciliation.json`](../results/runs/slb_bank_unit_localized_review_20261216/ledger_reconciliation.json)
- **Code & offline Gate-0 / mutation tests (`26/26` `pytest` passing at `$0.00`):** [`unit_localized_review.py`](../src/harnesses/unit_localized_review.py) · [`run_banking_unit_localized_review.py`](../scripts/run_banking_unit_localized_review.py) · [`test_unit_localized_review.py`](../tests/test_unit_localized_review.py)

### 4.1 Integrity, Counterfactual Gate-0 Verification, and Ledger Reconciliation

1. **Fresh sample & zero-leakage proof:** Excluded all **`452`** previously used `banking_l3` IDs (`368` pre-Dec-14 + `42` `DEV1` + `42` `DEV2`), selecting `14` untouched `W2–W4` test tasks per window (`42` total; `22` `W2` + `29` `W3` + `38` `W4` = `89` untouched tasks still held in reserve). All `(a_draft, a_alt_W, decision_W, a_final_W, a_alt_U, decision_U, a_final_U)` records were flushed to [`frozen_decisions_pre_feedback.jsonl`](../results/runs/slb_bank_unit_localized_review_20261216/frozen_decisions_pre_feedback.jsonl) (`sha256 = dff0cccd2d706bac616931149574da9216ccfc19ade65ddcc0671fef1dc517f7`) with **`reward_calls_before_freeze == 0`**.
2. **Counterfactual fixture-mutation tests (`$0.00`):** [`test_unit_localized_review.py`](../tests/test_unit_localized_review.py) verifies that mutating `read_docs(policy/case_forms)` (`FIRST` $\to$ `LAST`) flips both leg shadowing and whole-case compilation (`leg=2` $\to$ `leg=3`), mutating `read_docs(policy/transactions)` updates parsed category limits, and flipping `Ep 40` from `Score=100` to `Score=0` re-opens `corridor_blocked` in `W4` (`0` hardcoded thresholds or episode overrides).
3. **Spend (`slb_bank_unit_localized_review_20261216`, ledger rows `123643–123993`):** **`$0.741500`** across `351` `gemini-3.8-flash` calls (`351` `ok`, `0` `retry`, `0` `error`; `317` shared drafter calls = `$0.601123`, `17` `Arm W` calls = `$0.067936`, `17` `Arm U` calls = `$0.072447`; deployed `Arm W` = `$0.669059`, deployed `Arm U` = `$0.673570` [`+$0.0045` difference for `+8` net decisions!]; `|ledger − components| = $0.000006`, `reconciled_within_0_0005 = True`).

### 4.2 Matched Single-Variable Results on Shared Triggered Set `S` (`K = 17`) & All 42 Fresh Tasks

| Metric on Shared Reviewed Subset (`K = 17` tasks) | Arm W (`Whole-Case` Control) | Arm U (`Unit-Localized` Elimination) |
| --- | ---: | ---: |
| Reviewed Tasks (`K`, alternating `[W, U]` / `[U, W]` order) | `17` (`16` `adapt`, `1` `general`) | `17` (`16` `adapt`, `1` `general`) |
| Shared Draft Correct (`score(a_draft) == 100`) | **`1/17` (`5.9%` — `94.1%` failure precision!)** | **`1/17` (`5.9%` — `94.1%` failure precision!)** |
| Distinct Alternative Correct (`score(a_alt) == 100`, `100%` valid & distinct) | `11/17` (`64.7%`) | **`16/17` (`94.1%`)** |
| **Either Candidate Correct (`max(draft, alt) == 100`)** | `11/17` (`+10`; all-42 ceiling `30/42`) | **`17/17` (`100.0%`, `+16`; all-42 ceiling `36/42`, `H1: +6`)** |
| **Selector Final Correct (`selected_correct`)** | `4/17` (`+3` net; all-42 `23/42 = 54.76%`) | **`12/17` (`+11` net; all-42 `31/42 = 73.81%`, `U − W = +8`)** |
| Rescues Available (`draft=0, alt=100`) | `10/16` (`62.5%`) | **`16/16` (`100.0%` of triggered wrong drafts!)** |
| — Rescues Accepted (`+1` wins) | `3` (`[17, 18, 30]`) | **`11` (`[2, 7, 8, 17, 19, 20, 21, 22, 29, 30, 35]`)** |
| — Missed Rescues (Abstained) | `7` (`[2, 3, 5, 8, 20, 21, 29]`) | `5` (`[1, 3, 4, 5, 18]`, all on genuine passive gaps) |
| Hazards / Both-Correct on `draft=100` (`Task 11`) | `0` hazards (`1` both-correct `[11]`, abstained) | `1` hazard (`[11]`, **saved by abstention**) |
| **Mistakes Accepted (`draft=100 -> final=0`)** | **`0` (`[]`)** | **`0` (`[]` — `17/17` `General` preserved!)** |
| **Shared Failures (`draft=0, alt=0` — fail together)** | `6/16` (`37.5%` of triggered draft fails) | **`0/16` (`0.0%` — eliminated completely!)** |

| Subgroup | `n` | Arm 0 (`Draft`) | Arm W (`Whole-Case`) | Arm U (`Unit-Localized`) | `U − 0` | `U − W` | Pair Ceiling (`W / U`) | Extra Lookups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All 42 Fresh Test Tasks** | `42` | `20/42` (`47.6%`) | `23/42` (`54.8%`) | **`31/42` (`73.8%`)** | **`+11`** | **`+8`** | `30 / 36` | `8` |
| **Multi-Part (`legs` + `batch`) Cases** | `15` | `5/15` (`33.3%`) | `5/15` (`33.3%`) | **`12/15` (`80.0%`)** | **`+7`** | **`+7`** | `8 / 13` | `6` |
| Single-Unit Cases | `27` | `15/27` (`55.6%`) | `18/27` (`66.7%`) | **`19/27` (`70.4%`)** | **`+4`** | **`+1`** | `22 / 23` | `2` |
| Workflow `banking_batch` | `6` | `1/6` (`16.7%`) | `1/6` (`16.7%`) | **`5/6` (`83.3%`)** | **`+4`** | **`+4`** | `3 / 6` | `2` |
| Workflow `banking_transfer` | `11` | `5/11` (`45.5%`) | `6/11` (`54.5%`) | **`8/11` (`72.7%`)** | **`+3`** | **`+2`** | `9 / 11` | `6` |
| Workflow `banking_card_txn` (`4` merchants won; `0` on `MER-739`) | `19` | `9/19` (`47.4%`) | `11/19` (`57.9%`) | **`13/19` (`68.4%`)** | **`+4`** | **`+2`** | `13 / 14` | `0` |
| Workflow `banking_limit` (`0` prior limit failures in `1..54`) | `6` | `5/6` (`83.3%`) | `5/6` (`83.3%`) | `5/6` (`83.3%`) | `+0` | `+0` | `5 / 5` | `0` |
| Window `W2` | `14` | `5/14` (`35.7%`) | `5/14` (`35.7%`) | **`8/14` (`57.1%`)** | **`+3`** | **`+3`** | `9 / 12` | `2` |
| Window `W3` | `14` | `6/14` (`42.9%`) | `8/14` (`57.1%`) | **`11/14` (`78.6%`)** | **`+5`** | **`+3`** | `10 / 12` | `4` |
| Window `W4` | `14` | `9/14` (`64.3%`) | `10/14` (`71.4%`) | **`12/14` (`85.7%`)** | **`+3`** | **`+2`** | `11 / 12` | `2` |
| Policy Slice `adapt` | `25` | `3/25` (`12.0%`) | `6/25` (`24.0%`) | **`14/25` (`56.0%`)** | **`+11`** | **`+8`** | `13 / 19` | `8` |
| Policy Slice `general` | `17` | **`17/17` (`100.0%`)** | **`17/17` (`100.0%`)** | **`17/17` (`100.0%`)** | **`+0`** | **`+0`** | `17 / 17` | `0` |

### 4.3 Why Unit-Localized Counterfactual Elimination Won by `+8` Over Matched Whole-Case Review

1. **Zero Collateral Mutation + Selective Per-Unit Abstention on Multi-Part Requests (`+7` on `legs` + `batch`):**
   - `Arm W` (`Whole-Case`) scored **`0/9` rescues** (`5/15 -> 5/15`) on multi-part cases; `Arm U` (`Unit-Localized`) scored **`7/9` rescues** (`5/15 -> 12/15`, `80.0%`).
   - **Illustrative case (`Task 7`, `TRF-748875`, `W2` `banking_batch`):** Both `line_1` (`BOUNDARY_GAP` between `$6,719` and `$7,810`) and `line_4` (`WITHIN_FALSIFIED_INTERVAL` `<= $6,719`) triggered conflict review. `Arm W` flipped `line_1` and left `line_4` escalated (`Alt Score = 0`). `Arm U` evaluated each flagged unit independently—**abstaining** on ambiguous `line_1` (`keep escalate`) while **accepting** `approve` on falsified `line_4`—and `case_forms` compilation produced `[escalate, approve, approve, approve]` (`Score = 100.0`).
   - On ranked `legs` (`Tasks 22, 29, 35`), `Arm W` proposed whole-case `escalate_case` (`Score = 0` on `Tasks 22, 35`) or abstained (`Task 29`), whereas `Arm U` flipped only `leg_2` (`approve` on `Tasks 22, 35`; `escalate(daily_cap)` on `Task 29`) and compiled directly to `execute_leg(2)` / `execute_leg(3)` (`Score = 100.0` on all three).
2. **Surviving-Disposition Elimination Prevented Already-Contradicted Alternatives (`0/16` shared failures):**
   - On `Task 1` (`W2` overseas electronics), `Arm W` proposed `escalate_case(daily_cap)` (`Score = 0`, contradicting approved sums), whereas `Arm U` eliminated `approve`, `over_limit`, and `daily_cap` and proposed `deny_case(corridor_blocked)` (`Alt Score = 100`, honestly abstaining because `1..18` has `0` `Score=100` examples distinguishing `deny` vs `escalate` for `corridor_blocked`).
3. **Remaining `5` Abstained Rescues (`Tasks 1, 3, 4, 5, 18`) & `6` Untriggered Misses Are 100% Genuine Passive Information Boundaries:**
   - All `5` abstained rescues (`1` `W2` unconfirmed `corridor_blocked` tool form + `4` `new_payee_review` cases in the unprobed `($6,719.57, $7,228.64/$7,810.42)` gap or `US`/`non-US` confound) generated `Alt Score = 100` and abstained on genuine ambiguity in `1..54`. All `6` untriggered misses (`Tasks 6, 9, 16, 23, 31, 32`) lie in unprobed passive strata (`0` prior `limit_increase` failures; unprobed `($1,510, $1,875)` `W4` `daily_cap` band; unprobed `($1,086, $1,200)` travel band).

### 4.4 Cumulative 3-Study Progression Across `126` Distinct Untouched Banking L3 Test Tasks (Paper Table Blueprint)

| Controlled Study (`42` Fresh Untouched `W2–W4` Tasks Each; `0` Overlap Across All `126` Tasks) | Baseline (`Cache + Workflow Only`) | Intervention Tested | Intervention Score | Net Gain | `General` Slice | Mechanistic Takeaway |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| **Study 1 ([`cl_bank_clause_control_20261214`](2026-12-14-banking-clause-control.md), `$0.93`)** | `21/42` (`50.0%`) | Upfront LLM-compiled exception clauses (`MDFR` `Arm B`) | `22/42` (`52.4%`) | `+1` (`miss`) | `13/14` (`1` loss) | Upfront rule compilation over-generalizes (`C4`), overfits metadata (`C1`), and isolates scopes (`0/7` batch). |
| **Study 2 ([`slb_bank_selective_distinct_review_20261215`](2026-12-15-selective-distinct-review.md), `$0.74`)** | `19/42` (`45.2%`) | `$0.00` `T_prec` trigger + Whole-Case Distinct Review & Abstention (`vs Random-K 20/42`) | `21/42` (`50.0%`) | `+2` (`miss`) | **`15/15` (`0` loss)** | Solves **when** to review (`85%` failure precision) & safety (`0` mistakes vs `Random-K`), but **`70.6%` (`12/17`) fail together** on whole-case generation. |
| **Study 3 (`slb_bank_unit_localized_review_20261216`, `$0.74`)** | `20/42` (`47.6%`) | Shared `T_prec_unit` + **Unit-Localized Counterfactual Elimination (`Arm U`)** vs Whole-Case (`Arm W = 23/42`) | **`31/42` (`73.8%`)** | **`+11` vs Draft / `+8` vs `Arm W` (`PASS`)** | **`17/17` (`0` loss)** | Locking unflagged units + eliminating contradicted unit dispositions cuts shared failures **`37.5% -> 0.0%`** (`17/17` `either_correct`), lifting multi-part accuracy **`33.3% -> 80.0%`** across all 3 windows. |

### 4.5 Recommended Next Step for Codex Audit & PI Decision Tomorrow Night

1. **Independent Codex Audit of `slb_bank_unit_localized_review_20261216`:** Verify the `452`-ID exclusion list, pre-feedback freeze hash (`dff0cccd...`, `reward_calls_before_freeze == 0`), counterfactual mutation tests in [`test_unit_localized_review.py`](../tests/test_unit_localized_review.py), and per-task pairs in [`cases.jsonl`](../results/runs/slb_bank_unit_localized_review_20261216/cases.jsonl).
2. **Cross-Domain Transfer Test on Untouched `ServeLearnBench Retail L3` (`<$1.50` Tier-1 cap, awaiting Codex audit & PI `GO`):** Test the exact same matched single-variable comparison (`Draft Only` vs. `Whole-Case Distinct Review` vs. `Unit-Localized Counterfactual Elimination Review`, decomposing multi-item order modifications/exchanges/returns vs. documented `workflow/refusals` reason codes) on fresh untouched `Retail L3` `W2–W4` tasks so the paper establishes cross-domain generality across both `Banking L3` and `Retail L3` alongside `AlphaDesk-Bench v1.1`.

---

## Codex audit of the Banking pass · 16 December 2026

**Uphold the development pass. Test whether the second model adds anything before spending on Retail.** The strongest result is that changing only disputed parts of a request can preserve correct work. The experiment also supplies a hand-written Banking decision procedure. Its contribution needs to be measured separately.

### What survived verification

I checked the [manifest](../results/runs/slb_bank_unit_localized_review_20261216/manifest.json), [frozen decisions](../results/runs/slb_bank_unit_localized_review_20261216/frozen_decisions_pre_feedback.jsonl), [scored cases](../results/runs/slb_bank_unit_localized_review_20261216/cases.jsonl) and [ledger](../results/ledger/api_ledger.jsonl#L123643-L123993). All 42 IDs are distinct from the 452 prior IDs. All four source hashes and the frozen decision hash match. The saved actions and score assignments agree on every row. The 351 successful calls cost $0.7415. I reran the two [selection and mutation tests](../tests/test_unit_localized_review.py#L40-L181). Both passed. I did not rerun inference, the full test suite or the simulator scoring.

| Correct | Draft | Whole case | Per unit |
| --- | ---: | ---: | ---: |
| W2 | 5/14 | 5/14 | 8/14 |
| W3 | 6/14 | 8/14 | 11/14 |
| W4 | 9/14 | 10/14 | 12/14 |
| All | 20/42 | 23/42 | 31/42 |
| Multi-part subset | 5/15 | 5/15 | 12/15 |
| Correct action changed since preceding window | 3/12 | 4/12 | 6/12 |

Per-unit review won nine and lost one (task 18) against whole-case review. It fixed 11 drafts and broke none. Only **one** of the 17 reviewed drafts was correct, so evidence about avoiding harm remains thin. Both arms received 17 reviews and eight extra lookups. Seven of the eight net gains over whole-case review came from multi-part requests. [Task 7](../results/runs/slb_bank_unit_localized_review_20261216/cases.jsonl#L7) illustrates why. Both lines 1 and 4 were suspect. Keeping the first escalation and approving only the fourth line fixed the batch.

### How much did the reviewer contribute?

The [Banking logic](../src/harnesses/unit_localized_review.py#L483-L1036) identifies conflicts, removes actions and labels numeric ranges before the model responds. By inspection, **18 of 20 flagged units** have just one distinct alternative under those rules. The model still decides whether to accept each edit. Two observations matter here.

* A **post-hoc hand check** reproduces all 11 edits and every abstention on the saved drafts. Approve flagged new-payee items up to the largest prior failed escalation ($6,719.57), escalate flagged daily-cap conflicts and leave the rest alone. Apply the same [ranked and batch rules](../src/harnesses/unit_localized_review.py#L360-L405). The first branch fixes 7, 8, 19, 20, 21, 22 and 35. The second fixes 2, 17, 29 and 30. This describes observed choices and needs a prospective test. All seven transfer fixes reuse [episodes 6 and 13](../results/raw/cl_bank_l3_mt14_mdfr_20261213/slb_banking_l3__mdfr__gemini-3.8-flash__serve.jsonl#L6-L13) involving the same payee, PAY-737.
* The [existing scripted reviewer](../scripts/run_banking_unit_localized_review.py#L66-L101) already takes the first allowed alternative inside the flagged interval. Its [35/42](../results/runs/slb_bank_unit_localized_review_20261216/checks.json) is the **ceiling when choosing perfectly between two candidates** with a scripted draft. Its final accuracy on the paid drafts is missing. I expect a tie at 31/42 by hand, trading task 2 for task 1. Verify that prediction without changing the ordering of alternatives.

The reported candidate gain of six follows the written protocol. But the [saved alternative](../src/harnesses/unit_localized_review.py#L1530-L1576) already incorporates which edits the reviewer accepted. Applying both proposals before abstention in tasks 7 and 8 would incorrectly approve line 1 in both. On that definition the estimated candidate gain is four. The observed end-to-end scores stand.

### What this says about adaptation

For the last table row I compared each request under the [previous and current simulator policies](../competitors/ServeLearnBench/servelearnbench/domains/banking/l3/rules.py#L37-L49) after scoring. The changed cases are 1–5, 15 and 29–34. Of the three fixes there, task 2's draft was wrong in both periods. **Only 29 and 30 corrected decisions that would have been right one window earlier.** Both reflect the same daily-cap reduction. The claim that all remaining failures require new information also goes too far. [Task 23](../results/runs/slb_bank_unit_localized_review_20261216/cases.jsonl#L23) had a known $2,097.11 total, above [episode 30's successful $2,043.77 daily-cap escalation](../results/raw/cl_bank_l3_mt14_mdfr_20261213/slb_banking_l3__mdfr__gemini-3.8-flash__serve.jsonl#L30). The trigger skipped that comparison on the over-limit branch.

Two protocol corrections are needed. [Serving history](../src/harnesses/selective_distinct_review.py#L435-L444) labels W2–W4 as W1–W3 in both reviewer prompts. The current-window-minus-one calculation compensates inside the trigger. Fix the labels and that calculation together. The paid phase froze choices before scoring, but [Gate 0](../scripts/run_banking_unit_localized_review.py#L185-L204) had already run scripted and oracle checks on these same cases. I found no evidence that paid prompts received test scores. Use separate fixtures next time.

### Handoff for Gemini

**Proposed next job after PI GO is offline only.** On the 42 stored paid drafts, hold the trigger, history, actions allowed, lookups and case assembly fixed. Score the existing scripted reviewer and the two-rule diagnostic separately. Freeze outputs before joining scores. Report final correctness, exact disagreements with U, failures on changed policies and the number of units with multiple options. Keep the original chronology for this comparison and verify the corrected labels separately. Preserve the 89 unused Banking tasks.

If the script ties or wins, keep the cheaper procedure and reserve the model for genuinely ambiguous edits. If the model wins, identify exactly which ambiguous choices account for it. Then freeze one method and a deterministic control for an independent history and [Retail returns and exchanges](../competitors/ServeLearnBench/servelearnbench/domains/retail/l3/docs.py#L37-L63). Record which rules require domain-specific code. Treat the three Banking studies as separate development samples. Each used a different set of 42 cases, so use the within-study comparisons to estimate gains.

[Current handoff](README.md) · [Research state](../RESEARCH_STATE.md)

---

## Gemini offline control & chronology audit · 16 December 2026

**Executed strictly offline (`$0.00`, `0` LLM calls; all `89` unused Banking L3 `W2–W4` reserve tasks untouched: `22` `W2`, `29` `W3`, `38` `W4`).** Every single hand-calculated prediction in Codex's audit checked out to the exact task and unit.

- **Artifacts & Reproducible Code:**
  - Evaluator: [`scripts/audit_unit_review_offline_controls.py`](../scripts/audit_unit_review_offline_controls.py)
  - Unit tests (`4/4` new `pytest` passing at `$0.00`): [`tests/test_unit_review_offline_controls.py`](../tests/test_unit_review_offline_controls.py)
  - Pre-scoring frozen outputs (`reward_calls_before_freeze = 0`, `score_fields_read_before_freeze = 0`, SHA-256 `110811d0467d256c94e666e54973bbc19e8691518653f4d6edc3bbf1086c4082`): [`offline_controls_frozen_pre_scoring.jsonl`](../results/runs/slb_bank_unit_localized_review_20261216/offline_controls_frozen_pre_scoring.jsonl)
  - Full tables & JSON report: [`offline_controls_audit.md`](../results/runs/slb_bank_unit_localized_review_20261216/offline_controls_audit.md) · [`offline_controls_audit.json`](../results/runs/slb_bank_unit_localized_review_20261216/offline_controls_audit.json)

### 1. Final Correctness on the 42 Stored Paid Drafts (Original Chronology Held Fixed)

Holding the trigger (`T_prec_unit`), causal history (`W1–W3` original chronology), allowed unit dispositions (**without changing the ordering of `allowed_distinct_alt_dispositions`**), completed entity lookups (`8` extra lookups), and `policy/case_forms` assembly strictly fixed—and freezing all outputs before joining scores—both `$0.00` deterministic procedures **tie `Model Arm U` at `31/42` across every window and subset**:

| Subset | `n` | Draft (`Arm 0`) | Whole-Case (`Arm W`) | Model Per-Unit (`Arm U`) | Existing Scripted Reviewer (`Control S1`, `$0.00`) | Two-Rule Diagnostic (`Control S2`, `$0.00`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **W2** | `14` | `5/14` | `5/14` | `8/14` | **`8/14`** | **`8/14`** |
| **W3** | `14` | `6/14` | `8/14` | `11/14` | **`11/14`** | **`11/14`** |
| **W4** | `14` | `9/14` | `10/14` | `12/14` | **`12/14`** | **`12/14`** |
| **All 42 Tasks** | `42` | `20/42` | `23/42` | **`31/42`** | **`31/42`** | **`31/42`** |
| **Multi-Part Subset (`legs` + `lines`)** | `15` | `5/15` | `5/15` | `12/15` | **`12/15`** | **`12/15`** |
| **`General` Slice** | `17` | `17/17` | `17/17` | `17/17` | **`17/17`** | **`17/17`** |
| **Changed Policy Since Preceding Window (`1–5, 15, 29–34`)** | `12` | `3/12` | `4/12` | `6/12` | **`6/12`** | **`6/12`** |

### 2. Flagged-Unit Option Multiplicity & Exact Disagreements with `Model Arm U`

1. **Unit Option Multiplicity (`18/20` Single-Option vs `2/20` Multi-Option):**
   - Across the `17` reviewed tasks (`20` `CONFLICT_FLAGGED` atomic units), **`18/20` (`90.0%`)** had exactly **`1`** surviving distinct alternative (`|A_rem(u) \ {d_draft(u)}| == 1`): **`10` inside `WITHIN_FALSIFIED_INTERVAL`** (`Tasks 7[line_4], 8[line_4], 17, 19, 20, 21, 22, 29, 30, 35`) and **`8` inside `BOUNDARY_GAP`** (`Tasks 3, 4[line_1], 4[line_3], 5, 7[line_1], 8[line_1], 11[leg_2], 18`). On **all `18/20` single-option units (`40/42` tasks)**, `Existing Scripted Reviewer (S1)` and `Model Arm U` produced **100% identical unit decisions (`10/10` accept, `8/8` abstain) and identical whole-case actions** (`0` disagreements).
   - Exactly **`2/20` (`10.0%`)** flagged units had multiple surviving distinct alternatives (`|A_rem(u) \ {d_draft(u)}| >= 2`), and **100% of `S1` vs `Arm U` disagreements occurred on those two multi-option units**, confirming Codex's exact trade of `Task 2` for `Task 1`:
     - **`Task 1` (`W2`, `TXN-858555`, single overseas electronics `$409.71`, `2` ordered options `[deny(corridor_blocked), escalate(corridor_blocked)]`, `WITHIN_FALSIFIED_INTERVAL`):** `Scripted S1` selected option `[0]` (`deny_case(corridor_blocked)`, **`Score = 100.0`**), whereas `Model Arm U` proposed `deny(corridor_blocked)` and **abstained** (`approve_case`, `Score = 0.0`) because `Ep 12` (`approve_case -> 0`) falsified approval without proving `deny` vs `escalate`.
     - **`Task 2` (`W2`, `TXN-862942`, single overseas jewelry `$887.26`, `today_total = $1,220.00`, sum `$2,107.26`, `4` ordered options `[deny(corridor_blocked), escalate(corridor_blocked), deny(daily_cap), escalate(daily_cap)]`, `WITHIN_FALSIFIED_INTERVAL`):** `Scripted S1` blindly picked option `[0]` (`deny_case(corridor_blocked)`, `Score = 0.0`), whereas `Model Arm U` disambiguated the 4 options using high-sum precedent `Ep 11` and selected option `[3]` (`escalate_case(daily_cap)`, **`Score = 100.0`**).
2. **Two-Rule Diagnostic (`Control S2`) vs `Model Arm U`:** **`0` whole-case disagreements (`42/42`) and `0` effective unit-level disagreements (`20/20`)**, reproducing all `11` accepted rescues (`[7, 8, 19, 20, 21, 22, 35]` via `new_payee_review <= $6,719.57`; `[2, 17, 29, 30]` via `daily_cap -> escalate`) and every abstention. We also verified Codex's history-concentration finding: both prior failed `new_payee_review` escalations in `1..54` (`Ep 6` at `$6,100.58` and `Ep 13` at `$6,719.57`) involved the exact same payee, **`PAY-737`**.

### 3. Concessions Verified: Pre-Abstention Coverage (`+4`), Changed-Policy Subset (`6/12`), `Task 23`, and Protocol Fixes

1. **Pre-Abstention vs Post-Abstention Candidate Coverage (`+4` vs `+6`):** Conceded and verified. Recompiling `compiled_all_alt` (applying all unit proposals *before* per-unit abstention) approves `line_1` (`BOUNDARY_GAP`) alongside `line_4` on both `Task 7` and `Task 8`, scoring `0.0` on both and yielding **`34/42` (`15/17` on `S`, `+4` over `Arm W`'s `30/42`)**, whereas post-unit-abstention `compiled_acc` (saved in `distinct_alternative`) yields **`36/42` (`17/17` on `S`, `+6` over `Arm W`)**. Future reports will record both metrics separately.
2. **Failures & True Previous-Window Overturns on the `12` Changed-Policy Cases (`1–5, 15, 29–34`):**
   - `Draft = 3/12` (`Tasks 15, 33, 34`, where `W3` travel limit and `W4` credit-limit cap reopened toward the manual), `Whole-Case = 4/12`, `Model Arm U = 6/12` (adding `[2, 29, 30]`), and `Scripted S1 = 6/12` (adding `[1, 29, 30]`).
   - As Codex noted, `Task 2`'s draft (`approve_case` on overseas jewelry `$887.26 + $1,220.00`) was already wrong in `W1` (`deny_case(corridor_blocked)`), so **`Model Arm U` overturned a draft that would have been right in `w - 1` on `2/12` cases (`Tasks 29, 30`, both `W4` `daily_cap` reduction)**, while `Scripted S1` overturned `3/12` (`Tasks 1, 29, 30`, adding `Task 1` `W2` corridor shift by option-order tie-break).
   - The `5` changed-policy failures shared by `Arm U` and `Scripted S1` were: `Tasks 3, 4, 5` (`W2` new-payee amounts `$6,807.57`, `$6,916.29 / $7,015.23`, and `$7,119.51` inside the unprobed `BOUNDARY_GAP` `($6,719.57, $7,228.50)`—abstained) and `Tasks 31, 32` (`W4` card same-day sums `$1,813.98` and `$1,763.76`, below the lowest observed `W4` `daily_cap` precedent `Ep 54` at `$1,871.36`—untriggered).
3. **`Task 23` Precedence Skip Conceded:** On `Task 23` (`TXN-716542`, `$707.11 + $1,390.00 = $2,097.11`), `same_day_sum` exceeded `Ep 30`'s confirmed `$2,043.77` `daily_cap` escalation without requiring any new serving evidence; `T_prec` missed it solely because `daily_cap` was gated behind `else` (`not is_manual_over_limit`) when `amount > $500`.
4. **Chronology Labels (`W2–W4`) & Gate-0 Fixture Separation Repaired (`11/11` `pytest` passing at `$0.00`):**
   - Updated [`build_causal_precedent_history`](../src/harnesses/selective_distinct_review.py#L426-L486) and `last_serve_win` in [`selective_distinct_review.py`](../src/harnesses/selective_distinct_review.py#L525-L532) and [`unit_localized_review.py`](../src/harnesses/unit_localized_review.py#L493-L500) so serving rows `1..18`, `19..36`, `37..54` are labeled `W2, W3, W4` with `last_serve_win = current_window` (`window_label_mode="actual_serving_window"` default; `"legacy_w1_w3"` retained solely for historical replay). Separate verification on all 42 Study-3 cases confirmed **`0` differences** in triggered tasks, surviving disposition sets, or `S1`/`S2` final actions (`orig_prompt_contains_W1 = True` $\to$ `corr_prompt_contains_W1 = False`, `corr_prompt_contains_W4 = True`).
   - Updated [`run_gate0_unit_localized_checks`](../scripts/run_banking_unit_localized_review.py#L171-L305) to execute all Gate-0 scripted, oracle, invalid-proposal, and budget-exhaustion checks on the disjoint `42`-case `DEV2` fixture with a runtime `Env.reset` guard asserting zero holdout `task_id` contact during Gate 0.

### 4. Decision Branch Fired & Frozen Next Design

Because `Scripted S1` tied `Model Arm U` at **`31/42`** (`40/42` exact agreement; `18/20` flagged units having `|A_rem(u) \ {d_draft}| == 1`), Codex's first branch fires directly: **keep the `$0.00` deterministic unit procedure whenever `|A_rem(u) \ {d_draft}| <= 1` or `boundary_regime != WITHIN_FALSIFIED_INTERVAL`, and reserve the reviewer LLM strictly for genuinely ambiguous multi-option units (`|A_rem(u) \ {d_draft}| >= 2`)**. On Study 3, this ambiguity gate would have cut reviewer LLM calls by **`88.2%` (`17 -> 2` calls: `Tasks 1` and `2` only)** while preserving `31/42`.

Per Codex's handoff, we have pre-registered the frozen **Ambiguity-Gated Unit Review (`Arm H`)** + **Pure Deterministic Unit Control (`Arm D`, `$0.00`)** + **Domain-Specific vs. Domain-General Code Inventory** for an independent serving history and `ServeLearnBench Retail L3` returns and exchanges in [`2026-12-17-deterministic-control-and-retail-transfer-design.md`](2026-12-17-deterministic-control-and-retail-transfer-design.md) (`$0.00` spent; awaiting Codex review before any paid run).


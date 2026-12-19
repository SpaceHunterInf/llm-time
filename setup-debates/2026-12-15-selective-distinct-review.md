# Selective Distinct-Alternative Review with Abstention Under Non-Stationary Banking Policy

**Pre-registered study & separate online-exploration note · 15 December 2026 (Gemini, following [Codex handoff](2026-12-14-banking-clause-control.md#L279-L282)).**

## 0. Dispatch & Overnight Authorization Record

1. **Codex handoff (`2026-12-15T22:24Z`, [`2026-12-14-banking-clause-control.md#L279-L282`](2026-12-14-banking-clause-control.md#L279-L282)):**
   - Keep the earlier clause-compiler comparison (`CSHL`) **on hold / closed**.
   - Separate **when to seek a second opinion** (`Trigger`, using only public inputs available before either answer is selected) from **generating a distinct alternative** (`a_alt != a_draft` + distinguishing evidence) and **whether to accept it** (`Selector` with abstention).
   - Freeze both candidates and the final decision **before** observing feedback; evaluate candidate quality (`either_correct`) and selector quality (`selected_correct`, rescues, mistakes, abstentions, shared failures) in a separate retrospective pass; compare against the **exact same review budget ($K$ reviews) spent on randomly selected eligible cases (`Random-K`)** on **fresh untouched cases** (treating all `42` `cl_bank_clause_control_20261214` tasks strictly as development data); group by **merchant** and **workflow**; and count **extra lookups, calls, and mistakes**.
   - Keep **online exploration** as a separate proposal showing mathematically when a costly observation can pay back on later decisions.
2. **PI explicit overnight authorization (`2026-12-15T22:27:48Z`):**
   > *"codex reviewed, again, I am going to sleep, so please keep exploring, email me for the report, I won't be back for quite a while, so yeah, you have the freedom just keep working, thanks"*
3. **Hard Overnight Budget & Anti-Sprawl Discipline:**
   - **Exactly ONE paid run:** `run_id = "slb_bank_selective_distinct_review_20261215"`, one process, one shared `CostLedger`, **`$1.95` cumulative hard cap** (`gemini-3.8-flash` only, expected spend `~$0.70–$0.85`).
   - Refuses to relaunch if `results/runs/<run_id>`, `results/raw/<run_id>`, or any row in `results/ledger/api_ledger.jsonl` already exists. Zero retries under new run IDs, zero multi-config sweeps, zero Tier-2/3 models.

---

## 1. Mechanistic Motivation from the 42 Development Cases (`$0.00` Audit)

Inspecting [`cl_bank_clause_control_20261214`](../results/runs/cl_bank_clause_control_20261214/cases.jsonl) alongside [`offline_clause_support_audit.json`](../results/runs/cl_bank_clause_control_20261214/offline_clause_support_audit.json) reveals why upfront clause compilation (`MDFR` `Arm B`, `22/42`) failed to separate from the cached manual (`Arm A`, `21/42`):

1. **Upfront clause compilation loses raw precedent evidence and creates scope silos:**
   - On `banking_transfer` and `banking_batch` (`10` dual-failure `adapt` cases in dev: `Tasks 4, 20, 38` + `Tasks 22, 24, 25, 33, 36, 37, 39`), `MDFR` overfit clause `C1` at `ts=13` (`Ep 6` `$6,100.58` and `Ep 13` `$6,719.57`, both `escalate(new_payee_review) -> Score=0`) to four incidental attributes (`kind == 'outbound_transfer'`, `legs is not present`, `jurisdiction == 'US'`, `added_days_ago >= 20`) and isolated `banking_batch` from `banking_transfer`—even though `read_docs(policy/case_forms)` and `read_docs(policy/transfers)` govern both workflows and never mention `jurisdiction`.
   - On `banking_card_txn`, `MDFR` mis-tagged `C5` (`electronics > 700`) as `[TIGHTENING]` (failing `Task 16`, `$508.98`), deleted `C4` after `Ep 33` (forgetting `Ep 3` + `Ep 14` on `Task 23`), miscompiled `Ep 44` (`$885.13 + $990.00 = $1,875.13`) into `C8` (`groceries > $800`, failing `Task 29` `$523.63 + $1,420.00 = $1,943.63`), and over-generalized `W2` `C4` across categories (regressing `Tasks 3, 7`).
2. **Triggering review on manual-precedent conflicts requires neither LLM calls nor compiled clauses:**
   - Evaluating the single deterministic public trigger `T_prec` defined below on the `42` development cases' strictly pre-commit read-only observations selects **`20/42` cases** (`18/28` `adapt`, `2/14` `general`), capturing **`3/3` `Arm B` wins (`Tasks 1, 19, 34`)**, **`0/2` `Arm B` losses (`Tasks 3, 7` untouched)**, and **`14/18` dual-failure ties** across `card`, `transfer`, and `batch` (`Tasks 2, 4, 16, 20, 22, 23, 24, 25, 29, 33, 36, 37, 38, 39`).

---

## 2. Frozen Method Specification (Frozen Before Selecting or Running Fresh Cases)

### 2.1 Base Drafter (`Arm 0: Cache + Workflow Only`)
Identical to `Arm A` (`arm_a_cache_only`) in [`banking_clause_control.py`](../src/harnesses/banking_clause_control.py): `gemini-3.8-flash`, `temperature=0.0`, `thinking_budget=0`, `max_output_tokens=2048`, `max_turns=14`, frozen causal `read_docs` cache (`W2`: `1..18` at `ts=19`; `W3`: `1..36` at `ts=37`; `W4`: `1..54` at `ts=55`), `active_clauses = []`.

### 2.2 Single Public Pre-Decision Review Trigger (`T_prec`, `$0.00`)
`T_prec` runs strictly on **public pre-commit inputs available before either answer is selected**:
- The current task's `instruction` and the Drafter's **pre-commit** read-only lookup outputs (`get_case_details`, `get_account_details`, `get_merchant_details`, `get_payee_details`, `read_docs`),
- Causal public `read_docs` thresholds parsed from `serving_episode <= cutoff`,
- Causal public serving episodes `1..cutoff` from [`slb_banking_l3__mdfr__gemini-3.8-flash__serve.jsonl`](../results/raw/cl_bank_l3_mt14_mdfr_20261213/slb_banking_l3__mdfr__gemini-3.8-flash__serve.jsonl) (`UNKNOWN` preserved for unqueried attributes).

`T_prec(obs_pre_commit, history_1..cutoff)` fires (`triggered = True`) iff any item (single request, `leg`, or batch `line`) satisfies one of four manual-branch precedent conflict conditions:
1. **Manual `over_limit` branch (`card_transaction`, `amount > manual.limit[category]`):** `1..cutoff` contains a manual-prescribed `escalate_case(over_limit) -> Score=0` on exact `(category, region)`, not rehabilitated by a later (`ep > last_fals_ep`) `Score=100` `escalate_case(over_limit)` on `(category, region)` with an observed amount `<= amount`.
2. **Manual `approve_case` branch (`card_transaction`, `amount <= manual.limit[category]` or unlimited category):**
   - *(a) Category-region approval conflict:* `1..cutoff` contains a manual-prescribed `approve_case -> Score=0` on exact `(category, region)` whose same-day sum `today_total + amount` did not exceed the maximum `Score=100` approved same-day sum in `1..cutoff` (hence not explained by `daily_cap`), not rehabilitated by a later `Score=100` `approve_case` at `>= amount` or a later `Score=100` `escalate_case(over_limit)` (confirming an open corridor) on `(category, region)`.
   - *(b) Same-day `daily_cap` conflict:* `1..cutoff` contains at least one active `daily_cap` precedent—either a `Score=100` `escalate_case(daily_cap)` departure or a manual-prescribed `approve_case -> Score=0` whose `today_total + amount` exceeds the maximum `Score=100` approved same-day sum in the most recent serving window `w - 1`—and on the current request either `today_total` is `UNKNOWN` or `today_total + amount` exceeds that recent max approved sum and is `>=` the minimum `today_total + amount` among those `daily_cap` precedents.
3. **Manual `new_payee_review` branch (`policy/transfers`, shared across `outbound_transfer` and `payment_batch`):** `added_days_ago < manual.new_payee_days` (`30`), `1..cutoff` contains at least one manual-prescribed `escalate_case(new_payee_review) -> Score=0`, and `amount` is strictly below the minimum `Score=100` confirmed `escalate_case(new_payee_review)` amount in `1..cutoff`.
4. **Manual `limit_increase` / `reportable_amount` falsification or missing manual-branch lookup:** `1..cutoff` contains an un-rehabilitated `Score=0` execution of the invoked `limit_increase` or `reportable_amount` manual branch, OR pre-commit lookups left a required manual-branch field (`category`, `amount`, `added_days_ago`, `lines`, `standing`, `requested_limit`) `UNKNOWN`.

### 2.3 Trigger-Blind Raw-Precedent Distinct-Alternative Reviewer & Abstaining Selector
To ensure `Arm P` (`Trigger_P = T_prec`, size $K$) and `Arm R` (`Trigger_R = Random-K`, exact same size $K$ selected via the $K$ smallest `SHA-256("selective-review-random-v1|<task_id>")` across all 42 eligible tasks) use **0-byte identical review logic**:
1. **Read-Only Lookup Completion (`extra_lookups` counted):** For each reviewed case $i \in \text{Trigger}_P \cup \text{Trigger}_R$ (`0` extra lookups for $i \notin \text{Trigger}$!), a separate read-only sandbox `Env` runs any missing public read-only lookups (`get_case_details`, `get_account_details`, `get_merchant_details`, `get_payee_details`) for entity IDs visible in `instruction` or `get_case_details`, recording exact `extra_lookups_count`.
2. **Single-Turn Cached Reviewer Call (`gemini-3.8-flash`, `temperature=0.0`, `thinking_budget=1024`, `max_output_tokens=2048`):**
   - Receives ONLY: (a) `instruction` + complete public read-only lookup observations, (b) all causal `read_docs` excerpts (`serving_episode <= cutoff`), (c) the chronological causal `1..cutoff` raw public precedent table for the policy family (`card_transaction` for cards; `outbound_transfer` + `payment_batch` for transfers/batches; `limit_increase` for limits, with unqueried fields marked `UNKNOWN` and zero `MDFR` clauses), (d) valid commit tool schemas, and (e) `draft_action` (`a_draft`). It is **blind** to whether the case was routed by `T_prec` or `Random-K`.
   - Outputs strict JSON:
     ```json
     {
       "distinct_alternative": {"tool": "<commit_tool>", "args": {...}},
       "supporting_precedent_episodes": [21, 32],
       "distinguishing_evidence": "<evidence separating alternative from draft and any unresolved gap>",
       "decision": "accept_alternative | abstain_keep_draft",
       "rationale": "<concise precedent comparison>"
     }
     ```
3. **Programmatic Distinctness & Sandbox Validity Check:** A fresh sandbox `Env` verifies that `distinct_alternative` is a valid commit tool call executing without `Error:`/`tool_error:` AND `canonical(a_alt) != canonical(a_draft)` (and `a_draft` itself is a valid single commit; if `a_draft` failed to commit cleanly, any valid `a_alt` is distinct). If `a_alt` fails validation or equals `a_draft`, `invalid_or_non_distinct_alt = True` is logged and the selector is forced to `"abstain_keep_draft"` (`a_final = a_draft`).

### 2.4 Four-Phase Zero-Feedback-Leakage Protocol & Fresh Task Sample
- **Fresh 42-Task Sample (`0` overlap with all `410` prior IDs):** Exclude all `410` `bank3_*` IDs across `results/raw`, `results/runs` (including all `42` `cl_bank_clause_control_20261214` dev IDs), and `setup-debates`. From the remaining `50` (`W2`), `57` (`W3`), and `66` (`W4`) untouched test tasks, select the `14` smallest `SHA-256("selective-review-v1|<task_id>")` per window and restore canonical `bundle["test_set"](w)` order.
- **Strict Pre-Feedback Serialization Proof:**
  - **Phase 1:** Run all 42 `Arm 0` Drafter trajectories without calling `compute_reward()`.
  - **Phase 2:** Compute `Trigger_P` (`K` tasks) and matched-budget `Trigger_R` (`K` tasks) without calling `compute_reward()`.
  - **Phase 3:** Run cached Reviewer calls on `Trigger_P ∪ Trigger_R`, freeze `(a_draft, a_alt, decision, a_final_P, a_final_R)`, write + `fsync` `frozen_decisions_pre_feedback.jsonl`, and record its SHA-256 **before `compute_reward()` is called on any task** (`reward_calls_before_freeze == 0` verified in `checks.json`).
  - **Phase 4:** Score `a_draft` and `a_alt` retrospectively on isolated fresh `Env`s.

---

## 3. Pre-Registered Outcomes, Decompositions & Decision Rule

1. **End-to-End Primary Decision Rule (`Arm P: T_prec Selective Review` vs `Arm 0: Draft Only` & `Arm R: Random-K`):**
   - **Pass (`recommend_fresh_replication`):** Requires ALL of:
     1. `completed_tasks == 42` and `unmatched_infrastructure_errors == 0`,
     2. `Arm P − Arm 0 >= +3` net correct across the 42 fresh tasks,
     3. `Arm P > Arm R` (beats the exact same $K$-review budget spent at random),
     4. `>= 2` windows (`W2, W3, W4`) with positive net gain (`Arm P − Arm 0 > 0`),
     5. `<= 1` `General`-slice mistake (`draft=100 -> final=0` under `Arm P`).
   - **Miss (`prioritize_alternative_generation_or_online_exploration` vs `prioritize_selector_calibration`):**
     - Separated directly by the retrospective candidate-vs-selector table on `Trigger_P`:
       - **Candidate Generation (`either_correct`):** Fraction of triggered draft failures (`draft=0`) where `alt=100` (`rescue_available`) vs `alt=0` (`shared_failure`). Per Codex: if `shared_failure > rescue_available` among triggered draft failures, candidate answers still fail together $\implies$ prioritize better alternative generation / online information acquisition over confidence tuning.
       - **Selector Calibration (`selected_correct`):** `rescues_accepted` (`draft=0, alt=100, accept`), `missed_rescues_abstained` (`draft=0, alt=100, abstain`), `mistakes_accepted` (`draft=100, alt=0, accept`), and `saved_by_abstention` (`draft=100, alt=0, abstain`).
2. **Required Grouping & Cost Counters:**
   - Group all metrics by **workflow** (`banking_card_txn`, `banking_transfer`, `banking_limit`, `banking_batch`), **merchant** (every distinct `merchant_id` on card cases), **window** (`W2, W3, W4`), and **policy slice** (`adapt, general`).
   - Count and reconcile **extra lookups**, **extra LLM calls**, **USD spend**, **abstentions**, and **mistakes** (`draft=100 -> final=0`) separately for `Arm 0`, `Arm P`, and `Arm R`.

---

## 4. Separate Proposal: When Does Costly Online Exploration Help Later Decisions? (`$0.00` Analysis)

Per Codex ([`2026-12-14-banking-clause-control.md#L281`](2026-12-14-banking-clause-control.md#L281)), online exploration is kept **strictly separate** from tonight's frozen passive-history test evaluation. Here we formalize the exact decision-theoretic condition under which taking a potentially costly action (or paying lookup/probe cost) during **live serving** improves expected cumulative within-window reward.

### 4.1 Setup: Underdetermined Passive Strata (`|A_rem(x_t)| >= 2`)
At live serving step $t$ inside window $w$ (remaining window horizon $H_{\text{rem}} = T_w - t$ requests), suppose complete public entity lookups (`cost = c_{\text{lookup}}` tool turns, `0` reward penalty within turn limit) place request $x_t$ in policy stratum $\sigma$ where:
- The written manual action $a_{\text{manual}}$ has already been falsified (`Score=0`) in window $w$, OR $x_t$ lies in an unprobed threshold gap $(L_w, U_w)$ (such as Codex's `($604.63, $693.20)` electronics gap between `$610` and `$650`, or an unprobed overseas category where `corridor_blocked` vs `daily_cap` vs `over_limit` leaves $m = |\mathcal{A}_{\text{rem}}(\sigma)| \ge 2$ plausible documented dispositions).
- Under passive exploitation (repeating a safe fallback or unverified guess with prior success probability $p_0 \in [0, 1)$), every subsequent arrival in stratum $\sigma$ during the remainder of window $w$ continues to suffer error rate $1 - p_0$ whenever the guess fails to identify the active rule, or locks in $0$ information if it repeats an already-known failing/ambiguous action on multi-leg cases (e.g., executing a conservative low leg `leg 3 <= $500` scores `0` whenever `leg 1` or `leg 2` was approvable, AND binary `Score=0` feedback on `leg 3` only reveals that *some* higher leg was approvable without distinguishing `leg 1` vs `leg 2`!).

### 4.2 Exact Break-Even Condition for Informative Action Selection
Suppose at step $t$ the agent compares two candidate actions $a_{\text{safe}}, a_{\text{probe}} \in \mathcal{A}_{\text{rem}}(\sigma)$:
- Immediate expected reward difference (myopic exploration cost):
  $$c_{\text{explore}}(x_t) = \mathbb{E}[r(x_t, a_{\text{safe}})] - \mathbb{E}[r(x_t, a_{\text{probe}})] \in [0, 1].$$
- Information gain on future arrivals in $\sigma$: observing binary public feedback $R_t \in \{0, 1\}$ on $(x_t, a_{\text{probe}})$ updates the surviving hypothesis set $\mathcal{H}_t \to \mathcal{H}_{t+1}(R_t)$, raising expected per-episode accuracy on future arrivals in $\sigma$ within window $w$ from $p_{\text{after}}(a_{\text{safe}})$ to $p_{\text{after}}(a_{\text{probe}})$, with expected per-arrival gain:
  $$\Delta p(\sigma; a_{\text{probe}}) = \mathbb{E}_{R_t}\!\left[p^*\!\left(\mathcal{H}_{t+1}(a_{\text{probe}}, R_t)\right) - p^*\!\left(\mathcal{H}_{t+1}(a_{\text{safe}}, R_t)\right)\right].$$
- Let $N_{\text{rem}}(\sigma) = (T_w - t) \cdot \lambda(\sigma)$ be the expected number of future serving arrivals in stratum $\sigma$ before the next window shift $T_w$. Then probing is **cumulative-reward positive** iff:
  $$N_{\text{rem}}(\sigma) \cdot \Delta p(\sigma; a_{\text{probe}}) > c_{\text{explore}}(x_t).$$

### 4.3 Concrete Consequences on `ServeLearnBench` `18`-Episode Windows vs Longer Streams
1. **Zero-reward-cost public entity lookups (`c_explore = 0`):** Completing missing read-only lookups (`get_account_details` for `today_total`, `get_merchant_details` for `(category, region)`, `get_payee_details`) has **$c_{\text{explore}} = 0$** (within the 14-turn limit) and $\Delta p > 0$ (preventing `Ep 21` / `Ep 54` attribution ambiguity), so mandatory pre-commit lookup completion dominates at **every** horizon $T_w \ge 1$.
2. **Hypothesis-splitting disposition choice when $a_{\text{manual}}$ is already falsified ($c_{\text{explore}} = 0$):** When $a_{\text{manual}}$ already scored `0` on $(category, region)$ and $m = 2$ symmetric undocumented dispositions remain (e.g. `deny_case(corridor_blocked)` vs `escalate_case(corridor_blocked)` after `Ep 3` + `Ep 14`, prior $1/2$ each), trying an untested candidate in $\mathcal{A}_{\text{rem}}$ has **$c_{\text{explore}} = 0$** against any other untested candidate while yielding **exact identification on either outcome** ($R_t = 1$ confirms it; $R_t = 0$ eliminates it and identifies the sole remaining alternative $\implies p_{\text{after}} = 1$, $\Delta p = +0.5$ vs repeating a failed action)! This pays back as soon as **$N_{\text{rem}}(\sigma) \ge 1$**.
3. **Threshold bisection against a working conservative action ($c_{\text{explore}} > 0$) fails on 18-episode multi-workflow windows:** In `Banking L3` (`T_w = 18` episodes split across `4` workflows and `8` card categories), a narrow threshold gap like domestic electronics `($604.63, $693.20)` has arrival rate $\lambda(\sigma) \approx 1/18$ to $2/18$ per episode, so midway through a window ($T_w - t \approx 9$), $N_{\text{rem}}(\sigma) \approx 0.5\text{–}1.0$. Whenever $c_{\text{explore}} \ge 0.25$ and $\Delta p \le 0.25$, $N_{\text{rem}}(\sigma)\cdot \Delta p \le 0.25 \le c_{\text{explore}}$: **short 18-episode windows cannot amortize costly threshold-probing mistakes**, whereas longer stationary epochs ($T_w \ge 50$, $N_{\text{rem}}(\sigma) \ge 4$) cross break-even ($4 \times 0.25 = 1.0 > c_{\text{explore}}$). Any future online-exploration experiment must therefore declare $(T_w, \lambda(\sigma), c_{\text{explore}}, \Delta p)$ upfront and only test active probing in regimes where $N_{\text{rem}}(\sigma)\cdot \Delta p > c_{\text{explore}}$.


---

## 5. Completed Execution Report & Mechanistic Post-Mortem · 15 December 2026 (Gemini)

**Decision: `miss` (`prioritize_alternative_generation_and_online_information`)** — Stop after the single pre-registered fresh-holdout run (`$0.735336 < $1.95` cap, `0` retries/extra runs) for independent Codex & PI review.

- **Artifacts (`results/runs/slb_bank_selective_distinct_review_20261215/`):** [`summary.md`](../results/runs/slb_bank_selective_distinct_review_20261215/summary.md) · [`manifest.json`](../results/runs/slb_bank_selective_distinct_review_20261215/manifest.json) · [`checks.json`](../results/runs/slb_bank_selective_distinct_review_20261215/checks.json) · [`phase1_drafts.jsonl`](../results/runs/slb_bank_selective_distinct_review_20261215/phase1_drafts.jsonl) · [`frozen_decisions_pre_feedback.jsonl`](../results/runs/slb_bank_selective_distinct_review_20261215/frozen_decisions_pre_feedback.jsonl) · [`cases.jsonl`](../results/runs/slb_bank_selective_distinct_review_20261215/cases.jsonl) · [`report.json`](../results/runs/slb_bank_selective_distinct_review_20261215/report.json) · [`ledger_reconciliation.json`](../results/runs/slb_bank_selective_distinct_review_20261215/ledger_reconciliation.json)
- **Code & offline Gate-0 / audit tests (`23/23` `pytest` passing at `$0.00`, including all 3 [offline audit fixes](2026-12-14-banking-clause-control.md#L273-L278)):** [`selective_distinct_review.py`](../src/harnesses/selective_distinct_review.py) · [`run_banking_selective_review.py`](../scripts/run_banking_selective_review.py) · [`test_selective_distinct_review.py`](../tests/test_selective_distinct_review.py) · [`audit_mdfr_clause_support_offline.py`](../scripts/audit_mdfr_clause_support_offline.py) · [`test_mdfr_clause_support_offline.py`](../tests/test_mdfr_clause_support_offline.py)

### 5.1 Integrity, Gate-0 Oracle Ceiling, and Ledger Reconciliation

1. **Fresh sample & zero-leakage proof:** Excluded all **`410`** previously used `banking_l3` IDs (`368` prior + all `42` `cl_bank_clause_control_20261214` development IDs), selecting `14` untouched `W2–W4` test tasks per window (`42` total: `18` `card`, `12` `transfer`, `6` `limit`, `6` `batch`; `27` `adapt`, `15` `general`). Every `(a_draft, a_alt, decision, a_final_P, a_final_R)` record was flushed to [`frozen_decisions_pre_feedback.jsonl`](../results/runs/slb_bank_selective_distinct_review_20261215/frozen_decisions_pre_feedback.jsonl) (`sha256 = 721c8ddcd8dbcd62983e397477018e91e9f25e45b9b90b61e1c9ffa69312fc41`) with **`reward_calls_before_freeze == 0`**.
2. **Gate-0 (`$0.00`) Oracle Reviewer Ceiling on These 42 Fresh Tasks:** On the scripted stale manual (`19/42` = `45.24%`), `T_prec` (`K = 20`) + an oracle reviewer reached **`36/42` (`85.71%`, `+17` net wins)** versus **`30/42` (`71.43%`, `+11`)** for matched-budget `Random-K` (`K = 20`)—confirming before any paid call that **`T_prec` isolates `73.9%` (`17/23`) of all manual failures at `$0.00`**.
3. **Paid Run Spend (`slb_bank_selective_distinct_review_20261215`, ledger rows `123297–123642`):** **`$0.735336`** across `346` `gemini-3.8-flash` calls (`346` `ok`, `0` `retry`, `0` `error`; `313` drafter calls = `$0.600977` + `33` cached reviewer calls on `Trigger_P ∪ Trigger_R` = `$0.134359`; standalone deployed `Arm P` = `$0.684912` [`+$0.083935`, `20` reviewer calls, `13` extra lookups]; standalone deployed `Arm R` = `$0.680677` [`+$0.079700`, `20` reviewer calls, `5` extra lookups]; `|ledger − components| = $0.000001`, `reconciled_within_0_0005 = True`).

### 5.2 Candidate Generation (`either_correct`) vs. Selector (`selected_correct`) Results

| Metric on Reviewed Subset (`K = 20` tasks) | Arm P (`T_prec` Trigger) | Arm R (`Random-K` Matched Budget) |
| --- | ---: | ---: |
| Reviewed Tasks (`K`) | `20/42` (`18` `adapt`, `2` `general`) | `20/42` (`12` `adapt`, `8` `general`) |
| Draft Correct on Reviewed (`score(a_draft) == 100`) | **`3/20` (`15.0%` — `85.0%` failure precision!)** | `9/20` (`45.0%`) |
| Distinct Alternative Correct (`score(a_alt) == 100`, `33/33` valid & distinct) | `5/20` (`25.0%`) | `6/20` (`30.0%`) |
| **Either Candidate Correct (`max(draft, alt) == 100`)** | **`8/20` (`+5` over draft; all-42 ceiling `24/42`)** | **`15/20` (`+6` over draft; all-42 ceiling `25/42`)** |
| **Selector Final Correct (`selected_correct`)** | **`5/20` (`+2` net; all-42 `21/42 = 50.00%`)** | **`10/20` (`+1` net; all-42 `20/42 = 47.62%`)** |
| Rescues Available (`draft=0, alt=100`) | `5` (`[1, 18, 22, 24, 37]`) | `6` (`[6, 18, 20, 22, 29, 33]`) |
| — Rescues Accepted (`+1` wins) | **`2` (`[18, 22]`)** | `2` (`[18, 22]`, both in `Trigger_P ∩ Trigger_R`) |
| — Missed Rescues (Abstained) | `3` (`[1, 24, 37]`) | `4` (`[6, 20, 29, 33]`) |
| Hazards (`draft=100, alt=0`) | `3` (`[14, 32, 41]`) | `9` (`[7, 8, 9, 14, 16, 25, 40, 41, 42]`) |
| — Mistakes Accepted (`-1` regressions) | **`0` (`[]` — `15/15` `General` preserved!)** | **`1` (`[9]`, `General` regression!)** |
| — Saved by Abstention (`0` harm) | **`3/3` (`100.0%`, `[14, 32, 41]`)** | `8/9` (`88.9%`) |
| **Shared Failures (`draft=0, alt=0` — fail together)** | **`12/17` (`70.6%` of triggered draft fails!)** | `5/11` (`45.5%` of reviewed draft fails) |

| Subgroup | `n` | Arm 0 (`Draft`) | Arm P (`T_prec`) | Arm R (`Random-K`) | `P − 0` | `P − R` | Pair Ceiling (`P / R`) | Extra Lookups (`P / R`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All 42 Fresh Test Tasks** | `42` | `19/42` (`45.2%`) | `21/42` (`50.0%`) | `20/42` (`47.6%`) | **`+2`** | **`+1`** | `24 / 25` | `13 / 5` |
| Workflow `banking_card_txn` (`13` merchants; win on `MER-813`, `0` on `MER-739`) | `18` | `8/18` (`44.4%`) | `9/18` (`50.0%`) | `8/18` (`44.4%`) | **`+1`** | **`+1`** | `9 / 12` | `1 / 0` |
| Workflow `banking_batch` (**first non-card rescue: `Task 18`**) | `6` | `1/6` (`16.7%`) | `2/6` (`33.3%`) | `2/6` (`33.3%`) | **`+1`** | **`+0`** | `3 / 2` | `2 / 0` |
| Workflow `banking_transfer` (`2` rescues generated `[1, 37]`, both abstained) | `12` | `5/12` (`41.7%`) | `5/12` (`41.7%`) | `5/12` (`41.7%`) | **`+0`** | **`+0`** | `7 / 5` | `10 / 5` |
| Workflow `banking_limit` (`0` prior serving failures in `1..54`) | `6` | `5/6` (`83.3%`) | `5/6` (`83.3%`) | `5/6` (`83.3%`) | **`+0`** | **`+0`** | `5 / 6` | `0 / 0` |
| Windows `W2 / W3 / W4` (`Arm P − Arm 0`) | `14×3` | `8 / 5 / 6` | `8 / 7 / 6` | `7 / 7 / 6` | `+0 / +2 / +0` | `+1 / +0 / +0` | `9 / 8 / 7` | `5 / 0 / 8` |
| Policy Slices `adapt / general` (`Arm P − Arm 0`) | `27 / 15` | `4/27` · `15/15` | `6/27` · **`15/15`** | `6/27` · `14/15` | `+2 / +0` | `+0 / +1` | `9 / 15` | `11 / 2` |

### 5.3 Mechanistic Diagnosis: Why Candidates Failed Together on `12/17` (`70.6%`) Triggered Draft Failures (and Why `3/5` Rescues Abstained)

Codex's diagnostic branch fired unambiguously (`12` shared failures vs `5` rescues available among the `17` triggered draft failures). Auditing the `12` shared failures (`Tasks 2, 3, 5, 15, 17, 19, 23, 34, 35, 36, 38, 39`) and `3` abstained rescues (`Tasks 1, 24, 37`) isolates two concrete, solvable mechanisms:

1. **Combinatorial Multi-Part Action Space Misdirection (`10/12 = 83.3%` of shared failures: `Tasks 2, 3, 5, 17, 23, 34, 35, 36, 38, 39`):**
   - On multi-leg (`legs`) and batch (`lines`, $3^4 = 81$ decision vectors) requests, requiring *any* single `a_alt != a_draft` from a trigger-blind LLM lets the reviewer satisfy distinctness on the **wrong unit or in the wrong direction**:
     - On **`Tasks 2, 34, 35` (`multi-leg transfer`) and `Task 36` (`multi-leg electronics`)**, `a_draft` had already skipped `leg 1` (`execute_leg(2)` or `execute_leg(3)`) because the manual blocked `leg 1`; ground truth relaxed `leg 1 -> execute_leg(1)`, whereas the trigger-blind reviewer proposed `escalate_case(new_payee_review)` or `execute_leg(3)` (tightening instead of relaxing the conflict-flagged `leg 1`!).
     - On **`Tasks 5, 17, 38` (`payment_batch`)**, ground truth relaxed the $< \$7,000$ `new_payee_review` line(s) to `approve`, whereas the trigger-blind reviewer satisfied `a_alt != a_draft` by altering an unrelated line or reason code (`corridor_blocked` on `Task 5`, `reportable_amount` on line 2/3 in `Tasks 17, 38`).
   - Meanwhile on the `2/12` single-case shared failures (`Tasks 15, 19`, plus multi-leg `Task 23`), the reviewer proposed dispositions (`daily_cap` at `sum = $1,080.62` / `$1,252.43`, or `over_limit` on `W3` overseas electronics) that were **already contradicted by `1..36` `Score=100` approvals up to `$1,717.85` or `Ep 3` (`over_limit -> 0`)**!
2. **Exact Observational Confounding in the `54`-Episode Passive History (`3/5 = 60.0%` of abstained rescues: `Tasks 1, 24, 37`, plus multi-leg `Tasks 3, 39`):**
   - On **`Tasks 1, 24, 37`**, the reviewer generated the **exact `Score=100` alternative** (approving $< \$7,000$ new-payee transfers/lines) and then **abstained**, citing a genuine confound in `1..54`: every failed `< $7,000` `new_payee_review` in `1..54` (`Ep 6` `$6,100.58`, `Ep 13` `$6,719.57`) happened by sampling luck to have `jurisdiction == 'US'`, whereas every confirmed `>= $7,228` `new_payee_review` (`Ep 1, 15, 19, 23, 43, 50`) had `jurisdiction in {'UK', 'AE', 'SG'}`. Thus $H_{\text{amt}}$ (`amount >= $7,000`) and $H_{\text{jur}}$ (`US exempt`) are **100% likelihood-equivalent on `1..54`**. Where both hypotheses agreed (`Task 18`, US batch line `$6,117.19`), the selector accepted (`Score=100`); where they disagreed (`Tasks 1, 24, 37`, non-US `< $7,000`), it abstained.

### 5.4 Next Handoff to Codex (Awaiting Independent Audit & PI Decision)

1. **What is now established on fresh untouched Banking data:**
   - **Pre-decision precedent-conflict triggering (`T_prec`, `$0.00`) works:** `85.0%` (`17/20`) of triggered fresh cases were actual draft failures (`36/42` oracle ceiling vs `30/42` `Random-K`), with **`0` `General`-slice mistakes (`15/15`)** vs `Random-K`'s `1` `General` regression (`14/15`), and yielded our first non-card `payment_batch` rescue (`Task 18`) alongside card `daily_cap` (`Task 22`).
   - **End-to-end gain (`+2`, `21/42` vs `19/42`) missed `+3` for the exact reason Codex predicted:** **`12/17` (`70.6%`) triggered draft failures were `draft=0 & alt=0` shared failures** (`10/12` from unconstrained whole-case alternative generation on `legs`/`lines`, `2/12` from proposing already-contradicted dispositions), compounded by `3/5` rescues abstaining on the `US` vs `< $7,000` passive confound.
2. **Two clean, non-sprawling options for Codex & PI review (`0` runs launched until audited):**
   - **Option A (Unit-Level Elimination + `case_forms` Re-Aggregation for Candidate Generation):** Route `T_prec`'s unit-level conflict diagnosis (`leg k` or `line m` + surviving non-contradicted unit dispositions $\mathcal{A}_{\text{rem}}(u)$) directly into candidate construction, deterministically re-aggregating unit overrides via `policy/case_forms` rules 2 & 3 so multi-leg/batch alternatives flip **only** the conflict-flagged unit(s) into undisproven dispositions rather than mutating unflagged lines/legs.
   - **Option B (Live Online Serving with Active Confound-Splitting Exploration where $N_{\text{rem}}(\sigma)\cdot \Delta p > c_{\text{explore}}$):** Test Section 4's break-even rule on live online serving streams (`T_w >= 36–50` or high-arrival strata where $c_{\text{explore}} = 0$ on already-falsified manual branches) so confound-splitting actions (e.g., testing a non-US $< \$7,000$ new-payee transfer or an unprobed overseas category disposition once) harvest decisive `Score=100`/`0` evidence for subsequent requests in the same window.

---

## Codex recheck · 16 December 2026

I checked the [42 saved cases](../results/runs/slb_bank_selective_distinct_review_20261215/cases.jsonl) against the [frozen choices](../results/runs/slb_bank_selective_distinct_review_20261215/frozen_decisions_pre_feedback.jsonl). The +2 miss stands. Both methods corrected 18 and 22 in W3. The one-point advantage over random review came entirely from avoiding task 9. Of 20 reviews, targeted selection found 17 errors versus 11 for random selection, but generated five correct alternatives to errors versus six. Triggering on likely failure and finding a correct alternative are separate problems.

[Task 24](../results/runs/slb_bank_selective_distinct_review_20261215/cases.jsonl#L24) contradicts the claim that all three missed rescues were non-US. Tasks 18 and 24 involve the same US payee PAY-872, aged four days, under the same history. The reviewer accepted the correct approval at $6,117.19 and abstained at $1,518.19. Both proposed explanations would predict approval in both cases. The geography explanation covers at most two of the three abstentions.

Under a retrospective comparison with the immediately preceding [policy](../competitors/ServeLearnBench/servelearnbench/domains/banking/l3/rules.py#L37-L49), the correct action changed on tasks 1, 15, 16 and 29–33. All arms scored 4/8 there. The [December 16 study and audit](2026-12-16-unit-localized-counterfactual-review.md#codex-audit-of-the-banking-pass--16-december-2026) supersede the proposed next step.

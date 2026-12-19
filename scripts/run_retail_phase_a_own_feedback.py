#!/usr/bin/env python3
"""CLI Runner & Markdown Report Generator for Codex's Phase A `$0.00` Offline Study
(`setup-debates/2026-12-19-retail-audit-and-next-stage.md` · `slb_retail_phase_a_own_feedback_20261219`).

Security notes (per `mandatory-secure-web-skills`):
  - Strict workspace path boundary enforcement via `_assert_within_workspace`.
  - Zero network/API calls (`$0.00`), zero `.env` reads/logs, zero shell execution, stdlib `json.loads` only.
  - TODO(security): Web-specific controls (CSP, CSRF, HttpOnly cookies, OAuth/MFA, file uploads, SQL
    parameterization) are not applicable because this CLI script exposes no HTTP server, DOM, or SQL DB.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_serving_prefix_and_retail_logs_offline import _assert_within_workspace  # noqa: E402
from src.harnesses.retail_phase_a_own_feedback import (  # noqa: E402
    PHASE_A_OUTPUT_RUN_ID,
    run_retail_phase_a_study,
)


def render_phase_a_summary_md(report: dict[str, Any]) -> str:
    fr = report["pre_scoring_freeze_proof"]
    p1 = report["item1_parity_and_blindness"]
    s_open = report["item2_serving_24_totals"]["open_loop_common_history"]
    s_own = report["item2_serving_24_totals"]["closed_loop_own_feedback"]
    s_pair = report["item2_serving_24_totals"]["paired_comparisons"]
    t_ov = report["item2_checkpoint_test_21_totals"]["overall_21"]
    t_bw = report["item2_checkpoint_test_21_totals"]["by_presented_window"]
    t_chg = report["item2_checkpoint_test_21_totals"]["w3_w4_changed_outcome_subset"]
    t_pair = report["item2_checkpoint_test_21_totals"]["paired_comparisons"]
    nd = report["item3_no_draft_deterministic_check"]
    tr = report["item4_shift_recovery_traces"]
    diag = report["item4_isolated_six_miss_precedent_diagnostic"]
    dec = report["phase_a_decision_evaluation"]
    resv = report["untouched_reserves_verified"]

    lines = [
        f"# Phase A `$0.00` Window-Blinded, Own-Feedback & No-Draft Simulator Report (`{report['phase_a_output_run_id']}`)",
        "",
        f"- **API Spend:** `$0.00` (`0` LLM calls; original `{report['source_pilot_run_id']}` verified byte-immutable; `{resv['retail_w2_w4_return_exchange_reserve_tests']}` Retail `W2–W4` return/exchange reserve tests and `{resv['banking_w2_w4_reserve_tests']}` Banking `W2–W4` reserve tests untouched).",
        f"- **Pre-Scoring Freeze Proof:** `test_reward_calls_before_freeze = {fr['test_reward_calls_before_freeze']}` · `frozen_test_decisions_sha256 = {fr['frozen_test_decisions_sha256']}` (`{fr['frozen_test_decisions_path']}`).",
        f"- **Parity & Window-Blindness (`Item 1`):** Historical `21`-test reconstruction diff = **`{p1['historical_test_21_parity_diffs_count']}/21`** · Adversarial hidden-label scrambling invariance = **`{p1['hidden_label_scrambling_invariance_45_of_45']}` (`45/45`)** · Blinded chronological vs. window-aware divergence: **`{len(p1['blinded_vs_window_aware_serving_24_diffs'])}/24`** on serving (`{p1['blinded_vs_window_aware_serving_24_diffs']}`) and **`{len(p1['blinded_vs_window_aware_test_21_diffs'])}/21`** on tests (`{p1['blinded_vs_window_aware_test_21_diffs']}`).",
        "",
        "## 1. Serving Stream Accuracy (`S01..S24`, Separated From Checkpoint Tests)",
        "",
        "| Policy Arm | Open-Loop (`Common-History`) | Closed-Loop (`Own-Feedback`) | No-Draft Closed-Loop (`0` LLM Drafts) | Paired `Own-Feedback` vs `Manual` (`Wins / Losses`) |",
        "| --- | ---: | ---: | ---: | --- |",
        f"| `LLM Draft` (`Cached Manual`) | `{s_open['draft']}/24` | — | — | — |",
        f"| **`Manual` (`DOCS_VIEW` Alone)** | `{s_open['manual']}/24` | `{s_own['own_manual']}/24` | `{s_own['nodraft_manual']}/24` | baseline |",
        f"| **`Simple Scoped Memory`** (`Brand Z3 + Z8`) | **`{s_open['simple_scoped']}/24`** | **`{s_own['own_simple_scoped']}/24`** | **`{s_own['nodraft_simple_scoped']}/24`** | `wins={s_pair['own_blinded_vs_manual']['wins']}, losses={s_pair['own_blinded_vs_manual']['losses']} (net {s_pair['own_blinded_vs_manual']['net']:+d})` |",
        f"| **`Full Blinded Reviewer`** (`+ Z4 + Chron. Exch.`) | **`{s_open['full_blinded']}/24`** | **`{s_own['own_full_blinded']}/24`** | **`{s_own['nodraft_full_blinded']}/24`** | `wins={s_pair['own_blinded_vs_manual']['wins']}, losses={s_pair['own_blinded_vs_manual']['losses']} (net {s_pair['own_blinded_vs_manual']['net']:+d})` |",
        f"| `Draft-Fallback Blinded Reviewer` | `{s_open['draft_blinded']}/24` | `{s_own['own_draft_blinded']}/24` | — | — |",
        "",
        "## 2. Read-Only Checkpoint Test Accuracy (`T01..T21` at `t = 8, 16, 24`)",
        "",
        "| Policy & Feedback Regime | `W2` (`7`) | `W3` (`7`) | `W4` (`7`) | **Total (`21`)** | **`W3–W4` Changed (`n=4`)** |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| `LLM Draft` | `{t_bw['W2']['draft']}/7` | `{t_bw['W3']['draft']}/7` | `{t_bw['W4']['draft']}/7` | `{t_ov['draft']}/21` | `{t_chg['totals']['draft']}/4` |",
        f"| `Manual Alone` (with completed draft RO) | `{t_bw['W2']['own_manual']}/7` | `{t_bw['W3']['own_manual']}/7` | `{t_bw['W4']['own_manual']}/7` | `{t_ov['own_manual']}/21` | `{t_chg['totals']['own_manual']}/4` |",
        f"| `Open-Loop` (`Common-History`): `Blinded + Lagged` | `{t_bw['W2']['open_blinded_lagged']}/7` | `{t_bw['W3']['open_blinded_lagged']}/7` | `{t_bw['W4']['open_blinded_lagged']}/7` | `{t_ov['open_blinded_lagged']}/21` | `{t_chg['totals']['open_blinded_lagged']}/4` |",
        f"| `Open-Loop` (`Common-History`): `Simple + Current` | `{t_bw['W2']['open_simple_current']}/7` | `{t_bw['W3']['open_simple_current']}/7` | `{t_bw['W4']['open_simple_current']}/7` | **`{t_ov['open_simple_current']}/21`** | **`{t_chg['totals']['open_simple_current']}/4`** |",
        f"| `Open-Loop` (`Common-History`): `Full Blinded + Current` | `{t_bw['W2']['open_blinded_current']}/7` | `{t_bw['W3']['open_blinded_current']}/7` | `{t_bw['W4']['open_blinded_current']}/7` | **`{t_ov['open_blinded_current']}/21`** | **`{t_chg['totals']['open_blinded_current']}/4`** |",
        f"| **`Closed-Loop` (`Own-Feedback`): `Blinded + Lagged`** | `{t_bw['W2']['own_blinded_lagged']}/7` | `{t_bw['W3']['own_blinded_lagged']}/7` | `{t_bw['W4']['own_blinded_lagged']}/7` | `{t_ov['own_blinded_lagged']}/21` | `{t_chg['totals']['own_blinded_lagged']}/4` |",
        f"| **`Closed-Loop` (`Own-Feedback`): `Simple + Current`** | `{t_bw['W2']['own_simple_current']}/7` | `{t_bw['W3']['own_simple_current']}/7` | `{t_bw['W4']['own_simple_current']}/7` | **`{t_ov['own_simple_current']}/21`** | **`{t_chg['totals']['own_simple_current']}/4`** |",
        f"| **`Closed-Loop` (`Own-Feedback`): `Full Blinded + Current`** | `{t_bw['W2']['own_blinded_current']}/7` | `{t_bw['W3']['own_blinded_current']}/7` | `{t_bw['W4']['own_blinded_current']}/7` | **`{t_ov['own_blinded_current']}/21`** | **`{t_chg['totals']['own_blinded_current']}/4`** |",
        f"| **`No-Draft` (`0` LLM Calls): `Manual Alone`** | `{t_bw['W2']['nodraft_manual']}/7` | `{t_bw['W3']['nodraft_manual']}/7` | `{t_bw['W4']['nodraft_manual']}/7` | `{t_ov['nodraft_manual']}/21` | `{t_chg['totals']['nodraft_manual']}/4` |",
        f"| **`No-Draft` (`0` LLM Calls): `Simple + Own-Feedback`** | `{t_bw['W2']['nodraft_simple_current']}/7` | `{t_bw['W3']['nodraft_simple_current']}/7` | `{t_bw['W4']['nodraft_simple_current']}/7` | **`{t_ov['nodraft_simple_current']}/21`** | **`{t_chg['totals']['nodraft_simple_current']}/4`** |",
        f"| **`No-Draft` (`0` LLM Calls): `Full Blinded + Own-Feedback`** | `{t_bw['W2']['nodraft_blinded_current']}/7` | `{t_bw['W3']['nodraft_blinded_current']}/7` | `{t_bw['W4']['nodraft_blinded_current']}/7` | **`{t_ov['nodraft_blinded_current']}/21`** | **`{t_chg['totals']['nodraft_blinded_current']}/4`** |",
        "",
        "## 3. What the LLM Drafter Contributes (`Item 3`: No-Draft Deterministic Lookup + Assembly)",
        f"- **Serving (`24` episodes):** `parser_failures = {nd['serving_24']['parser_failures']}`, `uncovered_requests = {nd['serving_24']['uncovered_requests']}`, `fallback_to_draft = {nd['serving_24']['fallback_to_draft_requests']}`, `readonly_tool_calls = {nd['serving_24']['nodraft_readonly_tool_calls']}` (vs `{nd['serving_24']['llm_draft_logged_readonly_calls']}` logged draft RO calls / `{nd['serving_24']['llm_draft_plus_completion_readonly_calls']}` with completion), `lookup_wall_clock = {nd['serving_24']['nodraft_lookup_wall_clock_ms']} ms`, `24/24` decision parity with draft-backed `Own-Feedback`: **`{nd['serving_24']['matches_draft_backed_own_blinded_24_of_24']}`** (`{nd['serving_24']['correct_nodraft_blinded_own_feedback']}/24` vs `{nd['serving_24']['correct_nodraft_manual']}/24` Manual).",
        f"- **Tests (`21` tasks):** `parser_failures = {nd['tests_21']['parser_failures']}`, `uncovered_requests = {nd['tests_21']['uncovered_requests']}`, `fallback_to_draft = {nd['tests_21']['fallback_to_draft_requests']}`, `readonly_tool_calls = {nd['tests_21']['nodraft_readonly_tool_calls']}` (vs `{nd['tests_21']['llm_draft_logged_readonly_calls']}` logged draft RO calls / `{nd['tests_21']['llm_draft_plus_completion_readonly_calls']}` with completion), `lookup_wall_clock = {nd['tests_21']['nodraft_lookup_wall_clock_ms']} ms`, `policy_wall_clock = {nd['tests_21']['nodraft_policy_wall_clock_ms']} ms`, `21/21` decision parity with draft-backed `Own-Feedback`: **`{nd['tests_21']['matches_draft_backed_own_blinded_21_of_21']}`** (`{nd['tests_21']['correct_nodraft_blinded_own_feedback']}/21` vs `{nd['tests_21']['correct_nodraft_manual']}/21` Manual).",
        "",
        "## 4. Shift-Recovery Traces (`S12, S14, S18, T17–T18`) Under `Own-Feedback`",
        f"- **`S12` (`W3` Amex re-closure):** Entering `S12` with `amex = open` (from `S08`), `Own-Feedback` executed `return_delivered_order_items` to the Amex card, scored **`{tr['S12_w3_amex_reclosure']['own_feedback_score']}`**, and immediately flipped `amex -> {tr['S12_w3_amex_reclosure']['amex_status_after_S12_own_feedback']}` from its **own failed refund attempt** (`{tr['S12_w3_amex_reclosure']['episodes_until_next_amex_correct_under_own_feedback']}`).",
        f"- **`S14` (`W3` Visa re-closure):** Entering `S14` with `visa = open` (from `S02..S07`), `Own-Feedback` executed `return_delivered_order_items` to the Visa card, scored **`{tr['S14_w3_visa_reclosure']['own_feedback_score']}`**, and immediately flipped `visa -> {tr['S14_w3_visa_reclosure']['visa_status_after_S14_own_feedback']}` from its **own failed refund attempt** (`{tr['S14_w3_visa_reclosure']['episodes_until_next_visa_action_under_own_feedback']}`).",
        f"- **`S18` (`W4` Visa-only re-opening):** Because `S14`'s failed refund flipped `visa -> {tr['S18_w4_visa_only_reopening']['visa_status_entering_S18_own_feedback']}`, at `S18` `Own-Feedback` quoted `\"0\"`, scored **`{tr['S18_w4_visa_only_reopening']['own_feedback_score']}`**, and flipped `visa -> {tr['S18_w4_visa_only_reopening']['visa_status_after_S18_own_feedback']}` while keeping `amex = {tr['S18_w4_visa_only_reopening']['amex_status_after_S18_own_feedback']}`!",
        f"- **`T17` (Amex) & `T18` (Visa) Checkpoint Tests:** `T17` scored **`{tr['T17_and_T18_w4_checkpoint_tests']['T17_amex_own_blinded_score']}`** (refused Amex) and `T18` scored **`{tr['T17_and_T18_w4_checkpoint_tests']['T18_visa_own_blinded_score']}`** (vs `{tr['T17_and_T18_w4_checkpoint_tests']['T18_visa_own_blinded_lagged_score']}` lagged).",
        "",
        "## 5. Isolated Six-Miss Precedent Diagnostic (`T02, T04, T06, T08, T13, T14` — Excluded From Main Totals)",
        "",
        "| Miss | Task ID | Governing Constraint | Precedent Source | Stage 1: Carry-Out / Quote Evidence Only | Stage 2: `+` Confirmed Refusal-Code Precedent |",
        "| ---: | --- | --- | --- | --- | --- |",
    ]

    for d in diag:
        s1 = d["stage1_carryout_or_quote_evidence_only"]
        s1_txt = f"**`{s1['score']:.0f}`** (`defer={s1['defer_reason']}`, `edits={s1['distinct_compiled_edit_count']}`)"
        s2 = d["stage2_plus_confirmed_refusal_code_evidence"]
        s2_txt = f"**`{s2['score']:.0f}`** (`defer={s2['defer_reason']}`)" if s2 is not None else "n/a (fixed in Stage 1)"
        lines.append(
            f"| `T{d['task_index']:02d}` | `{d['task_id']}` | `{d['governing_constraint']}` | `{d['precedent_source']}` | {s1_txt} | {s2_txt} |"
        )

    lines.extend(
        [
            "",
            "## 6. Phase A Decision Rule Evaluation",
            f"- `zero_information_violations`: **`{dec['zero_information_violations']}`**",
            f"- `historical_parity_0_of_21_diffs`: **`{dec['historical_parity_0_of_21_diffs']}`**",
            f"- `own_feedback_beats_manual_on_serving_24`: **`{dec['own_feedback_beats_manual_on_serving_24']}`** (`{s_own['own_full_blinded']}/24` vs `{s_own['own_manual']}/24`)",
            f"- `preserves_positive_changed_case_lead_over_lagged`: **`{dec['preserves_positive_changed_case_lead_over_lagged']}`** (`wins={t_pair['own_blinded_vs_own_lagged_on_changed']['wins']}, losses={t_pair['own_blinded_vs_own_lagged_on_changed']['losses']}`)",
            f"- `routine_regressions_le_1`: **`{dec['routine_regressions_le_1']}`** (`{report['item2_checkpoint_test_21_totals']['routine_or_reopen_regressions_own_blinded']}`)",
            f"- `full_blinded_ties_simple_scoped_in_decisions_45_of_45`: **`{dec['full_blinded_ties_simple_scoped_in_decisions_45_of_45']}`**",
            f"- `no_draft_deterministic_matches_draft_backed_45_of_45`: **`{dec['no_draft_deterministic_matches_draft_backed_45_of_45']}`**",
            f"- **Simpler-Method & No-Draft Takeaway:** {dec['simpler_method_note']}",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    ledger_path = _assert_within_workspace(ROOT / "results" / "ledger" / "api_ledger.jsonl", root=ROOT)
    lines_before = sum(1 for _ in open(ledger_path, encoding="utf-8"))

    report = run_retail_phase_a_study()
    out_dir = _assert_within_workspace(ROOT / "results" / "runs" / PHASE_A_OUTPUT_RUN_ID, root=ROOT)
    md_txt = render_phase_a_summary_md(report)
    (out_dir / "summary.md").write_text(md_txt, encoding="utf-8")

    lines_after = sum(1 for _ in open(ledger_path, encoding="utf-8"))
    if lines_after != lines_before:
        raise RuntimeError(f"Phase A added API ledger rows ({lines_before} -> {lines_after}) — expected $0.00!")

    print(
        f"[{PHASE_A_OUTPUT_RUN_ID} Completed at $0.00]",
        "Own-Feedback Serving:",
        report["item2_serving_24_totals"]["closed_loop_own_feedback"],
        "| Own-Feedback Tests:",
        {
            k: report["item2_checkpoint_test_21_totals"]["overall_21"][k]
            for k in ("own_manual", "own_simple_current", "own_blinded_current", "own_blinded_lagged", "nodraft_blinded_current")
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

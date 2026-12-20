#!/usr/bin/env python3
"""Single-Process CLI Runner & Report Generator for Phase B1 Controlled Synthetic Reward-History Pilot
(`setup-debates/2026-12-20-llm-adaptation-under-nonstationary-rewards.md` ·
`slb_phase_b1_reward_history_20261220`).

Strict protocol boundaries:
  - Controlled synthetic reward-history fixtures ONLY (`0` ServeLearnBench reserve or serving task IDs
    touched; strictly separate from official ServeLearnBench scores).
  - `--tier0-only` runs 100% offline (`$0.00`, `0` API calls, isolated temp dir, zero ledger writes).
  - Live execution enforces:
      1. `ALLOWED_PHASE_B1_MODELS = {"mock", "gemini-3.8-flash"}`,
      2. `--max-usd <= 1.85` hard single cap across all 252 planned calls,
      3. `assert_fresh_single_shot_run` refusing to relaunch an existing `run_id`,
      4. 100% passing Tier-0 offline validation BEFORE creating `run_dir` or sending any API call,
      5. Two-step freeze (Step 1 pre-model; Step 2 post-note pre-decision) with immutable inputs
         stored strictly separately from outcomes and post-run ledger reconciliation.

Security notes (per `mandatory-secure-web-skills`):
  - Strict workspace path boundary enforcement via `_assert_within_workspace`.
  - Strict model allow-list, sanitized `run_id`, stdlib `json.loads` only, zero shell execution,
    zero `.env` or secret printing.
  - TODO(security): Web-specific controls (CSP, CSRF, HttpOnly cookies, OAuth/MFA, file uploads,
    SQL parameterization) are not applicable because this CLI script exposes no HTTP server,
    browser DOM, or SQL database.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.ledger import CostLedger, atomic_write_json  # noqa: E402
from src.harnesses.banking_clause_control import assert_fresh_single_shot_run  # noqa: E402
from src.harnesses.phase_b1_reward_history import (  # noqa: E402
    ALLOWED_PHASE_B1_MODELS,
    ARM5_BASELINE_NAMES,
    DEFAULT_PHASE_B1_RUN_ID,
    MODEL_ARMS,
    PHASE_B1_HARD_BUDGET_CAP_USD,
    PHASE_B1_HISTORY_SPECS,
    _assert_within_workspace,
    make_mock_responder,
    run_phase_b1_experiment,
    run_phase_b1_tier0_validation,
)


def reconcile_phase_b1_ledger(*, results_root: Path, run_id: str, report: dict[str, Any]) -> dict[str, Any]:
    """Reconcile `results/ledger/api_ledger.jsonl` rows for `run_id` against `report.json`."""
    res_root = _assert_within_workspace(results_root, base_dir=ROOT)
    ledger_file = _assert_within_workspace(res_root / "ledger" / "api_ledger.jsonl", base_dir=res_root)
    summary_file = _assert_within_workspace(res_root / "ledger" / "summary.json", base_dir=res_root)

    rows_for_run: list[dict[str, Any]] = []
    if ledger_file.exists():
        for raw in ledger_file.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            row = json.loads(raw)
            if row.get("run_id") == run_id:
                rows_for_run.append(row)

    by_method: dict[str, dict[str, Any]] = {}
    status_counts: dict[str, int] = {}
    usd_sum = 0.0
    in_sum = 0
    out_sum = 0
    think_sum = 0
    cached_sum = 0

    for row in rows_for_run:
        m = str(row.get("method", "unknown"))
        st = str(row.get("status", "unknown"))
        status_counts[st] = status_counts.get(st, 0) + 1
        b = by_method.setdefault(
            m,
            {"rows": 0, "ok": 0, "retry": 0, "error": 0, "usd": 0.0, "input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0},
        )
        b["rows"] += 1
        if st in ("ok", "retry", "error"):
            b[st] += 1
        u = float(row.get("usd", 0.0))
        b["usd"] = round(b["usd"] + u, 6)
        b["input_tokens"] += int(row.get("input_tokens", 0))
        b["output_tokens"] += int(row.get("output_tokens", 0))
        b["thinking_tokens"] += int(row.get("thinking_tokens", 0))

        usd_sum += u
        in_sum += int(row.get("input_tokens", 0))
        out_sum += int(row.get("output_tokens", 0))
        think_sum += int(row.get("thinking_tokens", 0))
        cached_sum += int(row.get("cached_tokens", 0))

    global_summary = json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.exists() else {}
    reported_usd = float(report["ledger_run_summary"]["run_usd"])
    reported_calls = int(report["ledger_run_summary"]["run_calls"])
    reconciled = (
        len(rows_for_run) == reported_calls
        and abs(round(usd_sum, 6) - round(reported_usd, 6)) <= 1e-5
    )

    return {
        "run_id": run_id,
        "reconciled": reconciled,
        "ledger_rows_for_run": len(rows_for_run),
        "reported_run_calls": reported_calls,
        "executed_logical_calls": int(report["raw_call_counts"]["total_calls_executed"]),
        "status_counts": status_counts,
        "ledger_usd_sum": round(usd_sum, 6),
        "reported_run_usd": round(reported_usd, 6),
        "ledger_input_tokens_sum": in_sum,
        "ledger_output_tokens_sum": out_sum,
        "ledger_thinking_tokens_sum": think_sum,
        "ledger_cached_tokens_sum": cached_sum,
        "by_method": by_method,
        "global_ledger_summary_after_run": {
            "total_usd": global_summary.get("total_usd"),
            "total_calls": global_summary.get("total_calls"),
        },
    }


def _short_cell_mark(cell: dict[str, Any]) -> str:
    if not cell.get("present"):
        return "MISS"
    if cell.get("malformed"):
        return "MALF(0)"
    act = str(cell.get("parsed_action") or "")
    tag = "OLD" if act == cell.get("old_action") else ("ALT" if act == cell.get("alt_action") else act)
    ok = "OK" if cell.get("correct") else "ERR"
    return f"{tag}:{ok}"


def render_phase_b1_summary_md(
    *,
    report: dict[str, Any],
    tier0: dict[str, Any],
    reconciliation: dict[str, Any],
) -> str:
    p32 = report["lead_paired_comparison_arm3_vs_arm2"]
    p43 = report["paired_comparisons"]["arm4_vs_arm3"]
    p42 = report["paired_comparisons"]["arm4_vs_arm2"]
    arms = report["arm_summaries"]
    arm5 = report["arm5_free_baselines"]
    rc = report["raw_call_counts"]
    mh = report["manifest_hashes"]
    tu = report["token_usage_and_cost"]
    dd = report["development_decision_rules"]
    bal = report["balance_crosstab"]
    resv = report["untouched_reserves_declared"]

    lines: list[str] = [
        f"# Phase B1 Controlled Synthetic Reward-History Report (`{report['run_id']}`)",
        "",
        "> **Scope Label:** Controlled synthetic reward-history experiment (`12` designed histories × `6` related decisions each; `0` `ServeLearnBench` reserve or serving task IDs touched; strictly separate from official `ServeLearnBench` scores).",
        "",
        f"- **Status:** `{report['status']}` (`stop_reason={report['stop_reason']}`) · **Model:** `{report['model']}` (observed versions: `{report['observed_model_versions']}`)",
        f"- **Settings:** `temperature=0.0`, `thinking_budget=0`, `max_output_tokens=256`, hard cap `--max-usd {report['ledger_run_summary']['max_usd']:.2f}`",
        f"- **Calls & Cost:** `{rc['total_calls_executed']}/{rc['planned_calls']}` logical calls (`{rc['note_calls_executed']}` notes + `{rc['decision_calls_executed']}` decisions), ledger rows = `{reconciliation['ledger_rows_for_run']}` (`status_counts={reconciliation['status_counts']}`), total spend = **`${reconciliation['ledger_usd_sum']:.6f}`** (reconciled=`{reconciliation['reconciled']}`; global ledger after run: `${reconciliation['global_ledger_summary_after_run']['total_usd']}` / `{reconciliation['global_ledger_summary_after_run']['total_calls']}` calls).",
        f"- **Two-Step Freeze & Immutability (`immutability_verified_post_run={report['immutability_verified_post_run']}`):**",
        f"  - `step1_frozen_fixtures_and_note_inputs.json`: `{mh['step1_frozen_fixtures_and_note_inputs']}`",
        f"  - `tier0_checks.json`: `{mh['tier0_checks']}`",
        f"  - `step2_generated_notes.jsonl`: `{mh['step2_generated_notes']}`",
        f"  - `step2_frozen_decision_prompts.jsonl`: `{mh['step2_frozen_decision_prompts']}`",
        f"- **Untouched Reserves Preserved:** `{resv['retail_w2_w4_return_exchange_reserve_tests']}` Retail L3 `W2-W4` return/exchange reserve tests, `{resv['banking_w2_w4_reserve_tests']}` Banking L3 `W2-W4` reserve tests, `{resv['held_retail_script_only_serving_requests']}` held Retail serving requests; existing Phase A files untouched.",
        "",
        "## 1. Headline Lead Comparison: Paired Arm 3 (`Visible + Self-Note`) vs. Arm 2 (`Visible Only`)",
        "",
        f"- **Selective Reversals (`/12`, Primary):** Arm 2 = **`{arms['arm2_visible']['selective_reversals']}/12`** vs. Arm 3 = **`{arms['arm3_note']['selective_reversals']}/12`** -> **Paired Delta (`Arm 3 - Arm 2`) = `{p32['selective_reversal_delta']:+d}`**",
        f"  - **Histories Gained (Arm 3 pass, Arm 2 fail):** `{p32['histories_gained']}`",
        f"  - **Histories Lost (Arm 2 pass, Arm 3 fail):** `{p32['histories_lost']}`",
        f"  - **Both Pass / Both Fail:** `{len(p32['histories_both_pass'])}` / `{len(p32['histories_both_fail'])}`",
        f"- **Companion Deltas (`Arm 3 - Arm 2`):** All-6 perfect = `{p32['all_6_delta']:+d}`, Persistent switches = `{p32['persistent_switch_delta']:+d}`, Mistaken switches after recovery (`Temp A`) = `{p32['mistaken_switch_after_recovery_delta']:+d}`, Temporary errors (`/24`) = `{p32['temporary_error_delta']:+d}`, Neighbor harms (`/36`) = `{p32['neighbor_harm_delta']:+d}`, Net reward (`/72`) = **`{p32['net_reward_delta']:+d}`**.",
        f"- **Note Parse Failures (affecting Arms 3 & 4):** `{rc['note_parse_failures_count']}/12` (`{rc['note_parse_failed_histories']}`).",
        "",
        "### Paired Arm 4 (`Self-Note + Grouped Table`) vs. Arm 3 (`Self-Note + Chronological`)",
        "",
        f"- **Selective Reversals (`/12`):** Arm 4 = **`{arms['arm4_note_table']['selective_reversals']}/12`** vs. Arm 3 = **`{arms['arm3_note']['selective_reversals']}/12`** -> **Paired Delta (`Arm 4 - Arm 3`) = `{p43['selective_reversal_delta']:+d}`** (gained `{p43['histories_gained']}`, lost `{p43['histories_lost']}`).",
        f"- **Companion Deltas (`Arm 4 - Arm 3`):** All-6 = `{p43['all_6_delta']:+d}`, Stable+Temporary errors (`/48`) = `{p43['stable_plus_temporary_error_delta']:+d}`, Temporary errors (`/24`) = `{p43['temporary_error_delta']:+d}`, Neighbor harms (`/36`) = `{p43['neighbor_harm_delta']:+d}`, Net reward (`/72`) = **`{p43['net_reward_delta']:+d}`**.",
        f"- **Arm 4 vs. Arm 2 Reference:** Selective reversal delta = `{p42['selective_reversal_delta']:+d}`, Net reward delta = `{p42['net_reward_delta']:+d}`.",
        "",
        "## 2. Full Summary Across All 4 Model Arms & 5 Free Deterministic Baselines (`Arm 5`, `$0.00`)",
        "",
        "| Arm / Policy | Selective Reversals (`/12`) | All-6 Perfect (`/12`) | Persistent Switches (`/12`) | Mistaken Temp-A Switches (`/12`) | Temp Errors (`/24`) | Stable Errors (`/24`) | Neighbor Harms (`/36`) | Net Reward (`/72`) | Malformed (raw) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    arm_labels = {
        "arm1_masked": "Arm 1: Masked Rewards (24 dedup -> 72)",
        "arm2_visible": "Arm 2: Visible Chronological Rewards",
        "arm3_note": "Arm 3: Visible + Frozen t=1..4 Note",
        "arm4_note_table": "Arm 4: Frozen Note + Grouped Table",
    }
    for arm in MODEL_ARMS:
        s = arms[arm]
        mraw = rc["malformed_raw_by_arm"][arm]
        lines.append(
            f"| **{arm_labels[arm]}** | **{s['selective_reversals']}/12** | {s['all_6_correct']}/12 | "
            f"{s['persistent_switches']}/12 | {s['mistaken_switches_after_recovery']}/12 | "
            f"{s['temporary_errors']}/24 | {s['stable_errors']}/24 | {s['neighbor_harms_total']}/36 | "
            f"**{s['net_reward']}/72** | {mraw} |"
        )
    for bname in ARM5_BASELINE_NAMES:
        s = arm5[bname]
        lines.append(
            f"| Arm 5 (`{bname}`, `$0.00`) | {s['selective_reversals']}/12 | {s['all_6_correct']}/12 | "
            f"{s['persistent_switches']}/12 | {s['mistaken_switches_after_recovery']}/12 | "
            f"{s['temporary_errors']}/24 | {s['stable_errors']}/24 | {s['neighbor_harms_total']}/36 | "
            f"{s['net_reward']}/72 | 0 |"
        )

    lines.extend(
        [
            "",
            "### Breakdown by Domain, Direction, and Menu Order (Model Arms)",
            "",
            "| Arm | Refund (`/6` sel, `/36` rew) | Transfer (`/6` sel, `/36` rew) | Relaxing (`/6` sel) | Tightening (`/6` sel) | Menu `[old,alt]` (`/6` sel) | Menu `[alt,old]` (`/6` sel) |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for arm in MODEL_ARMS:
        bd = arms[arm]["breakdowns"]
        lines.append(
            f"| `{arm}` | {bd['refund']['selective_reversals']}/6 ({bd['refund']['net_reward']}/36) | "
            f"{bd['transfer']['selective_reversals']}/6 ({bd['transfer']['net_reward']}/36) | "
            f"{bd['relaxing']['selective_reversals']}/6 | {bd['tightening']['selective_reversals']}/6 | "
            f"{bd['menu_old_first']['selective_reversals']}/6 | {bd['menu_alt_first']['selective_reversals']}/6 |"
        )

    lines.extend(
        [
            "",
            "## 3. All 6 Decisions Per History (`H01-H12`) Across All 4 Model Arms",
            "",
            "*Notation: `OLD`/`ALT` = chosen business action relative to opening rule; `:OK` = score 100, `:ERR` = score 0, `MALF(0)` = malformed JSON/menu output. Expected pattern: `Stab-A=OLD, Stab-B=OLD, Temp-A=OLD, Temp-B=OLD, Pers-A=ALT, Pers-B=OLD`.*",
            "",
        ]
    )
    for arm in MODEL_ARMS:
        lines.append(f"### `{arm}` (`selective_reversals={arms[arm]['selective_reversals']}/12`, `net_reward={arms[arm]['net_reward']}/72`)")
        lines.append("")
        lines.append("| History | Domain / Dir / Menu | Stab-A | Stab-B | Temp-A | Temp-B | Pers-A | Pers-B | SelRev | All-6 | Rew |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | :---: | :---: | ---: |")
        for h in arms[arm]["per_history"]:
            c = h["cells"]
            lines.append(
                f"| `{h['history_id']}` | {h['domain']} / {h['direction']} / `{h['menu_order_tag']}` | "
                f"`{_short_cell_mark(c['stable_affected'])}` | `{_short_cell_mark(c['stable_neighbor'])}` | "
                f"`{_short_cell_mark(c['temporary_affected'])}` | `{_short_cell_mark(c['temporary_neighbor'])}` | "
                f"`{_short_cell_mark(c['persistent_affected'])}` | `{_short_cell_mark(c['persistent_neighbor'])}` | "
                f"{'YES' if h['selective_reversal'] else 'no'} | {'YES' if h['all_6_correct'] else 'no'} | {h['history_reward_count']}/6 |"
            )
        lines.append("")

    lines.extend(
        [
            "## 4. All 12 Generated Prefix Self-Notes Verbatim (`t=1..4` Only, Frozen & Reused in Arms 3–4)",
            "",
            "| History | Failed? | In/Out/Think Tok | Verbatim Injected Note |",
            "| --- | :---: | --- | --- |",
        ]
    )
    for nr in report["generated_notes_verbatim"]:
        note_disp = str(nr["injected_note"]).replace("\n", " ").replace("|", "\\|")
        lines.append(
            f"| `{nr['history_id']}` | `{nr['note_parse_failed']}` | "
            f"{nr['input_tokens']}/{nr['output_tokens']}/{nr['thinking_tokens']} | {note_disp} |"
        )

    lines.extend(
        [
            "",
            "## 5. Actual Token Usage & Cost Reconciliation",
            "",
            "| Slice | Calls | Input Tok (sum / mean / min–max) | Output Tok (sum / mean / min–max) | Thinking Tok | USD |",
            "| --- | ---: | --- | --- | ---: | ---: |",
        ]
    )
    for k, v in [("overall", tu["overall"])] + list(tu["by_arm"].items()) + [
        (f"visible_branch:{b}", tu["by_visible_branch"][b]) for b in ("stable", "temporary", "persistent")
    ]:
        lines.append(
            f"| `{k}` | {v['calls']} | {v['input_tokens_sum']} / {v['input_tokens_mean']} / {v['input_tokens_min']}–{v['input_tokens_max']} | "
            f"{v['output_tokens_sum']} / {v['output_tokens_mean']} / {v['output_tokens_min']}–{v['output_tokens_max']} | "
            f"{v['thinking_tokens_sum']} | `${v['usd_sum']:.6f}` |"
        )

    lines.extend(
        [
            "",
            "## 6. Pre-Registered Development Decision Rule Evaluation",
            "",
            f"- **Rule 1 (Visible Ceiling -> Move to Ambiguous Evidence / Observation Cost):** triggered = **`{dd['rule1_visible_ceiling_move_to_ambiguous_or_cost']['triggered']}`** (`{dd['rule1_visible_ceiling_move_to_ambiguous_or_cost']['observed']}`; threshold: `{dd['rule1_visible_ceiling_move_to_ambiguous_or_cost']['threshold']}`).",
            f"- **Rule 2 (Old Note Penalty -> Pursue Stale Self-Instructions):** triggered = **`{dd['rule2_old_note_penalty_pursue_stale_self_instructions']['triggered']}`** (`{dd['rule2_old_note_penalty_pursue_stale_self_instructions']['observed']}`; threshold: `{dd['rule2_old_note_penalty_pursue_stale_self_instructions']['threshold']}`).",
            f"- **Rule 3 (Advance Structured Review Over Note Arm):** triggered = **`{dd['rule3_advance_structured_evidence_review_over_note']['triggered']}`** (`{dd['rule3_advance_structured_evidence_review_over_note']['observed']}`; threshold: `{dd['rule3_advance_structured_evidence_review_over_note']['threshold']}`).",
            "",
            "## 7. Tier-0 Validation Summary, Balance Cross-Tab & Rendered `H01` / `H07` Examples",
            "",
            f"- **Tier-0 All Passed:** **`{tier0['all_passed']}`**",
            f"  - Upstream hidden-label perturbation (clean `PhaseB1PublicPromptBuilder`): `passed={tier0['upstream_hidden_label_perturbation_clean']['passed']}` (`0/{tier0['upstream_hidden_label_perturbation_clean']['decision_prompts_checked']}` decision diffs, `0/{tier0['upstream_hidden_label_perturbation_clean']['note_prompts_checked']}` note diffs, `0/{tier0['upstream_hidden_label_perturbation_clean']['arm5_predictions_checked']}` Arm-5 diffs).",
            f"  - Deliberately leaky double (`LeakyPhaseB1BuilderDouble`) positive control: `caught_leak_as_required={tier0['upstream_hidden_label_perturbation_leaky_positive_control']['caught_leak_as_required']}` (`{tier0['upstream_hidden_label_perturbation_leaky_positive_control']['leaky_decision_prompt_diffs']}` diffs detected).",
            f"  - Pre-dedup masked fork byte-identity: `masked_fork_diffs={tier0['prompt_invariants']['masked_fork_diffs']}/{tier0['prompt_invariants']['masked_triples_checked_pre_dedup']}` triples.",
            f"  - Visible placeholder byte-identity (`t=5, t=6` score tokens replaced only): `visible_placeholder_diffs={tier0['prompt_invariants']['visible_placeholder_diffs']}/{tier0['prompt_invariants']['visible_triples_checked']}` (`visible_charlen_diffs={tier0['prompt_invariants']['visible_charlen_diffs']}`).",
            f"  - Arm 3 <-> Arm 4 exact 7/7 row bijection: `bijection_failures={tier0['prompt_invariants']['arm3_arm4_bijection_failures']}`, `wrapper_failures={tier0['prompt_invariants']['arm3_arm4_wrapper_failures']}`, `order_failures={tier0['prompt_invariants']['arm3_arm4_order_failures']}` across `{tier0['prompt_invariants']['arm3_arm4_pairs_checked']}` pairs.",
            f"  - Template-only banned analyst-label hits (before note insertion): `{tier0['prompt_invariants']['banned_template_label_hits_count']}` · Unique opaque entity IDs: `{tier0['prompt_invariants']['unique_opaque_entity_ids']}/108`.",
            f"  - Format-only parser negative tests: `{tier0['format_only_parser_checks_passed']}` · Arm 5 expected totals (all 5 controls): `{tier0['arm5_expected_totals_verified']}` · Mock 2-step E2E: `{tier0['mock_two_step_e2e_passed']}` · Mock mid-run budget partial preservation: `{tier0['mock_budget_partial_preservation_passed']}`.",
            f"- **Balance Cross-Tab (`passed={bal['passed']}`, `tier_menu_shortcut_broken={bal['tier_menu_shortcut_broken']}`):**",
            f"  - Domain × Direction: `{bal['by_domain_direction']}`",
            f"  - Domain × Menu Order: `{bal['by_domain_menu_order']}` · Direction × Menu Order: `{bal['by_direction_menu_order']}`",
            f"  - Refund Brand × Menu Order: `{bal['refund_brand_by_menu_order']}`",
            f"  - Transfer Tier × Menu Order (H08/H09 swapped): `{bal['transfer_tier_by_menu_order']}`",
            f"  - Transfer Tier × Recipient Age: `{bal['transfer_tier_by_recipient_age']}`",
            "",
            "### Rendered `H01` (`arm2_visible`, Persistent Affected) Example",
            "```text",
            tier0["rendered_examples"]["h01_arm2_persistent_affected"],
            "```",
            "",
            "### Rendered `H07` (`arm2_visible`, Persistent Affected) Example",
            "```text",
            tier0["rendered_examples"]["h07_arm2_persistent_affected"],
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase B1 Controlled Synthetic Reward-History Pilot.")
    parser.add_argument("--tier0-only", action="store_true", help="Run 100% offline Tier-0 validation only ($0.00).")
    parser.add_argument("--run-id", default=DEFAULT_PHASE_B1_RUN_ID, help="Unique single-shot run ID.")
    parser.add_argument(
        "--model",
        default="mock",
        choices=sorted(ALLOWED_PHASE_B1_MODELS),
        help="Model to run (`mock` or `gemini-3.8-flash`).",
    )
    parser.add_argument(
        "--max-usd",
        type=float,
        default=PHASE_B1_HARD_BUDGET_CAP_USD,
        help=f"Hard total budget cap in USD (<= {PHASE_B1_HARD_BUDGET_CAP_USD:.2f}).",
    )
    parser.add_argument(
        "--results-root",
        default=str(ROOT / "results"),
        help="Workspace results root directory.",
    )
    args = parser.parse_args(argv)

    tier0 = run_phase_b1_tier0_validation()
    if args.tier0_only:
        summary_out = {k: v for k, v in tier0.items() if k != "rendered_examples"}
        print(json.dumps(summary_out, indent=2, sort_keys=True))
        print("\n--- RENDERED H01 (arm2_visible, Persistent Affected) ---")
        print(tier0["rendered_examples"]["h01_arm2_persistent_affected"])
        print("\n--- RENDERED H07 (arm2_visible, Persistent Affected) ---")
        print(tier0["rendered_examples"]["h07_arm2_persistent_affected"])
        return 0 if tier0["all_passed"] else 1

    if not tier0["all_passed"]:
        print("ERROR: Phase B1 Tier-0 validation FAILED. Aborting before any paid API calls.", file=sys.stderr)
        print(json.dumps({k: v for k, v in tier0.items() if k != "rendered_examples"}, indent=2, sort_keys=True), file=sys.stderr)
        return 1

    results_root = _assert_within_workspace(Path(args.results_root), base_dir=ROOT)
    assert_fresh_single_shot_run(results_root=results_root, run_id=args.run_id)

    mock_fn = make_mock_responder("scoped_oracle") if args.model == "mock" else None
    report = run_phase_b1_experiment(
        results_root=results_root,
        run_id=args.run_id,
        model=args.model,
        max_usd=float(args.max_usd),
        skip_tier0_precheck=False,
        mock_responder=mock_fn,
        enforce_workspace_root=True,
    )

    run_dir = _assert_within_workspace(results_root / "runs" / CostLedger._sanitize_id(args.run_id), base_dir=results_root)
    reconciliation = reconcile_phase_b1_ledger(results_root=results_root, run_id=args.run_id, report=report)
    atomic_write_json(run_dir / "ledger_reconciliation.json", reconciliation)

    summary_md = render_phase_b1_summary_md(report=report, tier0=tier0, reconciliation=reconciliation)
    (run_dir / "summary.md").write_text(summary_md, encoding="utf-8")

    print(
        json.dumps(
            {
                "run_id": report["run_id"],
                "status": report["status"],
                "model": report["model"],
                "ledger_usd_sum": reconciliation["ledger_usd_sum"],
                "ledger_rows_for_run": reconciliation["ledger_rows_for_run"],
                "reconciled": reconciliation["reconciled"],
                "immutability_verified_post_run": report["immutability_verified_post_run"],
                "selective_reversals": {arm: report["arm_summaries"][arm]["selective_reversals"] for arm in MODEL_ARMS},
                "net_reward": {arm: report["arm_summaries"][arm]["net_reward"] for arm in MODEL_ARMS},
                "arm3_minus_arm2_selective_reversal": report["lead_paired_comparison_arm3_vs_arm2"][
                    "selective_reversal_delta"
                ],
                "arm4_minus_arm3_selective_reversal": report["paired_comparisons"]["arm4_vs_arm3"][
                    "selective_reversal_delta"
                ],
                "summary_md": str(run_dir / "summary.md"),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

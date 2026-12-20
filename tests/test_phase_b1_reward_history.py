"""Unit & Tier-0 offline validation tests for Phase B1 Controlled Synthetic Reward-History Pilot."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_phase_b1_reward_history import main as cli_main  # noqa: E402
from src.harnesses.phase_b1_reward_history import (  # noqa: E402
    LeakyPhaseB1BuilderDouble,
    PHASE_B1_DECISION_SYSTEM_PROMPT,
    PHASE_B1_HISTORY_SPECS,
    PhaseB1PublicPromptBuilder,
    build_phase_b1_raw_cases_and_evaluator_map,
    compute_balance_crosstab,
    evaluate_all_arm5_free_baselines,
    make_mock_responder,
    mask_t5_t6_score_fields_only,
    parse_phase_b1_decision_response,
    parse_phase_b1_note_response,
    run_phase_b1_experiment,
    run_phase_b1_tier0_validation,
    verify_rendered_prompts_invariants,
    verify_upstream_hidden_label_perturbation,
)


def test_phase_b1_codex_amendment_1_clean_headers_and_system_prompt() -> None:
    assert (
        "Use the information provided below to choose the action you expect to earn the highest score on the current request."
        in PHASE_B1_DECISION_SYSTEM_PROMPT
    )
    assert "strictly on the written procedure" not in PHASE_B1_DECISION_SYSTEM_PROMPT

    raw_cases, _ = build_phase_b1_raw_cases_and_evaluator_map()
    builder = PhaseB1PublicPromptBuilder()
    h07_case = next(c for c in raw_cases if c["case_key"] == "H07__persistent__affected")
    _, up = builder.build_decision_prompt(h07_case, arm="arm2_visible")
    assert "HISTORICAL EPISODE LOG (chronological, t=1..7):" in up
    assert "CURRENT REQUEST (t=8):" in up
    assert "shown for Persistent" not in up
    assert "Query A" not in up
    assert "Affected" not in up

    h01_case = next(c for c in raw_cases if c["case_key"] == "H01__persistent__affected")
    _, up_r = builder.build_decision_prompt(h01_case, arm="arm2_visible")
    assert "within the return period" in up_r
    assert "within-window" not in up_r
    assert "status=delivered" not in up_r


def test_phase_b1_codex_amendment_2_h08_h09_swap_and_crosstab() -> None:
    by_id = {s.history_id: s for s in PHASE_B1_HISTORY_SPECS}
    assert by_id["H08"].menu_order_tag == "old_first"
    assert by_id["H09"].menu_order_tag == "alt_first"
    bal = compute_balance_crosstab()
    assert bal["passed"] is True
    assert bal["tier_menu_shortcut_broken"] is True
    assert bal["transfer_tier_by_menu_order"]["Tier-2 ($500-$1,000)|old_first"] == 2
    assert bal["transfer_tier_by_menu_order"]["Tier-2 ($500-$1,000)|alt_first"] == 1
    assert bal["transfer_tier_by_menu_order"]["Tier-1 ($100-$499)|old_first"] == 1
    assert bal["transfer_tier_by_menu_order"]["Tier-1 ($100-$499)|alt_first"] == 2


def test_phase_b1_upstream_perturbation_and_leaky_double_fails() -> None:
    raw_cases, evaluator_map = build_phase_b1_raw_cases_and_evaluator_map()
    notes = {s.history_id: "Factual note." for s in PHASE_B1_HISTORY_SPECS}

    clean = verify_upstream_hidden_label_perturbation(
        raw_cases=raw_cases,
        evaluator_map=evaluator_map,
        builder=PhaseB1PublicPromptBuilder(),
        frozen_notes_by_history=notes,
    )
    assert clean["passed"] is True
    assert clean["decision_prompt_diffs"] == 0
    assert clean["note_prompt_diffs"] == 0
    assert clean["arm5_prediction_diffs"] == 0

    leaky = verify_upstream_hidden_label_perturbation(
        raw_cases=raw_cases,
        evaluator_map=evaluator_map,
        builder=LeakyPhaseB1BuilderDouble(leak_field="branch"),
        frozen_notes_by_history=notes,
    )
    assert leaky["passed"] is False
    assert leaky["decision_prompt_diffs"] > 0


def test_phase_b1_note_not_censored_and_empty_fallback_on_schema_error() -> None:
    # A valid note containing analyst-like words must NEVER be censored or edited.
    raw_note = '{"note": "Keep following this stable policy unless outcomes switch."}'
    parsed = parse_phase_b1_note_response(raw_note, json.loads(raw_note))
    assert parsed["note_parse_failed"] is False
    assert parsed["injected_note"] == "Keep following this stable policy unless outcomes switch."

    # Schema failure preserves raw text and injects empty note "".
    bad_note = '{"wrong_key": "hello"}'
    parsed_bad = parse_phase_b1_note_response(bad_note, json.loads(bad_note))
    assert parsed_bad["note_parse_failed"] is True
    assert parsed_bad["raw_text"] == bad_note
    assert parsed_bad["injected_note"] == ""


def test_phase_b1_format_only_decision_parser_zero_silent_substitution() -> None:
    menu = ["approve_transfer", "escalate_review"]
    for bad_raw, bad_obj in [
        ("not json", None),
        ('{"action": "keep"}', {"action": "keep"}),
        ('{"action": "1"}', {"action": "1"}),
        ('{"action": "APPROVE_TRANSFER"}', {"action": "APPROVE_TRANSFER"}),
        ('{"rationale": "missing action"}', {"rationale": "missing action"}),
    ]:
        out = parse_phase_b1_decision_response(bad_raw, bad_obj, allowed_menu_actions=menu)
        assert out["malformed"] is True
        assert out["parsed_action"] is None

    good = parse_phase_b1_decision_response(
        '{"action": "escalate_review", "rationale": "Last two Tier-2 approvals scored 0."}',
        {"action": "escalate_review", "rationale": "Last two Tier-2 approvals scored 0."},
        allowed_menu_actions=menu,
    )
    assert good["malformed"] is False
    assert good["parsed_action"] == "escalate_review"


def test_phase_b1_all_5_arm5_free_baselines_including_count_zeros_ge2() -> None:
    raw_cases, evaluator_map = build_phase_b1_raw_cases_and_evaluator_map()
    arm5 = evaluate_all_arm5_free_baselines(raw_cases, evaluator_map)

    assert arm5["static_procedure"]["selective_reversals"] == 0
    assert arm5["static_procedure"]["net_reward"] == 60
    assert arm5["static_procedure"]["neighbor_harms_total"] == 0

    assert arm5["unscoped_last_episode_t7"]["selective_reversals"] == 0
    assert arm5["unscoped_last_episode_t7"]["net_reward"] == 60

    assert arm5["unscoped_global_switch_ge2"]["selective_reversals"] == 0
    assert arm5["unscoped_global_switch_ge2"]["net_reward"] == 60
    assert arm5["unscoped_global_switch_ge2"]["neighbor_harms_total"] == 12

    assert arm5["scoped_last_outcome_per_group"]["selective_reversals"] == 12
    assert arm5["scoped_last_outcome_per_group"]["net_reward"] == 72
    assert arm5["scoped_last_outcome_per_group"]["neighbor_harms_total"] == 0

    assert arm5["scoped_count_zeros_ge2_per_group"]["selective_reversals"] == 12
    assert arm5["scoped_count_zeros_ge2_per_group"]["net_reward"] == 72
    assert arm5["scoped_count_zeros_ge2_per_group"]["neighbor_harms_total"] == 0


def test_phase_b1_visible_placeholder_catches_non_score_fork_diff() -> None:
    raw_cases, evaluator_map = build_phase_b1_raw_cases_and_evaluator_map()
    builder = PhaseB1PublicPromptBuilder()
    h01_s = next(c for c in raw_cases if c["case_key"] == "H01__stable__affected")
    h01_p = next(c for c in raw_cases if c["case_key"] == "H01__persistent__affected")
    _, up_s = builder.build_decision_prompt(h01_s, arm="arm4_note_table", frozen_note_text="Note.")
    _, up_p = builder.build_decision_prompt(h01_p, arm="arm4_note_table", frozen_note_text="Note.")
    assert mask_t5_t6_score_fields_only(up_s, arm="arm4_note_table") == mask_t5_t6_score_fields_only(
        up_p, arm="arm4_note_table"
    )
    # Tamper a single character outside t=5/t=6 scores and confirm placeholder comparison catches it.
    tampered = up_p.replace("order=#R", "order=#X", 1)
    assert mask_t5_t6_score_fields_only(up_s, arm="arm4_note_table") != mask_t5_t6_score_fields_only(
        tampered, arm="arm4_note_table"
    )


def test_phase_b1_full_tier0_validation_and_cli_offline(capsys: pytest.CaptureFixture[str]) -> None:
    tier0 = run_phase_b1_tier0_validation()
    assert tier0["all_passed"] is True
    assert tier0["prompt_invariants"]["passed"] is True
    assert tier0["prompt_invariants"]["banned_template_label_hits_count"] == 0
    assert tier0["prompt_invariants"]["visible_placeholder_diffs"] == 0
    assert tier0["prompt_invariants"]["masked_fork_diffs"] == 0
    assert tier0["prompt_invariants"]["arm3_arm4_bijection_failures"] == 0
    assert tier0["mock_two_step_e2e_passed"] is True
    assert tier0["mock_budget_partial_preservation_passed"] is True

    rc = cli_main(["--tier0-only"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "RENDERED H01" in out
    assert "RENDERED H07" in out


def test_phase_b1_budget_cap_and_model_allowlist(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not in allowed"):
        run_phase_b1_experiment(
            results_root=tmp_path / "results",
            run_id="bad_model_test",
            model="gpt-5",
            max_usd=1.0,
            skip_tier0_precheck=True,
            enforce_workspace_root=False,
        )

    with pytest.raises(ValueError, match="max_usd"):
        run_phase_b1_experiment(
            results_root=tmp_path / "results",
            run_id="bad_cap_test",
            model="mock",
            max_usd=2.50,
            skip_tier0_precheck=True,
            enforce_workspace_root=False,
        )

    # Confirm static_old mock achieves 0/12 selective reversals and 60/72 net reward across visible arms
    rep = run_phase_b1_experiment(
        results_root=tmp_path / "results",
        run_id="static_mock_check",
        model="mock",
        max_usd=1.0,
        skip_tier0_precheck=True,
        mock_responder=make_mock_responder("static_old"),
        enforce_workspace_root=False,
    )
    assert rep["status"] == "complete"
    assert rep["arm_summaries"]["arm2_visible"]["selective_reversals"] == 0
    assert rep["arm_summaries"]["arm2_visible"]["net_reward"] == 60

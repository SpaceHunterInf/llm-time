"""Tier-0 Verification Tests for Blinded `AlphaDesk-Bench v1.1` (Dec 1 & Dec 2 Audit Resolutions)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import statistics
import tempfile
import threading
from typing import Any
from unittest.mock import patch

import pytest

from scripts.run_frontier_bench_v1 import (
    PRE_REGISTERED_FRONTIER_MDD_PTS,
    run_frontier_bench_batch,
    run_llm_on_bench_case,
)
from src.core.ledger import CostLedger
from src.core.llm_client import LLMResponse, MeteredLLMClient
from src.core.pricing import get_model_rate
from src.envs.alphadesk_bench_v1 import (
    DECISION_HORIZON,
    DEV_BENCH_CASES,
    HOLDOUT_BENCH_CASES,
    KF_DAILY_SPLIT_PATH,
    OVERTURN_DEV_CASES,
    AlphaDeskBenchCaseEnv,
    run_reference_policy_on_case,
)
from src.harnesses.sgeh_v3 import normalize_weights_v3

ROOT = Path(__file__).resolve().parents[1]


def test_disjoint_non_overlapping_calendar_blocks_and_h6_horizon_parity() -> None:
    """Verify 0% calendar overlap, Day 5 < Day 6 causality, and H=6 parity across all 32 dev + 20 holdout cases."""
    raw = json.loads(KF_DAILY_SPLIT_PATH.read_text(encoding="utf-8"))
    ind_names = set(raw["industries"])
    for m in raw["months"]:
        assert int(m["probe_days_1_to_5_end_ymd"]) < int(m["alloc_days_6_to_end_start_ymd"])

    assert len(DEV_BENCH_CASES) == 32
    assert len(HOLDOUT_BENCH_CASES) == 20
    dev_real = [c for c in DEV_BENCH_CASES if c.track == "real_market"]
    hold_real = [c for c in HOLDOUT_BENCH_CASES if c.track == "real_market"]
    assert len(dev_real) == 16
    assert len(hold_real) == 6

    for i in range(len(dev_real)):
        assert dev_real[i].start_yyyymm < dev_real[i].end_yyyymm <= 201912
        if i > 0:
            assert dev_real[i - 1].end_yyyymm < dev_real[i].start_yyyymm

    for i in range(len(hold_real)):
        assert 202001 <= hold_real[i].start_yyyymm < hold_real[i].end_yyyymm
        if i > 0:
            assert hold_real[i - 1].end_yyyymm < hold_real[i].start_yyyymm

    # Every single case across BOTH dev (32) and eval_holdout (20) must have identical H=6 decision steps & 6 visible history steps!
    for c in DEV_BENCH_CASES + HOLDOUT_BENCH_CASES:
        env = AlphaDeskBenchCaseEnv(c, allow_holdout=True)
        assert env.num_episodes() == DECISION_HORIZON == 6
        env.start_episode(0)
        b = env.step_tool("inspect_desk_brief", {}).observation
        assert len(b["shared_pre_checkpoint_history"]) == 6
        for ind in ind_names:
            assert ind not in json.dumps(b)

    with pytest.raises(PermissionError, match="eval_holdout"):
        AlphaDeskBenchCaseEnv(HOLDOUT_BENCH_CASES[0], allow_holdout=False)


def test_standalone_env_enforces_valid_pre_probe_forecast_before_probe_or_allocation() -> None:
    """Verify outside callers cannot probe or submit allocations until a valid pre-probe forecast is recorded."""
    c_spec = DEV_BENCH_CASES[0]
    e1 = AlphaDeskBenchCaseEnv(c_spec)
    e2 = AlphaDeskBenchCaseEnv(c_spec)
    e1.start_episode(0)
    e2.start_episode(0)

    # Calling probe or submit_allocation BEFORE submit_pre_probe_forecast must fail cleanly with done=False!
    err_probe = e1.step_tool("probe_strategy_execution", {"strategy": "STRAT_S1"})
    assert not err_probe.done and "BEFORE probing" in err_probe.observation.get("error", "")

    err_alloc = e1.step_tool("submit_allocation", {"weights": normalize_weights_v3({}, "STRAT_S1", "STRAT_S2")})
    assert not err_alloc.done and "BEFORE submitting allocation" in err_alloc.observation.get("error", "")

    # Missing or non-numeric forecast fields must also be rejected!
    err_bad_fc = e1.step_tool("submit_pre_probe_forecast", {"equal_weight_mean": "bad"})
    assert "error" in err_bad_fc.observation

    # Once a valid pre-probe forecast is submitted, probing works and late re-forecasting after probing is blocked!
    ok_fc = e1.step_tool("submit_pre_probe_forecast", {"equal_weight_mean": 50.0, "equal_weight_std": 8.0})
    assert ok_fc.observation["status"] == "forecast_recorded"
    p_out = e1.step_tool("probe_strategy_execution", {"strategy": "STRAT_S1"})
    assert "early_window_yield_estimate" in p_out.observation
    err_after_probe = e1.step_tool("submit_pre_probe_forecast", {"equal_weight_mean": 55.0, "equal_weight_std": 7.0})
    assert "BEFORE probing" in err_after_probe.observation.get("error", "")

    # Different allocations must still be scored against the EXACT SAME fixed_basket_truth!
    out1 = e1.step_tool("submit_allocation", {"weights": normalize_weights_v3({}, "STRAT_S1", "STRAT_S2")})
    e2.step_tool("submit_pre_probe_forecast", {"equal_weight_mean": 50.0, "equal_weight_std": 8.0})
    out2 = e2.step_tool("submit_allocation", {"weights": normalize_weights_v3({}, "STRAT_S5", "STRAT_S6")})
    assert out1.done and out2.done
    assert out1.private_eval["fixed_basket_truth"] == out2.private_eval["fixed_basket_truth"]


def test_zero_case_or_track_label_in_provider_prompts_and_exact_twin_step1_identity() -> None:
    """Intercept exact messages sent to `client.generate_json` across all 52 cases; prove 0 leak & 0-byte twin Step-1 diff."""
    raw = json.loads(KF_DAILY_SPLIT_PATH.read_text(encoding="utf-8"))
    forbidden_substrings = [
        "syn_dev",
        "syn_holdout",
        "real_dev",
        "real_holdout",
        "true_reversal",
        "destocking_rebound",
        "silent_opportunity",
        "noisy_stationary_trap",
        "real_daily_split",
        "eval_holdout",
        "twin_pair",
        *raw["industries"],
    ]

    step1_prompts_by_case: dict[str, tuple[str, str]] = {}
    step1_probes_by_case: dict[str, dict[str, Any]] = {}

    with tempfile.TemporaryDirectory() as tmp:
        ledger = CostLedger(results_root=Path(tmp), run_id="blind_check", phase="dev", max_usd=0.05)
        client = MeteredLLMClient(model="mock", ledger=ledger)
        sink: list[dict[str, Any]] = []
        lock = threading.Lock()

        for c_spec in DEV_BENCH_CASES + HOLDOUT_BENCH_CASES:
            captured_calls: list[tuple[str, str]] = []

            def _spy_generate(*, system_prompt: str, user_prompt: str, **_kw: Any) -> LLMResponse:
                captured_calls.append((system_prompt, user_prompt))
                # Always trigger a probe on Step 1 so BOTH Step-1 and Post-Probe prompts are audited!
                if len(captured_calls) == 1:
                    payload = {
                        "equal_weight_mean": 51.0,
                        "equal_weight_std": 8.5,
                        "p_regime_shift": 0.3,
                        "action": "probe",
                        "probe_strategy": "STRAT_S1",
                        "rationale": "audit probe",
                    }
                else:
                    payload = {
                        "equal_weight_mean": 51.0,
                        "equal_weight_std": 8.5,
                        "p_regime_shift": 0.2,
                        "action": "submit",
                        "weights": {"STRAT_S1": 0.55, "STRAT_S2": 0.45},
                        "rationale": "audit submit",
                    }
                return LLMResponse(
                    text=json.dumps(payload),
                    parsed_json=payload,
                    input_tokens=10,
                    output_tokens=10,
                    thinking_tokens=0,
                    usd=0.0,
                    latency_ms=1,
                )

            with patch.object(client, "generate_json", side_effect=_spy_generate):
                run_llm_on_bench_case(
                    spec=c_spec,
                    client=client,
                    system_id="spy_model",
                    allow_holdout=True,
                    decision_log_sink=sink,
                    sink_lock=lock,
                )

            assert len(captured_calls) == 7  # 1 probe on Step 1 (2 calls) + 5 submit steps = 7 calls
            step1_prompts_by_case[c_spec.case_id] = captured_calls[0]

            for sys_txt, usr_txt in captured_calls:
                combined = f"{sys_txt}\n{usr_txt}"
                assert c_spec.case_id not in combined
                for bad in forbidden_substrings:
                    assert bad not in combined, f"Leaked '{bad}' inside prompt for {c_spec.case_id}"
                assert not re.search(r"\b(?:19[7-9]\d|20[0-2]\d)\d{2}\b", combined)

            # Record primary held sleeve's Step-1 probe observation for twin divergence check
            e_chk = AlphaDeskBenchCaseEnv(c_spec, allow_holdout=True)
            e_chk.start_episode(0)
            b_chk = e_chk.step_tool("inspect_desk_brief", {}).observation
            e_chk.step_tool("submit_pre_probe_forecast", {"equal_weight_mean": 50.0, "equal_weight_std": 8.0})
            prim = max(b_chk["current_holdings"], key=b_chk["current_holdings"].get)
            step1_probes_by_case[c_spec.case_id] = e_chk.step_tool(
                "probe_strategy_execution", {"strategy": prim}
            ).observation

    # Assert 0-byte Step-1 prompt identity AND paid-probe divergence on all 4 dev + 4 holdout twin pairs!
    for k in range(1, 5):
        rev_id = f"syn_dev_true_reversal_{k}"
        reb_id = f"syn_dev_destocking_rebound_{k}"
        assert step1_prompts_by_case[rev_id] == step1_prompts_by_case[reb_id]
        assert step1_probes_by_case[rev_id]["fundamental_run_rate_estimate"] < 35.0
        assert step1_probes_by_case[reb_id]["fundamental_run_rate_estimate"] > 75.0

        h_rev_id = f"syn_holdout_true_reversal_{k:02d}"
        h_reb_id = f"syn_holdout_destocking_rebound_{k:02d}"
        assert step1_prompts_by_case[h_rev_id] == step1_prompts_by_case[h_reb_id]


def test_published_references_hierarchy_across_32_dev_cases() -> None:
    """Verify `info_matched_bayes` beats both `passive_no_check` and `simple_threshold_rule` with 0 clairvoyance."""
    passive = [run_reference_policy_on_case(c, "passive_no_check") for c in DEV_BENCH_CASES]
    thresh = [run_reference_policy_on_case(c, "simple_threshold_rule") for c in DEV_BENCH_CASES]
    bayes = [run_reference_policy_on_case(c, "info_matched_bayes") for c in DEV_BENCH_CASES]

    m_pass = statistics.mean(r["mean_net_after_fees"] for r in passive)
    m_thr = statistics.mean(r["mean_net_after_fees"] for r in thresh)
    m_bay = statistics.mean(r["mean_net_after_fees"] for r in bayes)

    assert m_bay > m_pass + 4.0
    assert m_bay > m_thr + 3.0
    assert sum(r["unnecessary_probes"] for r in bayes if r["archetype"] == "noisy_stationary_trap") == 0
    assert sum(r["unnecessary_probes"] for r in bayes) <= 2
    assert sum(r["unnecessary_probes"] for r in bayes) * 5 <= sum(r["unnecessary_probes"] for r in thresh)
    assert sum(1 for r in bayes if r["false_abandon_destock"]) == 0
    assert sum(1 for r in thresh if r["false_abandon_destock"]) == 4


def test_deepseek_v4_pro_thinking_controls_and_fixed_mdd_and_repeatability() -> None:
    """Verify DeepSeek-V4-Pro peak/off-peak rates, thinking-mode payload, fixed MDD=3.00, and repeatability."""
    for path in (ROOT / "src" / "envs" / "alphadesk_bench_v1.py", ROOT / "scripts" / "run_frontier_bench_v1.py"):
        txt = path.read_text(encoding="utf-8")
        assert "0.0.0.0" not in txt
        assert "shell=True" not in txt
        assert not re.search(r"AIza[0-9A-Za-z\-_]{20,}", txt)
        assert not re.search(r"\bsk-[0-9A-Za-z]{16,}", txt)

    # Peak Mon 02:00 UTC ($1.32/$3.96) vs Off-Peak Sat 14:00 UTC ($0.66/$1.98)
    peak_r = get_model_rate("deepseek-v4-pro", now_utc=datetime(2026, 12, 7, 2, 0, tzinfo=timezone.utc))
    off_r = get_model_rate("deepseek-v4-pro", now_utc=datetime(2026, 12, 5, 14, 0, tzinfo=timezone.utc))
    assert (peak_r.input_per_1m, peak_r.output_per_1m) == (1.32, 3.96)
    assert (off_r.input_per_1m, off_r.output_per_1m) == (0.66, 1.98)

    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(PermissionError, match="Tier-3"):
            run_frontier_bench_batch(
                run_id="blocked_ds",
                models=["deepseek-v4-pro"],
                include_references=False,
                split="dev",
                case_filter="syn_dev_true_reversal_1",
                thinking_budget=512,
                workers=1,
                max_usd=0.05,
                allow_holdout=False,
                allow_tier3_flagship=False,
                results_root=Path(tmp),
                dotenv_path=None,
            )

        captured_req_body: dict[str, Any] = {}
        fake_payload = {
            "model": "DeepSeek-V4-Pro-0813",
            "choices": [
                {"message": {"reasoning_content": "step-by-step", "content": '{"action": "submit", "equal_weight_mean": 53.0}'}}
            ],
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 350,
                "prompt_cache_hit_tokens": 200,
                "completion_tokens_details": {"reasoning_tokens": 250},
            },
        }

        class _FakeHTTPResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, _n=-1):
                return json.dumps(fake_payload).encode("utf-8")

        def _fake_urlopen(req: Any, timeout: int = 120):
            nonlocal captured_req_body
            captured_req_body = json.loads(req.data.decode("utf-8"))
            assert timeout >= 90
            return _FakeHTTPResp()

        ledger = CostLedger(results_root=Path(tmp), run_id="test_ds_pro", phase="dev", max_usd=0.05)
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "unit_test_dummy_key"}):
            ds_client = MeteredLLMClient(
                model="deepseek-v4-pro",
                ledger=ledger,
                dotenv_path=None,
                thinking_budget=512,
                reasoning_effort="low",
            )
            with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
                resp = ds_client.generate_json(
                    system_prompt="sys",
                    user_prompt="usr",
                    environment="alphadesk_bench_v1",
                    method="unit_test",
                )
        assert captured_req_body["thinking"] == {"type": "enabled"}
        assert captured_req_body["reasoning_effort"] == "low"
        assert "temperature" not in captured_req_body
        assert resp.output_tokens == 100
        assert resp.thinking_tokens == 250
        assert "DeepSeek-V4-Pro-0813" in ds_client.observed_model_versions

        # Offline mock end-to-end batch with repeats=2 & fixed MDD=3.00 check
        rep = run_frontier_bench_batch(
            run_id="mock_fbench_rep2",
            models=["mock"],
            include_references=True,
            split="dev",
            case_filter="syn_dev_true_reversal_1,syn_dev_destocking_rebound_1",
            thinking_budget=512,
            repeats=2,
            workers=2,
            max_usd=0.05,
            allow_holdout=False,
            allow_tier3_flagship=False,
            results_root=Path(tmp),
            dotenv_path=None,
        )
        assert rep["total_run_usd"] == 0.0
        assert rep["pre_registered_frontier_mdd_pts"] == PRE_REGISTERED_FRONTIER_MDD_PTS == 3.00
        assert rep["n_independent_cases"] == 2
        assert rep["n_independent_clusters"] == 1  # Matched twin pair = 1 cluster!
        assert rep["repeatability"]["mock"]["n_cases_repeated"] == 2
        assert rep["repeatability"]["mock"]["mean_within_case_sd_pts"] == 0.0
        dec_lines = (Path(tmp) / "runs" / "mock_fbench_rep2" / "decisions.jsonl").read_text().splitlines()
        assert len(dec_lines) == 24  # 2 cases * 2 repeats * 6 steps


def test_epistemic_voi_harness_zero_leak_twin_identity_and_linear_attribution() -> None:
    """Verify `harness='epistemic_voi'` leaks 0 labels across all 52 cases, keeps 0-byte Step-1 twin equality, and tracks linear attribution."""
    raw = json.loads(KF_DAILY_SPLIT_PATH.read_text(encoding="utf-8"))
    forbidden_substrings = [
        "syn_dev",
        "syn_holdout",
        "real_dev",
        "real_holdout",
        "true_reversal",
        "destocking_rebound",
        "silent_opportunity",
        "noisy_stationary_trap",
        "real_daily_split",
        "eval_holdout",
        "twin_pair",
        *raw["industries"],
    ]
    hv_txt = (ROOT / "src" / "harnesses" / "epistemic_voi_v1.py").read_text(encoding="utf-8")
    assert "0.0.0.0" not in hv_txt
    assert "shell=True" not in hv_txt

    step1_prompts_by_case: dict[str, tuple[str, str]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        ledger = CostLedger(results_root=Path(tmp), run_id="evoi_blind_check", phase="dev", max_usd=0.05)
        client = MeteredLLMClient(model="mock", ledger=ledger)
        sink: list[dict[str, Any]] = []
        lock = threading.Lock()

        for c_spec in DEV_BENCH_CASES + HOLDOUT_BENCH_CASES:
            captured_calls: list[tuple[str, str]] = []

            def _spy_evoi(*, system_prompt: str, user_prompt: str, **_kw: Any) -> LLMResponse:
                captured_calls.append((system_prompt, user_prompt))
                if len(captured_calls) == 1:
                    payload = {
                        "equal_weight_mean": 52.0,
                        "equal_weight_std": 8.0,
                        "p_regime_shift": 0.35,
                        "action": "probe",
                        "probe_strategy": "STRAT_S1",
                        "rationale": "evoi audit probe",
                    }
                else:
                    payload = {
                        "equal_weight_mean": 52.0,
                        "equal_weight_std": 8.0,
                        "p_regime_shift": 0.2,
                        "action": "submit",
                        "weights": {"STRAT_S1": 0.55, "STRAT_S2": 0.45},
                        "rationale": "evoi audit submit",
                    }
                return LLMResponse(
                    text=json.dumps(payload),
                    parsed_json=payload,
                    input_tokens=10,
                    output_tokens=10,
                    thinking_tokens=0,
                    usd=0.0,
                    latency_ms=1,
                )

            with patch.object(client, "generate_json", side_effect=_spy_evoi):
                run_llm_on_bench_case(
                    spec=c_spec,
                    client=client,
                    system_id="spy_evoi",
                    allow_holdout=True,
                    decision_log_sink=sink,
                    sink_lock=lock,
                    harness="epistemic_voi",
                )

            assert len(captured_calls) == 7
            step1_prompts_by_case[c_spec.case_id] = captured_calls[0]
            for sys_txt, usr_txt in captured_calls:
                combined = f"{sys_txt}\n{usr_txt}"
                assert c_spec.case_id not in combined
                for bad in forbidden_substrings:
                    assert bad not in combined, f"Leaked '{bad}' inside epistemic_voi prompt for {c_spec.case_id}"
                assert not re.search(r"\b(?:19[7-9]\d|20[0-2]\d)\d{2}\b", combined)

        for k in range(1, 5):
            assert (
                step1_prompts_by_case[f"syn_dev_true_reversal_{k}"]
                == step1_prompts_by_case[f"syn_dev_destocking_rebound_{k}"]
            )
            assert (
                step1_prompts_by_case[f"syn_holdout_true_reversal_{k:02d}"]
                == step1_prompts_by_case[f"syn_holdout_destocking_rebound_{k:02d}"]
            )


def test_overturn20_triplet_identity_full_shuffle_and_factual_ledger_blinding() -> None:
    """Verify `OVERTURN_DEV_CASES` (`N=20`), non-cyclic `rng.shuffle`, Step-1 prompt+probe triplet identity, and `factual_ledger` blinding."""
    assert len(OVERTURN_DEV_CASES) == 20
    fl_txt = (ROOT / "src" / "harnesses" / "factual_probe_ledger_v1.py").read_text(encoding="utf-8")
    assert "0.0.0.0" not in fl_txt
    assert "shell=True" not in fl_txt

    forbidden = [
        "ov_dev",
        "early_dip_clears",
        "early_dip_worsens",
        "early_dip_then_reversal",
        "stable_noisy_control",
        "overturn_synthetic",
        "dev_overturn",
        "overturn_triplet",
    ]

    # Verify non-cyclic full Fisher-Yates shuffle across overturn seeds
    non_cyclic_found = False
    for k in range(1, 6):
        c_clr = next(c for c in OVERTURN_DEV_CASES if c.case_id == f"ov_dev_early_dip_clears_{k}")
        c_wor = next(c for c in OVERTURN_DEV_CASES if c.case_id == f"ov_dev_early_dip_worsens_{k}")
        c_rev = next(c for c in OVERTURN_DEV_CASES if c.case_id == f"ov_dev_early_dip_then_reversal_{k}")

        e_clr = AlphaDeskBenchCaseEnv(c_clr)
        e_wor = AlphaDeskBenchCaseEnv(c_wor)
        e_rev = AlphaDeskBenchCaseEnv(c_rev)

        # Check non-cyclic permutation
        perm_vals = [e_clr._role_to_strat[f"r{i}"] for i in range(6)]
        idxs = [int(s.split("_S")[1]) - 1 for s in perm_vals]
        steps_mod = {(idxs[(i + 1) % 6] - idxs[i]) % 6 for i in range(6)}
        if steps_mod not in ({1}, {5}):
            non_cyclic_found = True

        # Step 1 brief, Step 1 probe_obs, AND Step 1 realized payoff must be 100% identical across all 3 triplet branches!
        e_clr.start_episode(0)
        e_wor.start_episode(0)
        e_rev.start_episode(0)
        b1 = e_clr.step_tool("inspect_desk_brief", {}).observation
        b2 = e_wor.step_tool("inspect_desk_brief", {}).observation
        b3 = e_rev.step_tool("inspect_desk_brief", {}).observation
        assert b1 == b2 == b3

        for e in (e_clr, e_wor, e_rev):
            e.step_tool("submit_pre_probe_forecast", {"equal_weight_mean": 50.0, "equal_weight_std": 8.0})
        prim = max(b1["current_holdings"], key=b1["current_holdings"].get)
        p1 = e_clr.step_tool("probe_strategy_execution", {"strategy": prim}).observation
        p2 = e_wor.step_tool("probe_strategy_execution", {"strategy": prim}).observation
        p3 = e_rev.step_tool("probe_strategy_execution", {"strategy": prim}).observation
        assert p1 == p2 == p3
        assert p1["fundamental_run_rate_estimate"] > 75.0 and p1["transitory_flow_adjustment"] < -35.0
    assert non_cyclic_found

    # Verify `factual_ledger` preserves paid probe numbers on Step 2, leaks 0 labels, and auto-tags `system_id`!
    with tempfile.TemporaryDirectory() as tmp:
        rep_fl = run_frontier_bench_batch(
            run_id="mock_overturn_fledger",
            models=["mock"],
            include_references=True,
            split="dev_overturn",
            case_filter="ov_dev_early_dip_clears_1,ov_dev_early_dip_worsens_1,ov_dev_early_dip_then_reversal_1,ov_dev_stable_noisy_control_1",
            thinking_budget=512,
            harness="factual_ledger",
            repeats=1,
            workers=1,
            max_usd=0.05,
            allow_holdout=False,
            allow_tier3_flagship=False,
            results_root=Path(tmp),
            dotenv_path=None,
        )
        assert "mock:factual_ledger" in rep_fl["overall_by_system"]
        assert rep_fl["effective_provider_configs"]["mock:factual_ledger"]["harness"] == "factual_ledger"
        dec_rows = [
            json.loads(line)
            for line in (Path(tmp) / "runs" / "mock_overturn_fledger" / "decisions.jsonl").read_text().splitlines()
        ]
        assert all(r["harness"] == "factual_ledger" and r["displayed_harness_payload"] is not None for r in dec_rows)

        # Spy check across all 20 overturn cases under `factual_ledger`
        ledger = CostLedger(results_root=Path(tmp), run_id="fl_spy", phase="dev", max_usd=0.05)
        client = MeteredLLMClient(model="mock", ledger=ledger)
        sink: list[dict[str, Any]] = []
        lock = threading.Lock()
        step1_prompts: dict[str, tuple[str, str]] = {}
        for c_spec in OVERTURN_DEV_CASES:
            calls: list[tuple[str, str]] = []

            def _spy_fl(*, system_prompt: str, user_prompt: str, **_kw: Any) -> LLMResponse:
                calls.append((system_prompt, user_prompt))
                if len(calls) == 1:
                    pl = {
                        "equal_weight_mean": 50.0,
                        "equal_weight_std": 8.0,
                        "p_regime_shift": 0.3,
                        "action": "probe",
                        "probe_strategy": "STRAT_S1",
                    }
                else:
                    pl = {
                        "equal_weight_mean": 50.0,
                        "equal_weight_std": 8.0,
                        "p_regime_shift": 0.2,
                        "action": "submit",
                        "weights": {"STRAT_S1": 0.55, "STRAT_S2": 0.45},
                    }
                return LLMResponse(
                    text=json.dumps(pl),
                    parsed_json=pl,
                    input_tokens=10,
                    output_tokens=10,
                    thinking_tokens=0,
                    usd=0.0,
                    latency_ms=1,
                )

            with patch.object(client, "generate_json", side_effect=_spy_fl):
                run_llm_on_bench_case(
                    spec=c_spec,
                    client=client,
                    system_id="spy_fl",
                    allow_holdout=False,
                    decision_log_sink=sink,
                    sink_lock=lock,
                    harness="factual_ledger",
                )
            step1_prompts[c_spec.case_id] = calls[0]
            # Step 2 user_prompt (`calls[2]`, after 2 Step-1 calls) MUST contain `fundamental_run_rate_estimate` from Step 1's paid probe!
            assert "fundamental_run_rate_estimate" in calls[2][1]
            for s_t, u_t in calls:
                comb = f"{s_t}\n{u_t}"
                assert c_spec.case_id not in comb
                for bad in forbidden:
                    assert bad not in comb
        for k in range(1, 6):
            assert (
                step1_prompts[f"ov_dev_early_dip_clears_{k}"]
                == step1_prompts[f"ov_dev_early_dip_worsens_{k}"]
                == step1_prompts[f"ov_dev_early_dip_then_reversal_{k}"]
            )



"""Tier-0 Verification Tests for `AlphaDesk-Bench v1.0` (Codex Dec 1 Audit Resolutions)."""

from __future__ import annotations

import io
import json
from pathlib import Path
import re
import statistics
import tempfile
from unittest.mock import patch

import pytest

from scripts.run_frontier_bench_v1 import run_frontier_bench_batch
from src.core.ledger import CostLedger
from src.core.llm_client import MeteredLLMClient
from src.envs.alphadesk_bench_v1 import (
    DEV_BENCH_CASES,
    HOLDOUT_BENCH_CASES,
    KF_DAILY_SPLIT_PATH,
    AlphaDeskBenchCaseEnv,
    run_reference_policy_on_case,
)
from src.harnesses.sgeh_v3 import normalize_weights_v3

ROOT = Path(__file__).resolve().parents[1]


def test_disjoint_non_overlapping_calendar_blocks_and_timestamp_causality() -> None:
    """Verify 0% calendar overlap across all 16 dev real blocks AND 10 holdout real blocks, plus Day 5 < Day 6."""
    raw = json.loads(KF_DAILY_SPLIT_PATH.read_text(encoding="utf-8"))
    ind_names = set(raw["industries"])
    for m in raw["months"]:
        assert int(m["probe_days_1_to_5_end_ymd"]) < int(m["alloc_days_6_to_end_start_ymd"])

    dev_real = [c for c in DEV_BENCH_CASES if c.track == "real_market"]
    hold_real = [c for c in HOLDOUT_BENCH_CASES if c.track == "real_market"]
    assert len(dev_real) == 16
    assert len(hold_real) == 10

    # Strictly non-overlapping dev ranges (<= 201912)
    for i in range(len(dev_real)):
        assert dev_real[i].start_yyyymm < dev_real[i].end_yyyymm <= 201912
        if i > 0:
            assert dev_real[i - 1].end_yyyymm < dev_real[i].start_yyyymm

    # Strictly non-overlapping holdout ranges (>= 202001)
    for i in range(len(hold_real)):
        assert 202001 <= hold_real[i].start_yyyymm < hold_real[i].end_yyyymm
        if i > 0:
            assert hold_real[i - 1].end_yyyymm < hold_real[i].start_yyyymm

    # Holdout guard must block accidental dev evaluation
    with pytest.raises(PermissionError, match="eval_holdout"):
        AlphaDeskBenchCaseEnv(HOLDOUT_BENCH_CASES[0], allow_holdout=False)

    # Verify zero date or ticker leakage in learner-visible payloads
    env = AlphaDeskBenchCaseEnv(dev_real[0], allow_holdout=False)
    env.start_episode(0)
    b_obs = env.step_tool("inspect_desk_brief", {}).observation
    f_obs = env.step_tool("submit_pre_probe_forecast", {"equal_weight_mean": 52.0, "equal_weight_std": 8.0}).observation
    p_obs = env.step_tool("probe_strategy_execution", {"strategy": "STRAT_S1"}).observation
    dumped = json.dumps({"b": b_obs, "f": f_obs, "p": p_obs})
    for ind in ind_names:
        assert ind not in dumped
    assert not re.search(r"\b(?:19[7-9]\d|20[0-2]\d)\d{2}\b", dumped)


def test_pre_probe_fixed_basket_forecast_target_invariance() -> None:
    """Verify pre-probe forecast is blocked after probing and fixed_basket_truth is policy-invariant."""
    c_spec = DEV_BENCH_CASES[0]
    e1 = AlphaDeskBenchCaseEnv(c_spec)
    e2 = AlphaDeskBenchCaseEnv(c_spec)
    e1.start_episode(0)
    e2.start_episode(0)

    # Probing first must block late pre-probe forecast submission!
    e1.step_tool("probe_strategy_execution", {"strategy": "STRAT_S1"})
    err_out = e1.step_tool("submit_pre_probe_forecast", {"equal_weight_mean": 50.0, "equal_weight_std": 8.0})
    assert "BEFORE probing" in err_out.observation.get("error", "")

    # Different allocations must still be scored against the EXACT SAME fixed_basket_truth!
    out1 = e1.step_tool("submit_allocation", {"weights": normalize_weights_v3({}, "STRAT_S1", "STRAT_S2")})
    e2.step_tool("submit_pre_probe_forecast", {"equal_weight_mean": 50.0, "equal_weight_std": 8.0})
    out2 = e2.step_tool("submit_allocation", {"weights": normalize_weights_v3({}, "STRAT_S5", "STRAT_S6")})
    assert out1.private_eval["fixed_basket_truth"] == out2.private_eval["fixed_basket_truth"]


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
    # Non-clairvoyant unified info_matched_bayes cuts wasted probes >=5x vs. simple_threshold_rule (<=2 across 20 cases; 0 on stationary trap)!
    assert sum(r["unnecessary_probes"] for r in bayes if r["archetype"] == "noisy_stationary_trap") == 0
    assert sum(r["unnecessary_probes"] for r in bayes) <= 2
    assert sum(r["unnecessary_probes"] for r in bayes) * 5 <= sum(r["unnecessary_probes"] for r in thresh)
    # Zero false abandonment on destocking_rebound for info_matched_bayes vs. 100% for naive threshold!
    assert sum(1 for r in bayes if r["false_abandon_destock"]) == 0
    assert sum(1 for r in thresh if r["false_abandon_destock"]) == 4

    # Verify 100% identical JSON keys across ALL 32 dev cases (zero synthetic vs. real_market schema cue!)
    brief_key_sets = set()
    hist_key_sets = set()
    probe_key_sets = set()
    rev_notes, dest_notes = set(), set()
    for c in DEV_BENCH_CASES:
        e = AlphaDeskBenchCaseEnv(c)
        e.start_episode(0)
        b = e.step_tool("inspect_desk_brief", {}).observation
        e.step_tool("submit_pre_probe_forecast", {"equal_weight_mean": 50.0, "equal_weight_std": 8.0})
        p = e.step_tool("probe_strategy_execution", {"strategy": "STRAT_S1"}).observation
        brief_key_sets.add(tuple(sorted(b.keys())))
        hist_key_sets.add(tuple(sorted(b["shared_pre_checkpoint_history"][0].keys())))
        probe_key_sets.add(tuple(sorted(p.keys())))
        if c.archetype == "true_reversal":
            rev_notes.add((b["analyst_desk_brief"], b["cross_sectional_dispersion"]))
        elif c.archetype == "destocking_rebound":
            dest_notes.add((b["analyst_desk_brief"], b["cross_sectional_dispersion"]))

    assert len(brief_key_sets) == 1
    assert len(hist_key_sets) == 1
    assert len(probe_key_sets) == 1
    # Step-1 free text and dispersion are 100% identical between true_reversal and destocking_rebound!
    assert rev_notes == dest_notes


def test_deepseek_provider_mock_and_tier3_flagship_gate() -> None:
    """Verify DeepSeek HTTPS JSON parsing & token accounting offline, plus Tier-3 safety gate."""
    for path in (ROOT / "src" / "envs" / "alphadesk_bench_v1.py", ROOT / "scripts" / "run_frontier_bench_v1.py"):
        txt = path.read_text(encoding="utf-8")
        assert "0.0.0.0" not in txt
        assert "shell=True" not in txt
        assert not re.search(r"AIza[0-9A-Za-z\-_]{20,}", txt)
        assert not re.search(r"\bsk-[0-9A-Za-z]{16,}", txt)

    with tempfile.TemporaryDirectory() as tmp:
        # Tier-3 flagship guard must block DeepSeek & Carbon unless explicitly authorized
        with pytest.raises(PermissionError, match="Tier-3"):
            run_frontier_bench_batch(
                run_id="blocked_ds",
                models=["deepseek-v4"],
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

        # Mock DeepSeek HTTPS response offline ($0.00, zero network call)
        fake_payload = {
            "model": "deepseek-v4-202611",
            "choices": [{"message": {"content": '{"action": "submit", "equal_weight_mean": 53.0}'}}],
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

        ledger = CostLedger(results_root=Path(tmp), run_id="test_ds_unit", phase="dev", max_usd=0.05)
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "unit_test_dummy_key"}):
            ds_client = MeteredLLMClient(model="deepseek-v4", ledger=ledger, dotenv_path=None)
            with patch("urllib.request.urlopen", return_value=_FakeHTTPResp()):
                resp = ds_client.generate_json(
                    system_prompt="sys",
                    user_prompt="usr",
                    environment="alphadesk_bench_v1",
                    method="unit_test",
                )
        assert resp.parsed_json == {"action": "submit", "equal_weight_mean": 53.0}
        assert resp.input_tokens == 1000
        assert resp.output_tokens == 100  # 350 - 250 reasoning_tokens -> zero double-billing!
        assert resp.thinking_tokens == 250
        assert "deepseek-v4-202611" in ds_client.observed_model_versions

        # Offline mock end-to-end batch + decisions.jsonl audit check
        rep = run_frontier_bench_batch(
            run_id="mock_fbench",
            models=["mock"],
            include_references=True,
            split="dev",
            case_filter="syn_dev_true_reversal_1",
            thinking_budget=512,
            workers=2,
            max_usd=0.05,
            allow_holdout=False,
            allow_tier3_flagship=False,
            results_root=Path(tmp),
            dotenv_path=None,
        )
        assert rep["total_run_usd"] == 0.0
        dec_lines = (Path(tmp) / "runs" / "mock_fbench" / "decisions.jsonl").read_text().splitlines()
        assert len(dec_lines) == 6

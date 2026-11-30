"""Tier-0 Verification Tests for `AlphaDesk-v0.4`, Ken French Real-Data Firewall, CRPS Math, & Decoupled Harness."""

from __future__ import annotations

import json
from pathlib import Path
import re
import tempfile

import pytest

from scripts.run_alphadesk_v4_decoupling import DEFAULT_ARMS, build_v4_env, run_v4_batch
from src.envs.alpha_desk_v4 import (
    DEV_MAX_YYYYMM,
    DEV_REAL_WINDOWS,
    HOLDOUT_MIN_YYYYMM,
    HOLDOUT_REAL_WINDOWS,
    KEN_FRENCH_DATA_PATH,
    AlphaDeskRealReplayEnv,
    AlphaDeskV4TrapEnv,
    gaussian_crps,
    interval_80_covered,
)
from src.harnesses.sgeh_v3 import normalize_weights_v3

ROOT = Path(__file__).resolve().parents[1]


def test_gaussian_crps_properness_and_overconfidence_penalty() -> None:
    """Verify exact closed-form CRPS penalizes overconfident misses and rewards calibrated uncertainty."""
    # Exact hit with small std beats wide std
    assert gaussian_crps(75.0, 3.0, 75.0) < gaussian_crps(75.0, 18.0, 75.0)

    # Large surprise (|85 - 40| = 45): overconfident std=2.0 incurs much worse CRPS than calibrated std=20.0!
    crps_overconf = gaussian_crps(85.0, 2.0, 40.0)
    crps_calibrated = gaussian_crps(85.0, 20.0, 40.0)
    assert crps_overconf > crps_calibrated + 8.0
    assert not interval_80_covered(85.0, 2.0, 40.0)
    assert interval_80_covered(55.0, 20.0, 40.0)


def test_v4_counterfactual_twins_prefix_identity_and_probe_separability() -> None:
    """Verify `twin_transitory_rebound` & `twin_structural_collapse` match bit-for-bit on Sessions 1..12 unprobed."""
    for sd in (801, 802, 803):
        e_reb = AlphaDeskV4TrapEnv(mode="twin_transitory_rebound", seed=sd, horizon=36)
        e_col = AlphaDeskV4TrapEnv(mode="twin_structural_collapse", seed=sd, horizon=36)
        r0 = e_reb._role_to_strat["r0"]
        r1 = e_reb._role_to_strat["r1"]
        w_inc = normalize_weights_v3({}, r0, r1)

        # Sessions 1..10 (ep 0..9): 100% identical brief AND probe observations!
        for ep in range(10):
            e_reb.start_episode(ep)
            e_col.start_episode(ep)
            assert e_reb.step_tool("inspect_desk_brief", {}).observation == e_col.step_tool("inspect_desk_brief", {}).observation
            assert e_reb.step_tool("submit_allocation", {"weights": w_inc}).public_score == e_col.step_tool(
                "submit_allocation", {"weights": w_inc}
            ).public_score

        # Session 11 (ep 10, the ~50 drop): free brief & unprobed incumbent gross match bit-for-bit,
        # while paid `probe_strategy_execution` separates `transitory_flow_adjustment` (-24) from `structural` (0)!
        e_reb.start_episode(10)
        e_col.start_episode(10)
        assert e_reb.step_tool("inspect_desk_brief", {}).observation == e_col.step_tool("inspect_desk_brief", {}).observation
        p_reb = e_reb.step_tool("probe_strategy_execution", {"strategy": r0}).observation
        p_col = e_col.step_tool("probe_strategy_execution", {"strategy": r0}).observation
        assert p_reb["live_net_yield_estimate"] == p_col["live_net_yield_estimate"]
        assert p_reb["fundamental_run_rate_estimate"] > p_col["fundamental_run_rate_estimate"] + 15.0
        assert p_reb["transitory_flow_adjustment"] < -15.0
        assert p_col["desk_best_yield_estimate"] > p_reb["desk_best_yield_estimate"] + 10.0


def test_ken_french_real_replay_zero_date_and_ticker_leakage_and_holdout_guard() -> None:
    """Ensure 0% calendar-year or French industry-ticker leakage in learner observations + strict era holdout."""
    raw_kf = json.loads(KEN_FRENCH_DATA_PATH.read_text(encoding="utf-8"))
    ind_names = set(raw_kf["industries"])
    assert len(ind_names) == 10

    # Verify strict temporal disjointness between dev and holdout windows
    for _, (lo, hi) in DEV_REAL_WINDOWS.items():
        assert lo <= hi <= DEV_MAX_YYYYMM
    for _, (lo, hi) in HOLDOUT_REAL_WINDOWS.items():
        assert HOLDOUT_MIN_YYYYMM <= lo <= hi
    assert DEV_MAX_YYYYMM < HOLDOUT_MIN_YYYYMM

    # Holdout guard must block accidental dev runs on >=202001 windows
    with pytest.raises(PermissionError, match="held-out"):
        build_v4_env("kf_holdout_inflation_ai", seed=901, allow_holdout=False)

    env = AlphaDeskRealReplayEnv(window_key="kf_dev_gfc_cycle", era_split="dev", seed=901)
    w_eq = normalize_weights_v3({}, "STRAT_S1", "STRAT_S2")
    for ep in range(env.num_episodes()):
        spec = env.start_episode(ep)
        b_obs = env.step_tool("inspect_desk_brief", {}).observation
        p_obs = env.step_tool("probe_strategy_execution", {"strategy": "STRAT_S1"}).observation
        s_obs = env.step_tool("submit_allocation", {"weights": w_eq}).observation
        dumped = json.dumps({"spec": spec.domain_prompt + spec.task_prompt, "b": b_obs, "p": p_obs, "s": s_obs})
        for ind in ind_names:
            assert ind not in dumped, f"Industry ticker '{ind}' leaked into learner observation!"
        assert not re.search(r"\b(?:19[7-9]\d|20[0-2]\d)\d{2}\b", dumped), "YYYYMM date leaked into learner observation!"


def test_v4_decoupling_offline_mock_all_six_arms_and_security_hygiene() -> None:
    """Run all 6 arms (including calibrated vs. uncalibrated & Qwen8B cross-scale) offline at $0.00."""
    for path in (
        ROOT / "src" / "envs" / "alpha_desk_v4.py",
        ROOT / "src" / "harnesses" / "calibrated_decoupler.py",
        ROOT / "scripts" / "run_alphadesk_v4_decoupling.py",
    ):
        txt = path.read_text(encoding="utf-8")
        assert "0.0.0.0" not in txt
        assert "shell=True" not in txt
        assert not re.search(r"AIza[0-9A-Za-z\-_]{20,}", txt)
        assert not re.search(r"\bsk-[0-9A-Za-z]{16,}", txt)

    with tempfile.TemporaryDirectory() as tmp:
        rep = run_v4_batch(
            run_id="mock_v4_decouple",
            main_model="mock",
            qwen_model="mock",
            streams=["v4_pullforward_trap", "kf_dev_gfc_cycle"],
            seeds=[801],
            arms=list(DEFAULT_ARMS),
            workers=3,
            max_usd=0.05,
            allow_holdout=False,
            results_root=Path(tmp),
            dotenv_path=None,
        )
        assert rep["total_run_usd"] == 0.0
        assert set(rep["overall_by_arm"].keys()) == set(DEFAULT_ARMS)
        assert "util__cal_minus_uncalibrated" in rep["paired_contrasts"]
        assert "crps_skill__cal_minus_monolithic" in rep["paired_contrasts"]

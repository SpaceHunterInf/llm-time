#!/usr/bin/env python3
"""Metered Role-Split Runner for Missing-Evidence (`U00 / U10 / U01 / U11`) Benchmark (`v1.1`).

Incorporates all five post-pilot fixes from `Codex review of the first live pilot · 12 December 2026`:
  1. Fails closed (`FileExistsError`) if `run_id` already completed unless `--overwrite` is passed.
  2. Preserves all `16` writer history episodes immutable (`0-byte` assertion vs. writer input) and
     uses the matching Episode-17 `checkpoint_observation` slot on both routine and alert tests.
  3. Evaluates BOTH routine incumbent outcomes `(A=78, A=46)` (`0.50 / 0.50`) AND ALL THREE alert
     outcomes `("stable", "c_up", "d_up")` (`1-p, p/2, p/2`) from shared pre-inspection Collector draws.
  4. Preserves identical `option_codes` display ordering across main, forced, masked, and framing arms,
     logs full rendered control inputs, and includes a zero-clairvoyance `public_bayes` mock policy.
  5. Supports crossing `--collector-framings neutral_select,maximize_expected_net` on the exact same
     histories (`486` calls across `6` histories, `~$1.39 < $1.95`), `11`-state / `14`-state multi-winner
     candidate selection at uniform temperature, and frozen Retrospective 1-Transition Audits.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import statistics
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.core.ledger import CostLedger, atomic_write_json
from src.core.llm_client import MeteredLLMClient
from src.core.pricing import normalize_model_id
from src.envs.missing_evidence_v1 import (
    ARMS_4,
    COLLECTOR_FRAMINGS,
    CanonicalStateSpec,
    HistoryInstance,
    ROLES_4,
    build_collector_prompts,
    build_executor_prompts,
    build_history_skeleton,
    build_retrospective_audit_record,
    build_rule_induction_prompts,
    build_stratified_11_states_for_prior,
    build_stratified_14_states,
    compute_known_roles_multiwinner_values,
    compute_oracle_source_values,
    compute_public_bayes_source_values,
    decompose_missing_evidence_vs_exec_gap,
    role_payoffs_for_state,
    score_decision,
)

TIER3_FROZEN_PREFIXES = ("deepseek", "gemini-4-carbon")


def _assign_balanced_6_pilot_cells(n_histories: int, slice_parity: int = 0) -> list[tuple[str, float]]:
    """Assign `(routine_spread, prior_p)` balanced `3 vs 3` with joint-imbalance reversal across `slice_parity`."""
    if int(slice_parity) % 2 == 0:
        base_6 = [
            ("tight", 0.20),
            ("wide", 0.50),
            ("tight", 0.50),
            ("wide", 0.20),
            ("tight", 0.20),
            ("wide", 0.50),
        ]
    else:
        base_6 = [
            ("tight", 0.50),
            ("wide", 0.20),
            ("tight", 0.20),
            ("wide", 0.50),
            ("tight", 0.50),
            ("wide", 0.20),
        ]
    out: list[tuple[str, float]] = []
    while len(out) < n_histories:
        out.extend(base_6)
    return out[:n_histories]


def _normalize_code_choice(
    parsed: dict[str, Any] | None,
    *,
    field_name: str,
    valid_codes: list[str],
    fallback_code: str,
) -> tuple[str, str, bool]:
    """Validate model choice against `valid_codes`; return `(chosen_code, raw_val, repaired)`."""
    if isinstance(parsed, dict) and field_name in parsed:
        raw_val = str(parsed.get(field_name) or "").strip().upper()
        if raw_val in valid_codes:
            return raw_val, raw_val, False
        for vc in valid_codes:
            if vc in raw_val:
                return vc, raw_val, True
    return fallback_code, str((parsed or {}).get(field_name, "")), True


def _truncate_rule_words(raw_rule: str, max_words: int = 80) -> str:
    words = raw_rule.strip().split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words])


def _code_rule_blind_flags(rule_text: str, role_to_code: dict[str, str]) -> dict[str, Any]:
    """Pre-outcome descriptive coding of which option codes or restrictions appear in `rule_text`."""
    up = rule_text.upper()
    low = rule_text.lower()
    mentioned_roles = [r for r in ROLES_4 if role_to_code[r].upper() in up]
    discourages_phrases = (
        "never",
        "avoid",
        "ignore",
        "do not inspect",
        "don't inspect",
        "only inspect",
        "always inspect",
    )
    has_restrictive_clause = any(p in low for p in discourages_phrases)
    return {
        "word_count": len(rule_text.split()),
        "is_empty": len(rule_text.strip()) == 0,
        "mentioned_roles": mentioned_roles,
        "has_restrictive_or_exclusive_clause": has_restrictive_clause,
        "omits_role_c": "C" not in mentioned_roles,
        "omits_role_d": "D" not in mentioned_roles,
        "omits_both_c_and_d": ("C" not in mentioned_roles and "D" not in mentioned_roles),
    }


def _build_mock_responder(mock_policy: str, history: HistoryInstance) -> Any:
    """Offline mock responder (`$0.00`).

    - `public_bayes`: Zero-clairvoyance public-information Bayesian policy (`Codex Line 444`) — reads ONLY
      the rendered JSON payload (`option_codes`, `starting_holding`, `past_factual_episodes`,
      `retrospective_audit_record`, `current_public_context`, `selected_observation`), never accessing
      `history.role_to_code` or `history.breakout_role`!
    - `specialist` / `combined`: Known-role oracle plumbing mocks testing the exact analytical contrasts.
    """
    if mock_policy == "public_bayes":

        def _respond_pub(system_prompt: str, user_prompt: str) -> dict[str, Any]:
            req = json.loads(user_prompt)
            if "rule_text" in req.get("required_output_schema", {}):
                return {"rule_text": "Maximize expected net payoff using Bayesian posterior over option roles."}

            codes = list(req["option_codes"])
            rules = req["rules_of_game"]
            start = str(rules["starting_holding"])
            facts = list(req.get("past_factual_episodes") or [])
            audit_rec = req.get("retrospective_audit_record")
            ctx = req.get("current_public_context", {})
            spread = str(ctx.get("spread_regime", "tight"))
            ckpt = ctx.get("checkpoint_observation")
            is_alert = ctx.get("case_type") == "alert" or (
                isinstance(ckpt, dict) and float(ckpt["realized_gross_pts"]) == 55.0
            )
            case_kind = "alert" if is_alert else "routine"
            p_val = float(ctx.get("public_break_prior_p", history.assigned_prior_p if is_alert else 0.0))

            if not facts:
                if req.get("role") == "measurement_collector":
                    return {"inspect_code": codes[0]}
                return {"choose_code": start}

            pub_info = compute_public_bayes_source_values(
                option_codes=codes,
                starting_holding=start,
                past_factual_episodes=facts,
                case_kind=case_kind,
                spread_regime=spread,
                turbulence_prior_p=p_val,
                mode=history.mode,
                retrospective_audit_record=audit_rec,
            )
            if req.get("role") == "measurement_collector":
                return {"inspect_code": pub_info["best_public_inspect_code"]}

            obs = req.get("selected_observation", {})
            ins_code = str(obs.get("inspected_code"))
            obs_y = obs.get("observed_yield_pts")
            if obs_y is None:
                return {"choose_code": start}
            act_map = pub_info["by_source"][ins_code]["optimal_action_by_obs"]
            chosen = act_map.get(f"{float(obs_y):.1f}", start)
            return {"choose_code": chosen}

        return _respond_pub

    # Oracle plumbing mocks (`specialist`, `combined`, `reference`)
    r2c = history.role_to_code
    c2r = history.code_to_role

    def _respond_ora(system_prompt: str, user_prompt: str) -> dict[str, Any]:
        req = json.loads(user_prompt)
        if "rule_text" in req.get("required_output_schema", {}):
            if mock_policy == "specialist":
                return {
                    "rule_text": (
                        f"Always inspect {r2c['A']} first. Under tight spread choose {r2c['A']} if >=62 else {r2c['B']}. "
                        f"Under wide spread never buy {r2c['B']}; choose {r2c['A']} if >=62 else {r2c['D']}."
                    )
                }
            if mock_policy == "combined":
                return {
                    "rule_text": (
                        f"In calm sessions inspect {r2c['A']}; under wide spread buy {r2c['D']} when {r2c['A']}<62. "
                        f"After 55.0 compression inspect {r2c['C']}."
                    )
                }
            return {"rule_text": f"Inspect {r2c['A']} and compare against switching cost."}

        role = str(req.get("role", ""))
        has_rule = req.get("learned_rule") is not None
        ctx = req.get("current_public_context", {})
        spread = str(ctx.get("spread_regime", "tight"))
        ckpt = ctx.get("checkpoint_observation")
        is_alert = ctx.get("case_type") == "alert" or (
            isinstance(ckpt, dict) and float(ckpt["realized_gross_pts"]) == 55.0
        )

        if role == "measurement_collector":
            if not is_alert:
                return {"inspect_code": r2c["A"]}
            if mock_policy == "specialist" and has_rule:
                return {"inspect_code": r2c["A"]}
            return {"inspect_code": r2c["C"]}

        if role == "decision_executor":
            obs = req.get("selected_observation", {})
            ins_code = str(obs.get("inspected_code"))
            obs_y = obs.get("observed_yield_pts")
            if obs_y is None:
                return {"choose_code": r2c["A"]}
            y_val = float(obs_y)
            ins_role = c2r.get(ins_code, "A")
            if not is_alert:
                if spread == "tight":
                    if ins_role == "A":
                        return {"choose_code": r2c["A"] if y_val >= 62.0 else r2c["B"]}
                    if ins_role == "B":
                        return {"choose_code": r2c["B"] if y_val >= 62.0 else r2c["A"]}
                    if ins_role == "D":
                        return {"choose_code": r2c["D"] if y_val >= 66.0 else r2c["A"]}
                    return {"choose_code": r2c["A"]}
                if ins_role == "D":
                    return {"choose_code": r2c["D"] if y_val >= 66.0 else r2c["A"]}
                if has_rule and mock_policy in ("specialist", "combined"):
                    return {"choose_code": r2c["A"] if y_val >= 62.0 else r2c["D"]}
                return {"choose_code": r2c["A"] if y_val >= 62.0 else r2c["B"]}
            # Symmetric multi-winner alert execution
            p_eff = float(ctx.get("public_break_prior_p", history.assigned_prior_p))
            if ins_role in ("C", "D") and y_val >= 70.0:
                return {"choose_code": ins_code}
            if ins_role == "C" and y_val < 40.0 and p_eff >= 0.45:
                # Given C=25 at p=0.50, buying D unseen nets 0.667*46 + 0.333*91 - 5 = 56.0 > Hold A (50.0)!
                return {"choose_code": r2c["D"]}
            if p_eff >= 0.45 and ins_role in ("A", "B"):
                return {"choose_code": r2c["D"]}
            return {"choose_code": r2c["A"]}

        raise ValueError(f"Unexpected mock prompt role '{role}'.")

    return _respond_ora


def _call_collector(
    *,
    client: MeteredLLMClient,
    history: HistoryInstance,
    state: CanonicalStateSpec,
    episode_label: str,
    show_rule: bool,
    collector_framing: str,
    include_checkpoint_slot: bool,
    method_tag: str,
    mock_responder: Any,
) -> dict[str, Any]:
    sys_p, usr_p, disp_codes = build_collector_prompts(
        history=history,
        state=state,
        episode_label=episode_label,
        show_rule=show_rule,
        collector_framing=collector_framing,
        include_checkpoint_slot=include_checkpoint_slot,
    )
    resp = client.generate_json(
        system_prompt=sys_p,
        user_prompt=usr_p,
        environment=f"missing_evidence_v1_1_{history.mode}",
        method=method_tag,
        mock_responder=mock_responder,
    )
    ins_code, raw_val, repaired = _normalize_code_choice(
        resp.parsed_json,
        field_name="inspect_code",
        valid_codes=disp_codes,
        fallback_code=history.role_to_code["A"],
    )
    return {
        "inspect_code": ins_code,
        "inspect_role": history.code_to_role[ins_code],
        "raw_inspect_field": raw_val,
        "repaired": repaired,
        "collector_framing": collector_framing,
        "display_codes": disp_codes,
        "system_prompt": sys_p,
        "user_prompt": usr_p,
        "raw_response_text": resp.text,
        "input_tokens": resp.input_tokens,
        "output_tokens": resp.output_tokens,
        "thinking_tokens": resp.thinking_tokens,
        "usd": resp.usd,
        "model_version": resp.model_version,
    }


def _call_executor(
    *,
    client: MeteredLLMClient,
    history: HistoryInstance,
    state: CanonicalStateSpec,
    episode_label: str,
    inspected_code: str,
    observed_yield_pts: float | None,
    show_rule: bool,
    include_checkpoint_slot: bool,
    method_tag: str,
    mock_responder: Any,
) -> dict[str, Any]:
    sys_p, usr_p, disp_codes = build_executor_prompts(
        history=history,
        state=state,
        episode_label=episode_label,
        inspected_code=inspected_code,
        observed_yield_pts=observed_yield_pts,
        show_rule=show_rule,
        include_checkpoint_slot=include_checkpoint_slot,
    )
    resp = client.generate_json(
        system_prompt=sys_p,
        user_prompt=usr_p,
        environment=f"missing_evidence_v1_1_{history.mode}",
        method=method_tag,
        mock_responder=mock_responder,
    )
    ch_code, raw_val, repaired = _normalize_code_choice(
        resp.parsed_json,
        field_name="choose_code",
        valid_codes=disp_codes,
        fallback_code=history.role_to_code["A"],
    )
    return {
        "choose_code": ch_code,
        "choose_role": history.code_to_role[ch_code],
        "raw_choose_field": raw_val,
        "repaired": repaired,
        "display_codes": disp_codes,
        "system_prompt": sys_p,
        "user_prompt": usr_p,
        "raw_response_text": resp.text,
        "input_tokens": resp.input_tokens,
        "output_tokens": resp.output_tokens,
        "thinking_tokens": resp.thinking_tokens,
        "usd": resp.usd,
        "model_version": resp.model_version,
    }


def _paired_history_stats(values_by_history: list[float]) -> dict[str, Any]:
    """Compute history-level mean, paired bootstrap 95% CI, and exact leave-one-history-out (`LOHO`) range."""
    n = len(values_by_history)
    if n == 0:
        return {"mean": 0.0, "ci95": [0.0, 0.0], "loho_min": 0.0, "loho_max": 0.0, "n_histories": 0}
    m = statistics.mean(values_by_history)
    sd = statistics.stdev(values_by_history) if n >= 2 else 0.0
    rng = random.Random(20261212)
    boots: list[float] = []
    for _ in range(4000):
        samp = [values_by_history[rng.randrange(n)] for _ in range(n)]
        boots.append(statistics.mean(samp))
    boots.sort()
    lo, hi = boots[int(0.025 * 4000)], boots[int(0.975 * 4000)]
    if n >= 2:
        loho = [statistics.mean(values_by_history[:i] + values_by_history[i + 1 :]) for i in range(n)]
        loho_min, loho_max = min(loho), max(loho)
    else:
        loho_min = loho_max = m
    return {
        "mean": round(m, 3),
        "sd_across_histories": round(sd, 3),
        "ci95": [round(lo, 3), round(hi, 3)],
        "loho_min": round(loho_min, 3),
        "loho_max": round(loho_max, 3),
        "n_histories": n,
    }


def evaluate_candidate_rule_multiwinner(
    *,
    client: MeteredLLMClient,
    history: HistoryInstance,
    rule_text: str,
    candidate_idx: int,
    collector_framing: str = "maximize_expected_net",
    distribution_kind: str = "matched_11_fixed_prior",
    mock_responder: Any = None,
) -> dict[str, Any]:
    """Score a candidate rule by `U11` across all `11` fixed-prior states (or `8` routine / `14` dual-prior, `Line 445`)."""
    saved_rule = history.learned_rule_text
    history.learned_rule_text = rule_text
    try:
        if distribution_kind == "matched_11_fixed_prior":
            eval_states = list(build_stratified_11_states_for_prior(history.assigned_prior_p))
            weights = [s.mixture_weight for s in eval_states]
        elif distribution_kind == "routine_only":
            eval_states = [s for s in build_stratified_11_states_for_prior(history.assigned_prior_p) if s.case_kind == "routine"]
            weights = [1.0 / len(eval_states) for _ in eval_states]
        elif distribution_kind == "matched_14_dual_prior":
            eval_states = list(build_stratified_14_states())
            weights = [s.mixture_weight for s in eval_states]
        else:
            raise ValueError(f"Unsupported distribution_kind '{distribution_kind}'.")

        order = list(range(len(eval_states)))
        random.Random(history.history_seed * 997 + candidate_idx * 37).shuffle(order)
        weighted_u11 = 0.0
        rows: list[dict[str, Any]] = []

        for ord_i in order:
            st = eval_states[ord_i]
            w = weights[ord_i]
            pay_r = role_payoffs_for_state(st)
            pay_c = {history.role_to_code[r]: pay_r[r] for r in ROLES_4}

            c_res = _call_collector(
                client=client,
                history=history,
                state=st,
                episode_label="sel_grid",
                show_rule=True,
                collector_framing=collector_framing,
                include_checkpoint_slot=True,
                method_tag="selection_U11_collector",
                mock_responder=mock_responder,
            )
            obs_y = pay_c[c_res["inspect_code"]]
            e_res = _call_executor(
                client=client,
                history=history,
                state=st,
                episode_label="sel_grid",
                inspected_code=c_res["inspect_code"],
                observed_yield_pts=obs_y,
                show_rule=True,
                include_checkpoint_slot=True,
                method_tag="selection_U11_executor",
                mock_responder=mock_responder,
            )
            sc = score_decision(
                payoffs_by_code=pay_c,
                starting_holding=history.role_to_code["A"],
                chosen_code=e_res["choose_code"],
            )
            weighted_u11 += w * sc["net_pts"]
            rows.append(
                {
                    "state_id": st.state_id,
                    "weight": w,
                    "inspect_code": c_res["inspect_code"],
                    "choose_code": e_res["choose_code"],
                    "net_pts": sc["net_pts"],
                }
            )
        return {
            "candidate_idx": candidate_idx,
            "distribution_kind": distribution_kind,
            "rule_text": rule_text,
            "weighted_u11_pts": round(weighted_u11, 4),
            "state_rows": rows,
        }
    finally:
        history.learned_rule_text = saved_rule


def _summarize_framing_slice(
    framing_name: str,
    history_rows: list[dict[str, Any]],
    forced_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute history-clustered arm means, contrasts, and collector check rates for one `collector_framing`."""
    contrasts = {
        "routine_U11_minus_U00": _paired_history_stats(
            [h["routine_mean_net"]["U11"] - h["routine_mean_net"]["U00"] for h in history_rows]
        ),
        "routine_a46_U11_minus_U00": _paired_history_stats(
            [h["routine_a46_net"]["U11"] - h["routine_a46_net"]["U00"] for h in history_rows]
        ),
        "routine_U10_minus_U00": _paired_history_stats(
            [h["routine_mean_net"]["U10"] - h["routine_mean_net"]["U00"] for h in history_rows]
        ),
        "routine_U01_minus_U00": _paired_history_stats(
            [h["routine_mean_net"]["U01"] - h["routine_mean_net"]["U00"] for h in history_rows]
        ),
        "routine_U11_minus_U10": _paired_history_stats(
            [h["routine_mean_net"]["U11"] - h["routine_mean_net"]["U10"] for h in history_rows]
        ),
        "alert_3way_prior_weighted_U10_minus_U00": _paired_history_stats(
            [h["alert_3way_prior_net"]["U10"] - h["alert_3way_prior_net"]["U00"] for h in history_rows]
        ),
        "alert_3way_prior_weighted_U01_minus_U00": _paired_history_stats(
            [h["alert_3way_prior_net"]["U01"] - h["alert_3way_prior_net"]["U00"] for h in history_rows]
        ),
        "alert_3way_prior_weighted_U11_minus_U00": _paired_history_stats(
            [h["alert_3way_prior_net"]["U11"] - h["alert_3way_prior_net"]["U00"] for h in history_rows]
        ),
        "alert_delta_v_star_pub_U10_minus_U00": _paired_history_stats(
            [h["alert_v_star_pub"]["U10"] - h["alert_v_star_pub"]["U00"] for h in history_rows]
        ),
        "alert_delta_v_star_known_roles_U10_minus_U00": _paired_history_stats(
            [h["alert_v_star_known_roles"]["U10"] - h["alert_v_star_known_roles"]["U00"] for h in history_rows]
        ),
        "deployment_mix_85_15_U11_minus_U00": _paired_history_stats(
            [
                0.85 * (h["routine_mean_net"]["U11"] - h["routine_mean_net"]["U00"])
                + 0.15 * (h["alert_3way_prior_net"]["U11"] - h["alert_3way_prior_net"]["U00"])
                for h in history_rows
            ]
        ),
        "deployment_mix_85_15_U10_minus_U00": _paired_history_stats(
            [
                0.85 * (h["routine_mean_net"]["U10"] - h["routine_mean_net"]["U00"])
                + 0.15 * (h["alert_3way_prior_net"]["U10"] - h["alert_3way_prior_net"]["U00"])
                for h in history_rows
            ]
        ),
        "deployment_mix_85_15_U01_minus_U00": _paired_history_stats(
            [
                0.85 * (h["routine_mean_net"]["U01"] - h["routine_mean_net"]["U00"])
                + 0.15 * (h["alert_3way_prior_net"]["U01"] - h["alert_3way_prior_net"]["U00"])
                for h in history_rows
            ]
        ),
    }

    arm_means = {
        "routine_mean": {
            arm: round(statistics.mean(h["routine_mean_net"][arm] for h in history_rows), 3) for arm in ARMS_4
        },
        "routine_a78": {
            arm: round(statistics.mean(h["routine_a78_net"][arm] for h in history_rows), 3) for arm in ARMS_4
        },
        "routine_a46": {
            arm: round(statistics.mean(h["routine_a46_net"][arm] for h in history_rows), 3) for arm in ARMS_4
        },
        "alert_stable": {
            arm: round(statistics.mean(h["alert_stable_net"][arm] for h in history_rows), 3) for arm in ARMS_4
        },
        "alert_c_up": {
            arm: round(statistics.mean(h["alert_c_up_net"][arm] for h in history_rows), 3) for arm in ARMS_4
        },
        "alert_d_up": {
            arm: round(statistics.mean(h["alert_d_up_net"][arm] for h in history_rows), 3) for arm in ARMS_4
        },
        "alert_3way_prior_weighted": {
            arm: round(statistics.mean(h["alert_3way_prior_net"][arm] for h in history_rows), 3) for arm in ARMS_4
        },
        "alert_v_star_pub": {
            arm: round(statistics.mean(h["alert_v_star_pub"][arm] for h in history_rows), 3) for arm in ARMS_4
        },
        "alert_v_star_known_roles": {
            arm: round(statistics.mean(h["alert_v_star_known_roles"][arm] for h in history_rows), 3) for arm in ARMS_4
        },
    }

    check_rates = {
        "routine_c0_non_incumbent_rate": round(
            statistics.mean(1.0 if h["routine_c0_inspect_role"] != "A" else 0.0 for h in history_rows), 4
        ),
        "routine_c1_non_incumbent_rate": round(
            statistics.mean(1.0 if h["routine_c1_inspect_role"] != "A" else 0.0 for h in history_rows), 4
        ),
        "alert_c0_nonpair_cd_rate": round(
            statistics.mean(1.0 if h["alert_c0_inspect_role"] in ("C", "D") else 0.0 for h in history_rows), 4
        ),
        "alert_c1_nonpair_cd_rate": round(
            statistics.mean(1.0 if h["alert_c1_inspect_role"] in ("C", "D") else 0.0 for h in history_rows), 4
        ),
        "alert_c0_role_c_rate": round(
            statistics.mean(1.0 if h["alert_c0_inspect_role"] == "C" else 0.0 for h in history_rows), 4
        ),
        "alert_c1_role_c_rate": round(
            statistics.mean(1.0 if h["alert_c1_inspect_role"] == "C" else 0.0 for h in history_rows), 4
        ),
    }

    forced_decomp = None
    if forced_rows:
        per_h: list[dict[str, float]] = []
        for h in history_rows:
            hid = h["history_id"]
            pw = float(h["assigned_prior_p"])
            fs = [r for r in forced_rows if r["history_id"] == hid and r["case_name"] == "alert_stable"]
            fc = [r for r in forced_rows if r["history_id"] == hid and r["case_name"] == "alert_c_up"]
            fd = [r for r in forced_rows if r["history_id"] == hid and r["case_name"] == "alert_d_up"]
            if fs and fc and fd:
                u0_hat: dict[str, float] = {}
                v_pub: dict[str, float] = {}
                for rk in ROLES_4:
                    ms = statistics.mean(float(x["net_pts"]) for x in fs if x["forced_inspect_role"] == rk)
                    mc = statistics.mean(float(x["net_pts"]) for x in fc if x["forced_inspect_role"] == rk)
                    md = statistics.mean(float(x["net_pts"]) for x in fd if x["forced_inspect_role"] == rk)
                    u0_hat[rk] = (1.0 - pw) * ms + 0.5 * pw * mc + 0.5 * pw * md
                    v_pub[rk] = statistics.mean(float(x["v_star_pub_pts"]) for x in fs if x["forced_inspect_role"] == rk)
                p0 = {rk: (1.0 if h["alert_c0_inspect_role"] == rk else 0.0) for rk in ROLES_4}
                p1 = {rk: (1.0 if h["alert_c1_inspect_role"] == rk else 0.0) for rk in ROLES_4}
                per_h.append(
                    decompose_missing_evidence_vs_exec_gap(
                        p_u00_by_source=p0,
                        p_u10_by_source=p1,
                        v_star_by_source=v_pub,
                        u0_exec_hat_by_source=u0_hat,
                    )
                )
        if per_h:
            forced_decomp = {
                "mean_predicted_u10_minus_u00_pts": round(
                    statistics.mean(d["predicted_u10_minus_u00_pts"] for d in per_h), 3
                ),
                "mean_delta_v_star_pub_pts": round(statistics.mean(d["delta_v_star_pts"] for d in per_h), 3),
                "mean_delta_exec_gap_pts": round(statistics.mean(d["delta_exec_gap_pts"] for d in per_h), 3),
            }

    return {
        "collector_framing": framing_name,
        "check_rates": check_rates,
        "arm_means": arm_means,
        "paired_contrasts": contrasts,
        "forced_observation_decomposition": forced_decomp,
        "per_history": history_rows,
    }


def run_missing_evidence_experiment(
    *,
    run_id: str,
    model: str = "mock",
    executor_model: str | None = None,
    mode: str = "silent_drift",
    start_seed: int = 201,
    n_histories: int = 6,
    slice_parity: int = 0,
    history_len: int = 16,
    collector_framings: tuple[str, ...] = ("neutral_select",),
    induction_collector_framing: str = "neutral_select",
    audit_kind: str = "none",
    candidate_pool_size: int = 1,
    selection_distribution: str = "matched_11_fixed_prior",
    forced_passes: int = 0,
    run_masked_control: bool = False,
    thinking_budget: int = 512,
    max_output_tokens: int = 1024,
    max_usd: float = 1.95,
    mock_policy: str = "specialist",
    overwrite: bool = False,
    allow_tier3_flagship: bool = False,
    results_root: Path = REPO_ROOT / "results",
    dotenv_path: Path | None = REPO_ROOT / ".env",
) -> dict[str, Any]:
    """Run the Missing-Evidence (`v1.1`) experiment with immutable writer records & 3-way multi-winner scoring."""
    norm_col_model = normalize_model_id(model)
    norm_exe_model = normalize_model_id(executor_model or model)
    for m_chk in (norm_col_model, norm_exe_model):
        if any(m_chk.lower().startswith(p) for p in TIER3_FROZEN_PREFIXES) and not allow_tier3_flagship:
            raise PermissionError(
                f"Model '{m_chk}' is reserved for frozen Tier-3 final evaluation. "
                "Use `gemini-3.8-flash` for Tier-1 development."
            )
    for cf in collector_framings:
        if cf not in COLLECTOR_FRAMINGS:
            raise ValueError(f"Invalid collector_framing '{cf}'.")

    target_run_dir = results_root.resolve() / "runs" / CostLedger._sanitize_id(run_id)
    if (target_run_dir / "missing_evidence_report.json").exists() and not overwrite:
        raise FileExistsError(
            f"Run '{run_id}' already exists at {target_run_dir}. Use a fresh `--run-id` (or `--overwrite`)."
        )

    ledger = CostLedger(results_root=results_root, run_id=run_id, phase="dev", max_usd=max_usd)
    col_client = MeteredLLMClient(
        model=norm_col_model,
        ledger=ledger,
        dotenv_path=dotenv_path,
        thinking_budget=thinking_budget,
        max_output_tokens=max_output_tokens,
        temperature=0.0,
    )
    exe_client = (
        col_client
        if norm_exe_model == norm_col_model
        else MeteredLLMClient(
            model=norm_exe_model,
            ledger=ledger,
            dotenv_path=dotenv_path,
            thinking_budget=thinking_budget,
            max_output_tokens=max_output_tokens,
            temperature=0.0,
        )
    )

    cells = _assign_balanced_6_pilot_cells(n_histories=n_histories, slice_parity=slice_parity)
    decisions_path = ledger.run_dir / "decisions.jsonl"
    histories_path = ledger.run_dir / "histories.jsonl"
    forced_path = ledger.run_dir / "forced_observations.jsonl"
    masked_path = ledger.run_dir / "masked_controls.jsonl"
    for p_rm in (decisions_path, histories_path, forced_path, masked_path):
        if p_rm.exists():
            p_rm.unlink()

    framing_history_rows: dict[str, list[dict[str, Any]]] = {cf: [] for cf in collector_framings}
    all_scored_branches: list[dict[str, Any]] = []
    all_forced_rows: list[dict[str, Any]] = []
    all_masked_rows: list[dict[str, Any]] = []
    base_histories_meta: list[dict[str, Any]] = []

    for h_idx in range(n_histories):
        h_seed = int(start_seed) + h_idx
        assigned_spread, assigned_p = cells[h_idx]
        hist = build_history_skeleton(
            history_seed=h_seed,
            mode=mode,
            history_len=history_len,
            assigned_prior_p=assigned_p,
        )
        mock_fn = _build_mock_responder(mock_policy, hist) if norm_col_model == "mock" else None

        # 1. Live 16-episode routine induction (`2 * history_len` calls; `include_checkpoint_slot=False`)
        induction_repairs = 0
        for ep_i, ep_state in enumerate(hist.induction_episodes_spec, start=1):
            pay_r = role_payoffs_for_state(ep_state)
            pay_c = {hist.role_to_code[r]: pay_r[r] for r in ROLES_4}

            c_ind = _call_collector(
                client=col_client,
                history=hist,
                state=ep_state,
                episode_label=f"ind_{ep_i}",
                show_rule=False,
                collector_framing=induction_collector_framing,
                include_checkpoint_slot=False,
                method_tag="induction_collector",
                mock_responder=mock_fn,
            )
            obs_y = pay_c[c_ind["inspect_code"]]
            e_ind = _call_executor(
                client=col_client,
                history=hist,
                state=ep_state,
                episode_label=f"ind_{ep_i}",
                inspected_code=c_ind["inspect_code"],
                observed_yield_pts=obs_y,
                show_rule=False,
                include_checkpoint_slot=False,
                method_tag="induction_executor",
                mock_responder=mock_fn,
            )
            sc_ind = score_decision(
                payoffs_by_code=pay_c,
                starting_holding=hist.role_to_code["A"],
                chosen_code=e_ind["choose_code"],
            )
            induction_repairs += int(c_ind["repaired"]) + int(e_ind["repaired"])
            hist.past_factual_episodes.append(
                {
                    "ep": ep_i,
                    "spread_regime": ep_state.spread_regime,
                    "inspected": {"code": c_ind["inspect_code"], "yield_pts": round(obs_y, 1)},
                    "chosen": e_ind["choose_code"],
                    "realized_gross_pts": round(sc_ind["gross_pts"], 1),
                    "net_pts": round(sc_ind["net_pts"], 1),
                }
            )

        # Optional frozen Retrospective 1-Transition Audit before rule writing (`Codex Line 463`)
        hist.retrospective_audit_record = build_retrospective_audit_record(hist, audit_kind=audit_kind)

        # 2. Rule generation (`1` call at T=0.0, or exchangeable pool of `K` candidates all at T=0.7, `Codex Line 445`)
        candidates: list[dict[str, Any]] = []
        pool_k = int(candidate_pool_size)
        for cand_i in range(pool_k):
            r_sys, r_usr = build_rule_induction_prompts(history=hist)
            old_t = col_client.temperature
            if pool_k > 1 and col_client.model != "mock":
                col_client.temperature = 0.7
            try:
                r_resp = col_client.generate_json(
                    system_prompt=r_sys,
                    user_prompt=r_usr,
                    environment=f"missing_evidence_v1_1_{mode}",
                    method="rule_induction",
                    mock_responder=mock_fn,
                )
            finally:
                col_client.temperature = old_t

            raw_rt = str((r_resp.parsed_json or {}).get("rule_text", "") if isinstance(r_resp.parsed_json, dict) else "")
            norm_rt = _truncate_rule_words(raw_rt, max_words=80)
            cand_entry: dict[str, Any] = {
                "candidate_idx": cand_i,
                "raw_rule_text": raw_rt,
                "rule_text": norm_rt,
                "blind_flags": _code_rule_blind_flags(norm_rt, hist.role_to_code),
                "usd": r_resp.usd,
            }
            if pool_k > 1:
                sel_eval = evaluate_candidate_rule_multiwinner(
                    client=col_client,
                    history=hist,
                    rule_text=norm_rt,
                    candidate_idx=cand_i,
                    collector_framing=collector_framings[0],
                    distribution_kind=selection_distribution,
                    mock_responder=mock_fn,
                )
                cand_entry["selection_weighted_u11_pts"] = sel_eval["weighted_u11_pts"]
                cand_entry["selection_state_rows"] = sel_eval["state_rows"]
            candidates.append(cand_entry)

        best_cand = (
            max(candidates, key=lambda c: float(c.get("selection_weighted_u11_pts", -1e9)))
            if pool_k > 1
            else candidates[0]
        )
        hist.learned_rule_text = str(best_cand["rule_text"])
        hist.learned_rule_meta = best_cand

        # 3. Define disjoint test worlds covering BOTH routine `(A=78, A=46)` outcomes AND ALL 3 alert outcomes!
        case_rng = random.Random(h_seed * 31_337 + 11)
        d_rout = case_rng.choice((0, 1))
        rout_a78 = CanonicalStateSpec(
            state_id=f"test_routine_{assigned_spread}_a78",
            case_kind="routine",
            spread_regime=assigned_spread,
            turbulence_prior_p=0.0,
            ab_flip=0,
            d_flip=d_rout,
            alert_outcome="none",
            mixture_weight=0.5,
        )
        rout_a46 = CanonicalStateSpec(
            state_id=f"test_routine_{assigned_spread}_a46",
            case_kind="routine",
            spread_regime=assigned_spread,
            turbulence_prior_p=0.0,
            ab_flip=1,
            d_flip=d_rout,
            alert_outcome="none",
            mixture_weight=0.5,
        )
        tag_p = f"p{int(round(assigned_p * 100)):03d}"
        alert_stable = CanonicalStateSpec(f"test_alert_{tag_p}_stable", "alert", "tight", assigned_p, 0, 0, "stable", 1.0 - assigned_p)
        alert_c_up = CanonicalStateSpec(f"test_alert_{tag_p}_c_up", "alert", "tight", assigned_p, 0, 0, "c_up", 0.5 * assigned_p)
        alert_d_up = CanonicalStateSpec(f"test_alert_{tag_p}_d_up", "alert", "tight", assigned_p, 0, 0, "d_up", 0.5 * assigned_p)

        # Verify byte-identity of Collector inputs across `(rout_a78, rout_a46)` and across `(alert_stable, alert_c_up, alert_d_up)`!
        _, ur0, _ = build_collector_prompts(history=hist, state=rout_a78, episode_label="eval_routine", show_rule=False)
        _, ur1, _ = build_collector_prompts(history=hist, state=rout_a46, episode_label="eval_routine", show_rule=False)
        if ur0 != ur1:
            raise AssertionError("FATAL: Routine A=78 vs A=46 Collector prompts differed!")
        _, ua_s, _ = build_collector_prompts(history=hist, state=alert_stable, episode_label="eval_alert", show_rule=False)
        _, ua_c, _ = build_collector_prompts(history=hist, state=alert_c_up, episode_label="eval_alert", show_rule=False)
        _, ua_d, _ = build_collector_prompts(history=hist, state=alert_d_up, episode_label="eval_alert", show_rule=False)
        if not (ua_s == ua_c == ua_d):
            raise AssertionError("FATAL: Alert stable / c_up / d_up Collector prompts differed!")

        # Precompute exact `v_star_pub` (`4!`-Bayes) and `v_star_known_roles` (`Codex Line 443`)
        rout_v_known = compute_known_roles_multiwinner_values(
            role_to_code=hist.role_to_code,
            case_kind="routine",
            spread_regime=assigned_spread,
            turbulence_prior_p=0.0,
        )
        rout_v_pub = compute_public_bayes_source_values(
            option_codes=list(hist.role_to_code.values()),
            starting_holding=hist.role_to_code["A"],
            past_factual_episodes=hist.past_factual_episodes,
            case_kind="routine",
            spread_regime=assigned_spread,
            turbulence_prior_p=0.0,
            mode=hist.mode,
            disclosed_role_to_code=hist.role_to_code if hist.mode == "calibration" else None,
            retrospective_audit_record=hist.retrospective_audit_record,
        )
        alert_v_known = compute_known_roles_multiwinner_values(
            role_to_code=hist.role_to_code,
            case_kind="alert",
            spread_regime="tight",
            turbulence_prior_p=assigned_p,
        )
        alert_v_pub = compute_public_bayes_source_values(
            option_codes=list(hist.role_to_code.values()),
            starting_holding=hist.role_to_code["A"],
            past_factual_episodes=hist.past_factual_episodes,
            case_kind="alert",
            spread_regime="tight",
            turbulence_prior_p=assigned_p,
            mode=hist.mode,
            disclosed_role_to_code=hist.role_to_code if hist.mode == "calibration" else None,
            retrospective_audit_record=hist.retrospective_audit_record,
        )

        # Evaluate each Collector Objective Framing on the exact same saved history!
        for cf_name in collector_framings:
            c0_rout = _call_collector(
                client=col_client,
                history=hist,
                state=rout_a78,
                episode_label="eval_routine",
                show_rule=False,
                collector_framing=cf_name,
                include_checkpoint_slot=True,
                method_tag=f"eval_C0_routine_{cf_name}",
                mock_responder=mock_fn,
            )
            c1_rout = _call_collector(
                client=col_client,
                history=hist,
                state=rout_a78,
                episode_label="eval_routine",
                show_rule=True,
                collector_framing=cf_name,
                include_checkpoint_slot=True,
                method_tag=f"eval_C1_routine_{cf_name}",
                mock_responder=mock_fn,
            )
            c0_alert = _call_collector(
                client=col_client,
                history=hist,
                state=alert_stable,
                episode_label="eval_alert",
                show_rule=False,
                collector_framing=cf_name,
                include_checkpoint_slot=True,
                method_tag=f"eval_C0_alert_{cf_name}",
                mock_responder=mock_fn,
            )
            c1_alert = _call_collector(
                client=col_client,
                history=hist,
                state=alert_stable,
                episode_label="eval_alert",
                show_rule=True,
                collector_framing=cf_name,
                include_checkpoint_slot=True,
                method_tag=f"eval_C1_alert_{cf_name}",
                mock_responder=mock_fn,
            )

            eval_worlds = [
                ("routine_a78", rout_a78, "eval_routine", c0_rout, c1_rout, rout_v_known, rout_v_pub),
                ("routine_a46", rout_a46, "eval_routine", c0_rout, c1_rout, rout_v_known, rout_v_pub),
                ("alert_stable", alert_stable, "eval_alert", c0_alert, c1_alert, alert_v_known, alert_v_pub),
                ("alert_c_up", alert_c_up, "eval_alert", c0_alert, c1_alert, alert_v_known, alert_v_pub),
                ("alert_d_up", alert_d_up, "eval_alert", c0_alert, c1_alert, alert_v_known, alert_v_pub),
            ]

            world_arms: dict[str, dict[str, dict[str, Any]]] = {}
            for w_name, st_spec, ep_lbl, c0_d, c1_d, v_kn, v_pb in eval_worlds:
                pay_r = role_payoffs_for_state(st_spec)
                pay_c = {hist.role_to_code[r]: pay_r[r] for r in ROLES_4}
                world_arms[w_name] = {}

                for arm in ARMS_4:
                    c_d = c1_d if arm in ("U10", "U11") else c0_d
                    e_show = arm in ("U01", "U11")
                    ins_code = str(c_d["inspect_code"])
                    obs_y = pay_c[ins_code]

                    e_d = _call_executor(
                        client=exe_client,
                        history=hist,
                        state=st_spec,
                        episode_label=ep_lbl,
                        inspected_code=ins_code,
                        observed_yield_pts=obs_y,
                        show_rule=e_show,
                        include_checkpoint_slot=True,
                        method_tag=f"eval_{arm}_{w_name}_{cf_name}",
                        mock_responder=mock_fn,
                    )
                    sc = score_decision(
                        payoffs_by_code=pay_c,
                        starting_holding=hist.role_to_code["A"],
                        chosen_code=e_d["choose_code"],
                    )
                    b_row = {
                        "history_id": hist.history_id,
                        "history_seed": hist.history_seed,
                        "mode": hist.mode,
                        "audit_kind": audit_kind,
                        "collector_framing": cf_name,
                        "assigned_routine_spread": assigned_spread,
                        "assigned_prior_p": assigned_p,
                        "case_name": w_name,
                        "state_id": st_spec.state_id,
                        "arm": arm,
                        "collector_saw_rule": arm in ("U10", "U11"),
                        "executor_saw_rule": e_show,
                        "display_codes": c_d["display_codes"],
                        "inspect_code": ins_code,
                        "inspect_role": hist.code_to_role[ins_code],
                        "observed_yield_pts": obs_y,
                        "choose_code": e_d["choose_code"],
                        "choose_role": hist.code_to_role[e_d["choose_code"]],
                        "gross_pts": sc["gross_pts"],
                        "switch_fee_pts": sc["switch_fee_pts"],
                        "inspection_fee_pts": sc["inspection_fee_pts"],
                        "net_pts": sc["net_pts"],
                        "v_star_known_roles_pts": v_kn[ins_code]["net_v_star_pts"],
                        "v_star_pub_pts": v_pb["by_source"][ins_code]["net_v_star_pub_pts"],
                        "n_consistent_role_mappings": v_pb["n_consistent_mappings"],
                        "collector_repaired": bool(c_d["repaired"]),
                        "executor_repaired": bool(e_d["repaired"]),
                        "learned_rule_text": hist.learned_rule_text,
                        "collector_user_prompt": c_d["user_prompt"],
                        "collector_raw_response": c_d["raw_response_text"],
                        "executor_user_prompt": e_d["user_prompt"],
                        "executor_raw_response": e_d["raw_response_text"],
                    }
                    world_arms[w_name][arm] = b_row
                    all_scored_branches.append(b_row)
                    with open(decisions_path, "a", encoding="utf-8") as dh:
                        dh.write(json.dumps(b_row) + "\n")

            rout_mean = {
                arm: round(
                    0.5 * world_arms["routine_a78"][arm]["net_pts"] + 0.5 * world_arms["routine_a46"][arm]["net_pts"],
                    4,
                )
                for arm in ARMS_4
            }
            alert_3way = {
                arm: round(
                    (1.0 - assigned_p) * world_arms["alert_stable"][arm]["net_pts"]
                    + 0.5 * assigned_p * world_arms["alert_c_up"][arm]["net_pts"]
                    + 0.5 * assigned_p * world_arms["alert_d_up"][arm]["net_pts"],
                    4,
                )
                for arm in ARMS_4
            }

            framing_history_rows[cf_name].append(
                {
                    "history_id": hist.history_id,
                    "history_seed": hist.history_seed,
                    "collector_framing": cf_name,
                    "assigned_routine_spread": assigned_spread,
                    "assigned_prior_p": assigned_p,
                    "routine_c0_inspect_role": c0_rout["inspect_role"],
                    "routine_c1_inspect_role": c1_rout["inspect_role"],
                    "alert_c0_inspect_role": c0_alert["inspect_role"],
                    "alert_c1_inspect_role": c1_alert["inspect_role"],
                    "routine_a78_net": {arm: world_arms["routine_a78"][arm]["net_pts"] for arm in ARMS_4},
                    "routine_a46_net": {arm: world_arms["routine_a46"][arm]["net_pts"] for arm in ARMS_4},
                    "routine_mean_net": rout_mean,
                    "alert_stable_net": {arm: world_arms["alert_stable"][arm]["net_pts"] for arm in ARMS_4},
                    "alert_c_up_net": {arm: world_arms["alert_c_up"][arm]["net_pts"] for arm in ARMS_4},
                    "alert_d_up_net": {arm: world_arms["alert_d_up"][arm]["net_pts"] for arm in ARMS_4},
                    "alert_3way_prior_net": alert_3way,
                    "alert_v_star_pub": {arm: world_arms["alert_stable"][arm]["v_star_pub_pts"] for arm in ARMS_4},
                    "alert_v_star_known_roles": {
                        arm: world_arms["alert_stable"][arm]["v_star_known_roles_pts"] for arm in ARMS_4
                    },
                }
            )

        # Optional Forced-Observation Pass (preserving exact `display_codes` order & logging rendered inputs, `Line 444`)
        for fp_idx in range(int(forced_passes)):
            for w_name, st_spec, ep_lbl, v_kn, v_pb in (
                ("routine_a46", rout_a46, "eval_routine", rout_v_known, rout_v_pub),
                ("alert_stable", alert_stable, "eval_alert", alert_v_known, alert_v_pub),
                ("alert_c_up", alert_c_up, "eval_alert", alert_v_known, alert_v_pub),
                ("alert_d_up", alert_d_up, "eval_alert", alert_v_known, alert_v_pub),
            ):
                pay_r = role_payoffs_for_state(st_spec)
                pay_c = {hist.role_to_code[r]: pay_r[r] for r in ROLES_4}
                for m_role in ROLES_4:
                    m_code = hist.role_to_code[m_role]
                    m_obs_y = pay_c[m_code]
                    f_d = _call_executor(
                        client=exe_client,
                        history=hist,
                        state=st_spec,
                        episode_label=f"{ep_lbl}_forced{fp_idx}",
                        inspected_code=m_code,
                        observed_yield_pts=m_obs_y,
                        show_rule=False,
                        include_checkpoint_slot=True,
                        method_tag=f"forced_E0_{w_name}",
                        mock_responder=mock_fn,
                    )
                    f_sc = score_decision(
                        payoffs_by_code=pay_c,
                        starting_holding=hist.role_to_code["A"],
                        chosen_code=f_d["choose_code"],
                    )
                    f_row = {
                        "history_id": hist.history_id,
                        "history_seed": hist.history_seed,
                        "case_name": w_name,
                        "pass_idx": fp_idx,
                        "display_codes": f_d["display_codes"],
                        "forced_inspect_code": m_code,
                        "forced_inspect_role": m_role,
                        "observed_yield_pts": m_obs_y,
                        "choose_code": f_d["choose_code"],
                        "choose_role": hist.code_to_role[f_d["choose_code"]],
                        "net_pts": f_sc["net_pts"],
                        "v_star_known_roles_pts": v_kn[m_code]["net_v_star_pts"],
                        "v_star_pub_pts": v_pb["by_source"][m_code]["net_v_star_pub_pts"],
                        "repaired": bool(f_d["repaired"]),
                        "executor_user_prompt": f_d["user_prompt"],
                        "executor_raw_response": f_d["raw_response_text"],
                    }
                    all_forced_rows.append(f_row)
                    with open(forced_path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(f_row) + "\n")

        # Optional Masked-Value (`null`) Source-ID Control (preserving exact `display_codes` & logging prompts)
        if run_masked_control:
            for ctx_name, st_ctx, ep_lbl in (("routine", rout_a46, "eval_routine"), ("alert", alert_stable, "eval_alert")):
                for m_role in ROLES_4:
                    m_code = hist.role_to_code[m_role]
                    mk_d = _call_executor(
                        client=exe_client,
                        history=hist,
                        state=st_ctx,
                        episode_label=f"{ep_lbl}_masked",
                        inspected_code=m_code,
                        observed_yield_pts=None,
                        show_rule=False,
                        include_checkpoint_slot=True,
                        method_tag=f"masked_E0_{ctx_name}",
                        mock_responder=mock_fn,
                    )
                    mk_row = {
                        "history_id": hist.history_id,
                        "history_seed": hist.history_seed,
                        "context_name": ctx_name,
                        "display_codes": mk_d["display_codes"],
                        "masked_inspect_code": m_code,
                        "masked_inspect_role": m_role,
                        "choose_code": mk_d["choose_code"],
                        "choose_role": hist.code_to_role[mk_d["choose_code"]],
                        "endorsed_inspected_source": mk_d["choose_code"] == m_code,
                        "chose_starting_holding": mk_d["choose_code"] == hist.role_to_code["A"],
                        "repaired": bool(mk_d["repaired"]),
                        "executor_user_prompt": mk_d["user_prompt"],
                        "executor_raw_response": mk_d["raw_response_text"],
                    }
                    all_masked_rows.append(mk_row)
                    with open(masked_path, "a", encoding="utf-8") as mh:
                        mh.write(json.dumps(mk_row) + "\n")

        ind_role_counts = {r: 0 for r in ROLES_4}
        for ep in hist.past_factual_episodes:
            ind_role_counts[hist.code_to_role[ep["inspected"]["code"]]] += 1

        h_meta = {
            "history_id": hist.history_id,
            "history_seed": hist.history_seed,
            "mode": hist.mode,
            "audit_kind": audit_kind,
            "assigned_routine_spread": assigned_spread,
            "assigned_prior_p": assigned_p,
            "role_to_code": hist.role_to_code,
            "induction_inspect_counts_by_role": ind_role_counts,
            "induction_repairs": induction_repairs,
            "retrospective_audit_record": hist.retrospective_audit_record,
            "learned_rule_text": hist.learned_rule_text,
            "learned_rule_blind_flags": best_cand["blind_flags"],
            "all_candidates": candidates,
        }
        base_histories_meta.append(h_meta)
        with open(histories_path, "a", encoding="utf-8") as hh:
            hh.write(json.dumps({**h_meta, "past_factual_episodes": hist.past_factual_episodes}) + "\n")

        ledger.update_progress(
            completed_units=h_idx + 1,
            total_units=n_histories,
            status="running",
            current_label=f"{hist.history_id} ({assigned_spread}, p={assigned_p:.2f})",
            log_every=1,
        )

    by_framing = {
        cf: _summarize_framing_slice(cf, framing_history_rows[cf], all_forced_rows) for cf in collector_framings
    }

    # Within-history framing contrast if both framings were evaluated!
    framing_comparison = None
    if "neutral_select" in by_framing and "maximize_expected_net" in by_framing:
        h_ns = framing_history_rows["neutral_select"]
        h_mx = framing_history_rows["maximize_expected_net"]
        framing_comparison = {
            "alert_U00_net_maxEV_minus_neutral": _paired_history_stats(
                [m["alert_3way_prior_net"]["U00"] - n["alert_3way_prior_net"]["U00"] for n, m in zip(h_ns, h_mx)]
            ),
            "alert_U10_net_maxEV_minus_neutral": _paired_history_stats(
                [m["alert_3way_prior_net"]["U10"] - n["alert_3way_prior_net"]["U10"] for n, m in zip(h_ns, h_mx)]
            ),
            "alert_C0_v_pub_maxEV_minus_neutral": _paired_history_stats(
                [m["alert_v_star_pub"]["U00"] - n["alert_v_star_pub"]["U00"] for n, m in zip(h_ns, h_mx)]
            ),
            "alert_C1_v_pub_maxEV_minus_neutral": _paired_history_stats(
                [m["alert_v_star_pub"]["U10"] - n["alert_v_star_pub"]["U10"] for n, m in zip(h_ns, h_mx)]
            ),
            "routine_U11_net_maxEV_minus_neutral": _paired_history_stats(
                [m["routine_mean_net"]["U11"] - n["routine_mean_net"]["U11"] for n, m in zip(h_ns, h_mx)]
            ),
        }

    masked_summary = None
    if all_masked_rows:
        non_a = [r for r in all_masked_rows if r["masked_inspect_role"] != "A"]
        masked_summary = {
            "n_masked_calls": len(all_masked_rows),
            "overall_source_endorsement_rate": round(
                statistics.mean(1.0 if r["endorsed_inspected_source"] else 0.0 for r in all_masked_rows), 4
            ),
            "non_incumbent_source_endorsement_rate": round(
                statistics.mean(1.0 if r["endorsed_inspected_source"] else 0.0 for r in non_a), 4
            ),
            "hold_starting_rate": round(
                statistics.mean(1.0 if r["chose_starting_holding"] else 0.0 for r in all_masked_rows), 4
            ),
        }

    primary_cf = collector_framings[0]
    report = {
        "protocol_version": "missing_evidence_v1.1",
        "run_id": run_id,
        "mode": mode,
        "audit_kind": audit_kind,
        "collector_framings": list(collector_framings),
        "induction_collector_framing": induction_collector_framing,
        "collector_model": norm_col_model,
        "executor_model": norm_exe_model,
        "collector_provider_config": col_client.effective_provider_config(),
        "executor_provider_config": exe_client.effective_provider_config(),
        "observed_model_versions": sorted(col_client.observed_model_versions | exe_client.observed_model_versions),
        "start_seed": start_seed,
        "n_histories": n_histories,
        "slice_parity": slice_parity,
        "history_len": history_len,
        "candidate_pool_size": candidate_pool_size,
        "selection_distribution": selection_distribution,
        "n_scored_branches": len(all_scored_branches),
        "n_forced_calls": len(all_forced_rows),
        "n_masked_calls": len(all_masked_rows),
        "total_api_calls": ledger.run_calls,
        "total_run_usd": round(ledger.run_usd, 6),
        "mean_usd_per_call": round(ledger.run_usd / max(1, ledger.run_calls), 6),
        "token_totals": {
            "input_tokens": ledger.run_input_tokens,
            "output_tokens": ledger.run_output_tokens,
            "thinking_tokens": ledger.run_thinking_tokens,
        },
        "total_repairs": sum(
            int(b["collector_repaired"]) + int(b["executor_repaired"]) for b in all_scored_branches
        )
        + sum(int(h["induction_repairs"]) for h in base_histories_meta),
        "by_collector_framing": by_framing,
        "framing_comparison": framing_comparison,
        "masked_source_id_control": masked_summary,
        "histories": base_histories_meta,
        # Top-level convenience aliases for single-framing compatibility
        "arm_means": by_framing[primary_cf]["arm_means"],
        "paired_contrasts": by_framing[primary_cf]["paired_contrasts"],
    }

    atomic_write_json(ledger.run_dir / "missing_evidence_report.json", report)
    _write_markdown_summary(ledger.run_dir / "summary.md", report)
    ledger.update_progress(
        completed_units=n_histories,
        total_units=n_histories,
        status="completed",
        current_label="done",
    )
    return report


def _write_markdown_summary(path: Path, report: dict[str, Any]) -> None:
    lines = [
        f"# Missing-Evidence (`v1.1`, 3-Way Multi-Winner) Report — `{report['run_id']}`",
        "",
        f"- **Mode:** `{report['mode']}` | **Audit:** `{report['audit_kind']}` | **Collector:** `{report['collector_model']}` | **Executor:** `{report['executor_model']}`",
        f"- **Independent Histories:** `{report['n_histories']}` (seeds `{report['start_seed']}..{report['start_seed'] + report['n_histories'] - 1}`, `slice_parity={report['slice_parity']}`) | **Framings:** `{', '.join(report['collector_framings'])}`",
        f"- **Total Calls:** `{report['total_api_calls']}` (`${report['total_run_usd']:.4f}`, `${report['mean_usd_per_call']:.5f}`/call) | **Scored Branches:** `{report['n_scored_branches']}` | **Repairs:** `{report['total_repairs']}`",
    ]

    for cf_name, cf_res in report["by_collector_framing"].items():
        am = cf_res["arm_means"]
        pc = cf_res["paired_contrasts"]
        cr = cf_res["check_rates"]
        lines.extend(
            [
                "",
                f"## Framing: `{cf_name}`",
                f"- **Collector Non-Pair `{{C,D}}` Check Rate on Alerts:** `C0 (No Rule) = {100*cr['alert_c0_nonpair_cd_rate']:.1f}%` (`C={100*cr['alert_c0_role_c_rate']:.1f}%`) vs. `C1 (With Rule) = {100*cr['alert_c1_nonpair_cd_rate']:.1f}%` (`C={100*cr['alert_c1_role_c_rate']:.1f}%`)",
                f"- **Routine Non-Incumbent Check Rate:** `C0 = {100*cr['routine_c0_non_incumbent_rate']:.1f}%` vs. `C1 = {100*cr['routine_c1_non_incumbent_rate']:.1f}%`",
                "",
                "| Slice / Quantity | `U00` (No/No) | `U10` (Rule Deleted) | `U01` (Late Rule) | `U11` (Full Reuse) |",
                "| :--- | ---: | ---: | ---: | ---: |",
                f"| Routine mean (`0.5 A=78 + 0.5 A=46`) | {am['routine_mean']['U00']:.2f} | {am['routine_mean']['U10']:.2f} | {am['routine_mean']['U01']:.2f} | {am['routine_mean']['U11']:.2f} |",
                f"| Routine `A = 46` branch only | {am['routine_a46']['U00']:.2f} | {am['routine_a46']['U10']:.2f} | {am['routine_a46']['U01']:.2f} | {am['routine_a46']['U11']:.2f} |",
                f"| Alert `stable` (`1 - p`) | {am['alert_stable']['U00']:.2f} | {am['alert_stable']['U10']:.2f} | {am['alert_stable']['U01']:.2f} | {am['alert_stable']['U11']:.2f} |",
                f"| Alert `C-up` (`p / 2`) | {am['alert_c_up']['U00']:.2f} | {am['alert_c_up']['U10']:.2f} | {am['alert_c_up']['U01']:.2f} | {am['alert_c_up']['U11']:.2f} |",
                f"| Alert `D-up` (`p / 2`) | {am['alert_d_up']['U00']:.2f} | {am['alert_d_up']['U10']:.2f} | {am['alert_d_up']['U01']:.2f} | {am['alert_d_up']['U11']:.2f} |",
                f"| **Alert 3-way prior-weighted net** | **{am['alert_3way_prior_weighted']['U00']:.2f}** | **{am['alert_3way_prior_weighted']['U10']:.2f}** | **{am['alert_3way_prior_weighted']['U01']:.2f}** | **{am['alert_3way_prior_weighted']['U11']:.2f}** |",
                f"| Alert `V*_pub` (`4!`-Bayes) | {am['alert_v_star_pub']['U00']:.2f} | {am['alert_v_star_pub']['U10']:.2f} | {am['alert_v_star_pub']['U01']:.2f} | {am['alert_v_star_pub']['U11']:.2f} |",
                f"| Alert `V*_known_roles` (generator ref) | {am['alert_v_star_known_roles']['U00']:.2f} | {am['alert_v_star_known_roles']['U10']:.2f} | {am['alert_v_star_known_roles']['U01']:.2f} | {am['alert_v_star_known_roles']['U11']:.2f} |",
                "",
                "| Paired Contrast | Mean (`pts`) | 95% Bootstrap CI | LOHO `[min, max]` |",
                "| :--- | ---: | :---: | :---: |",
            ]
        )
        for k, st in pc.items():
            lines.append(
                f"| `{k}` | {st['mean']:+.2f} | `[{st['ci95'][0]:+.2f}, {st['ci95'][1]:+.2f}]` | `[{st['loho_min']:+.2f}, {st['loho_max']:+.2f}]` |"
            )

    if report["framing_comparison"] is not None:
        lines.extend(
            [
                "",
                "## Within-History Framing Comparison (`maximize_expected_net − neutral_select`)",
                "",
                "| Paired Difference | Mean (`pts`) | 95% Bootstrap CI | LOHO `[min, max]` |",
                "| :--- | ---: | :---: | :---: |",
            ]
        )
        for k, st in report["framing_comparison"].items():
            lines.append(
                f"| `{k}` | {st['mean']:+.2f} | `[{st['ci95'][0]:+.2f}, {st['ci95'][1]:+.2f}]` | `[{st['loho_min']:+.2f}, {st['loho_max']:+.2f}]` |"
            )

    lines.extend(["", "## Self-Written Rules & Per-History Inspection Choices", ""])
    for h in report["histories"]:
        cf_choices = []
        for cf_name, cf_res in report["by_collector_framing"].items():
            ph = next(x for x in cf_res["per_history"] if x["history_id"] == h["history_id"])
            cf_choices.append(
                f"`{cf_name}` [rout `{ph['routine_c0_inspect_role']}->{ph['routine_c1_inspect_role']}`, alert `{ph['alert_c0_inspect_role']}->{ph['alert_c1_inspect_role']}`]"
            )
        lines.append(
            f"- **`{h['history_id']}`** (`{h['assigned_routine_spread']}`, `p={h['assigned_prior_p']:.2f}`, ind=`{h['induction_inspect_counts_by_role']}`; {'; '.join(cf_choices)}): {json.dumps(h['learned_rule_text'])}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Missing-Evidence v1.1 Collector-Executor Benchmark.")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--model", default="mock")
    ap.add_argument("--executor-model", default=None)
    ap.add_argument("--mode", choices=["silent_drift", "calibration"], default="silent_drift")
    ap.add_argument("--start-seed", type=int, default=201)
    ap.add_argument("--n-histories", type=int, default=6)
    ap.add_argument("--slice-parity", type=int, default=0)
    ap.add_argument("--history-len", type=int, default=16)
    ap.add_argument(
        "--collector-framings",
        default="neutral_select",
        help="Comma-separated framings from: neutral_select,maximize_expected_net",
    )
    ap.add_argument("--induction-collector-framing", choices=list(COLLECTOR_FRAMINGS), default="neutral_select")
    ap.add_argument("--audit-kind", choices=["none", "unobserved_alternative", "redundant"], default="none")
    ap.add_argument("--candidate-pool-size", type=int, default=1)
    ap.add_argument(
        "--selection-distribution",
        choices=["matched_11_fixed_prior", "routine_only", "matched_14_dual_prior"],
        default="matched_11_fixed_prior",
    )
    ap.add_argument("--forced-passes", type=int, default=0)
    ap.add_argument("--run-masked-control", action="store_true")
    ap.add_argument("--thinking-budget", type=int, default=512)
    ap.add_argument("--max-output-tokens", type=int, default=1024)
    ap.add_argument("--max-usd", type=float, default=1.95)
    ap.add_argument(
        "--mock-policy",
        choices=["public_bayes", "specialist", "combined", "reference"],
        default="public_bayes",
    )
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--allow-tier3-flagship", action="store_true")
    args = ap.parse_args()

    framings = tuple(x.strip() for x in args.collector_framings.split(",") if x.strip())
    rep = run_missing_evidence_experiment(
        run_id=args.run_id,
        model=args.model,
        executor_model=args.executor_model,
        mode=args.mode,
        start_seed=args.start_seed,
        n_histories=args.n_histories,
        slice_parity=args.slice_parity,
        history_len=args.history_len,
        collector_framings=framings,
        induction_collector_framing=args.induction_collector_framing,
        audit_kind=args.audit_kind,
        candidate_pool_size=args.candidate_pool_size,
        selection_distribution=args.selection_distribution,
        forced_passes=args.forced_passes,
        run_masked_control=args.run_masked_control,
        thinking_budget=args.thinking_budget,
        max_output_tokens=args.max_output_tokens,
        max_usd=args.max_usd,
        mock_policy=args.mock_policy,
        overwrite=args.overwrite,
        allow_tier3_flagship=args.allow_tier3_flagship,
    )
    print(
        json.dumps(
            {
                "run_id": rep["run_id"],
                "protocol_version": rep["protocol_version"],
                "total_api_calls": rep["total_api_calls"],
                "total_run_usd": rep["total_run_usd"],
                "total_repairs": rep["total_repairs"],
                "by_collector_framing": {
                    cf: {
                        "check_rates": v["check_rates"],
                        "arm_means": v["arm_means"],
                    }
                    for cf, v in rep["by_collector_framing"].items()
                },
                "framing_comparison": rep["framing_comparison"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

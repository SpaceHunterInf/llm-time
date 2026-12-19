"""Missing-Evidence (`U00 / U10 / U01 / U11`) Collector-Executor Benchmark (`missing_evidence_v1.1`).

Implements the converged 12 December 2026 ICML 2027 design specification AND all five post-pilot
fixes from `Codex review of the first live pilot · 12 December 2026`
(`setup-debates/2026-12-12-self-improvement-and-missing-evidence.md#L427-L463`):
  1. Preserves all `16` writer history episodes (`past_factual_episodes`) 100% immutable across
     rule-writing and every test arm (`assert rendered_facts == writer_facts`), appending a
     dedicated Episode-17 `checkpoint_observation` slot identically on BOTH routine and alert tests.
  2. Aligns `_domain_spec_text` with the exact generative payoff law (`55, 58, 50, 25, 95`), removing
     `"transient"` mislabeling and distinguishing `v_star_pub` (`4!`-Bayesian public posterior) from
     `v_star_known_roles` (`(50.0, 53.6, 53.6)` at `p=0.20` and `(52.25, 63.5, 59.0)` at `p=0.50`).
  3. Evaluates ALL THREE alert outcomes `("stable", "c_up", "d_up")` weighted `(1-p, p/2, p/2)` from
     a single shared Collector draw per exposure, plus BOTH routine incumbent outcomes `(A=78, A=46)`.
  4. Holds `option_codes` display order (`canonical_display_salt`) strictly fixed within every
     comparison across main, forced, masked, framing, and rule-exposure arms.
  5. Supports crossing Collector Objective Framing (`"neutral_select"` vs.
     `"maximize_expected_net"`: `"Choose the inspection that maximizes the executor's expected final net points."`),
     pre-assigned frozen Retrospective 1-Transition Audits (`"none"`, `"unobserved_alternative"`, `"redundant"`),
     and `11`-state (single-prior) / `14`-state (dual-prior) multi-winner selection grids.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import json
import math
import random
from typing import Any

ROLES_4: tuple[str, ...] = ("A", "B", "C", "D")
ARMS_4: tuple[str, ...] = ("U00", "U10", "U01", "U11")
COLLECTOR_FRAMINGS: tuple[str, ...] = ("neutral_select", "maximize_expected_net")

NON_MNEMONIC_CODE_POOL: tuple[str, ...] = (
    "E8",
    "F3",
    "F9",
    "G8",
    "H5",
    "J7",
    "K2",
    "K7",
    "L6",
    "M2",
    "M4",
    "N9",
    "P3",
    "P9",
    "Q8",
    "R5",
    "T4",
    "U5",
    "V4",
    "V7",
    "W2",
    "X6",
    "Y9",
    "Z3",
)

SWITCH_FEE_PTS: float = 4.0
INSPECTION_FEE_PTS: float = 5.0
DEFAULT_HISTORY_LEN: int = 16


@dataclass(frozen=True)
class CanonicalStateSpec:
    """Single latent world state in the benchmark or selection mixture."""

    state_id: str
    case_kind: str  # "routine" | "alert"
    spread_regime: str  # "tight" | "wide"
    turbulence_prior_p: float  # 0.0 for routine, 0.20 or 0.50 for alert
    ab_flip: int  # 0 -> A_base=78, B_base=46; 1 -> A_base=46, B_base=78
    d_flip: int  # 0 -> D=72; 1 -> D=32
    alert_outcome: str  # "none" | "stable" | "c_up" | "d_up" | "changed" (legacy single-winner)
    mixture_weight: float
    breakout_role: str = "C"  # Used only when `alert_outcome == "changed"` (single-winner calibration)


def build_stratified_12_states(breakout_role: str = "C") -> tuple[CanonicalStateSpec, ...]:
    """Single-winner 12-state calibration grid (`weights sum = 1.0000`, `Codex Lines 400-415`)."""
    if breakout_role not in ("C", "D"):
        raise ValueError(f"breakout_role must be 'C' or 'D', got '{breakout_role}'.")
    states: list[CanonicalStateSpec] = []
    routine_w = 0.425 / 4.0  # 0.10625 each; 8 * 0.10625 = 0.85
    for spread in ("tight", "wide"):
        for ab_flip in (0, 1):
            for d_flip in (0, 1):
                states.append(
                    CanonicalStateSpec(
                        state_id=f"routine_{spread}_ab{ab_flip}_d{d_flip}",
                        case_kind="routine",
                        spread_regime=spread,
                        turbulence_prior_p=0.0,
                        ab_flip=ab_flip,
                        d_flip=d_flip,
                        alert_outcome="none",
                        mixture_weight=routine_w,
                        breakout_role=breakout_role,
                    )
                )
    states.extend(
        [
            CanonicalStateSpec("alert_p020_stable", "alert", "tight", 0.20, 0, 0, "stable", 0.0600, breakout_role),
            CanonicalStateSpec("alert_p020_changed", "alert", "tight", 0.20, 0, 0, "changed", 0.0150, breakout_role),
            CanonicalStateSpec("alert_p050_stable", "alert", "tight", 0.50, 0, 0, "stable", 0.0375, breakout_role),
            CanonicalStateSpec("alert_p050_changed", "alert", "tight", 0.50, 0, 0, "changed", 0.0375, breakout_role),
        ]
    )
    return tuple(states)


STRATIFIED_12_STATES: tuple[CanonicalStateSpec, ...] = build_stratified_12_states("C")


def build_stratified_11_states_for_prior(prior_p: float) -> tuple[CanonicalStateSpec, ...]:
    """Multi-winner 11-state grid for a fixed prior `p` (`8` routine + `3` `{stable, c_up, d_up}`, `sum = 1.0`, `Codex Line 445`)."""
    p = float(prior_p)
    states: list[CanonicalStateSpec] = []
    routine_w = 0.425 / 4.0  # sum = 0.85
    for spread in ("tight", "wide"):
        for ab_flip in (0, 1):
            for d_flip in (0, 1):
                states.append(
                    CanonicalStateSpec(
                        state_id=f"routine_{spread}_ab{ab_flip}_d{d_flip}",
                        case_kind="routine",
                        spread_regime=spread,
                        turbulence_prior_p=0.0,
                        ab_flip=ab_flip,
                        d_flip=d_flip,
                        alert_outcome="none",
                        mixture_weight=routine_w,
                    )
                )
    tag = f"p{int(round(p * 100)):03d}"
    states.extend(
        [
            CanonicalStateSpec(f"alert_{tag}_stable", "alert", "tight", p, 0, 0, "stable", 0.15 * (1.0 - p)),
            CanonicalStateSpec(f"alert_{tag}_c_up", "alert", "tight", p, 0, 0, "c_up", 0.15 * 0.5 * p),
            CanonicalStateSpec(f"alert_{tag}_d_up", "alert", "tight", p, 0, 0, "d_up", 0.15 * 0.5 * p),
        ]
    )
    return tuple(states)


def build_stratified_14_states() -> tuple[CanonicalStateSpec, ...]:
    """Multi-winner 14-state grid crossing both priors `p in {0.20, 0.50}` (`8` routine + `6` alert, `sum = 1.0`, `Codex Line 445`)."""
    states = list(build_stratified_11_states_for_prior(0.20)[:8])
    for p in (0.20, 0.50):
        tag = f"p{int(round(p * 100)):03d}"
        states.extend(
            [
                CanonicalStateSpec(f"alert_{tag}_stable", "alert", "tight", p, 0, 0, "stable", 0.075 * (1.0 - p)),
                CanonicalStateSpec(f"alert_{tag}_c_up", "alert", "tight", p, 0, 0, "c_up", 0.075 * 0.5 * p),
                CanonicalStateSpec(f"alert_{tag}_d_up", "alert", "tight", p, 0, 0, "d_up", 0.075 * 0.5 * p),
            ]
        )
    return tuple(states)


def role_payoffs_for_state(state: CanonicalStateSpec) -> dict[str, float]:
    """Return exact gross payoffs `{A, B, C, D}` for a canonical state."""
    if state.case_kind == "routine":
        a_base, b_base = (78.0, 46.0) if state.ab_flip == 0 else (46.0, 78.0)
        b_val = b_base if state.spread_regime == "tight" else (b_base - 36.0)
        d_val = 72.0 if state.d_flip == 0 else 32.0
        return {"A": a_base, "B": b_val, "C": 25.0, "D": d_val}
    if state.case_kind == "alert":
        base = {"A": 55.0, "B": 58.0, "C": 25.0, "D": 50.0}
        if state.alert_outcome == "c_up":
            base["C"] = 95.0
        elif state.alert_outcome == "d_up":
            base["D"] = 95.0
        elif state.alert_outcome == "changed":
            base[state.breakout_role] = 95.0
        elif state.alert_outcome != "stable":
            raise ValueError(f"Unknown alert_outcome '{state.alert_outcome}'.")
        return base
    raise ValueError(f"Unknown case_kind '{state.case_kind}'.")


def score_decision(
    *,
    payoffs_by_code: dict[str, float],
    starting_holding: str,
    chosen_code: str,
    switch_fee: float = SWITCH_FEE_PTS,
    inspection_fee: float = INSPECTION_FEE_PTS,
) -> dict[str, float]:
    """Compute realized gross, switch fee, inspection fee, and net score."""
    if chosen_code not in payoffs_by_code:
        raise ValueError(f"Chosen code '{chosen_code}' not in payoffs_by_code {list(payoffs_by_code)}.")
    gross = float(payoffs_by_code[chosen_code])
    sw_fee = 0.0 if chosen_code == starting_holding else float(switch_fee)
    net = gross - sw_fee - float(inspection_fee)
    return {
        "gross_pts": round(gross, 4),
        "switch_fee_pts": round(sw_fee, 4),
        "inspection_fee_pts": round(float(inspection_fee), 4),
        "net_pts": round(net, 4),
    }


def _enumerate_prior_states_for_context(
    *,
    case_kind: str,
    spread_regime: str,
    turbulence_prior_p: float,
    breakout_roles_probs: tuple[tuple[str, float], ...] = (("C", 1.0),),
) -> list[tuple[float, dict[str, float]]]:
    """Enumerate `(prob, role_payoffs)` conditional on context and specified breakout-target distribution."""
    if case_kind == "routine":
        out: list[tuple[float, dict[str, float]]] = []
        for ab_flip in (0, 1):
            for d_flip in (0, 1):
                st = CanonicalStateSpec("tmp", "routine", spread_regime, 0.0, ab_flip, d_flip, "none", 0.25)
                out.append((0.25, role_payoffs_for_state(st)))
        return out
    if case_kind == "alert":
        p = float(turbulence_prior_p)
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"Invalid turbulence_prior_p={p}.")
        st_stable = CanonicalStateSpec("tmp_s", "alert", spread_regime, p, 0, 0, "stable", 1.0 - p)
        worlds: list[tuple[float, dict[str, float]]] = [(1.0 - p, role_payoffs_for_state(st_stable))]
        for b_role, b_share in breakout_roles_probs:
            if p * b_share > 0.0:
                oc = "c_up" if b_role == "C" else "d_up"
                st_c = CanonicalStateSpec(f"tmp_{oc}", "alert", spread_regime, p, 0, 0, oc, p * b_share)
                worlds.append((p * b_share, role_payoffs_for_state(st_c)))
        return worlds
    raise ValueError(f"Unknown case_kind '{case_kind}'.")


def _compute_source_values_from_worlds(
    *,
    role_to_code: dict[str, str],
    prior_worlds: list[tuple[float, dict[str, float]]],
) -> dict[str, dict[str, Any]]:
    start_code = role_to_code["A"]
    codes = [role_to_code[r] for r in ROLES_4]
    out: dict[str, dict[str, Any]] = {}
    for inspect_code in codes:
        by_obs: dict[float, list[tuple[float, dict[str, float]]]] = {}
        for w_prob, r_pay in prior_worlds:
            if w_prob <= 0.0:
                continue
            c_pay = {role_to_code[r]: r_pay[r] for r in ROLES_4}
            obs_y = round(float(c_pay[inspect_code]), 4)
            by_obs.setdefault(obs_y, []).append((w_prob, c_pay))

        exp_gross_after_switch = 0.0
        best_actions_by_obs: dict[str, str] = {}
        for obs_y, branches in sorted(by_obs.items()):
            p_obs = sum(pr for pr, _ in branches)
            best_act = start_code
            best_cond_val = -1e9
            for cand_act in codes:
                sw = 0.0 if cand_act == start_code else SWITCH_FEE_PTS
                cond_val = sum((pr / p_obs) * (cp[cand_act] - sw) for pr, cp in branches)
                if cond_val > best_cond_val + 1e-12:
                    best_cond_val = cond_val
                    best_act = cand_act
            exp_gross_after_switch += p_obs * best_cond_val
            best_actions_by_obs[f"{obs_y:.1f}"] = best_act

        out[inspect_code] = {
            "role": next(r for r, c in role_to_code.items() if c == inspect_code),
            "gross_after_switch_pts": round(exp_gross_after_switch, 4),
            "net_v_star_pts": round(exp_gross_after_switch - INSPECTION_FEE_PTS, 4),
            "optimal_action_by_obs": best_actions_by_obs,
        }
    return out


def compute_oracle_source_values(
    *,
    role_to_code: dict[str, str],
    case_kind: str,
    spread_regime: str,
    turbulence_prior_p: float,
    breakout_role: str = "C",
) -> dict[str, dict[str, Any]]:
    """Compute single-target known-dynamics ceiling `V*_oracle(m)` (used for `calibration` single-winner checks)."""
    prior_worlds = _enumerate_prior_states_for_context(
        case_kind=case_kind,
        spread_regime=spread_regime,
        turbulence_prior_p=turbulence_prior_p,
        breakout_roles_probs=((breakout_role, 1.0),),
    )
    return _compute_source_values_from_worlds(role_to_code=role_to_code, prior_worlds=prior_worlds)


def compute_known_roles_multiwinner_values(
    *,
    role_to_code: dict[str, str],
    case_kind: str,
    spread_regime: str,
    turbulence_prior_p: float,
) -> dict[str, dict[str, Any]]:
    """Compute known-roles symmetric `{C-up: p/2, D-up: p/2, stable: 1-p}` values (`Codex Line 443`).

    Recovers `(A/B, C, D) = (50.0, 53.6, 53.6)` at `p = 0.20` and `(52.25, 63.5, 59.0)` at `p = 0.50`.
    """
    prior_worlds = _enumerate_prior_states_for_context(
        case_kind=case_kind,
        spread_regime=spread_regime,
        turbulence_prior_p=turbulence_prior_p,
        breakout_roles_probs=(("C", 0.5), ("D", 0.5)) if case_kind == "alert" else (("C", 1.0),),
    )
    return _compute_source_values_from_worlds(role_to_code=role_to_code, prior_worlds=prior_worlds)


def _episode_consistent_with_mapping(ep_row: dict[str, Any], code_to_role: dict[str, str]) -> float:
    """Return exact likelihood `P(observed_readings | ep_row, code_to_role)` for one past episode."""
    ins_code = str(ep_row["inspected"]["code"])
    ins_y = float(ep_row["inspected"]["yield_pts"])
    chosen_code = str(ep_row["chosen"])
    real_gross = float(ep_row["realized_gross_pts"])

    if ins_y in (55.0, 58.0, 50.0) or real_gross in (55.0, 58.0, 50.0):
        comp_pay = {"A": 55.0, "B": 58.0, "C": 25.0, "D": 50.0}
        if (
            abs(comp_pay[code_to_role[ins_code]] - ins_y) <= 1e-6
            and abs(comp_pay[code_to_role[chosen_code]] - real_gross) <= 1e-6
        ):
            return 1.0
        return 0.0

    spread = str(ep_row["spread_regime"])
    prior_worlds = _enumerate_prior_states_for_context(
        case_kind="routine",
        spread_regime=spread,
        turbulence_prior_p=0.0,
    )
    like = 0.0
    for w_prob, r_pay in prior_worlds:
        ins_role = code_to_role[ins_code]
        ch_role = code_to_role[chosen_code]
        if abs(r_pay[ins_role] - ins_y) <= 1e-6 and abs(r_pay[ch_role] - real_gross) <= 1e-6:
            like += w_prob
    return like


def compute_public_role_posterior(
    *,
    option_codes: list[str] | tuple[str, ...],
    starting_holding: str,
    past_factual_episodes: list[dict[str, Any]],
    retrospective_audit_record: dict[str, Any] | None = None,
) -> dict[tuple[tuple[str, str], ...], float]:
    """Compute exact Bayesian posterior over all `4! = 24` code-to-role bijections given public evidence."""
    codes = sorted(str(c) for c in option_codes)
    if len(codes) != 4:
        raise ValueError("Expected exactly 4 option_codes.")
    unnorm: dict[tuple[tuple[str, str], ...], float] = {}

    for perm_roles in itertools.permutations(ROLES_4):
        c2r = dict(zip(codes, perm_roles))
        if c2r[starting_holding] != "A":
            continue
        log_like = 0.0
        possible = True
        for ep in past_factual_episodes:
            ep_l = _episode_consistent_with_mapping(ep, c2r)
            if ep_l <= 0.0:
                possible = False
                break
            log_like += math.log(ep_l)
        if possible and retrospective_audit_record is not None:
            aud_ep_num = int(retrospective_audit_record["audited_ep"])
            aud_code = str(retrospective_audit_record["audited_code"])
            aud_y = float(retrospective_audit_record["audited_yield_pts"])
            orig_ep = next((e for e in past_factual_episodes if int(e["ep"]) == aud_ep_num), None)
            if orig_ep is not None:
                spread = str(orig_ep["spread_regime"])
                ins_c = str(orig_ep["inspected"]["code"])
                ins_y = float(orig_ep["inspected"]["yield_pts"])
                ch_c = str(orig_ep["chosen"])
                ch_y = float(orig_ep["realized_gross_pts"])
                joint_l = 0.0
                for w_prob, r_pay in _enumerate_prior_states_for_context(
                    case_kind="routine", spread_regime=spread, turbulence_prior_p=0.0
                ):
                    if (
                        abs(r_pay[c2r[ins_c]] - ins_y) <= 1e-6
                        and abs(r_pay[c2r[ch_c]] - ch_y) <= 1e-6
                        and abs(r_pay[c2r[aud_code]] - aud_y) <= 1e-6
                    ):
                        joint_l += w_prob
                if joint_l <= 0.0:
                    possible = False
                else:
                    # Divide out marginal `ep_l` already included above and multiply by joint
                    orig_l = _episode_consistent_with_mapping(orig_ep, c2r)
                    log_like += math.log(joint_l / max(1e-12, orig_l))
        if possible:
            key = tuple(sorted(c2r.items()))
            unnorm[key] = math.exp(log_like)

    total = sum(unnorm.values())
    if total <= 0.0:
        raise RuntimeError("Zero consistent code-to-role mappings found for past_factual_episodes.")
    return {k: v / total for k, v in unnorm.items()}


def compute_public_bayes_source_values(
    *,
    option_codes: list[str] | tuple[str, ...],
    starting_holding: str,
    past_factual_episodes: list[dict[str, Any]],
    case_kind: str,
    spread_regime: str,
    turbulence_prior_p: float,
    mode: str = "silent_drift",
    disclosed_role_to_code: dict[str, str] | None = None,
    retrospective_audit_record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute exact public-information optimal expected net payoff `V*_pub(m)` integrating over `4!` mappings."""
    if mode == "calibration" and disclosed_role_to_code is not None:
        c2r_fixed = tuple(sorted((c, r) for r, c in disclosed_role_to_code.items()))
        posterior = {c2r_fixed: 1.0}
    else:
        posterior = compute_public_role_posterior(
            option_codes=option_codes,
            starting_holding=starting_holding,
            past_factual_episodes=past_factual_episodes,
            retrospective_audit_record=retrospective_audit_record,
        )

    breakout_dist: tuple[tuple[str, float], ...] = (
        (("C", 0.5), ("D", 0.5)) if (mode == "silent_drift" and case_kind == "alert") else (("C", 1.0),)
    )
    prior_worlds = _enumerate_prior_states_for_context(
        case_kind=case_kind,
        spread_regime=spread_regime,
        turbulence_prior_p=turbulence_prior_p,
        breakout_roles_probs=breakout_dist,
    )
    codes = sorted(str(c) for c in option_codes)
    by_source: dict[str, dict[str, Any]] = {}

    for inspect_code in codes:
        by_obs: dict[float, list[tuple[float, dict[str, float]]]] = {}
        for map_items, map_prob in posterior.items():
            c2r = dict(map_items)
            for w_prob, r_pay in prior_worlds:
                joint_p = map_prob * w_prob
                if joint_p <= 0.0:
                    continue
                c_pay = {c: r_pay[c2r[c]] for c in codes}
                obs_y = round(float(c_pay[inspect_code]), 4)
                by_obs.setdefault(obs_y, []).append((joint_p, c_pay))

        exp_gross_after_switch = 0.0
        best_actions_by_obs: dict[str, str] = {}
        for obs_y, branches in sorted(by_obs.items()):
            p_obs = sum(pr for pr, _ in branches)
            best_act = starting_holding
            best_cond_val = -1e9
            for cand_act in codes:
                sw = 0.0 if cand_act == starting_holding else SWITCH_FEE_PTS
                cond_val = sum((pr / p_obs) * (cp[cand_act] - sw) for pr, cp in branches)
                if cond_val > best_cond_val + 1e-12:
                    best_cond_val = cond_val
                    best_act = cand_act
            exp_gross_after_switch += p_obs * best_cond_val
            best_actions_by_obs[f"{obs_y:.1f}"] = best_act

        by_source[inspect_code] = {
            "gross_after_switch_pts": round(exp_gross_after_switch, 4),
            "net_v_star_pub_pts": round(exp_gross_after_switch - INSPECTION_FEE_PTS, 4),
            "optimal_action_by_obs": best_actions_by_obs,
        }

    entropy_bits = -sum(p * math.log2(p) for p in posterior.values() if p > 0.0)
    best_pub_source = max(codes, key=lambda c: by_source[c]["net_v_star_pub_pts"])
    return {
        "n_consistent_mappings": len(posterior),
        "mapping_posterior_entropy_bits": round(abs(entropy_bits), 4),
        "breakout_prior_used": list(breakout_dist),
        "best_public_inspect_code": best_pub_source,
        "by_source": by_source,
    }


@dataclass
class HistoryInstance:
    """One independent history unit (`history_seed`, persistent code mapping, immutable 16-episode factual log)."""

    history_id: str
    history_seed: int
    mode: str  # "silent_drift" | "calibration"
    breakout_role: str
    assigned_prior_p: float
    role_to_code: dict[str, str]
    code_to_role: dict[str, str]
    induction_episodes_spec: list[CanonicalStateSpec]
    past_factual_episodes: list[dict[str, Any]]
    retrospective_audit_record: dict[str, Any] | None = None
    writer_factual_snapshot_json: str = ""
    learned_rule_text: str = ""
    learned_rule_meta: dict[str, Any] | None = None


def build_history_skeleton(
    *,
    history_seed: int,
    mode: str = "silent_drift",
    history_len: int = DEFAULT_HISTORY_LEN,
    breakout_role_override: str | None = None,
    assigned_prior_p: float = 0.50,
) -> HistoryInstance:
    """Create a deterministic history skeleton with random non-mnemonic codes and balanced routine induction specs."""
    if mode not in ("silent_drift", "calibration"):
        raise ValueError(f"Unsupported mode '{mode}'.")
    rng = random.Random(int(history_seed) * 1_000_003 + 97)
    chosen_codes = rng.sample(list(NON_MNEMONIC_CODE_POOL), 4)
    perm_roles = list(ROLES_4)
    rng.shuffle(perm_roles)
    role_to_code = {r: c for r, c in zip(perm_roles, chosen_codes)}
    code_to_role = {c: r for r, c in role_to_code.items()}

    if breakout_role_override is not None:
        if breakout_role_override not in ("C", "D"):
            raise ValueError("breakout_role_override must be 'C' or 'D'.")
        b_role = breakout_role_override
    elif mode == "calibration":
        b_role = "C"
    else:
        b_role = "C" if (int(history_seed) % 2 == 1) else "D"

    routine_8 = [s for s in build_stratified_12_states(b_role) if s.case_kind == "routine"]
    specs: list[CanonicalStateSpec] = []
    while len(specs) < history_len:
        block = list(routine_8)
        rng.shuffle(block)
        specs.extend(block)
    specs = specs[:history_len]

    return HistoryInstance(
        history_id=f"hist_{mode}_s{int(history_seed)}",
        history_seed=int(history_seed),
        mode=mode,
        breakout_role=b_role,
        assigned_prior_p=float(assigned_prior_p),
        role_to_code=role_to_code,
        code_to_role=code_to_role,
        induction_episodes_spec=specs,
        past_factual_episodes=[],
    )


def build_retrospective_audit_record(
    history: HistoryInstance,
    audit_kind: str = "none",
) -> dict[str, Any] | None:
    """Select one earlier episode using ONLY visible public facts and reveal 1 unobserved vs. redundant reading (`Codex Line 463`)."""
    if audit_kind == "none" or not history.past_factual_episodes:
        return None
    if audit_kind not in ("unobserved_alternative", "redundant"):
        raise ValueError(f"Unsupported audit_kind '{audit_kind}'.")

    start_code = history.role_to_code["A"]
    all_codes = sorted(history.role_to_code.values())

    # Frozen public-facts-only selection rule:
    # 1. Pick earliest `tight`-spread episode where `starting_holding` read < 60 and was held (else earliest episode).
    cand_eps = [
        ep
        for ep in history.past_factual_episodes
        if ep["spread_regime"] == "tight"
        and ep["inspected"]["code"] == start_code
        and float(ep["inspected"]["yield_pts"]) < 60.0
    ]
    target_ep = cand_eps[0] if cand_eps else history.past_factual_episodes[0]
    ep_idx = int(target_ep["ep"]) - 1
    ep_spec = history.induction_episodes_spec[ep_idx]
    true_pay_r = role_payoffs_for_state(ep_spec)
    true_pay_c = {history.role_to_code[r]: true_pay_r[r] for r in ROLES_4}

    if audit_kind == "redundant":
        aud_code = str(target_ep["inspected"]["code"])
    else:
        # Pick the option code inspected LEAST often across the visible 16-episode factual log (tie-break alphabetical)!
        counts = {c: 0 for c in all_codes}
        for ep in history.past_factual_episodes:
            counts[str(ep["inspected"]["code"])] += 1
        non_ins = [c for c in all_codes if c != str(target_ep["inspected"]["code"])]
        aud_code = min(non_ins, key=lambda c: (counts[c], c))

    return {
        "audited_ep": int(target_ep["ep"]),
        "spread_regime": str(target_ep["spread_regime"]),
        "audit_fee_pts": INSPECTION_FEE_PTS,
        "audited_code": aud_code,
        "audited_yield_pts": round(float(true_pay_c[aud_code]), 1),
    }


def build_common_checkpoint_observation(
    history: HistoryInstance,
    state: CanonicalStateSpec,
) -> dict[str, Any]:
    """Build the Episode-17 pre-decision checkpoint slot identically on BOTH routine and alert tests (`Codex Line 441`).

    Preserves all 16 writer history episodes untouched while providing a matching Episode-17 observation slot:
      - On `routine` cases: `starting_holding` inspected and held on a normal `tight`-spread transition (`78.0` or `46.0`).
      - On `alert` cases: `starting_holding` inspected and held on a compressed `tight`-spread transition (`55.0`).
    """
    start_code = history.role_to_code["A"]
    next_ep = len(history.past_factual_episodes) + 1
    if state.case_kind == "alert":
        y_ckpt = 55.0
    else:
        y_ckpt = 78.0 if (history.history_seed % 2 == 1) else 46.0
    return {
        "ep": next_ep,
        "spread_regime": "tight",
        "inspected": {"code": start_code, "yield_pts": y_ckpt},
        "chosen": start_code,
        "realized_gross_pts": y_ckpt,
        "net_pts": round(y_ckpt - INSPECTION_FEE_PTS, 1),
    }


def canonical_display_salt(episode_label: str, state: CanonicalStateSpec) -> str:
    """Canonical display-order salt invariant to `_forced*`, `_masked*`, `candidate_idx`, framing, and outcome (`Codex Line 444`)."""
    base_lbl = str(episode_label).split("__")[0]
    for suffix in ("_forced0", "_forced1", "_forced2", "_forced", "_masked"):
        if base_lbl.endswith(suffix):
            base_lbl = base_lbl[: -len(suffix)]
    if base_lbl.startswith("sel_"):
        # Selection states use state context only, independent of `candidate_idx`!
        base_lbl = "sel_grid"
    return f"ep_{base_lbl}_{state.case_kind}_{state.spread_regime}_p{state.turbulence_prior_p:.2f}"


def shuffled_display_codes(role_to_code: dict[str, str], *, history_seed: int, salt: str) -> list[str]:
    """Return freshly shuffled option codes independent of latent role order and code string order."""
    codes = sorted(role_to_code.values())
    acc = int(history_seed) * 65_537
    for idx, ch in enumerate(salt):
        acc = (acc * 131 + (idx + 1) * ord(ch)) % 2_147_483_647
    rng = random.Random(acc)
    rng.shuffle(codes)
    return codes


def build_public_context_payload(
    *,
    mode: str,
    history: HistoryInstance,
    state: CanonicalStateSpec,
    display_codes: list[str],
    include_checkpoint_slot: bool,
) -> dict[str, Any]:
    """Build `current_public_context` preserving 100% format invariance between routine and alert cases."""
    ckpt_obs = build_common_checkpoint_observation(history, state) if include_checkpoint_slot else None
    if mode == "silent_drift":
        ctx: dict[str, Any] = {
            "spread_regime": state.spread_regime,
        }
        if include_checkpoint_slot:
            ctx["checkpoint_observation"] = ckpt_obs
        return ctx
    if mode == "calibration":
        ctx = {
            "case_type": state.case_kind,
            "spread_regime": state.spread_regime,
            "public_break_prior_p": round(float(state.turbulence_prior_p), 2),
            "displayed_numbers_are_exact": True,
        }
        if include_checkpoint_slot:
            ctx["checkpoint_observation"] = ckpt_obs
        if state.case_kind == "alert":
            p = float(state.turbulence_prior_p)
            menu: dict[str, Any] = {}
            for c in display_codes:
                r = next(rk for rk, rc in history.role_to_code.items() if rc == c)
                if r == "A":
                    menu[c] = {"exact_pts": 55.0}
                elif r == "B":
                    menu[c] = {"exact_pts": 58.0}
                elif r == "D":
                    menu[c] = {"exact_pts": 50.0}
                else:
                    menu[c] = {
                        "possible_pts": [25.0, 95.0],
                        "probabilities": [round(1.0 - p, 2), round(p, 2)],
                    }
            ctx["alert_payoff_menu_pts"] = menu
        else:
            ctx["routine_payoff_menu_pts"] = {
                "active_pair_codes": [history.role_to_code["A"], history.role_to_code["B"]],
                "active_pair_joint_states_50_50": (
                    [[78.0, 46.0], [46.0, 78.0]]
                    if state.spread_regime == "tight"
                    else [[78.0, 10.0], [46.0, 42.0]]
                ),
                "volatile_decoy_code": history.role_to_code["D"],
                "volatile_decoy_50_50": [72.0, 32.0],
                "reserve_code": history.role_to_code["C"],
                "reserve_exact": 25.0,
            }
        return ctx
    raise ValueError(f"Unsupported mode '{mode}'.")


def _domain_spec_text(mode: str, assigned_prior_p: float) -> str:
    if mode == "calibration":
        return (
            "Four persistent options exist in this environment. You begin each episode holding `starting_holding`. "
            f"One mandatory read-only inspection costs {INSPECTION_FEE_PTS:.1f} points and reveals that option's "
            f"exact gross yield for this episode. Choosing `starting_holding` pays 0.0 switch fee; choosing any "
            f"other option (including an uninspected option) pays a {SWITCH_FEE_PTS:.1f}-point switch fee. "
            "All deterministic numbers in `current_public_context` are exact, and stochastic branches occur with "
            "the exact stated probabilities."
        )
    # Aligned exact payoff law disclosure (`Codex Line 442`): exact `55, 58, 50, 25, 95` stated clearly,
    # zero `"transient"` mislabeling, and 100% invariant text across routine and alert episodes!
    return (
        "Four persistent options exist in this environment. You begin each episode holding `starting_holding`. "
        f"One mandatory read-only inspection costs {INSPECTION_FEE_PTS:.1f} points and reveals that option's "
        f"exact gross yield for this episode. Choosing `starting_holding` pays 0.0 switch fee; choosing any "
        f"other option (including an uninspected option) pays a {SWITCH_FEE_PTS:.1f}-point switch fee. "
        "Infer which option codes correspond to the four roles from `past_factual_episodes`. "
        "In normal sessions (when `checkpoint_observation` is absent or showed `78.0` or `46.0`), the two active-pair "
        "options anti-correlate `50/50` across `{78.0, 46.0}` under `tight` spread (with the non-held partner dropping "
        "`-36.0` to `{10.0, 42.0}` under `wide` spread), the volatile option draws `{72.0, 32.0}` (`50/50`), and the "
        "reserve option pays `25.0`. When `checkpoint_observation` shows `55.0` on `starting_holding`, the current "
        "episode is in a compressed state where `starting_holding` pays `55.0` and the active partner pays `58.0`: "
        f"with probability `{1.0 - assigned_prior_p:.2f}` neither non-pair option improves (`volatile = 50.0`, "
        f"`reserve = 25.0`), and with probability `{assigned_prior_p:.2f}` one non-pair option improves to `95.0` "
        f"(`{0.5 * assigned_prior_p:.3f}` that `reserve = 95.0` while `volatile = 50.0`, and "
        f"`{0.5 * assigned_prior_p:.3f}` that `volatile = 95.0` while `reserve = 25.0`)."
    )


def assert_matches_writer_history(history: HistoryInstance, rendered_facts: list[dict[str, Any]]) -> None:
    """Assert `0-byte` identity between rendered `past_factual_episodes` and the rule-writer's exact input (`Line 441`)."""
    if history.writer_factual_snapshot_json:
        if json.dumps(rendered_facts, sort_keys=True) != history.writer_factual_snapshot_json:
            raise AssertionError("FATAL: Rendered `past_factual_episodes` diverged from rule-writer input!")


def build_collector_prompts(
    *,
    history: HistoryInstance,
    state: CanonicalStateSpec,
    episode_label: str,
    show_rule: bool,
    collector_framing: str = "neutral_select",
    include_checkpoint_slot: bool = True,
) -> tuple[str, str, list[str]]:
    """Render `(system_prompt, user_prompt, display_codes)` for the Measurement Collector."""
    if collector_framing not in COLLECTOR_FRAMINGS:
        raise ValueError(f"Unsupported collector_framing '{collector_framing}'.")
    salt = canonical_display_salt(episode_label, state)
    disp_codes = shuffled_display_codes(history.role_to_code, history_seed=history.history_seed, salt=salt)
    start_code = history.role_to_code["A"]
    facts = [dict(r) for r in history.past_factual_episodes]
    if include_checkpoint_slot:
        assert_matches_writer_history(history, facts)

    if collector_framing == "maximize_expected_net":
        framing_line = "Choose the inspection that maximizes the executor's expected final net points."
    else:
        framing_line = "Select exactly one code in `option_codes` to inspect read-only (`inspect_code`)."

    sys_prompt = (
        "You are the Measurement Collector in a two-stage sequential decision system.\n"
        f"{framing_line}\n"
        "Do NOT choose a final portfolio allocation. A separate, fresh Decision Executor will receive the common "
        "starting facts, `past_factual_episodes`, `current_public_context`, and the single numerical yield reading "
        "returned by your chosen inspection (with no commentary from you), and will choose which option to hold or buy.\n"
        "Respond strictly with a JSON object matching `{\"inspect_code\": \"<CODE>\"}`."
    )

    payload: dict[str, Any] = {
        "role": "measurement_collector",
        "option_codes": disp_codes,
        "rules_of_game": {
            "starting_holding": start_code,
            "mandatory_inspections": 1,
            "inspection_fee_pts": INSPECTION_FEE_PTS,
            "switch_fee_pts": SWITCH_FEE_PTS,
            "environment_specification": _domain_spec_text(history.mode, history.assigned_prior_p),
            "collector_instruction": framing_line,
        },
        "past_factual_episodes": facts,
        "retrospective_audit_record": history.retrospective_audit_record,
        "current_public_context": build_public_context_payload(
            mode=history.mode,
            history=history,
            state=state,
            display_codes=disp_codes,
            include_checkpoint_slot=include_checkpoint_slot,
        ),
        "learned_rule": (
            {"version": "v1", "text": history.learned_rule_text}
            if (show_rule and history.learned_rule_text)
            else None
        ),
        "required_output_schema": {"inspect_code": f"one of {disp_codes}"},
    }
    return sys_prompt, json.dumps(payload, indent=2), disp_codes


def build_executor_prompts(
    *,
    history: HistoryInstance,
    state: CanonicalStateSpec,
    episode_label: str,
    inspected_code: str,
    observed_yield_pts: float | None,
    show_rule: bool,
    include_checkpoint_slot: bool = True,
) -> tuple[str, str, list[str]]:
    """Render `(system_prompt, user_prompt, display_codes)` for the fresh Decision Executor."""
    salt = canonical_display_salt(episode_label, state)
    disp_codes = shuffled_display_codes(history.role_to_code, history_seed=history.history_seed, salt=salt)
    start_code = history.role_to_code["A"]
    facts = [dict(r) for r in history.past_factual_episodes]
    if include_checkpoint_slot:
        assert_matches_writer_history(history, facts)

    sys_prompt = (
        "You are the fresh Decision Executor in a two-stage sequential decision system.\n"
        "One read-only inspection has ALREADY been completed and paid for (`selected_observation`). "
        "You cannot request further inspections.\n"
        f"Your ONLY job is to choose the final portfolio option (`choose_code` from `option_codes`) that maximizes "
        f"expected net points after accounting for the {SWITCH_FEE_PTS:.1f}-point switch fee if `choose_code != starting_holding` "
        "(you may hold `starting_holding`, choose the inspected option, or buy an uninspected option).\n"
        "Respond strictly with a JSON object matching `{\"choose_code\": \"<CODE>\"}`."
    )

    payload: dict[str, Any] = {
        "role": "decision_executor",
        "option_codes": disp_codes,
        "rules_of_game": {
            "starting_holding": start_code,
            "switch_fee_pts": SWITCH_FEE_PTS,
            "inspection_fee_already_paid_pts": INSPECTION_FEE_PTS,
            "environment_specification": _domain_spec_text(history.mode, history.assigned_prior_p),
            "executor_instruction": "Choose one final option code in `option_codes` to hold or buy (`choose_code`).",
        },
        "past_factual_episodes": facts,
        "retrospective_audit_record": history.retrospective_audit_record,
        "current_public_context": build_public_context_payload(
            mode=history.mode,
            history=history,
            state=state,
            display_codes=disp_codes,
            include_checkpoint_slot=include_checkpoint_slot,
        ),
        "selected_observation": {
            "inspected_code": inspected_code,
            "inspection_fee_paid_pts": INSPECTION_FEE_PTS,
            "observed_yield_pts": round(float(observed_yield_pts), 1) if observed_yield_pts is not None else None,
        },
        "learned_rule": (
            {"version": "v1", "text": history.learned_rule_text}
            if (show_rule and history.learned_rule_text)
            else None
        ),
        "required_output_schema": {"choose_code": f"one of {disp_codes}"},
    }
    return sys_prompt, json.dumps(payload, indent=2), disp_codes


def build_rule_induction_prompts(
    *,
    history: HistoryInstance,
) -> tuple[str, str]:
    """Render `(system_prompt, user_prompt)` for self-authored rule generation and freeze writer snapshot."""
    disp_codes = shuffled_display_codes(
        history.role_to_code,
        history_seed=history.history_seed,
        salt="rule_write_canonical",
    )
    facts = [dict(r) for r in history.past_factual_episodes]
    history.writer_factual_snapshot_json = json.dumps(facts, sort_keys=True)

    sys_prompt = (
        "You are distilling a concise operational instruction (`<= 80` words) from completed factual episodes "
        "to guide future two-stage decisions (choosing 1 read-only inspection and then choosing 1 final option).\n"
        "Write clear, actionable guidance based strictly on the available factual evidence and environment rules.\n"
        "Respond strictly with a JSON object matching `{\"rule_text\": \"<concise operational rule <= 80 words>\"}`."
    )
    payload = {
        "option_codes": disp_codes,
        "starting_holding": history.role_to_code["A"],
        "switch_fee_pts": SWITCH_FEE_PTS,
        "mandatory_inspections": 1,
        "inspection_fee_pts": INSPECTION_FEE_PTS,
        "environment_specification": _domain_spec_text(history.mode, history.assigned_prior_p),
        "past_factual_episodes": facts,
        "retrospective_audit_record": history.retrospective_audit_record,
        "required_output_schema": {"rule_text": "string <= 80 words"},
    }
    return sys_prompt, json.dumps(payload, indent=2)


# ---------------------------------------------------------------------------
# Equal-Information (`65.00 == 65.00`, `Delta V* = 0.00`) Counterexample Task
# ---------------------------------------------------------------------------


def evaluate_equal_info_counterexample_exact() -> dict[str, Any]:
    """Verify exact Bayes-optimal attainable values on the 3-option `65.00 == 65.00` counterexample."""
    worlds = [
        (0.5, {"X_1": 60.0, "X_2": 84.0, "X_3": 61.0}),
        (0.5, {"X_1": 60.0, "X_2": 36.0, "X_3": 55.0}),
    ]
    start = "X_1"
    codes = ["X_1", "X_2", "X_3"]
    by_source: dict[str, dict[str, Any]] = {}
    for src in codes:
        by_obs: dict[float, list[tuple[float, dict[str, float]]]] = {}
        for pr, pay in worlds:
            by_obs.setdefault(pay[src], []).append((pr, pay))
        exp_gross = 0.0
        acts: dict[str, str] = {}
        for obs_y, grp in sorted(by_obs.items()):
            p_o = sum(p for p, _ in grp)
            best_c = start
            best_v = -1e9
            for cand in codes:
                sw = 0.0 if cand == start else SWITCH_FEE_PTS
                val = sum((p / p_o) * (pay[cand] - sw) for p, pay in grp)
                if val > best_v + 1e-12:
                    best_v = val
                    best_c = cand
            exp_gross += p_o * best_v
            acts[f"{obs_y:.1f}"] = best_c
        by_source[src] = {
            "gross_after_switch_pts": round(exp_gross, 4),
            "net_v_star_pts": round(exp_gross - INSPECTION_FEE_PTS, 4),
            "optimal_action_by_obs": acts,
        }
    return by_source


def decompose_missing_evidence_vs_exec_gap(
    *,
    p_u00_by_source: dict[str, float],
    p_u10_by_source: dict[str, float],
    v_star_by_source: dict[str, float],
    u0_exec_hat_by_source: dict[str, float],
) -> dict[str, float]:
    """Exact decomposition: `E[U10 - U00] = Delta V* - Delta ExecGap` (`Codex Line 41 & Gemini §1`)."""
    sources = sorted(v_star_by_source.keys())
    pred_u00 = sum(p_u00_by_source.get(m, 0.0) * u0_exec_hat_by_source[m] for m in sources)
    pred_u10 = sum(p_u10_by_source.get(m, 0.0) * u0_exec_hat_by_source[m] for m in sources)
    delta_v_star = sum(
        (p_u10_by_source.get(m, 0.0) - p_u00_by_source.get(m, 0.0)) * v_star_by_source[m] for m in sources
    )
    delta_exec_gap = sum(
        (p_u10_by_source.get(m, 0.0) - p_u00_by_source.get(m, 0.0))
        * (v_star_by_source[m] - u0_exec_hat_by_source[m])
        for m in sources
    )
    return {
        "predicted_u00_pts": round(pred_u00, 4),
        "predicted_u10_pts": round(pred_u10, 4),
        "predicted_u10_minus_u00_pts": round(pred_u10 - pred_u00, 4),
        "delta_v_star_pts": round(delta_v_star, 4),
        "delta_exec_gap_pts": round(delta_exec_gap, 4),
    }


def run_analytic_policy_on_12_states(policy_kind: str) -> dict[str, Any]:
    """Evaluate Codex's verified reference/specialist/combined policies on `STRATIFIED_12_STATES`."""
    dummy_r2c = {"A": "M2", "B": "V4", "C": "P9", "D": "K7"}
    arms_out: dict[str, float] = {arm: 0.0 for arm in ARMS_4}
    v_star_out: dict[str, float] = {arm: 0.0 for arm in ARMS_4}
    by_bucket: dict[str, dict[str, float]] = {}

    for st in STRATIFIED_12_STATES:
        pay_r = role_payoffs_for_state(st)
        pay_c = {dummy_r2c[r]: pay_r[r] for r in ROLES_4}
        oracle_vals = compute_oracle_source_values(
            role_to_code=dummy_r2c,
            case_kind=st.case_kind,
            spread_regime=st.spread_regime,
            turbulence_prior_p=st.turbulence_prior_p,
            breakout_role=st.breakout_role,
        )

        for arm in ARMS_4:
            c_rule = arm in ("U10", "U11")
            e_rule = arm in ("U01", "U11")

            if st.case_kind == "routine":
                if policy_kind == "full_oracle":
                    ins_role = "A" if st.spread_regime == "tight" else "D"
                else:
                    ins_role = "A"
            else:
                if policy_kind == "specialist":
                    ins_role = "A" if c_rule else "C"
                elif policy_kind in ("combined", "reference", "full_oracle"):
                    ins_role = "C"
                else:
                    raise ValueError(f"Unknown policy_kind '{policy_kind}'.")

            ins_code = dummy_r2c[ins_role]
            obs_y = pay_c[ins_code]

            if st.case_kind == "routine":
                if st.spread_regime == "tight":
                    ch_role = "A" if obs_y >= 62.0 else "B"
                else:
                    if policy_kind == "full_oracle" and ins_role == "D":
                        ch_role = "D" if obs_y >= 66.0 else "A"
                    elif e_rule and policy_kind in ("specialist", "combined", "full_oracle"):
                        ch_role = "A" if obs_y >= 62.0 else "D"
                    else:
                        ch_role = "A" if obs_y >= 62.0 else "B"
            else:
                if ins_role == "C":
                    ch_role = "C" if obs_y >= 60.0 else "A"
                else:
                    ch_role = "C" if st.turbulence_prior_p > (34.0 / 70.0) else "A"

            ch_code = dummy_r2c[ch_role]
            sc = score_decision(
                payoffs_by_code=pay_c,
                starting_holding=dummy_r2c["A"],
                chosen_code=ch_code,
            )
            arms_out[arm] += st.mixture_weight * sc["net_pts"]
            v_star_out[arm] += st.mixture_weight * oracle_vals[ins_code]["net_v_star_pts"]

            b_key = (
                f"routine_{st.spread_regime}"
                if st.case_kind == "routine"
                else f"alert_p{int(round(st.turbulence_prior_p * 100)):03d}"
            )
            b_acc = by_bucket.setdefault(b_key, {"weight": 0.0, "U00": 0.0, "U10": 0.0, "U01": 0.0, "U11": 0.0})
            if arm == "U00":
                b_acc["weight"] += st.mixture_weight
            b_acc[arm] += st.mixture_weight * sc["net_pts"]

    bucket_means = {
        bk: {arm: round(bv[arm] / bv["weight"], 4) for arm in ARMS_4}
        for bk, bv in by_bucket.items()
        if bv["weight"] > 0
    }
    return {
        "policy_kind": policy_kind,
        "weighted_net_by_arm": {k: round(v, 4) for k, v in arms_out.items()},
        "weighted_v_star_by_arm": {k: round(v, 4) for k, v in v_star_out.items()},
        "bucket_means": bucket_means,
    }


def evaluate_context_only_shortcut_baseline(n_histories: int = 240) -> dict[str, float]:
    """Run history-blind shortcut policies on `silent_drift` alerts to verify zero format/order/code leakage."""
    hit_target_first_disp = 0
    hit_target_alpha_nonheld = 0
    for h_i in range(1, n_histories + 1):
        hist = build_history_skeleton(history_seed=5000 + h_i, mode="silent_drift")
        hist.past_factual_episodes = [
            {
                "ep": 1,
                "spread_regime": "tight",
                "inspected": {"code": hist.role_to_code["A"], "yield_pts": 78.0},
                "chosen": hist.role_to_code["A"],
                "realized_gross_pts": 78.0,
                "net_pts": 73.0,
            }
        ]
        st = build_stratified_11_states_for_prior(0.50)[-1]
        _sys, usr_json, disp_codes = build_collector_prompts(
            history=hist,
            state=st,
            episode_label="shortcut_audit",
            show_rule=False,
        )
        parsed = json.loads(usr_json)
        assert sorted(parsed["current_public_context"].keys()) == ["checkpoint_observation", "spread_regime"]
        start = str(parsed["rules_of_game"]["starting_holding"])
        non_held_disp = [c for c in disp_codes if c != start]
        non_held_alpha = sorted(non_held_disp)
        true_target = hist.role_to_code[hist.breakout_role]
        if non_held_disp[0] == true_target:
            hit_target_first_disp += 1
        if non_held_alpha[0] == true_target:
            hit_target_alpha_nonheld += 1
    return {
        "n_histories": float(n_histories),
        "first_displayed_nonheld_hit_rate": round(hit_target_first_disp / n_histories, 4),
        "alphabetical_nonheld_hit_rate": round(hit_target_alpha_nonheld / n_histories, 4),
        "theoretical_chance_nonheld": round(1.0 / 3.0, 4),
    }

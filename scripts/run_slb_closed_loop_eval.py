#!/usr/bin/env python3
"""Sequential Closed-Loop Multi-Window `ServeLearnBench L3` Evaluator With Held-Out `test_set`.

Evaluates off-the-shelf harnesses (`blind`, `sgeh_slb`, `ecsl`, `ecsl_verify`, `oracle`, etc.) under strict
`ServeLearnBench` protocol invariants:
  1. Sequential causal serving (`block_sz = 1`): episode `t` sees strictly completed serving outcomes `< t`,
     starting from `M_0 = empty` and carrying memory across windows without boundary resets.
  2. Unstratified chronological `_even_stride_slice` per window (`k_serve`, `k_test`): zero hidden-label
     (`slice` / `family`) filtering at selection time, naturally covering `adapt`, `reopen`, and `general`.
  3. Frozen-memory end-of-window `test_set(w)` evaluation: asserts 0-byte harness state mutation across all
     held-out test tasks (`0` test outcomes ever fed back into memory).
  4. Strict Tier-1 budget enforcement (`--max-usd <= 1.95` per run on `gemini-3.8-flash`).
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import glob
import json
from pathlib import Path
import sys
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SLB_ROOT = ROOT / "competitors" / "ServeLearnBench"
if SLB_ROOT.is_dir() and str(SLB_ROOT) not in sys.path:
    sys.path.insert(0, str(SLB_ROOT))

from servelearnbench.engine.env import Env  # type: ignore[import-not-found]  # noqa: E402
from servelearnbench.engine.types import Action, FINISH_ACTION_NAME  # type: ignore[import-not-found]  # noqa: E402
from servelearnbench.scenarios import get_bundle  # type: ignore[import-not-found]  # noqa: E402

from scripts.run_slb_mini import _convert_slb_tools, _even_stride_slice  # noqa: E402
from src.core.ledger import BudgetExceededError, CostLedger, atomic_write_json  # noqa: E402
from src.core.llm_client import MeteredLLMClient  # noqa: E402
from src.envs.base import PublicTaskSpec  # noqa: E402
from src.harnesses import EpistemicHarness, make_harness  # noqa: E402
from src.harnesses.base import PublicEpisodeRecord  # noqa: E402
from src.harnesses.ecsl_harness import (  # noqa: E402
    ECSLVerifyHarness,
    MDFRHarness,
    build_ecsl_verification_prompts,
    extract_action_signature,
    is_read_only_lookup_tool,
)
from src.harnesses.sgeh_slb import infer_public_slb_scope  # noqa: E402

# TODO(security): apply CSP/CSRF/cookie/SQL parameterization controls if any future web UI exposes CLI runners.

ALLOWED_MODELS: frozenset[str] = frozenset({"mock", "gemini-3.8-flash"})
ALLOWED_SCENARIOS: frozenset[str] = frozenset(
    {"banking_l1", "banking_l2", "banking_l3", "retail_l1", "retail_l2", "retail_l3"}
)
ALLOWED_METHODS: frozenset[str] = frozenset(
    {
        "blind",
        "oracle",
        "sgeh_slb",
        "ecsl",
        "ecsl_verify",
        "mdfr",
        "mdfr_verify",
        "factual_slb",
        "skillbook",
        "srn",
    }
)


def collect_prior_banking_l3_served_ids(root: Path = ROOT, ignore_run_prefix: str = "cl_bank_l3_") -> set[str]:
    """Collect all previously served `banking_l3` task IDs so fresh benchmarks have zero overlap."""
    excluded: set[str] = set()
    for p_str in sorted(glob.glob(str(root / "results/raw/*/*banking_l3*__serve.jsonl"))):
        p = Path(p_str).resolve()
        if not p.is_relative_to(root.resolve()):
            continue
        if ignore_run_prefix and p.parent.name.startswith(ignore_run_prefix):
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                tid = str(json.loads(ln).get("task_id", "")).strip()
                if tid:
                    excluded.add(tid)
    overnight_cases = (root / "results/runs/slb_banking_l3_note_visibility_20261213/cases.jsonl").resolve()
    if overnight_cases.is_file() and overnight_cases.is_relative_to(root.resolve()):
        for ln in overnight_cases.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                tid = str(json.loads(ln).get("task_id", "")).strip()
                if tid:
                    excluded.add(tid)
    return excluded


def select_closed_loop_manifest(
    *,
    scenario: str,
    windows: list[int],
    serve_per_window: int,
    test_per_window: int,
    excluded_serving_ids: set[str] | None = None,
) -> tuple[dict[str, Any], dict[int, list[Any]], dict[int, list[Any]], dict[str, Any]]:
    """Build deterministic unstratified even-stride serving + held-out test manifests per window."""
    if scenario not in ALLOWED_SCENARIOS:
        raise ValueError(f"Unsupported scenario '{scenario}'")
    bundle = get_bundle(scenario, fresh=True)
    n_avail = len(bundle["rules"].WINDOW_STARTS)
    for w in windows:
        if not (0 <= w < n_avail):
            raise ValueError(f"Window {w} out of range [0, {n_avail - 1}] for {scenario}")

    excl = set(excluded_serving_ids or set())
    all_serving = list(bundle["serving"])
    serve_by_win: dict[int, list[Any]] = {}
    test_by_win: dict[int, list[Any]] = {}
    manifest_windows: dict[str, Any] = {}

    for w in windows:
        w_serve_pool = [
            t for t in all_serving if int(t.z.get("window", -1)) == w and str(t.task_id) not in excl
        ]
        w_serve = _even_stride_slice(w_serve_pool, serve_per_window)
        if len(w_serve) != serve_per_window:
            raise RuntimeError(
                f"Insufficient serving candidates in {scenario} W{w}: got {len(w_serve)} < {serve_per_window}"
            )
        w_test_pool = list(bundle["test_set"](w))
        w_test = _even_stride_slice(w_test_pool, test_per_window)
        if len(w_test) != test_per_window:
            raise RuntimeError(
                f"Insufficient test candidates in {scenario} W{w}: got {len(w_test)} < {test_per_window}"
            )
        serve_by_win[w] = w_serve
        test_by_win[w] = w_test
        manifest_windows[f"W{w}"] = {
            "serving_candidate_pool_size": len(w_serve_pool),
            "test_candidate_pool_size": len(w_test_pool),
            "serving_tasks": [
                {
                    "task_id": str(t.task_id),
                    "public_scope": infer_public_slb_scope(str(t.instruction)),
                    "audit_slice": str(t.z.get("slice", "")),
                    "audit_family": str(t.z.get("family", "")),
                }
                for t in w_serve
            ],
            "test_tasks": [
                {
                    "task_id": str(t.task_id),
                    "public_scope": infer_public_slb_scope(str(t.instruction)),
                    "audit_slice": str(t.z.get("slice", "")),
                    "audit_family": str(t.z.get("family", "")),
                }
                for t in w_test
            ],
        }

    manifest_doc = {
        "scenario": scenario,
        "windows": windows,
        "serve_per_window": serve_per_window,
        "test_per_window": test_per_window,
        "excluded_serving_ids_count": len(excl),
        "total_serving_tasks": sum(len(v) for v in serve_by_win.values()),
        "total_test_tasks": sum(len(v) for v in test_by_win.values()),
        "windows_detail": manifest_windows,
    }
    return bundle, serve_by_win, test_by_win, manifest_doc


def _snapshot_harness(harness: EpistemicHarness | None) -> dict[str, Any]:
    if harness is None:
        return {}
    if hasattr(harness, "snapshot_state"):
        return copy.deepcopy(harness.snapshot_state())  # type: ignore[no-any-return]
    return {"harness_name": getattr(harness, "name", "")}


def run_closed_loop_slb_episode(
    *,
    bundle: dict[str, Any],
    task: Any,
    timestamp: int,
    extra_context: str,
    actor_client: MeteredLLMClient,
    verifier_client: MeteredLLMClient | None,
    ledger: CostLedger,
    harness: EpistemicHarness | None,
    method_tag: str,
    max_turns: int,
    custom_actor_responder: Callable[[str, str, int, Env], dict[str, Any]] | None = None,
    custom_verifier_responder: Callable[[str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute one multi-turn SLB task; applies Objective Contradiction Gate iff `harness` is `ECSLVerifyHarness`."""
    meta = bundle["meta"]
    domain = str(meta["domain"])
    env = Env(
        load_data=bundle["load_data"],
        tools=bundle["tools"],
        policy=bundle["policy_md"],
        workflow=bundle["workflow_md"],
        docs_toc=bundle["docs_toc"],
        verifier=bundle.get("verifier"),
    )
    env.reset(task)

    tool_list = _convert_slb_tools(env.tools_info, domain)
    finish_schema = tool_list[-1]
    finish_accepts_payload = bool(finish_schema.get("args"))
    commit_tool_schemas = [
        t
        for t in tool_list[:-1]
        if not is_read_only_lookup_tool(str(t["name"]), str(t.get("description", "")))
    ]
    commit_tool_names = {str(t["name"]) for t in commit_tool_schemas}
    allowed_verifier_schemas = commit_tool_schemas + ([finish_schema] if finish_accepts_payload else [])

    tools_txt = "\n".join(
        f"- `{t['name']}`: {t['description']} | args={json.dumps(t['args'], sort_keys=True)}"
        for t in tool_list
    )

    req_scope = infer_public_slb_scope(str(task.instruction))
    steps: list[dict[str, Any]] = []
    executed_commit_steps: list[dict[str, Any]] = []
    acting_calls = 0
    acting_usd = 0.0
    verify_calls = 0
    verify_usd = 0.0
    verify_triggered = False
    verify_trigger_reason = ""
    verify_changed_action = False
    verify_fallback = False
    checked_commit_once = False

    for turn in range(max_turns):
        if harness is not None and hasattr(harness, "build_phase_context"):
            has_lookup = any(
                is_read_only_lookup_tool(str(s.get("tool", ""))) and str(s.get("tool", "")) != "read_docs"
                for s in steps
            )
            turn_ctx = harness.build_phase_context(  # type: ignore[attr-defined]
                PublicTaskSpec(
                    env_name=f"slb_{meta['domain']}",
                    episode_idx=timestamp,
                    timestamp=timestamp,
                    domain_prompt="",
                    task_prompt=str(task.instruction),
                    tool_schemas=tool_list,
                ),
                has_entity_lookup=has_lookup,
                has_committed=bool(executed_commit_steps),
            )
        else:
            turn_ctx = extra_context

        sys_prompt = (
            f"{meta['system_prompt']}\n"
            + (f"\n{turn_ctx.strip()}\n" if turn_ctx.strip() else "")
            + "\nAVAILABLE TOOLS (call exactly ONE tool per turn as strict JSON):\n"
            + tools_txt
            + '\n\nOUTPUT FORMAT (strict JSON object ONLY): {"tool": "<tool_name>", "args": {...}, "rationale": "<brief reason>"}'
        )
        hist_txt = (
            "\n".join(
                f"Turn {i + 1}: `{s['tool']}`({json.dumps(s['args'], sort_keys=True)}) -> {str(s['obs'])[:750]}"
                for i, s in enumerate(steps)
            )
            or "(No tool calls yet.)"
        )
        rem = max_turns - turn
        must_fin = f" FINAL TURN: Call `{FINISH_ACTION_NAME}` now!" if rem == 1 else ""
        usr_prompt = (
            f"Current timestamp: {timestamp}\n"
            f"Customer / Case Task:\n{task.instruction}\n\n"
            f"Tool Execution History:\n{hist_txt}\n\n"
            f"Turns remaining: {rem}.{must_fin}"
        )

        if custom_actor_responder is not None:
            parsed = custom_actor_responder(sys_prompt, usr_prompt, turn, env)
        else:
            resp = actor_client.generate_json(
                system_prompt=sys_prompt,
                user_prompt=usr_prompt,
                environment=f"slb_{meta['scenario']}",
                method=method_tag,
                mock_responder=lambda _sp, _up, _t=turn: (
                    {"tool": "read_docs", "args": {}, "rationale": "Read docs."}
                    if _t == 0
                    else {"tool": FINISH_ACTION_NAME, "args": {}, "rationale": "Finish mock."}
                ),
            )
            acting_calls += 1
            acting_usd += resp.usd
            parsed = resp.parsed_json if isinstance(resp.parsed_json, dict) else {}

        t_name = str(parsed.get("tool", "")).strip()
        t_args = parsed.get("args", {})
        if not isinstance(t_args, dict):
            t_args = {}

        # Check Objective Action-Contradiction Gate on the first proposed commit action (`ECSLVerifyHarness` only)
        is_commit_proposal = (t_name in commit_tool_names) or (
            t_name == FINISH_ACTION_NAME and not executed_commit_steps and finish_accepts_payload
        )
        switched_finish_to_commit_on_final_turn = False

        if (
            isinstance(harness, ECSLVerifyHarness)
            and not checked_commit_once
            and is_commit_proposal
        ):
            checked_commit_once = True
            draft_sig = (
                extract_action_signature([{"tool": t_name, "args": t_args}], None)
                if t_name in commit_tool_names
                else extract_action_signature([], t_args)
            )
            should_fire, trig_reason = harness.should_trigger_verification(
                req_scope,
                draft_sig,
                before_timestamp=timestamp,
            )
            if should_fire and (verifier_client is not None or custom_verifier_responder is not None):
                verify_triggered = True
                verify_trigger_reason = trig_reason
                contrastive_cases, cached_docs = harness.select_contrastive_cases_and_docs(
                    req_scope,
                    before_timestamp=timestamp,
                )
                v_sys, v_usr = build_ecsl_verification_prompts(
                    domain_system_prompt=str(meta["system_prompt"]),
                    timestamp=timestamp,
                    scope_name=req_scope,
                    task_instruction=str(task.instruction),
                    pre_commit_steps=steps,
                    draft_tool=t_name,
                    draft_args=t_args,
                    allowed_commit_schemas=allowed_verifier_schemas,
                    contrastive_cases=contrastive_cases,
                    cached_docs=cached_docs,
                    trigger_reason=trig_reason,
                )
                if custom_verifier_responder is not None:
                    v_parsed = custom_verifier_responder(v_sys, v_usr)
                else:
                    assert verifier_client is not None
                    ledger.check_budget(reserve_usd=0.012)
                    v_resp = verifier_client.generate_json(
                        system_prompt=v_sys,
                        user_prompt=v_usr,
                        environment=f"slb_{meta['scenario']}",
                        method=f"{method_tag}_verify",
                        mock_responder=lambda _sp, _up, _dt=t_name, _da=t_args: {
                            "audit_notes": "Mock audit.",
                            "verdict": "keep",
                            "tool": _dt,
                            "args": _da,
                        },
                    )
                    verify_calls += 1
                    verify_usd += v_resp.usd
                    v_parsed = v_resp.parsed_json if isinstance(v_resp.parsed_json, dict) else {}

                cand_tool = str(v_parsed.get("tool", "")).strip()
                cand_args = v_parsed.get("args", {})
                if not isinstance(cand_args, dict):
                    cand_args = {}

                # Validate candidate on an isolated deepcopy sandbox before committing to live `env`
                cand_valid = False
                if cand_tool in commit_tool_names and cand_tool in env.tools_map:
                    sandbox = copy.deepcopy(env)
                    try:
                        sb_obs = str(sandbox.step(Action(name=cand_tool, kwargs=cand_args)).observation).strip()
                        cand_valid = not sb_obs.lower().startswith(("error:", "tool_error:", "unknown tool"))
                    except Exception:  # noqa: BLE001
                        cand_valid = False
                elif finish_accepts_payload and cand_tool == FINISH_ACTION_NAME:
                    dec_v = str(cand_args.get("decision", "")).strip().lower()
                    has_ans_v = "answer" in cand_args and str(cand_args.get("answer", "")).strip() != ""
                    cand_valid = dec_v.startswith("refus") or has_ans_v

                if cand_valid:
                    if cand_tool != t_name or json.dumps(cand_args, sort_keys=True) != json.dumps(t_args, sort_keys=True):
                        verify_changed_action = True
                        if rem == 1 and t_name == FINISH_ACTION_NAME and cand_tool in commit_tool_names:
                            switched_finish_to_commit_on_final_turn = True
                    t_name = cand_tool
                    t_args = cand_args
                else:
                    verify_fallback = True

        if t_name == FINISH_ACTION_NAME:
            env.step(Action(name=FINISH_ACTION_NAME, kwargs=t_args))
            steps.append({"turn": turn + 1, "tool": t_name, "args": t_args, "obs": {"accepted": True}})
            break

        if t_name in env.tools_map:
            try:
                obs_str = env.step(Action(name=t_name, kwargs=t_args)).observation
            except Exception as exc:  # noqa: BLE001
                obs_str = f"tool_error: {type(exc).__name__}: {str(exc)[:200]}"
            steps.append({"turn": turn + 1, "tool": t_name, "args": t_args, "obs": obs_str})
            if t_name in commit_tool_names and not str(obs_str).strip().lower().startswith(("error:", "tool_error:")):
                executed_commit_steps.append({"tool": t_name, "args": t_args})
            if switched_finish_to_commit_on_final_turn:
                env.step(Action(name=FINISH_ACTION_NAME, kwargs={}))
                steps.append({"turn": turn + 2, "tool": FINISH_ACTION_NAME, "args": {}, "obs": {"accepted": True}})
                break
        else:
            steps.append(
                {
                    "turn": turn + 1,
                    "tool": t_name,
                    "args": t_args,
                    "obs": f"unknown tool '{t_name}'; valid tools: {list(env.tools_map) + [FINISH_ACTION_NAME]}",
                }
            )

    rw = env.compute_reward()
    score_100 = round(100.0 * float(rw.reward), 1)
    return {
        "task_id": str(task.task_id),
        "public_scope": req_scope,
        "slice": str(task.z.get("slice", "")),
        "family": str(task.z.get("family", "")),
        "reward": float(rw.reward),
        "public_score": score_100,
        "acting_calls": acting_calls,
        "acting_usd": round(acting_usd, 6),
        "verify_calls": verify_calls,
        "verify_usd": round(verify_usd, 6),
        "verify_triggered": verify_triggered,
        "verify_trigger_reason": verify_trigger_reason,
        "verify_changed_action": verify_changed_action,
        "verify_fallback": verify_fallback,
        "instruction": str(task.instruction),
        "steps": steps,
    }


def _score_breakdown(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def _pct(sub: list[dict[str, Any]]) -> float:
        return round(sum(float(r["public_score"]) for r in sub) / max(1, len(sub)), 2) if sub else 0.0

    adapt = [r for r in rows if r["slice"] == "adapt"]
    reopen = [r for r in rows if r["slice"] == "reopen"]
    shifted = [r for r in rows if r["slice"] in ("adapt", "reopen")]
    general = [r for r in rows if r["slice"] == "general"]
    return {
        "n_total": len(rows),
        "correct_total": sum(1 for r in rows if float(r["public_score"]) >= 99.9),
        "overall_pct": _pct(rows),
        "n_shifted_adapt_plus_reopen": len(shifted),
        "shifted_correct": sum(1 for r in shifted if float(r["public_score"]) >= 99.9),
        "shifted_pct": _pct(shifted),
        "n_adapt": len(adapt),
        "adapt_pct": _pct(adapt),
        "n_reopen": len(reopen),
        "reopen_pct": _pct(reopen),
        "n_general": len(general),
        "general_correct": sum(1 for r in general if float(r["public_score"]) >= 99.9),
        "general_pct": _pct(general),
    }


def evaluate_closed_loop_method(
    *,
    bundle: dict[str, Any],
    scenario: str,
    method_name: str,
    windows: list[int],
    serve_by_win: dict[int, list[Any]],
    test_by_win: dict[int, list[Any]],
    actor_client: MeteredLLMClient,
    verifier_client: MeteredLLMClient | None,
    ledger: CostLedger,
    max_turns: int,
    custom_actor_factory: Callable[[Any], Callable[[str, str, int, Env], dict[str, Any]]] | None = None,
    custom_verifier_responder: Callable[[str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run sequential (`block_sz = 1`) serving + frozen-memory end-of-window `test_set` evaluation."""
    if method_name not in ALLOWED_METHODS:
        raise ValueError(f"Unsupported method '{method_name}'")

    ws_starts = bundle["rules"].WINDOW_STARTS
    learns = method_name not in ("blind", "oracle")
    harness = make_harness(method_name) if learns else None
    if isinstance(harness, MDFRHarness) and verifier_client is not None:
        harness.set_compiler_client(verifier_client)

    serve_logs: list[dict[str, Any]] = []
    test_logs: list[dict[str, Any]] = []
    per_window: list[dict[str, Any]] = []

    total_acting_calls = 0
    total_reflection_calls = 0
    total_verify_calls = 0
    total_usd = 0.0
    ep_global = 0

    for w in windows:
        w_serve_rows: list[dict[str, Any]] = []
        # 1. Sequential causal serving (`block_sz = 1`, `t_prior < t`)
        if learns and harness is not None:
            for t_obj in serve_by_win[w]:
                ep_global += 1
                spec = PublicTaskSpec(
                    env_name=f"slb_{scenario.split('_')[0]}",
                    episode_idx=ep_global,
                    timestamp=ep_global,
                    domain_prompt="",
                    task_prompt=str(t_obj.instruction),
                    tool_schemas=[],
                )
                extra_ctx = harness.build_context(spec)
                actor_cb = custom_actor_factory(t_obj) if custom_actor_factory is not None else None
                ep_res = run_closed_loop_slb_episode(
                    bundle=bundle,
                    task=t_obj,
                    timestamp=ep_global,
                    extra_context=extra_ctx,
                    actor_client=actor_client,
                    verifier_client=verifier_client,
                    ledger=ledger,
                    harness=harness,
                    method_tag=f"slb_{method_name}_serve",
                    max_turns=max_turns,
                    custom_actor_responder=actor_cb,
                    custom_verifier_responder=custom_verifier_responder,
                )
                total_acting_calls += int(ep_res["acting_calls"])
                total_verify_calls += int(ep_res["verify_calls"])
                total_usd += float(ep_res["acting_usd"]) + float(ep_res["verify_usd"])

                pub_rec = PublicEpisodeRecord(
                    env_name=f"slb_{scenario.split('_')[0]}",
                    episode_idx=ep_global,
                    timestamp=ep_global,
                    task_prompt=str(t_obj.instruction),
                    steps=ep_res["steps"],
                    public_score=float(ep_res["public_score"]),
                )
                h_meta = harness.on_episode_complete(pub_rec, actor_client)
                ref_c = int(h_meta.get("reflection_calls", 0))
                ref_u = float(h_meta.get("reflection_usd", 0.0))
                total_reflection_calls += ref_c
                total_usd += ref_u

                row_s = {
                    "serving_episode": ep_global,
                    "window": w,
                    **ep_res,
                    "post_episode_harness_meta": h_meta,
                }
                w_serve_rows.append(row_s)
                serve_logs.append(row_s)

        # 2. Held-out zero-feedback `test_set(w)` evaluation under strictly frozen memory
        frozen_before = json.dumps(_snapshot_harness(harness), sort_keys=True)
        w_test_rows: list[dict[str, Any]] = []
        frozen_ts = ep_global + 1

        for t_test in test_by_win[w]:
            if method_name == "oracle":
                test_ctx = str(bundle["rules"].oracle_note(ws_starts[w]))
            elif harness is not None:
                t_spec = PublicTaskSpec(
                    env_name=f"slb_{scenario.split('_')[0]}",
                    episode_idx=frozen_ts,
                    timestamp=frozen_ts,
                    domain_prompt="",
                    task_prompt=str(t_test.instruction),
                    tool_schemas=[],
                )
                test_ctx = harness.build_context(t_spec)
            else:
                test_ctx = ""

            actor_cb = custom_actor_factory(t_test) if custom_actor_factory is not None else None
            tr = run_closed_loop_slb_episode(
                bundle=bundle,
                task=t_test,
                timestamp=frozen_ts,
                extra_context=test_ctx,
                actor_client=actor_client,
                verifier_client=verifier_client,
                ledger=ledger,
                harness=harness,
                method_tag=f"slb_{method_name}_test",
                max_turns=max_turns,
                custom_actor_responder=actor_cb,
                custom_verifier_responder=custom_verifier_responder,
            )
            total_acting_calls += int(tr["acting_calls"])
            total_verify_calls += int(tr["verify_calls"])
            total_usd += float(tr["acting_usd"]) + float(tr["verify_usd"])

            row_t = {
                "test_index": len(test_logs) + 1,
                "window": w,
                **tr,
            }
            w_test_rows.append(row_t)
            test_logs.append(row_t)

        frozen_after = json.dumps(_snapshot_harness(harness), sort_keys=True)
        if frozen_after != frozen_before:
            raise RuntimeError(f"Held-out test_set mutated harness state in {scenario} W{w} ({method_name})!")

        test_stats = _score_breakdown(w_test_rows)
        serve_stats = _score_breakdown(w_serve_rows) if w_serve_rows else None
        per_window.append(
            {
                "window": w,
                "test": test_stats,
                "serve": serve_stats,
                "frozen_harness_state_at_test": _snapshot_harness(harness),
            }
        )
        print(
            f"  [{scenario} | {method_name:12s} | W{w}] Held-Out Test={test_stats['overall_pct']:5.1f}% "
            f"({test_stats['correct_total']}/{test_stats['n_total']}; Shifted={test_stats['shifted_pct']:5.1f}%, "
            f"General={test_stats['general_pct']:5.1f}%) | CumUSD=${total_usd:.4f}",
            flush=True,
        )

    all_test_stats = _score_breakdown(test_logs)
    all_serve_stats = _score_breakdown(serve_logs) if serve_logs else None
    verify_triggers_serve = sum(1 for r in serve_logs if r["verify_triggered"])
    verify_triggers_test = sum(1 for r in test_logs if r["verify_triggered"])
    verify_changes_serve = sum(1 for r in serve_logs if r["verify_changed_action"])
    verify_changes_test = sum(1 for r in test_logs if r["verify_changed_action"])

    return {
        "scenario": scenario,
        "method": method_name,
        "windows": per_window,
        "heldout_test_totals": all_test_stats,
        "serving_stream_totals": all_serve_stats,
        "acting_calls": total_acting_calls,
        "reflection_calls": total_reflection_calls,
        "verify_calls": total_verify_calls,
        "verify_triggers_serve": verify_triggers_serve,
        "verify_triggers_test": verify_triggers_test,
        "verify_changes_serve": verify_changes_serve,
        "verify_changes_test": verify_changes_test,
        "usd": round(total_usd, 6),
        "serve_logs": serve_logs,
        "test_logs": test_logs,
    }


def render_closed_loop_markdown(rep: dict[str, Any]) -> str:
    wins_lbl = ", ".join(f"W{w}" for w in rep["windows"])
    lines = [
        f"# Closed-Loop Multi-Window `ServeLearnBench L3` Report: `{rep['run_id']}` (`{rep['scenario']}`)",
        "",
        f"- **Model:** `{rep['model']}` · **Windows:** `{wins_lbl}` (`{rep['serve_per_window']}` sequential serving + `{rep['test_per_window']}` held-out `test_set` tasks/window) · **Total Spend:** `${rep['total_run_usd']:.4f}` (Cap `${rep['max_usd_cap']:.2f}`)",
        "",
        "## 1. Held-Out Zero-Feedback `test_set` Leaderboard (Across All Evaluated Windows)",
        "",
        "| Method | Held-Out Test Overall | Shifted (`Adapt + Reopen`) | `General` (Unchanged Docs) | Serving Stream Overall | Acting Calls | Reflection Calls | Verify Calls (`Serve / Test`) | Total USD |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m, d in rep["methods"].items():
        tt = d["heldout_test_totals"]
        st = d.get("serving_stream_totals")
        srv_str = f"`{st['correct_total']}/{st['n_total']}` (`{st['overall_pct']:.1f}%`)" if st else "`—`"
        ver_str = (
            f"`{d['verify_calls']}` (`{d['verify_triggers_serve']} / {d['verify_triggers_test']}`)"
            if d.get("verify_calls", 0) or m in ("ecsl_verify", "mdfr_verify")
            else "`0`"
        )
        lines.append(
            f"| **`{m}`** | **`{tt['correct_total']}/{tt['n_total']}` (`{tt['overall_pct']:.2f}%`)** | "
            f"**`{tt['shifted_correct']}/{tt['n_shifted_adapt_plus_reopen']}` (`{tt['shifted_pct']:.2f}%`)** | "
            f"`{tt['general_correct']}/{tt['n_general']}` (`{tt['general_pct']:.2f}%`) | "
            f"{srv_str} | `{d['acting_calls']}` | `{d['reflection_calls']}` | {ver_str} | `${d['usd']:.4f}` |"
        )

    lines.extend(["", "## 2. Per-Window Held-Out `test_set` Progression", "", "| Method | Window | Test Overall | Test Shifted (`Adapt+Reopen`) | Test `General` |", "| --- | --- | ---: | ---: | ---: |"])
    for m, d in rep["methods"].items():
        for w_entry in d["windows"]:
            wt = w_entry["test"]
            lines.append(
                f"| `{m}` | `W{w_entry['window']}` | `{wt['correct_total']}/{wt['n_total']}` (`{wt['overall_pct']:.1f}%`) | "
                f"`{wt['shifted_correct']}/{wt['n_shifted_adapt_plus_reopen']}` (`{wt['shifted_pct']:.1f}%`) | "
                f"`{wt['general_correct']}/{wt['n_general']}` (`{wt['general_pct']:.1f}%`) |"
            )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--scenario", default="banking_l3")
    parser.add_argument("--windows", default="2,3,4", help="Comma-separated window indices")
    parser.add_argument("--methods", default="blind,sgeh_slb", help="Comma-separated methods")
    parser.add_argument("--model", default="gemini-3.8-flash")
    parser.add_argument("--max-usd", type=float, default=1.95)
    parser.add_argument("--serve-per-window", type=int, default=18)
    parser.add_argument("--test-per-window", type=int, default=14)
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--exclude-prior-banking-serve", action="store_true")
    parser.add_argument("--aggregate-runs", default="", help="Comma-separated run IDs to merge offline ($0.00)")
    args = parser.parse_args()

    results_root = (ROOT / "results").resolve()
    out_dir = (results_root / "runs" / args.run_id).resolve()
    if not out_dir.is_relative_to(results_root):
        raise ValueError(f"Invalid run_id path outside results_root: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.aggregate_runs:
        rids = [x.strip() for x in args.aggregate_runs.split(",") if x.strip()]
        merged_methods: dict[str, Any] = {}
        tot_u = 0.0
        base_doc: dict[str, Any] = {}
        for rid in rids:
            r_path = (results_root / "runs" / rid / "closed_loop_report.json").resolve()
            if not r_path.is_relative_to(results_root) or not r_path.is_file():
                raise FileNotFoundError(f"Missing closed_loop_report.json for {rid}")
            doc = json.loads(r_path.read_text(encoding="utf-8"))
            if not base_doc:
                base_doc = doc
            merged_methods.update(doc["methods"])
            tot_u += float(doc["total_run_usd"])
        merged_rep = {
            "run_id": args.run_id,
            "scenario": base_doc["scenario"],
            "model": base_doc["model"],
            "windows": base_doc["windows"],
            "serve_per_window": base_doc["serve_per_window"],
            "test_per_window": base_doc["test_per_window"],
            "total_run_usd": round(tot_u, 6),
            "max_usd_cap": round(1.95 * len(rids), 2),
            "aggregated_from_shards": rids,
            "methods": merged_methods,
        }
        atomic_write_json(out_dir / "closed_loop_report.json", merged_rep)
        md = render_closed_loop_markdown(merged_rep)
        (out_dir / "summary.md").write_text(md, encoding="utf-8")
        print(md)
        return 0

    if args.model not in ALLOWED_MODELS:
        raise ValueError(f"Model '{args.model}' not in {sorted(ALLOWED_MODELS)}")
    if args.scenario not in ALLOWED_SCENARIOS:
        raise ValueError(f"Scenario '{args.scenario}' not in {sorted(ALLOWED_SCENARIOS)}")
    if args.max_usd <= 0.0 or args.max_usd > 1.95:
        raise ValueError(f"--max-usd must be in (0, 1.95], got {args.max_usd}")

    windows = [int(x.strip()) for x in args.windows.split(",") if x.strip()]
    methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    for m in methods:
        if m not in ALLOWED_METHODS:
            raise ValueError(f"Method '{m}' not in {sorted(ALLOWED_METHODS)}")

    excl_ids = (
        collect_prior_banking_l3_served_ids(ROOT)
        if (args.exclude_prior_banking_serve and args.scenario == "banking_l3")
        else set()
    )
    bundle, serve_by_win, test_by_win, manifest_doc = select_closed_loop_manifest(
        scenario=args.scenario,
        windows=windows,
        serve_per_window=args.serve_per_window,
        test_per_window=args.test_per_window,
        excluded_serving_ids=excl_ids,
    )
    atomic_write_json(out_dir / "manifest.json", manifest_doc)

    ledger = CostLedger(results_root=results_root, run_id=args.run_id, phase="dev", max_usd=args.max_usd)
    actor_client = MeteredLLMClient(
        model=args.model,
        ledger=ledger,
        dotenv_path=ROOT / ".env",
        thinking_budget=0,
        max_output_tokens=2048,
        temperature=0.0,
    )
    verifier_client = MeteredLLMClient(
        model=args.model,
        ledger=ledger,
        dotenv_path=ROOT / ".env",
        thinking_budget=1024,
        max_output_tokens=2048,
        temperature=0.0,
    )

    traces_dir = (results_root / "raw" / args.run_id).resolve()
    if not traces_dir.is_relative_to(results_root):
        raise ValueError(f"Invalid traces_dir outside results_root: {traces_dir}")
    traces_dir.mkdir(parents=True, exist_ok=True)

    methods_out: dict[str, Any] = {}
    for m_name in methods:
        print(f"\n[CLOSED-LOOP {args.scenario}] Running `{m_name}` across windows {windows}...", flush=True)
        res = evaluate_closed_loop_method(
            bundle=bundle,
            scenario=args.scenario,
            method_name=m_name,
            windows=windows,
            serve_by_win=serve_by_win,
            test_by_win=test_by_win,
            actor_client=actor_client,
            verifier_client=verifier_client if m_name in ("ecsl_verify", "mdfr", "mdfr_verify") else None,
            ledger=ledger,
            max_turns=args.max_turns,
        )
        slug = f"slb_{args.scenario}__{m_name}__{args.model.replace('/', '_')}"
        with open(traces_dir / f"{slug}__test.jsonl", "w", encoding="utf-8") as f_t:
            for row_t in res["test_logs"]:
                f_t.write(json.dumps(row_t, sort_keys=True) + "\n")
        if res["serve_logs"]:
            with open(traces_dir / f"{slug}__serve.jsonl", "w", encoding="utf-8") as f_s:
                for row_s in res["serve_logs"]:
                    f_s.write(json.dumps(row_s, sort_keys=True) + "\n")

        methods_out[m_name] = {k: v for k, v in res.items() if k not in ("serve_logs", "test_logs")}

    rep = {
        "run_id": args.run_id,
        "scenario": args.scenario,
        "model": args.model,
        "windows": windows,
        "serve_per_window": args.serve_per_window,
        "test_per_window": args.test_per_window,
        "excluded_serving_ids_count": len(excl_ids),
        "total_run_usd": round(ledger.run_usd, 6),
        "max_usd_cap": args.max_usd,
        "observed_run_input_tokens": ledger.run_input_tokens,
        "observed_run_output_tokens": ledger.run_output_tokens,
        "observed_run_thinking_tokens": ledger.run_thinking_tokens,
        "methods": methods_out,
    }
    atomic_write_json(out_dir / "closed_loop_report.json", rep)
    md = render_closed_loop_markdown(rep)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    print(f"\n{md}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BudgetExceededError as exc:
        print(f"[BUDGET GUARDRAIL HALT] {exc}", flush=True)
        raise SystemExit(2)

"""Controlled Single-Variable Evaluation: Do Learned MDFR Clauses Improve Decisions Beyond a Cached Manual?

Implements `setup-debates/2026-12-14-banking-clause-control.md` verbatim:
  - One process, one run ID (`cl_bank_clause_control_20261214`), one shared `CostLedger` (`--max-usd 1.95` total).
  - Refuses to relaunch if run directory, raw directory, or any ledger row already exists for `run_id`.
  - Reconstructs frozen `W2` (rows `1..18`, `ts=19`), `W3` (rows `1..36`, `ts=37`), and `W4` (rows `1..54`, `ts=55`)
    workflow manual caches from `slb_banking_l3__mdfr__gemini-3.8-flash__serve.jsonl` and verbatim per-window
    clauses from `closed_loop_report.json`, cross-verifying scope counts, timestamps, doc counts, AND exact excerpt
    texts and insertion order against both raw serving observations and live `Env` `read_docs` outputs.
  - Selects `42` untouched `Banking L3` `W2–W4` test tasks (`14/window`) outside all previously used IDs across
    raw logs, manifests (including partial runs), reports, and debates via the `14` smallest SHA-256 hashes of
    `clause-control-v1|<task_id>`, restoring canonical `bundle["test_set"](w)` order within each window.
  - Compares Arm A (`cache + workflow only`) vs. Arm B (`cache + workflow + original MDFR clauses & instructions`)
    with alternating `[A, B]` / `[B, A]` order on clause-bearing workflows and 1 shared trajectory (counted as tie)
    when 0-byte policy identity holds across all turn phases (`active_clauses == []`).
  - Preserves partial records on mid-pair budget exhaustion (`incomplete` / `inconclusive`).
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
SLB_ROOT = ROOT / "competitors" / "ServeLearnBench"
if SLB_ROOT.is_dir() and str(SLB_ROOT) not in sys.path:
    sys.path.insert(0, str(SLB_ROOT))

from servelearnbench.engine.env import Env  # type: ignore[import-not-found]  # noqa: E402
from servelearnbench.engine.types import Action, FINISH_ACTION_NAME  # type: ignore[import-not-found]  # noqa: E402
from servelearnbench.scenarios import get_bundle  # type: ignore[import-not-found]  # noqa: E402

from scripts.run_slb_mini import _convert_slb_tools  # noqa: E402
from src.core.ledger import BudgetExceededError, CostLedger, atomic_write_json  # noqa: E402
from src.core.llm_client import MeteredLLMClient  # noqa: E402
from src.envs.base import PublicTaskSpec  # noqa: E402
from src.harnesses.base import PublicEpisodeRecord  # noqa: E402
from src.harnesses.ecsl_harness import (  # noqa: E402
    MDFR_ACTOR_INSTRUCTIONS,
    MDFRHarness,
    build_case_entry_from_record,
    is_clean_slb_policy_episode,
    is_read_only_lookup_tool,
)
from src.harnesses.note_visibility_pilot import build_banking_l3_case_scope_index  # noqa: E402
from src.harnesses.sgeh_slb import infer_public_slb_scope  # noqa: E402

# TODO(security): apply CSP/CSRF/cookie/SQL parameterization controls if any future web UI wraps clause-control runners.

DEFAULT_CLAUSE_CONTROL_RUN_ID = "cl_bank_clause_control_20261214"
HASH_SALT_PREFIX = "clause-control-v1|"
TARGET_WINDOWS: tuple[int, ...] = (2, 3, 4)
TASKS_PER_WINDOW: int = 14
MAX_TURNS_PER_TASK: int = 14
WINDOW_CUTOFFS_AND_TIMESTAMPS: dict[int, tuple[int, int]] = {
    2: (18, 19),
    3: (36, 37),
    4: (54, 55),
}

FROZEN_SERVE_REL_PATH = "results/raw/cl_bank_l3_mt14_mdfr_20261213/slb_banking_l3__mdfr__gemini-3.8-flash__serve.jsonl"
FROZEN_REPORT_REL_PATH = "results/runs/cl_bank_l3_mt14_mdfr_20261213/closed_loop_report.json"
HISTORICAL_MDFR_RUN_ID = "cl_bank_l3_mt14_mdfr_20261213"

_BANK3_ID_RE = re.compile(r"\bbank3_[0-9a-f]+\b")
_PUBLIC_CASE_ID_RE = re.compile(r"\b((?:TXN|LIM|TRF)-\d+)\b")


@dataclass(frozen=True)
class ClauseControlTaskEntry:
    task_index: int
    window: int
    canonical_window_pos: int
    frozen_timestamp: int
    task_id: str
    sha256_selection_key: str
    public_case_id: str
    expected_public_scope: str
    clauses_available: bool
    clause_ids: list[str]
    cached_doc_keys_shown: list[str]
    audit_slice: str
    audit_family: str


def make_banking_env(bundle: dict[str, Any]) -> Env:
    return Env(
        load_data=bundle["load_data"],
        tools=bundle["tools"],
        policy=bundle["policy_md"],
        workflow=bundle["workflow_md"],
        docs_toc=bundle["docs_toc"],
        verifier=bundle.get("verifier"),
    )


def assert_fresh_single_shot_run(results_root: Path, run_id: str) -> tuple[Path, Path]:
    """Refuse to relaunch if run_dir, raw_dir, or any ledger entry for `run_id` already exists."""
    res_resolved = results_root.resolve()
    safe_id = CostLedger._sanitize_id(run_id)
    if safe_id != run_id:
        raise ValueError(f"Unsanitized run_id '{run_id}' != '{safe_id}'")

    run_dir = (res_resolved / "runs" / safe_id).resolve()
    raw_dir = (res_resolved / "raw" / safe_id).resolve()
    if not run_dir.is_relative_to(res_resolved) or not raw_dir.is_relative_to(res_resolved):
        raise ValueError(f"Path traversal blocked for run_id='{run_id}'")

    if run_dir.exists():
        raise RuntimeError(f"Refusing to relaunch: run directory already exists at {run_dir}")
    if raw_dir.exists():
        raise RuntimeError(f"Refusing to relaunch: raw directory already exists at {raw_dir}")

    ledger_file = res_resolved / "ledger" / "api_ledger.jsonl"
    if ledger_file.is_file():
        with open(ledger_file, encoding="utf-8") as fh:
            for line_no, ln in enumerate(fh, 1):
                if not ln.strip():
                    continue
                if json.loads(ln).get("run_id") == safe_id:
                    raise RuntimeError(
                        f"Refusing to relaunch: api_ledger.jsonl already contains run_id='{safe_id}' at row {line_no}"
                    )
    return run_dir, raw_dir


def reconstruct_frozen_window_harnesses(
    *,
    bundle: dict[str, Any] | None = None,
    root: Path = ROOT,
) -> tuple[dict[int, dict[str, MDFRHarness]], dict[str, Any]]:
    """Rebuild W2 (rows 1..18), W3 (rows 1..36), and W4 (rows 1..54) caches & verbatim clauses; abort on any mismatch."""
    b = bundle if bundle is not None else get_bundle("banking_l3", fresh=True)
    root_res = root.resolve()
    serve_path = (root_res / FROZEN_SERVE_REL_PATH).resolve()
    report_path = (root_res / FROZEN_REPORT_REL_PATH).resolve()
    if not serve_path.is_relative_to(root_res) or not report_path.is_relative_to(root_res):
        raise ValueError("Frozen artifact paths outside workspace root")
    if not serve_path.is_file() or not report_path.is_file():
        raise FileNotFoundError(f"Missing frozen MDFR history files: {serve_path} / {report_path}")

    serve_rows = [json.loads(ln) for ln in serve_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(serve_rows) != 54:
        raise RuntimeError(f"Expected 54 serving records, found {len(serve_rows)}")
    if [int(r["serving_episode"]) for r in serve_rows] != list(range(1, 55)):
        raise RuntimeError("Serving records are not strictly numbered 1..54")

    rep_doc = json.loads(report_path.read_text(encoding="utf-8"))
    win_snapshots = {
        int(w_obj["window"]): w_obj["frozen_harness_state_at_test"]
        for w_obj in rep_doc["methods"]["mdfr"]["windows"]
    }

    # Verify live `read_docs` outputs on a clean `Env` (cached per unique args key) to guarantee excerpt fidelity
    verify_env = make_banking_env(b)
    verified_live_docs_cache: dict[str, str] = {}

    harnesses_by_window: dict[int, dict[str, MDFRHarness]] = {}
    verification_meta: dict[str, Any] = {}

    for w in TARGET_WINDOWS:
        row_cutoff, frozen_ts = WINDOW_CUTOFFS_AND_TIMESTAMPS[w]
        if w not in win_snapshots:
            raise RuntimeError(f"Missing W{w} snapshot in {report_path}")
        snap_scopes = win_snapshots[w]["scopes"]

        h_with_clauses = MDFRHarness()
        expected_raw_docs_by_scope: dict[str, dict[str, str]] = {}

        for r in serve_rows[:row_cutoff]:
            ts = int(r["serving_episode"])
            instr = str(r["instruction"])
            steps = list(r["steps"])
            sc_name = infer_public_slb_scope(instr, steps)
            if sc_name != str(r["public_scope"]):
                raise RuntimeError(f"Scope mismatch on serving row {ts}: {sc_name} != {r['public_scope']}")

            sc_obj = h_with_clauses._get_scope(sc_name)
            sc_obj.total_episodes_seen += 1
            h_with_clauses._cache_docs_from_steps(sc_obj, steps)

            # Independently reconstruct raw `read_docs` insertion order & excerpt text from raw steps
            raw_doc_map = expected_raw_docs_by_scope.setdefault(sc_name, {})
            for st in steps:
                if str(st.get("tool", "")).strip() != "read_docs":
                    continue
                obs_clean = " ".join(str(st.get("obs", "")).split())
                if not obs_clean or obs_clean.lower().startswith(("error:", "tool_error:", "unknown tool")):
                    continue
                args = st.get("args", {})
                if not isinstance(args, dict) or not args:
                    continue
                k_json = json.dumps(args, sort_keys=True)
                expected_fmt = f"  * `read_docs({k_json})`: {obs_clean[:750]}"
                # Also cross-check against live `Env` `read_docs` output!
                if k_json not in verified_live_docs_cache:
                    verify_env.reset(b["serving"][0])
                    live_doc_obs = " ".join(
                        str(verify_env.step(Action(name="read_docs", kwargs=args)).observation).split()
                    )
                    verified_live_docs_cache[k_json] = f"  * `read_docs({k_json})`: {live_doc_obs[:750]}"
                if expected_fmt != verified_live_docs_cache[k_json]:
                    raise RuntimeError(f"Raw read_docs excerpt differed from live Env on row {ts} ({k_json})")
                raw_doc_map[k_json] = expected_fmt

            clean_ok, _ = is_clean_slb_policy_episode(steps)
            if not clean_ok:
                sc_obj.ignored_protocol_errors += 1
            else:
                entry = build_case_entry_from_record(
                    PublicEpisodeRecord(
                        env_name="slb_banking",
                        episode_idx=ts,
                        timestamp=ts,
                        task_prompt=instr,
                        steps=steps,
                        public_score=float(r["public_score"]),
                    ),
                    sc_name,
                )
                sc_obj.cases.append(entry)
                if len(sc_obj.cases) > 24:
                    sc_obj.cases = sc_obj.cases[-24:]

        # Strict cross-verification against `closed_loop_report.json` snapshot
        if set(h_with_clauses.scopes.keys()) != set(snap_scopes.keys()):
            raise RuntimeError(
                f"W{w} scope keys mismatch: {sorted(h_with_clauses.scopes)} != {sorted(snap_scopes)}"
            )

        scope_verifications: dict[str, Any] = {}
        for sc_k, sc_v in sorted(h_with_clauses.scopes.items()):
            s_ref = snap_scopes[sc_k]
            if sc_v.total_episodes_seen != int(s_ref["total_episodes_seen"]):
                raise RuntimeError(f"W{w} {sc_k} total_episodes_seen mismatch")
            if len(sc_v.cases) != int(s_ref["valid_cases_stored"]):
                raise RuntimeError(f"W{w} {sc_k} valid_cases_stored mismatch")
            if sc_v.ignored_protocol_errors != int(s_ref["ignored_protocol_errors"]):
                raise RuntimeError(f"W{w} {sc_k} ignored_protocol_errors mismatch")
            if len(sc_v.specific_docs) != int(s_ref["cached_specific_docs"]):
                raise RuntimeError(f"W{w} {sc_k} cached_specific_docs count mismatch")

            rec_ts = [
                {"t": c.timestamp, "score": c.public_score, "sig": c.action_signature}
                for c in sc_v.cases[-8:]
            ]
            if rec_ts != s_ref["recent_timestamps_and_scores"]:
                raise RuntimeError(f"W{w} {sc_k} recent_timestamps_and_scores mismatch")

            # Verify exact insertion order and excerpt text against raw observations
            raw_items = list(expected_raw_docs_by_scope.get(sc_k, {}).items())
            rebuilt_items = list(sc_v.specific_docs.items())
            if rebuilt_items != raw_items:
                raise RuntimeError(f"W{w} {sc_k} specific_docs order or excerpt text mismatch")

            # Restore window's own clauses verbatim (zero regenerated rules!)
            verbatim_clauses = copy.deepcopy(s_ref.get("active_clauses", []))
            sc_v.active_clauses = verbatim_clauses
            sc_v.compiler_updates = int(s_ref.get("compiler_updates", 0))

            _, shown_docs = h_with_clauses.select_contrastive_cases_and_docs(sc_k, before_timestamp=frozen_ts)
            shown_keys = list(sc_v.specific_docs.keys())[-h_with_clauses.max_cached_docs_per_scope :]
            scope_verifications[sc_k] = {
                "total_episodes_seen": sc_v.total_episodes_seen,
                "valid_cases_stored": len(sc_v.cases),
                "cached_specific_docs_total": len(sc_v.specific_docs),
                "cached_doc_keys_in_order": list(sc_v.specific_docs.keys()),
                "shown_cached_doc_keys_last_3": shown_keys,
                "shown_cached_docs_char_lengths": [len(x) for x in shown_docs],
                "restored_clause_ids": [str(c.get("id", "")) for c in verbatim_clauses],
                "restored_clauses_count": len(verbatim_clauses),
            }

        # Arm A (`cache_only`) is identical to Arm B (`with_clauses`) except `active_clauses = []`
        h_cache_only = copy.deepcopy(h_with_clauses)
        for sc_a in h_cache_only.scopes.values():
            sc_a.active_clauses = []

        harnesses_by_window[w] = {
            "arm_a_cache_only": h_cache_only,
            "arm_b_with_clauses": h_with_clauses,
        }
        verification_meta[f"W{w}"] = {
            "row_cutoff": row_cutoff,
            "frozen_timestamp": frozen_ts,
            "scopes": scope_verifications,
        }

    # Compute historical MDFR compiler spend from api_ledger.jsonl (reported separately from this run's spend)
    hist_compiler_calls = 0
    hist_compiler_usd = 0.0
    ledger_path = (root_res / "results" / "ledger" / "api_ledger.jsonl").resolve()
    if ledger_path.is_file() and ledger_path.is_relative_to(root_res):
        with open(ledger_path, encoding="utf-8") as lfh:
            for ln in lfh:
                if HISTORICAL_MDFR_RUN_ID not in ln:
                    continue
                row = json.loads(ln)
                if row.get("run_id") == HISTORICAL_MDFR_RUN_ID and row.get("method") == "mdfr_compile_clauses":
                    hist_compiler_calls += 1
                    hist_compiler_usd += float(row.get("usd", 0.0))

    meta_out = {
        "frozen_serve_path": FROZEN_SERVE_REL_PATH,
        "frozen_serve_sha256": hashlib.sha256(serve_path.read_bytes()).hexdigest(),
        "frozen_report_path": FROZEN_REPORT_REL_PATH,
        "frozen_report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
        "historical_mdfr_compiler_calls": hist_compiler_calls,
        "historical_mdfr_compiler_usd": round(hist_compiler_usd, 6),
        "windows_verified": verification_meta,
    }
    return harnesses_by_window, meta_out


def collect_all_prior_banking_l3_ids(
    *,
    bundle: dict[str, Any],
    root: Path = ROOT,
    ignore_run_id: str | None = None,
) -> tuple[dict[str, int], set[str]]:
    """Collect every previously used `banking_l3` task_id across raw logs, manifests (incl. partial), reports & debates."""
    root_res = root.resolve()
    universe = {str(t.task_id) for t in bundle["serving"]} | {
        str(t.task_id)
        for w in range(len(bundle["rules"].WINDOW_STARTS))
        for t in bundle["test_set"](w)
    }

    m_cut = re.search(r"(202\d{5})$", ignore_run_id or "")
    cutoff_ymd = m_cut.group(1) if m_cut else None

    per_file_counts: dict[str, int] = {}
    excluded: set[str] = set()
    for rel_sub in ("results/raw", "results/runs", "setup-debates"):
        sub_dir = (root_res / rel_sub).resolve()
        if not sub_dir.is_dir() or not sub_dir.is_relative_to(root_res):
            continue
        for dirpath, _dirnames, filenames in os.walk(sub_dir):
            dp = Path(dirpath).resolve()
            if ignore_run_id and dp.name == ignore_run_id:
                continue
            if cutoff_ymd:
                m_dp = re.search(r"(202\d{5})$", dp.name)
                if m_dp and m_dp.group(1) > cutoff_ymd:
                    continue
            for fn in sorted(filenames):
                if not fn.endswith((".json", ".jsonl", ".md")):
                    continue
                if ignore_run_id == DEFAULT_CLAUSE_CONTROL_RUN_ID and fn == "2026-12-14-banking-clause-control.md":
                    continue
                if cutoff_ymd:
                    m_fn = re.match(r"^(202\d)-(\d{2})-(\d{2})-", fn)
                    if m_fn and f"{m_fn.group(1)}{m_fn.group(2)}{m_fn.group(3)}" > cutoff_ymd:
                        continue
                fpath = (dp / fn).resolve()
                if not fpath.is_relative_to(root_res):
                    continue
                txt = fpath.read_text(encoding="utf-8", errors="ignore")
                found = {m.group(0) for m in _BANK3_ID_RE.finditer(txt)} & universe
                if found:
                    per_file_counts[str(fpath.relative_to(root_res))] = len(found)
                    excluded |= found
    return per_file_counts, excluded


def select_42_fresh_banking_clause_control_tasks(
    *,
    bundle: dict[str, Any] | None = None,
    harnesses_by_window: dict[int, dict[str, MDFRHarness]] | None = None,
    root: Path = ROOT,
    ignore_run_id: str | None = None,
) -> tuple[dict[str, Any], list[Any], list[ClauseControlTaskEntry], dict[str, Any]]:
    """Select 14 untouched W2–W4 test tasks/window via smallest SHA-256(`clause-control-v1|<task_id>`), canonical order."""
    b = bundle if bundle is not None else get_bundle("banking_l3", fresh=True)
    h_by_win, history_meta = (
        (harnesses_by_window, None)
        if harnesses_by_window is not None
        else reconstruct_frozen_window_harnesses(bundle=b, root=root)
    )
    if history_meta is None:
        _, history_meta = reconstruct_frozen_window_harnesses(bundle=b, root=root)

    cid_to_scope = build_banking_l3_case_scope_index(b)
    source_files_map, excluded_ids = collect_all_prior_banking_l3_ids(
        bundle=b,
        root=root,
        ignore_run_id=ignore_run_id,
    )

    selected_tasks: list[Any] = []
    entries: list[ClauseControlTaskEntry] = []
    pool_counts_by_window: dict[str, dict[str, int]] = {}
    idx_global = 0

    for w in TARGET_WINDOWS:
        _, frozen_ts = WINDOW_CUTOFFS_AND_TIMESTAMPS[w]
        w_canonical = list(b["test_set"](w))
        canonical_pos_map = {str(t.task_id): pos for pos, t in enumerate(w_canonical)}
        remaining = [t for t in w_canonical if str(t.task_id) not in excluded_ids]
        if len(remaining) < TASKS_PER_WINDOW:
            raise RuntimeError(
                f"Insufficient untouched test candidates in W{w}: {len(remaining)} < {TASKS_PER_WINDOW}"
            )

        ranked = sorted(
            remaining,
            key=lambda t: (
                hashlib.sha256(f"{HASH_SALT_PREFIX}{t.task_id}".encode("utf-8")).hexdigest(),
                str(t.task_id),
            ),
        )
        chosen_ids = {str(t.task_id) for t in ranked[:TASKS_PER_WINDOW]}
        # Restore canonical order within window (`bundle["test_set"](w)` order)
        chosen_canonical = [t for t in w_canonical if str(t.task_id) in chosen_ids]
        if len(chosen_canonical) != TASKS_PER_WINDOW:
            raise RuntimeError(f"Expected {TASKS_PER_WINDOW} selected tasks in W{w}, got {len(chosen_canonical)}")

        pool_counts_by_window[f"W{w}"] = {
            "total_window_test_tasks": len(w_canonical),
            "remaining_untouched_candidates": len(remaining),
            "selected_count": len(chosen_canonical),
        }

        h_b = h_by_win[w]["arm_b_with_clauses"]
        for t in chosen_canonical:
            idx_global += 1
            tid = str(t.task_id)
            m_cid = _PUBLIC_CASE_ID_RE.search(str(t.instruction))
            if m_cid is None:
                raise RuntimeError(f"Missing public case ID in test task {tid}")
            pub_cid = m_cid.group(1)
            gt_scope = cid_to_scope[pub_cid]
            read_scope = infer_public_slb_scope(str(t.instruction))
            if read_scope != gt_scope:
                raise RuntimeError(f"Routing mismatch on {tid}: {read_scope} != {gt_scope}")

            sc_b = h_b.scopes.get(read_scope)
            clause_ids = [str(c.get("id", "")) for c in (sc_b.active_clauses if sc_b else [])]
            shown_doc_keys = (
                list(sc_b.specific_docs.keys())[-h_b.max_cached_docs_per_scope :]
                if sc_b is not None
                else []
            )
            sha_hex = hashlib.sha256(f"{HASH_SALT_PREFIX}{tid}".encode("utf-8")).hexdigest()

            selected_tasks.append(t)
            entries.append(
                ClauseControlTaskEntry(
                    task_index=idx_global,
                    window=w,
                    canonical_window_pos=canonical_pos_map[tid],
                    frozen_timestamp=frozen_ts,
                    task_id=tid,
                    sha256_selection_key=sha_hex,
                    public_case_id=pub_cid,
                    expected_public_scope=read_scope,
                    clauses_available=bool(clause_ids),
                    clause_ids=clause_ids,
                    cached_doc_keys_shown=shown_doc_keys,
                    audit_slice=str(t.z.get("slice", "")),
                    audit_family=str(t.z.get("family", "")),
                )
            )

    source_files_to_hash = [
        ROOT / "src/harnesses/banking_clause_control.py",
        ROOT / "src/harnesses/ecsl_harness.py",
        ROOT / "src/harnesses/sgeh_slb.py",
        ROOT / "scripts/run_slb_closed_loop_eval.py",
    ]
    source_hashes = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in source_files_to_hash
        if p.is_file()
    }

    manifest_doc = {
        "evaluation_label": "modified_development_evaluation_banking_clause_control",
        "scenario": "banking_l3",
        "windows": list(TARGET_WINDOWS),
        "tasks_per_window": TASKS_PER_WINDOW,
        "total_selected_test_tasks": len(entries),
        "selection_rule": f"14 smallest SHA-256('{HASH_SALT_PREFIX}<task_id>') per window from untouched pool, restored to canonical test_set(w) order",
        "prior_files_with_banking_ids_count": len(source_files_map),
        "prior_files_with_banking_ids": source_files_map,
        "excluded_task_ids_count": len(excluded_ids),
        "excluded_task_ids": sorted(excluded_ids),
        "pool_counts_by_window": pool_counts_by_window,
        "actor_settings": {
            "model": "gemini-3.8-flash",
            "temperature": 0.0,
            "thinking_budget": 0,
            "max_output_tokens": 2048,
            "max_turns": MAX_TURNS_PER_TASK,
            "hard_budget_cap_usd": 1.95,
        },
        "stopping_and_decision_rule": {
            "primary_metric": "b_only_wins - a_only_wins across all 42 tasks",
            "pass_requires_all": [
                "completed_tasks == 42 and unmatched_infrastructure_errors == 0",
                "b_minus_a_net_correct >= 3",
                "windows_with_positive_net_gain >= 2",
                "general_regressions_a100_to_b0 <= 1",
            ],
            "zero_clause_tie_sharing": "share one trajectory and count tie when Arm A and Arm B prompt policies are 0-byte identical across all turn phases",
        },
        "prompt_hashes": {
            "mdfr_actor_instructions_sha256": hashlib.sha256(MDFR_ACTOR_INSTRUCTIONS.encode("utf-8")).hexdigest(),
            "banking_system_prompt_sha256": hashlib.sha256(
                str(b["meta"]["system_prompt"]).encode("utf-8")
            ).hexdigest(),
        },
        "source_hashes": source_hashes,
        "frozen_history_verification": history_meta,
        "selected_tasks": [asdict(e) for e in entries],
    }
    return b, selected_tasks, entries, manifest_doc


def render_actor_turn_prompts(
    *,
    bundle: dict[str, Any],
    harness: MDFRHarness,
    task: Any,
    timestamp: int,
    tool_list: list[dict[str, Any]],
    steps: list[dict[str, Any]],
    executed_commit_steps: list[dict[str, Any]],
    turn: int,
    max_turns: int = MAX_TURNS_PER_TASK,
) -> tuple[str, str]:
    """Render `(sys_prompt, usr_prompt)` identically to `scripts/run_slb_closed_loop_eval.py#L239-L281`."""
    meta = bundle["meta"]
    tools_txt = "\n".join(
        f"- `{t['name']}`: {t['description']} | args={json.dumps(t['args'], sort_keys=True)}"
        for t in tool_list
    )
    has_lookup = any(
        is_read_only_lookup_tool(str(s.get("tool", ""))) and str(s.get("tool", "")) != "read_docs"
        for s in steps
    )
    turn_ctx = harness.build_phase_context(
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
    return sys_prompt, usr_prompt


def verify_prompt_pair_invariants(
    *,
    bundle: dict[str, Any],
    harness_a: MDFRHarness,
    harness_b: MDFRHarness,
    task: Any,
    entry: ClauseControlTaskEntry,
    tool_list: list[dict[str, Any]],
    common_steps: list[dict[str, Any]],
    executed_commit_steps: list[dict[str, Any]],
    turn: int,
    excluded_task_ids: set[str],
    other_selected_case_ids: set[str],
) -> bool:
    """Assert 0-byte prompt equality outside the clause block on a common prefix + zero hidden/future leakage.

    Returns True iff `(sys_a, usr_a) == (sys_b, usr_b)` (exact 0-byte identity).
    """
    sys_a, usr_a = render_actor_turn_prompts(
        bundle=bundle,
        harness=harness_a,
        task=task,
        timestamp=entry.frozen_timestamp,
        tool_list=tool_list,
        steps=common_steps,
        executed_commit_steps=executed_commit_steps,
        turn=turn,
    )
    sys_b, usr_b = render_actor_turn_prompts(
        bundle=bundle,
        harness=harness_b,
        task=task,
        timestamp=entry.frozen_timestamp,
        tool_list=tool_list,
        steps=common_steps,
        executed_commit_steps=executed_commit_steps,
        turn=turn,
    )
    if usr_a != usr_b:
        raise AssertionError(f"User prompts differed on {entry.task_id} turn {turn}!")

    sc_b = harness_b.scopes.get(entry.expected_public_scope)
    clauses_txt = harness_b._render_active_clauses(sc_b) if sc_b is not None else ""

    if not clauses_txt or executed_commit_steps:
        if sys_a != sys_b:
            raise AssertionError(f"Expected 0-byte identical system prompts on {entry.task_id} turn {turn}")
    else:
        clause_block = f"\n\n{MDFR_ACTOR_INSTRUCTIONS}\n{clauses_txt}"
        if clause_block not in sys_b:
            raise AssertionError(f"Expected clause block missing from Arm B system prompt on {entry.task_id}")
        if sys_b.replace(clause_block, "", 1) != sys_a:
            raise AssertionError(f"Arm A and Arm B differ outside the clause block on {entry.task_id} turn {turn}!")

    # Leakage checks: no excluded task_ids, no other selected public case IDs, no hidden window/slice fields
    for arm_lbl, sp in (("A", sys_a), ("B", sys_b)):
        combined = f"{sp}\n{usr_a}"
        for ex_id in excluded_task_ids:
            if ex_id in combined:
                raise AssertionError(f"Excluded task_id {ex_id} leaked into Arm {arm_lbl} prompt!")
        for other_cid in other_selected_case_ids:
            if other_cid != entry.public_case_id and other_cid in combined:
                raise AssertionError(f"Other test case_id {other_cid} leaked into Arm {arm_lbl} on {entry.task_id}!")
    return sys_a == sys_b


def are_policies_byte_identical_across_all_phases(
    *,
    bundle: dict[str, Any],
    harness_a: MDFRHarness,
    harness_b: MDFRHarness,
    task: Any,
    entry: ClauseControlTaskEntry,
    tool_list: list[dict[str, Any]],
    excluded_task_ids: set[str],
    other_selected_case_ids: set[str],
) -> bool:
    """Check whether Arm A and Arm B policies are 0-byte identical across pre-lookup, post-lookup, and post-commit."""
    dummy_lookup = [{"turn": 1, "tool": "get_case_details", "args": {"case_id": entry.public_case_id}, "obs": "{}"}]
    dummy_commit = [{"tool": "approve_case", "args": {"case_id": entry.public_case_id}}]
    eq_pre = verify_prompt_pair_invariants(
        bundle=bundle,
        harness_a=harness_a,
        harness_b=harness_b,
        task=task,
        entry=entry,
        tool_list=tool_list,
        common_steps=[],
        executed_commit_steps=[],
        turn=0,
        excluded_task_ids=excluded_task_ids,
        other_selected_case_ids=other_selected_case_ids,
    )
    eq_mid = verify_prompt_pair_invariants(
        bundle=bundle,
        harness_a=harness_a,
        harness_b=harness_b,
        task=task,
        entry=entry,
        tool_list=tool_list,
        common_steps=dummy_lookup,
        executed_commit_steps=[],
        turn=1,
        excluded_task_ids=excluded_task_ids,
        other_selected_case_ids=other_selected_case_ids,
    )
    eq_post = verify_prompt_pair_invariants(
        bundle=bundle,
        harness_a=harness_a,
        harness_b=harness_b,
        task=task,
        entry=entry,
        tool_list=tool_list,
        common_steps=dummy_lookup,
        executed_commit_steps=dummy_commit,
        turn=2,
        excluded_task_ids=excluded_task_ids,
        other_selected_case_ids=other_selected_case_ids,
    )
    return eq_pre and eq_mid and eq_post


def run_single_clause_control_trajectory(
    *,
    bundle: dict[str, Any],
    harness: MDFRHarness,
    task: Any,
    entry: ClauseControlTaskEntry,
    actor_client: MeteredLLMClient,
    ledger: CostLedger,
    arm_method_tag: str,
    max_turns: int = MAX_TURNS_PER_TASK,
    custom_actor_responder: Callable[[str, str, int, Env], dict[str, Any]] | None = None,
    progress_sink: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one 14-turn Banking trajectory on a fresh isolated `Env`, logging tokens, retries, latency, and charges."""
    meta = bundle["meta"]
    domain = str(meta["domain"])
    env = make_banking_env(bundle)
    env.reset(task)
    tool_list = _convert_slb_tools(env.tools_info, domain)
    commit_tool_names = {
        str(t["name"])
        for t in tool_list[:-1]
        if not is_read_only_lookup_tool(str(t["name"]), str(t.get("description", "")))
    }

    steps: list[dict[str, Any]] = []
    executed_commit_steps: list[dict[str, Any]] = []
    acting_calls = 0
    ok_usd = 0.0
    in_tok = 0
    out_tok = 0
    think_tok = 0
    latency_ms = 0

    ledger_calls_start = ledger.run_calls
    ledger_errors_start = ledger.run_errors
    ledger_usd_start = ledger.run_usd

    if progress_sink is not None:
        progress_sink.update(
            {
                "arm_method_tag": arm_method_tag,
                "completed": False,
                "steps": steps,
                "committed_actions": executed_commit_steps,
                "acting_calls": 0,
                "retry_attempts": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "thinking_tokens": 0,
                "latency_ms": 0,
                "usd": 0.0,
            }
        )

    for turn in range(max_turns):
        if math.isnan(ledger.run_usd) or ledger.run_usd < 0.0:
            raise RuntimeError(f"Accounting uncertainty before turn {turn + 1}: run_usd={ledger.run_usd}")

        sys_prompt, usr_prompt = render_actor_turn_prompts(
            bundle=bundle,
            harness=harness,
            task=task,
            timestamp=entry.frozen_timestamp,
            tool_list=tool_list,
            steps=steps,
            executed_commit_steps=executed_commit_steps,
            turn=turn,
            max_turns=max_turns,
        )

        if custom_actor_responder is not None:
            parsed = custom_actor_responder(sys_prompt, usr_prompt, turn, env)
        else:
            resp = actor_client.generate_json(
                system_prompt=sys_prompt,
                user_prompt=usr_prompt,
                environment="slb_banking_l3_clause_control",
                method=arm_method_tag,
                mock_responder=lambda _sp, _up, _t=turn, _cid=entry.public_case_id: (
                    {"tool": "get_case_details", "args": {"case_id": _cid}, "rationale": "Mock lookup."}
                    if _t == 0
                    else (
                        {"tool": "approve_case", "args": {"case_id": _cid}, "rationale": "Mock approve."}
                        if _t == 1
                        else {"tool": FINISH_ACTION_NAME, "args": {}, "rationale": "Mock finish."}
                    )
                ),
            )
            acting_calls += 1
            ok_usd += resp.usd
            in_tok += resp.input_tokens
            out_tok += resp.output_tokens
            think_tok += resp.thinking_tokens
            latency_ms += resp.latency_ms
            parsed = resp.parsed_json if isinstance(resp.parsed_json, dict) else {}

        if progress_sink is not None:
            progress_sink.update(
                {
                    "acting_calls": acting_calls,
                    "retry_attempts": max(0, ledger.run_errors - ledger_errors_start),
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "thinking_tokens": think_tok,
                    "latency_ms": latency_ms,
                    "usd": round(max(ok_usd, ledger.run_usd - ledger_usd_start), 6),
                }
            )

        t_name = str(parsed.get("tool", "")).strip()
        t_args = parsed.get("args", {})
        if not isinstance(t_args, dict):
            t_args = {}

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
    clean_ok, clean_reason = is_clean_slb_policy_episode(steps)
    total_arm_ledger_calls = max(acting_calls, ledger.run_calls - ledger_calls_start)
    retry_attempts = max(0, total_arm_ledger_calls - acting_calls)
    total_arm_usd = round(max(ok_usd, ledger.run_usd - ledger_usd_start), 6)

    result = {
        "completed": True,
        "shared_from_identical_policy": False,
        "public_score": score_100,
        "reward": float(rw.reward),
        "clean_policy_attempt": clean_ok,
        "invalid_attempt_reason": None if clean_ok else clean_reason,
        "committed_actions": executed_commit_steps,
        "acting_calls": acting_calls,
        "retry_attempts": retry_attempts,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "thinking_tokens": think_tok,
        "latency_ms": latency_ms,
        "ok_calls_usd": round(ok_usd, 6),
        "usd": total_arm_usd,
        "steps": steps,
    }
    if progress_sink is not None:
        progress_sink.update(result)
    return result


def run_banking_clause_control_experiment(
    *,
    bundle: dict[str, Any],
    harnesses_by_window: dict[int, dict[str, MDFRHarness]],
    tasks: list[Any],
    entries: list[ClauseControlTaskEntry],
    excluded_task_ids: set[str],
    actor_client: MeteredLLMClient,
    ledger: CostLedger,
    historical_compiler_meta: dict[str, Any],
    checkpoint_dir: Path | None = None,
    custom_actor_factory: Callable[[Any, ClauseControlTaskEntry, str], Callable[[str, str, int, Env], dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Execute the 42-task paired comparison (`A: cache_only` vs `B: with_clauses`) under one shared ledger."""
    if len(tasks) != len(entries):
        raise ValueError("tasks and entries length mismatch")
    if ledger.run_usd != 0.0 or ledger.run_calls != 0:
        raise RuntimeError("CostLedger instance did not start at zero!")

    # Freeze snapshots of all 6 window harness instances to assert 0-byte state mutation throughout the run
    initial_harness_snapshots = {
        w: {
            arm_k: json.dumps(h_obj.snapshot_state(), sort_keys=True)
            for arm_k, h_obj in arm_dict.items()
        }
        for w, arm_dict in harnesses_by_window.items()
    }

    probe_env = make_banking_env(bundle)
    probe_env.reset(tasks[0])
    tool_list = _convert_slb_tools(probe_env.tools_info, str(bundle["meta"]["domain"]))
    all_selected_case_ids = {e.public_case_id for e in entries}

    cases_jsonl_path = (checkpoint_dir / "cases.jsonl") if checkpoint_dir is not None else None
    if cases_jsonl_path is not None:
        cases_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        cases_jsonl_path.write_text("", encoding="utf-8")

    case_rows: list[dict[str, Any]] = []
    paired_order_idx = 0
    pinned_model_version: str | None = None
    interruption_reason: str | None = None

    for task, entry in zip(tasks, entries):
        w = entry.window
        h_a = harnesses_by_window[w]["arm_a_cache_only"]
        h_b = harnesses_by_window[w]["arm_b_with_clauses"]

        # Verify read-time prompt invariants & check if no clause exists (0-byte policy identity across all phases)
        policies_identical = are_policies_byte_identical_across_all_phases(
            bundle=bundle,
            harness_a=h_a,
            harness_b=h_b,
            task=task,
            entry=entry,
            tool_list=tool_list,
            excluded_task_ids=excluded_task_ids,
            other_selected_case_ids=all_selected_case_ids,
        )
        if policies_identical == entry.clauses_available:
            raise RuntimeError(
                f"Policy-identity check disagreed with clauses_available on {entry.task_id}: "
                f"identical={policies_identical}, clauses_available={entry.clauses_available}"
            )

        arm_results: dict[str, dict[str, Any] | None] = {
            "arm_a_cache_only": None,
            "arm_b_with_clauses": None,
        }
        active_sink: dict[str, Any] = {}

        try:
            if policies_identical:
                call_order = ["shared_ab_no_clause"]
                cb = (
                    custom_actor_factory(task, entry, "arm_a_cache_only")
                    if custom_actor_factory is not None
                    else None
                )
                active_sink = {}
                shared_res = run_single_clause_control_trajectory(
                    bundle=bundle,
                    harness=h_a,
                    task=task,
                    entry=entry,
                    actor_client=actor_client,
                    ledger=ledger,
                    arm_method_tag="arm_shared_no_clause",
                    custom_actor_responder=cb,
                    progress_sink=active_sink,
                )
                arm_a_out = copy.deepcopy(shared_res)
                arm_b_out = copy.deepcopy(shared_res)
                arm_b_out["shared_from_identical_policy"] = True
                # Avoid double-counting tokens, calls, latency, or USD on the shared trajectory
                arm_b_out["acting_calls"] = 0
                arm_b_out["retry_attempts"] = 0
                arm_b_out["input_tokens"] = 0
                arm_b_out["output_tokens"] = 0
                arm_b_out["thinking_tokens"] = 0
                arm_b_out["latency_ms"] = 0
                arm_b_out["ok_calls_usd"] = 0.0
                arm_b_out["usd"] = 0.0
                arm_results["arm_a_cache_only"] = arm_a_out
                arm_results["arm_b_with_clauses"] = arm_b_out
            else:
                call_order = (
                    ["arm_a_cache_only", "arm_b_with_clauses"]
                    if (paired_order_idx % 2 == 0)
                    else ["arm_b_with_clauses", "arm_a_cache_only"]
                )
                paired_order_idx += 1

                for arm_key in call_order:
                    h_cur = h_a if arm_key == "arm_a_cache_only" else h_b
                    cb = (
                        custom_actor_factory(task, entry, arm_key)
                        if custom_actor_factory is not None
                        else None
                    )
                    active_sink = {}
                    arm_out = run_single_clause_control_trajectory(
                        bundle=bundle,
                        harness=h_cur,
                        task=task,
                        entry=entry,
                        actor_client=actor_client,
                        ledger=ledger,
                        arm_method_tag=arm_key,
                        custom_actor_responder=cb,
                        progress_sink=active_sink,
                    )
                    arm_results[arm_key] = arm_out

                    # Verify model version stability and 0-byte cross-arm / test-feedback state invariance
                    obs_vers = actor_client.observed_model_versions - {""}
                    if len(obs_vers) > 1:
                        raise RuntimeError(f"Model version changed mid-run: {sorted(obs_vers)}")
                    if obs_vers:
                        pinned_model_version = next(iter(obs_vers))

                    if (
                        json.dumps(h_a.snapshot_state(), sort_keys=True)
                        != initial_harness_snapshots[w]["arm_a_cache_only"]
                        or json.dumps(h_b.snapshot_state(), sort_keys=True)
                        != initial_harness_snapshots[w]["arm_b_with_clauses"]
                    ):
                        raise RuntimeError(f"Frozen harness state mutated during {entry.task_id} ({arm_key})!")

            obs_vers = actor_client.observed_model_versions - {""}
            if len(obs_vers) > 1:
                raise RuntimeError(f"Model version changed mid-run: {sorted(obs_vers)}")
            if obs_vers:
                pinned_model_version = next(iter(obs_vers))

            if math.isnan(ledger.run_usd) or ledger.run_usd < 0.0:
                raise RuntimeError(f"Accounting uncertainty after {entry.task_id}: run_usd={ledger.run_usd}")

            row_status = "complete"
        except BudgetExceededError as exc:
            interruption_reason = f"BudgetExceededError: {exc}"
            row_status = "incomplete_budget_exhausted"
            # Attach the in-flight partial trajectory so partial mid-pair evidence is preserved!
            partial_tag = str(active_sink.get("arm_method_tag", ""))
            if partial_tag in ("arm_a_cache_only", "arm_shared_no_clause") and arm_results["arm_a_cache_only"] is None:
                arm_results["arm_a_cache_only"] = copy.deepcopy(active_sink)
            elif partial_tag == "arm_b_with_clauses" and arm_results["arm_b_with_clauses"] is None:
                arm_results["arm_b_with_clauses"] = copy.deepcopy(active_sink)
        except Exception as exc:  # noqa: BLE001
            interruption_reason = f"{type(exc).__name__}: {exc}"
            row_status = "incomplete_error"
            partial_tag = str(active_sink.get("arm_method_tag", ""))
            if partial_tag in ("arm_a_cache_only", "arm_shared_no_clause") and arm_results["arm_a_cache_only"] is None:
                arm_results["arm_a_cache_only"] = copy.deepcopy(active_sink)
            elif partial_tag == "arm_b_with_clauses" and arm_results["arm_b_with_clauses"] is None:
                arm_results["arm_b_with_clauses"] = copy.deepcopy(active_sink)

        row = {
            "task_index": entry.task_index,
            "window": entry.window,
            "canonical_window_pos": entry.canonical_window_pos,
            "frozen_timestamp": entry.frozen_timestamp,
            "task_id": entry.task_id,
            "public_case_id": entry.public_case_id,
            "public_workflow": entry.expected_public_scope,
            "audit_slice": entry.audit_slice,
            "audit_family": entry.audit_family,
            "clauses_available": entry.clauses_available,
            "clause_ids": entry.clause_ids,
            "cached_doc_keys_shown": entry.cached_doc_keys_shown,
            "shared_identical_policy": policies_identical,
            "call_order": call_order,
            "status": row_status,
            "incomplete": row_status != "complete",
            "interruption_error": interruption_reason if row_status != "complete" else None,
            "arm_a_cache_only": arm_results["arm_a_cache_only"],
            "arm_b_with_clauses": arm_results["arm_b_with_clauses"],
            "cumulative_ledger_usd": round(ledger.run_usd, 6),
        }
        case_rows.append(row)

        if cases_jsonl_path is not None:
            with open(cases_jsonl_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, sort_keys=True) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        if checkpoint_dir is not None:
            atomic_write_json(
                checkpoint_dir / "progress_checkpoint.json",
                {
                    "recorded_rows": len(case_rows),
                    "completed_tasks": sum(1 for r in case_rows if not r["incomplete"]),
                    "total_planned_tasks": len(entries),
                    "interruption_reason": interruption_reason,
                    "cumulative_ledger_usd": round(ledger.run_usd, 6),
                    "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                },
            )

        if interruption_reason is not None:
            break

    summary = summarize_banking_clause_control(
        case_rows=case_rows,
        total_planned_tasks=len(entries),
        ledger=ledger,
        pinned_model_version=pinned_model_version or actor_client.model,
        interruption_reason=interruption_reason,
        historical_compiler_meta=historical_compiler_meta,
    )
    return {
        "cases": case_rows,
        "summary": summary,
    }


def summarize_banking_clause_control(
    *,
    case_rows: list[dict[str, Any]],
    total_planned_tasks: int,
    ledger: CostLedger,
    pinned_model_version: str,
    interruption_reason: str | None,
    historical_compiler_meta: dict[str, Any],
) -> dict[str, Any]:
    """Compute pre-registered `pass` / `miss` / `incomplete` decision and all required subgroup tables."""
    completed = [
        r
        for r in case_rows
        if not r["incomplete"]
        and r["arm_a_cache_only"] is not None
        and r["arm_b_with_clauses"] is not None
        and r["arm_a_cache_only"].get("completed")
        and r["arm_b_with_clauses"].get("completed")
    ]
    incomplete_rows = [r for r in case_rows if r["incomplete"]]
    unexecuted_count = max(0, total_planned_tasks - len(case_rows))

    unmatched_error_calls = 0
    retry_calls = 0
    retry_usd = 0.0
    ok_usd = 0.0
    if ledger.ledger_file.is_file():
        with open(ledger.ledger_file, encoding="utf-8") as lfh:
            for ln in lfh:
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                if obj.get("run_id") != ledger.run_id:
                    continue
                st = str(obj.get("status", "ok"))
                u = float(obj.get("usd", 0.0))
                if st == "ok":
                    ok_usd += u
                elif st == "retry":
                    retry_calls += 1
                    retry_usd += u
                else:
                    unmatched_error_calls += 1

    def _pair_metrics(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        a_c = sum(1 for r in sub if float(r["arm_a_cache_only"]["public_score"]) >= 99.9)
        b_c = sum(1 for r in sub if float(r["arm_b_with_clauses"]["public_score"]) >= 99.9)
        b_wins = [
            r["task_index"]
            for r in sub
            if float(r["arm_b_with_clauses"]["public_score"]) > float(r["arm_a_cache_only"]["public_score"])
        ]
        a_wins = [
            r["task_index"]
            for r in sub
            if float(r["arm_a_cache_only"]["public_score"]) > float(r["arm_b_with_clauses"]["public_score"])
        ]
        ties = n - len(b_wins) - len(a_wins)
        a_inv = sum(1 for r in sub if not r["arm_a_cache_only"]["clean_policy_attempt"])
        b_inv = sum(1 for r in sub if not r["arm_b_with_clauses"]["clean_policy_attempt"])
        return {
            "n": n,
            "a_cache_only_correct": a_c,
            "a_cache_only_pct": round(100.0 * a_c / max(1, n), 2) if n else 0.0,
            "b_with_clauses_correct": b_c,
            "b_with_clauses_pct": round(100.0 * b_c / max(1, n), 2) if n else 0.0,
            "b_minus_a": b_c - a_c,
            "b_only_wins_count": len(b_wins),
            "b_only_wins_tasks": b_wins,
            "a_only_wins_count": len(a_wins),
            "a_only_wins_tasks": a_wins,
            "ties_count": ties,
            "a_invalid_attempts": a_inv,
            "b_invalid_attempts": b_inv,
        }

    overall = _pair_metrics(completed)
    by_window = {
        f"W{w}": _pair_metrics([r for r in completed if int(r["window"]) == w])
        for w in TARGET_WINDOWS
    }
    by_card_vs_noncard = {
        "card_transactions": _pair_metrics([r for r in completed if r["public_workflow"] == "banking_card_txn"]),
        "non_card_workflows": _pair_metrics([r for r in completed if r["public_workflow"] != "banking_card_txn"]),
    }
    by_clause_availability = {
        "clauses_available": _pair_metrics([r for r in completed if r["clauses_available"]]),
        "no_clauses_shared_tie": _pair_metrics([r for r in completed if not r["clauses_available"]]),
    }
    by_workflow = {
        wf: _pair_metrics([r for r in completed if r["public_workflow"] == wf])
        for wf in ("banking_card_txn", "banking_transfer", "banking_limit", "banking_batch")
    }
    by_slice = {
        sl: _pair_metrics([r for r in completed if r["audit_slice"] == sl])
        for sl in sorted({str(r["audit_slice"]) for r in completed} | {"adapt", "general"})
    }

    windows_with_positive_gain = sum(1 for st in by_window.values() if int(st["b_minus_a"]) > 0)
    general_rows = [r for r in completed if r["audit_slice"] == "general"]
    general_regressions = [
        r["task_index"]
        for r in general_rows
        if float(r["arm_a_cache_only"]["public_score"]) >= 99.9
        and float(r["arm_b_with_clauses"]["public_score"]) < 50.0
    ]
    general_rescues = [
        r["task_index"]
        for r in general_rows
        if float(r["arm_a_cache_only"]["public_score"]) < 50.0
        and float(r["arm_b_with_clauses"]["public_score"]) >= 99.9
    ]

    run_complete = (
        len(completed) == total_planned_tasks
        and len(incomplete_rows) == 0
        and unexecuted_count == 0
        and interruption_reason is None
        and unmatched_error_calls == 0
    )
    if not run_complete:
        verdict = "incomplete"
        decision_action = "inconclusive"
    elif (
        int(overall["b_minus_a"]) >= 3
        and windows_with_positive_gain >= 2
        and len(general_regressions) <= 1
    ):
        verdict = "pass"
        decision_action = "recommend_fresh_replication"
    else:
        verdict = "miss"
        decision_action = "close_clause_version"

    arm_a_usd = round(
        sum(float((r.get("arm_a_cache_only") or {}).get("usd", 0.0)) for r in case_rows),
        6,
    )
    arm_b_usd = round(
        sum(float((r.get("arm_b_with_clauses") or {}).get("usd", 0.0)) for r in case_rows),
        6,
    )
    arm_a_calls = sum(int((r.get("arm_a_cache_only") or {}).get("acting_calls", 0)) for r in case_rows)
    arm_b_calls = sum(int((r.get("arm_b_with_clauses") or {}).get("acting_calls", 0)) for r in case_rows)
    arm_a_lat_ms = sum(int((r.get("arm_a_cache_only") or {}).get("latency_ms", 0)) for r in case_rows)
    arm_b_lat_ms = sum(int((r.get("arm_b_with_clauses") or {}).get("latency_ms", 0)) for r in case_rows)

    return {
        "verdict": verdict,
        "decision_action": decision_action,
        "pinned_model_version": pinned_model_version,
        "completion_counts": {
            "planned_tasks": total_planned_tasks,
            "completed_tasks": len(completed),
            "incomplete_partial_tasks": len(incomplete_rows),
            "incomplete_task_indices": [r["task_index"] for r in incomplete_rows],
            "unexecuted_tasks": unexecuted_count,
            "shared_zero_clause_ties": sum(1 for r in completed if r["shared_identical_policy"]),
            "paired_dual_trajectory_tasks": sum(1 for r in completed if not r["shared_identical_policy"]),
            "interruption_reason": interruption_reason,
            "unmatched_infrastructure_errors": unmatched_error_calls,
            "retry_attempts": retry_calls,
        },
        "stopping_rule_checks": {
            "b_minus_a_net_correct": overall["b_minus_a"],
            "meets_min_3_net_gain": int(overall["b_minus_a"]) >= 3,
            "windows_with_positive_gain": windows_with_positive_gain,
            "meets_min_2_windows": windows_with_positive_gain >= 2,
            "general_regressions_count": len(general_regressions),
            "general_regressions_tasks": general_regressions,
            "general_rescues_count": len(general_rescues),
            "general_rescues_tasks": general_rescues,
            "meets_max_1_general_regression": len(general_regressions) <= 1,
        },
        "primary_all_42": overall,
        "by_window": by_window,
        "by_card_vs_noncard": by_card_vs_noncard,
        "by_clause_availability": by_clause_availability,
        "by_workflow": by_workflow,
        "by_policy_slice": by_slice,
        "accounting": {
            "this_run_arm_a_and_shared_usd": arm_a_usd,
            "this_run_arm_b_usd": arm_b_usd,
            "this_run_component_sum_usd": round(arm_a_usd + arm_b_usd, 6),
            "this_run_ok_ledger_usd": round(ok_usd, 6),
            "this_run_retry_ledger_usd": round(retry_usd, 6),
            "this_run_total_ledger_usd": round(ledger.run_usd, 6),
            "this_run_arm_a_and_shared_acting_calls": arm_a_calls,
            "this_run_arm_b_acting_calls": arm_b_calls,
            "this_run_total_ledger_calls": ledger.run_calls,
            "this_run_arm_a_latency_ms": arm_a_lat_ms,
            "this_run_arm_b_latency_ms": arm_b_lat_ms,
            "historical_prior_mdfr_compiler_run_id": HISTORICAL_MDFR_RUN_ID,
            "historical_prior_mdfr_compiler_calls": int(
                historical_compiler_meta.get("historical_mdfr_compiler_calls", 0)
            ),
            "historical_prior_mdfr_compiler_usd": float(
                historical_compiler_meta.get("historical_mdfr_compiler_usd", 0.0)
            ),
        },
    }

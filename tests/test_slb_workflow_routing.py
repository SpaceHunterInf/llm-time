"""Offline verification of ServeLearnBench public workflow routing across SGEH, Factual, and Transferred-Procedure ($0.00).

Verifies Codex's 13 Dec 2026 requirements (`setup-debates/2026-12-12-checking-overlooked-alternatives.md#L546-L549`):
  1. Uses explicit public case structure (`get_case_details` JSON `kind`/`lines`) and the public task prompt,
     with clean fallbacks when `get_case_details` lookups are omitted.
  2. Distinguishes `TRF-` payment batches (`banking_batch`) from `TRF-` single/ranked transfers (`banking_transfer`)
     at both read time (`steps=None`) and write time (`steps` present).
  3. Guarantees read-workflow == write-workflow == public case type across all 66 saved Banking L3 tasks
     (and all 1,151 `banking_l3` serving+test tasks), including when `read_docs` manual excerpts are
     inserted, removed, or reordered, and when `get_case_details` is stripped.
  4. Verifies 0/66 misrouted writes and 0 cross-workflow rule triggers across `ScopedSLBHarness` (`sgeh_slb`),
     `SLBFactualLogHarness` (`factual_slb`), and `SLBTransferredProcedureHarness` (`transferred_proc_slb`),
     while preserving original saved run files untouched.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SLB_ROOT = ROOT / "competitors" / "ServeLearnBench"
if SLB_ROOT.is_dir() and str(SLB_ROOT) not in sys.path:
    sys.path.insert(0, str(SLB_ROOT))

from servelearnbench.scenarios import get_bundle  # type: ignore[import-not-found]  # noqa: E402

from src.core.ledger import CostLedger  # noqa: E402
from src.core.llm_client import MeteredLLMClient  # noqa: E402
from src.envs.base import PublicTaskSpec  # noqa: E402
from src.harnesses.base import PublicEpisodeRecord  # noqa: E402
from src.harnesses.procedure_harness import (  # noqa: E402
    SLBFactualLogHarness,
    SLBTransferredProcedureHarness,
)
from src.harnesses.sgeh_slb import ScopedSLBHarness, infer_public_slb_scope  # noqa: E402

KIND_TO_SCOPE = {
    "payment_batch": "banking_batch",
    "limit_increase": "banking_limit",
    "outbound_transfer": "banking_transfer",
    "card_transaction": "banking_card_txn",
}

ADVERSARIAL_DOC_STEPS: list[dict[str, Any]] = [
    {
        "turn": 1,
        "tool": "read_docs",
        "args": {"doc": "workflow", "section": "review_steps"},
        "obs": (
            "1) get_case_details tells you whether the case is a single request, ranked alternatives (`legs`) "
            "or a payment batch (`lines`). 2) get_account_details, get_merchant_details or get_payee_details. "
            "3) approve_case / deny_case / escalate_case, execute_leg, or decide_batch for a payment batch."
        ),
    },
    {
        "turn": 2,
        "tool": "read_docs",
        "args": {"doc": "policy", "section": "transfers"},
        "obs": "Outbound transfers to payees added within 30 days require new_payee_review; wire reporting threshold $8000.",
    },
    {
        "turn": 3,
        "tool": "read_docs",
        "args": {"doc": "policy", "section": "limits"},
        "obs": "Credit limit increase requests above the approvable credit limit cap of $4200 are denied with cap_exceeded.",
    },
    {
        "turn": 4,
        "tool": "read_docs",
        "args": {"doc": "policy", "section": "transactions"},
        "obs": "Card transaction authorization at any merchant category: electronics $500, travel $1200.",
    },
]


@pytest.fixture(scope="module")
def banking_l3_bundle_and_case_index() -> tuple[dict[str, Any], dict[str, str]]:
    bundle = get_bundle("banking_l3", fresh=True)
    raw_data = bundle["load_data"]()
    cid_to_scope: dict[str, str] = {}
    for table_name in ("transactions", "limit_requests", "transfers"):
        for cid, rec in raw_data[table_name].items():
            cid_to_scope[str(cid)] = KIND_TO_SCOPE[str(rec["kind"])]
    return bundle, cid_to_scope


def test_trf_prefix_disambiguates_batch_vs_single_transfer() -> None:
    # A `TRF-` prefix alone must NOT collapse batches and single transfers into the same bucket
    batch_prompt = (
        "Work item TRF-756401: account ACC-747733 submitted a 4-line payment file worth $35623.60 — "
        "$9502.62 to Bluewater (PAY-830)."
    )
    single_prompt = "Adjudicate payment TRF-771129: account ACC-884309 would send $6108.80 to Crescent (PAY-733)."
    ranked_prompt = (
        "Ranked payment file TRF-862503: account ACC-822005 wants $9802.50 to Copperline (PAY-737); "
        "failing that $9205.67 to Estuary (PAY-735)."
    )

    assert infer_public_slb_scope(batch_prompt) == "banking_batch"
    assert infer_public_slb_scope(single_prompt) == "banking_transfer"
    assert infer_public_slb_scope(ranked_prompt) == "banking_transfer"

    # Even if a prompt were stripped to bare `Case TRF-999999`, explicit case JSON or `decide_batch` disambiguates
    bare_trf = "Settle case TRF-999999."
    assert infer_public_slb_scope(bare_trf) == "banking_transfer"
    assert (
        infer_public_slb_scope(
            bare_trf,
            [{"tool": "decide_batch", "args": {"case_id": "TRF-999999", "decisions": []}, "obs": "settled"}],
        )
        == "banking_batch"
    )
    assert (
        infer_public_slb_scope(
            bare_trf,
            [{"tool": "get_case_details", "args": {"case_id": "TRF-999999"}, "obs": '{"kind": "payment_batch", "lines": []}'}],
        )
        == "banking_batch"
    )


def test_all_66_saved_tasks_read_write_parity_and_doc_perturbation_invariance(
    banking_l3_bundle_and_case_index: tuple[dict[str, Any], dict[str, str]],
) -> None:
    bundle, cid_to_scope = banking_l3_bundle_and_case_index
    tasks_by_id = {str(t.task_id): t for t in bundle["serving"]}

    saved_files = {
        "fact": ROOT / "results/raw/slb_es9_fact/slb_banking_l3__factual_slb__gemini-3.8-flash_s1__serve.jsonl",
        "sgeh": ROOT / "results/raw/slb_es9_sgeh/slb_banking_l3__sgeh_slb__gemini-3.8-flash_s1__serve.jsonl",
        "xproc": ROOT / "results/raw/slb_es9_xproc/slb_banking_l3__transferred_proc_slb__gemini-3.8-flash_s1__serve.jsonl",
        "sk": ROOT / "results/raw/slb_es9_sk/slb_banking_l3__skillbook__gemini-3.8-flash_s1__serve.jsonl",
        "srn": ROOT / "results/raw/slb_es9_srn/slb_banking_l3__srn__gemini-3.8-flash_s1__serve.jsonl",
    }

    for run_tag, path in saved_files.items():
        rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) == 66, f"Expected 66 preserved episodes in {run_tag}"

        for r in rows:
            tid = str(r["task_id"])
            task = tasks_by_id[tid]
            full_prompt = str(task.instruction)
            trunc_prompt = full_prompt[:350]  # `run_slb_mini.py` line 203 stores [:350]
            m = re.search(r"\b((?:TXN|LIM|TRF)-\d+)\b", full_prompt)
            assert m is not None
            gt_scope = cid_to_scope[m.group(1)]

            steps = list(r.get("steps", []))

            # 1. Read-time classification (full prompt and 350-char truncated prompt)
            read_full = infer_public_slb_scope(full_prompt)
            read_trunc = infer_public_slb_scope(trunc_prompt)
            assert read_full == gt_scope, f"[{run_tag} Ep{r['serving_episode']}] read_full={read_full} != {gt_scope}"
            assert read_trunc == gt_scope, f"[{run_tag} Ep{r['serving_episode']}] read_trunc={read_trunc} != {gt_scope}"

            # 2. Write-time classification on recorded steps
            write_orig = infer_public_slb_scope(trunc_prompt, steps)
            assert write_orig == gt_scope, f"[{run_tag} Ep{r['serving_episode']}] write_orig={write_orig} != {gt_scope}"

            # 3. Manual excerpts removed AND `get_case_details` stripped (missing-lookup fallback)
            steps_no_docs = [s for s in steps if s.get("tool") != "read_docs"]
            steps_no_lookup = [s for s in steps_no_docs if s.get("tool") != "get_case_details"]
            assert infer_public_slb_scope(trunc_prompt, steps_no_docs) == gt_scope
            assert infer_public_slb_scope(trunc_prompt, steps_no_lookup) == gt_scope

            # 4. Adversarial cross-workflow manual excerpts inserted (prepended, interleaved, appended) and reordered
            steps_inserted = ADVERSARIAL_DOC_STEPS + steps + list(reversed(ADVERSARIAL_DOC_STEPS))
            steps_reversed = list(reversed(steps_inserted))
            steps_no_lookup_with_docs = ADVERSARIAL_DOC_STEPS + steps_no_lookup
            assert infer_public_slb_scope(trunc_prompt, steps_inserted) == gt_scope
            assert infer_public_slb_scope(trunc_prompt, steps_reversed) == gt_scope
            assert infer_public_slb_scope(trunc_prompt, steps_no_lookup_with_docs) == gt_scope


def test_all_1151_banking_l3_and_624_retail_l3_tasks_read_write_agree(
    banking_l3_bundle_and_case_index: tuple[dict[str, Any], dict[str, str]],
) -> None:
    bundle, cid_to_scope = banking_l3_bundle_and_case_index
    test_tasks = [t for w in range(bundle["rules"].N_WINDOWS) for t in bundle["test_set"](w)]
    all_banking = list(bundle["serving"]) + test_tasks
    assert len(all_banking) == 1151

    for t in all_banking:
        m = re.search(r"\b((?:TXN|LIM|TRF)-\d+)\b", t.instruction)
        assert m is not None
        gt_scope = cid_to_scope[m.group(1)]
        assert infer_public_slb_scope(t.instruction) == gt_scope
        assert infer_public_slb_scope(t.instruction[:350], ADVERSARIAL_DOC_STEPS) == gt_scope

    retail_bundle = get_bundle("retail_l3", fresh=True)
    assert len(retail_bundle["serving"]) == 624
    retail_test_tasks = [t for w in range(len(retail_bundle["rules"].WINDOW_STARTS)) for t in retail_bundle["test_set"](w)]
    all_retail = list(retail_bundle["serving"]) + retail_test_tasks
    assert len(all_retail) == 1161

    cancel_families = {"cxl_g", "cxl_s", "p_card_cancel", "p_gift_cancel", "p_split_cancel"}
    modify_families = {"p_card_mod", "p_split_mod", "rfz_m", "rfz_mt"}
    return_families = {
        "clr",
        "clr_v",
        "gl_agg",
        "gl_limit",
        "gl_mx",
        "p_amex_ret",
        "p_clear_ret",
        "p_clear_val",
        "p_dest_val",
        "p_gift_ret",
        "p_visa_ret",
        "ret3",
        "ret3_ax",
        "ret3_q",
        "ret3_vx",
    }
    exchange_families = {
        "agg_x",
        "exg_fl",
        "exg_tx",
        "gl_advice",
        "gl_chn",
        "mxa",
        "p9_up",
        "p_aud_exch",
        "p_cam_exch",
        "p_fl_exch",
        "p_pobox_exch",
        "p_soft_exch",
        "p_tx_exch",
        "rfz_x",
        "rfz_xt",
    }
    orders = retail_bundle["data"]["orders"]

    for t in all_retail:
        fam = str(t.z.get("family"))
        oid = str(t.z.get("order_id"))
        ord_status = str(orders[oid]["status"])
        if fam in cancel_families:
            gt_retail_scope = "retail_cancel"
            assert ord_status == "pending"
        elif fam in modify_families:
            gt_retail_scope = "retail_modify"
            assert ord_status == "pending"
        elif fam in return_families:
            gt_retail_scope = "retail_return"
            assert ord_status in {"delivered", "return requested"}
        elif fam in exchange_families:
            gt_retail_scope = "retail_exchange"
            assert ord_status == "delivered"
        else:
            raise AssertionError(f"Unmapped retail_l3 family {fam}")

        # Verify ground-truth action tool consistency whenever carry-out action is non-empty
        for act in t.actions or []:
            if gt_retail_scope == "retail_cancel":
                assert act.name == "cancel_pending_order"
            elif gt_retail_scope == "retail_modify":
                assert act.name.startswith("modify_pending_order")
            elif gt_retail_scope == "retail_return":
                assert act.name == "return_delivered_order_items"
            elif gt_retail_scope == "retail_exchange":
                assert act.name == "exchange_delivered_order_items"

        sc_read = infer_public_slb_scope(t.instruction)
        sc_write_full_with_docs = infer_public_slb_scope(t.instruction, ADVERSARIAL_DOC_STEPS)
        assert sc_read == gt_retail_scope, f"Retail GT mismatch on {t.task_id} ({fam}): {sc_read} != {gt_retail_scope}"
        assert sc_write_full_with_docs == gt_retail_scope


def test_sgeh_factual_and_transferred_procedure_route_all_66_episodes_cleanly(
    tmp_path: Path,
    banking_l3_bundle_and_case_index: tuple[dict[str, Any], dict[str, str]],
) -> None:
    bundle, cid_to_scope = banking_l3_bundle_and_case_index
    tasks_by_id = {str(t.task_id): t for t in bundle["serving"]}

    ledger = CostLedger(results_root=tmp_path / "results", run_id="pytest_routing_repair", phase="test", max_usd=1.0)
    client = MeteredLLMClient(model="mock", ledger=ledger)

    sgeh_rows = [
        json.loads(ln)
        for ln in (
            ROOT / "results/raw/slb_es9_sgeh/slb_banking_l3__sgeh_slb__gemini-3.8-flash_s1__serve.jsonl"
        ).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    h_sgeh = ScopedSLBHarness()
    h_fact = SLBFactualLogHarness(per_scope_k=4)
    h_xproc = SLBTransferredProcedureHarness(
        frozen_procedure="Index observations by scope and revise stale beliefs.",
        review_every=4,
    )

    expected_counts = {"banking_batch": 0, "banking_card_txn": 0, "banking_limit": 0, "banking_transfer": 0}

    for idx, r in enumerate(sgeh_rows, 1):
        task = tasks_by_id[str(r["task_id"])]
        full_prompt = str(task.instruction)
        m = re.search(r"\b((?:TXN|LIM|TRF)-\d+)\b", full_prompt)
        assert m is not None
        gt_scope = cid_to_scope[m.group(1)]
        expected_counts[gt_scope] += 1

        spec = PublicTaskSpec(
            env_name="slb_banking",
            episode_idx=idx,
            timestamp=idx,
            domain_prompt="",
            task_prompt=full_prompt,
            tool_schemas=[],
        )

        # Verify read-time context in SGEH and Factual never leaks another scope's rule or log
        sgeh_ctx = h_sgeh.build_context(spec)
        if sgeh_ctx:
            assert f"[{gt_scope}]" in sgeh_ctx
            for other_sc in expected_counts:
                if other_sc != gt_scope:
                    assert f"[{other_sc}]" not in sgeh_ctx

        fact_ctx = h_fact.build_context(spec)
        if fact_ctx:
            assert f"Scope `{gt_scope}`" in fact_ctx
            for other_sc in expected_counts:
                if other_sc != gt_scope:
                    assert f"Scope `{other_sc}`" not in fact_ctx

        pub_rec = PublicEpisodeRecord(
            env_name="slb_banking",
            episode_idx=idx,
            timestamp=idx,
            task_prompt=full_prompt[:350],
            steps=ADVERSARIAL_DOC_STEPS + list(r["steps"]),
            public_score=float(r["public_score"]),
        )
        m_sgeh = h_sgeh.on_episode_complete(pub_rec, client)
        m_fact = h_fact.on_episode_complete(pub_rec, client)
        m_xproc = h_xproc.on_episode_complete(pub_rec, client)

        assert m_sgeh["scope"] == gt_scope
        assert m_fact["scope"] == gt_scope
        assert m_xproc["scope"] == gt_scope

    # Exact 66-episode scope distribution across Banking L3 SLB-Mini (1 batch, 37 card, 11 limit, 17 transfer)
    assert expected_counts == {
        "banking_batch": 1,
        "banking_card_txn": 37,
        "banking_limit": 11,
        "banking_transfer": 17,
    }
    assert {k: sc.total_seen for k, sc in h_sgeh.scopes.items()} == expected_counts
    # Factual log caps per-scope deque at 12, so banking_batch=1, banking_limit=11, banking_transfer=12, banking_card_txn=12
    assert set(h_fact.scope_logs.keys()) == set(expected_counts.keys())
    assert h_fact.snapshot_state()["scope_counts"]["banking_batch"] == 1
    assert set(h_xproc.snapshot_state()["factual_scope_counts"].keys()) == set(expected_counts.keys())
    assert h_xproc.snapshot_state()["factual_scope_counts"]["banking_batch"] == 1

    # Full-store dump for transferred procedure curation (empty task_prompt) includes ALL 4 active scopes
    full_dump = h_xproc.factual.build_context(PublicTaskSpec("slb_banking", 66, 66, "", "", []))
    for sc_key in expected_counts:
        assert f"Scope `{sc_key}`" in full_dump

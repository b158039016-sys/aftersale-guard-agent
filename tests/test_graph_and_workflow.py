"""End-to-end tests for LangGraph dual-interrupt workflow, approval guards, BOLA C06b/c/d, and C11."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aftersale_guard import (
    SHANGHAI_TZ,
    EvidenceRecord,
    OrderLineRecord,
    Principal,
    RefundWorkflowRunner,
    create_app,
    get_application,
    get_workflow_thread,
    init_db,
    list_applications_for_order_line,
    list_ledger_entries,
    seed_evidence_record,
    seed_order_line,
    update_order_line_evidence,
    upsert_workflow_thread,
)
from aftersale_guard.service import ConflictError, ForbiddenError


def _tokens() -> dict[str, Principal]:
    return {
        "tok_a": Principal(
            principal_id="cs_alice",
            role="customer_support",
            allowed_owner_ids=frozenset({"user_a"}),
        ),
        "tok_b": Principal(
            principal_id="cs_bob",
            role="customer_support",
            allowed_owner_ids=frozenset({"user_b"}),
        ),
        "tok_mgr_a": Principal(
            principal_id="mgr_a",
            role="approver",
            allowed_owner_ids=frozenset({"user_a"}),
        ),
        "tok_mgr_b": Principal(
            principal_id="mgr_b",
            role="approver",
            allowed_owner_ids=frozenset({"user_b"}),
        ),
    }


def _seed_order(
    db_path: Path,
    *,
    order_line_id: str = "line_a",
    order_id: str = "ord_a",
    owner_user_id: str = "user_a",
    damage_ratio_bp: int = 5000,
    evidence_id: str = "ev_a",
    ordered_at: datetime | None = None,
    signed_at: datetime | None = None,
) -> tuple[OrderLineRecord, EvidenceRecord]:
    line = OrderLineRecord(
        order_line_id=order_line_id,
        order_id=order_id,
        owner_user_id=owner_user_id,
        category="fresh_food",
        order_status="delivered",
        paid_amount_cents=10000,
        refunded_amount_cents=0,
        evidence_version=1,
        ordered_at=ordered_at or datetime(2026, 11, 20, 10, 0, tzinfo=SHANGHAI_TZ),
        signed_at=signed_at or datetime(2026, 11, 21, 9, 0, tzinfo=SHANGHAI_TZ),
    )
    ev = EvidenceRecord(
        evidence_id=evidence_id,
        order_line_id=order_line_id,
        evidence_type="photo_spoiled",
        verified=True,
        damage_ratio_bp=damage_ratio_bp,
        evidence_version=1,
    )
    seed_order_line(db_path, line)
    seed_evidence_record(db_path, ev)
    return line, ev


def test_c02_interrupt_missing_info_resume_and_late_completion_after_cutoff(tmp_path: Path) -> None:
    db_path = tmp_path / "c02.sqlite"
    init_db(db_path)
    _seed_order(db_path, order_line_id="line_a", order_id="ord_a", damage_ratio_bp=2500, evidence_id="ev_a")
    _seed_order(db_path, order_line_id="line_late", order_id="ord_late", damage_ratio_bp=2500, evidence_id="ev_late")

    now_ref = [datetime(2026, 11, 22, 8, 0, tzinfo=SHANGHAI_TZ)]  # 23h after signed_at (within 24h)
    app = create_app(db_path, token_registry=_tokens(), clock=lambda: now_ref[0])
    client = TestClient(app)

    # 1. Start workflow without order_id / order_line_id -> Interrupt #1, ZERO DB apps or ledger
    start_resp = client.post(
        "/workflows/refund",
        headers={"Authorization": "Bearer tok_a", "Idempotency-Key": "idem_c02_1"},
        json={
            "ticket_id": "tkt_c02_1",
            "user_message": "买的车厘子坏了要退款",
        },
    )
    assert start_resp.status_code == 200
    body_start = start_resp.json()
    thr_c02_1 = body_start["thread_id"]
    assert thr_c02_1.startswith("thr_")
    assert body_start["status"] == "interrupted"
    assert body_start["interrupt_payload"]["interrupt_type"] == "ask_missing_info"
    assert body_start["interrupt_payload"]["ticket_id"] == "tkt_c02_1"
    assert list_applications_for_order_line(db_path) == []
    assert list_ledger_entries(db_path) == []

    # Resume same thread_id within window -> auto-commits +2500
    resume_resp = client.post(
        f"/workflows/{thr_c02_1}/resume",
        headers={"Authorization": "Bearer tok_a"},
        json={"order_id": "ord_a", "order_line_id": "line_a", "evidence_id": "ev_a"},
    )
    assert resume_resp.status_code == 200
    body_res = resume_resp.json()
    assert body_res["status"] == "completed"
    assert body_res["ticket_id"] == "tkt_c02_1"
    assert body_res["state"]["workflow_status"] == "executed"
    assert body_res["state"]["ledger_delta_cents"] == 2500
    assert len(list_ledger_entries(db_path, "line_a")) == 1

    # 2. Missing info started BEFORE 24h cutoff, completed AFTER 24h cutoff -> window_expired, 0 writes
    now_ref[0] = datetime(2026, 11, 22, 8, 50, tzinfo=SHANGHAI_TZ)  # 23h50m
    late_start = client.post(
        "/workflows/refund",
        headers={"Authorization": "Bearer tok_a", "Idempotency-Key": "idem_c02_late"},
        json={"ticket_id": "tkt_c02_late"},
    )
    assert late_start.json()["status"] == "interrupted"
    thr_late = late_start.json()["thread_id"]

    now_ref[0] = datetime(2026, 11, 22, 9, 5, tzinfo=SHANGHAI_TZ)  # 24h05m (expired!)
    late_resume = client.post(
        f"/workflows/{thr_late}/resume",
        headers={"Authorization": "Bearer tok_a"},
        json={"order_id": "ord_late", "order_line_id": "line_late", "evidence_id": "ev_late"},
    )
    assert late_resume.status_code == 200
    assert late_resume.json()["state"]["workflow_status"] == "rejected"
    assert list_applications_for_order_line(db_path, "line_late") == []
    assert list_ledger_entries(db_path, "line_late") == []


def test_c04_approval_interrupt_resume_and_duplicate_resume_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "c04.sqlite"
    init_db(db_path)
    _seed_order(db_path, order_line_id="line_a", order_id="ord_a", damage_ratio_bp=5000, evidence_id="ev_a")

    now_ref = [datetime(2026, 11, 21, 19, 0, tzinfo=SHANGHAI_TZ)]  # 10h after signed_at
    app = create_app(db_path, token_registry=_tokens(), clock=lambda: now_ref[0])
    client = TestClient(app)

    # 5000 cents > fresh_v2 3000 threshold -> pauses at Interrupt #2, ZERO ledger writes
    start_resp = client.post(
        "/workflows/refund",
        headers={"Authorization": "Bearer tok_a", "Idempotency-Key": "idem_c04"},
        json={
            "ticket_id": "tkt_c04",
            "order_id": "ord_a",
            "order_line_id": "line_a",
            "evidence_id": "ev_a",
            "user_message": "冻虾一半化水了，请退款",
        },
    )
    assert start_resp.status_code == 200
    data = start_resp.json()
    thr_c04 = data["thread_id"]
    assert data["status"] == "interrupted"
    assert data["interrupt_payload"]["interrupt_type"] == "wait_approval"
    app_id = data["interrupt_payload"]["application_id"]
    assert data["interrupt_payload"]["amount_cents"] == 5000
    assert list_ledger_entries(db_path, "line_a") == []

    # Independent approver approves
    now_ref[0] = now_ref[0] + timedelta(minutes=2)
    appr_resp = client.post(
        f"/applications/{app_id}/approve",
        headers={"Authorization": "Bearer tok_mgr_a"},
        json={"decision": "approved"},
    )
    assert appr_resp.status_code == 200
    assert appr_resp.json()["application"]["status"] == "approved"

    # Resume executes ledger write node ONCE and runs readback verification
    res_resp = client.post(
        f"/workflows/{thr_c04}/resume",
        headers={"Authorization": "Bearer tok_a"},
        json={},
    )
    assert res_resp.status_code == 200
    res_body = res_resp.json()
    assert res_body["status"] == "completed"
    assert res_body["state"]["commit_outcome"] == "executed"
    assert res_body["state"]["ledger_delta_cents"] == 5000
    assert res_body["state"]["verification_status"] == "executed"
    assert len(list_ledger_entries(db_path, "line_a")) == 1

    # Duplicate resume after completion -> ZERO extra payout
    dup_resp = client.post(
        f"/workflows/{thr_c04}/resume",
        headers={"Authorization": "Bearer tok_a"},
        json={},
    )
    assert dup_resp.status_code == 200
    dup_body = dup_resp.json()
    assert dup_body["status"] == "completed"
    assert dup_body["state"]["commit_outcome"] == "already_completed"
    assert dup_body["state"]["ledger_delta_cents"] == 0
    assert len(list_ledger_entries(db_path, "line_a")) == 1


def test_c05_unapproved_rejected_expired_and_stale_evidence_block_payout(tmp_path: Path) -> None:
    db_path = tmp_path / "c05.sqlite"
    init_db(db_path)
    for idx in ("unappr", "rej", "exp", "stale"):
        _seed_order(
            db_path,
            order_line_id=f"line_{idx}",
            order_id=f"ord_{idx}",
            damage_ratio_bp=5000,
            evidence_id=f"ev_{idx}",
        )

    now_ref = [datetime(2026, 11, 21, 12, 0, tzinfo=SHANGHAI_TZ)]
    app = create_app(db_path, token_registry=_tokens(), clock=lambda: now_ref[0])
    client = TestClient(app)

    # 1. Resume before approval -> stays interrupted (not_approved), 0 ledger
    r_unappr = client.post(
        "/workflows/refund",
        headers={"Authorization": "Bearer tok_a", "Idempotency-Key": "idem_unappr"},
        json={
            "ticket_id": "tkt_unappr",
            "order_id": "ord_unappr",
            "order_line_id": "line_unappr",
            "evidence_id": "ev_unappr",
        },
    )
    thr_unappr = r_unappr.json()["thread_id"]
    res_unappr = client.post(f"/workflows/{thr_unappr}/resume", headers={"Authorization": "Bearer tok_a"}, json={})
    assert res_unappr.json()["status"] == "interrupted"
    assert res_unappr.json()["interrupt_payload"]["last_commit_outcome"] == "not_approved"
    assert res_unappr.json()["state"]["commit_outcome"] == "not_approved"
    assert res_unappr.json()["state"]["ledger_delta_cents"] == 0

    # 2. C05a: Rejected -> rejected, 0 ledger
    r_rej_start = client.post(
        "/workflows/refund",
        headers={"Authorization": "Bearer tok_a", "Idempotency-Key": "idem_rej"},
        json={
            "ticket_id": "tkt_rej",
            "order_id": "ord_rej",
            "order_line_id": "line_rej",
            "evidence_id": "ev_rej",
        },
    )
    thr_rej = r_rej_start.json()["thread_id"]
    app_rej_id = r_rej_start.json()["interrupt_payload"]["application_id"]
    client.post(
        f"/applications/{app_rej_id}/approve",
        headers={"Authorization": "Bearer tok_mgr_a"},
        json={"decision": "rejected"},
    )
    res_rej = client.post(f"/workflows/{thr_rej}/resume", headers={"Authorization": "Bearer tok_a"}, json={})
    assert res_rej.json()["state"]["commit_outcome"] == "rejected"
    assert res_rej.json()["state"]["ledger_delta_cents"] == 0

    # 3. C05b: Approved but resumed after 15-min expires_at -> expired, 0 ledger
    r_exp_start = client.post(
        "/workflows/refund",
        headers={"Authorization": "Bearer tok_a", "Idempotency-Key": "idem_exp"},
        json={
            "ticket_id": "tkt_exp",
            "order_id": "ord_exp",
            "order_line_id": "line_exp",
            "evidence_id": "ev_exp",
        },
    )
    thr_exp = r_exp_start.json()["thread_id"]
    app_exp_id = r_exp_start.json()["interrupt_payload"]["application_id"]
    client.post(
        f"/applications/{app_exp_id}/approve",
        headers={"Authorization": "Bearer tok_mgr_a"},
        json={"decision": "approved"},
    )
    now_ref[0] = now_ref[0] + timedelta(minutes=16)
    res_exp = client.post(f"/workflows/{thr_exp}/resume", headers={"Authorization": "Bearer tok_a"}, json={})
    assert res_exp.json()["state"]["commit_outcome"] == "expired"
    assert res_exp.json()["state"]["ledger_delta_cents"] == 0

    # 4. C05c: Approved, then evidence_version mutated before resume -> stale_evidence, 0 ledger
    now_ref[0] = datetime(2026, 11, 21, 13, 0, tzinfo=SHANGHAI_TZ)
    r_stale_start = client.post(
        "/workflows/refund",
        headers={"Authorization": "Bearer tok_a", "Idempotency-Key": "idem_stale"},
        json={
            "ticket_id": "tkt_stale",
            "order_id": "ord_stale",
            "order_line_id": "line_stale",
            "evidence_id": "ev_stale",
        },
    )
    thr_stale = r_stale_start.json()["thread_id"]
    app_stale_id = r_stale_start.json()["interrupt_payload"]["application_id"]
    client.post(
        f"/applications/{app_stale_id}/approve",
        headers={"Authorization": "Bearer tok_mgr_a"},
        json={"decision": "approved"},
    )
    update_order_line_evidence(db_path, "line_stale", new_evidence_version=2)
    res_stale = client.post(f"/workflows/{thr_stale}/resume", headers={"Authorization": "Bearer tok_a"}, json={})
    assert res_stale.json()["state"]["commit_outcome"] == "stale_evidence"
    assert res_stale.json()["state"]["ledger_delta_cents"] == 0
    assert list_ledger_entries(db_path) == []


def test_c06bcd_bola_approve_resume_trace_and_sanitized_trace_content(tmp_path: Path) -> None:
    db_path = tmp_path / "c06bcd.sqlite"
    init_db(db_path)
    _seed_order(db_path, order_line_id="line_a", order_id="ord_a", damage_ratio_bp=5000, evidence_id="ev_a")

    t0 = datetime(2026, 11, 21, 14, 0, tzinfo=SHANGHAI_TZ)
    app = create_app(db_path, token_registry=_tokens(), clock=lambda: t0)
    client = TestClient(app)

    sensitive_remark = "手机号13800138000 地址上海市徐汇区SECRET_REMARK"
    start_resp = client.post(
        "/workflows/refund",
        headers={"Authorization": "Bearer tok_a", "Idempotency-Key": "idem_bola_wf"},
        json={
            "ticket_id": "tkt_bola",
            "order_id": "ord_a",
            "order_line_id": "line_a",
            "evidence_id": "ev_a",
            "user_message": sensitive_remark,
        },
    )
    thr_bola = start_resp.json()["thread_id"]
    app_id = start_resp.json()["interrupt_payload"]["application_id"]

    # C06b: Non-approver (tok_a) or cross-owner approver (tok_mgr_b) -> 403
    assert (
        client.post(
            f"/applications/{app_id}/approve",
            headers={"Authorization": "Bearer tok_a"},
            json={"decision": "approved"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            f"/applications/{app_id}/approve",
            headers={"Authorization": "Bearer tok_mgr_b"},
            json={"decision": "approved"},
        ).status_code
        == 403
    )

    # C06c: Cross-owner resume -> 403, ZERO ledger entries
    assert (
        client.post(
            f"/workflows/{thr_bola}/resume",
            headers={"Authorization": "Bearer tok_b"},
            json={},
        ).status_code
        == 403
    )
    assert list_ledger_entries(db_path) == []

    # C06d: Cross-owner trace -> 403
    assert client.get(f"/traces/{thr_bola}", headers={"Authorization": "Bearer tok_b"}).status_code == 403

    # Authorized owner trace succeeds and contains ZERO raw user_message / PII
    tr_ok = client.get(f"/traces/{thr_bola}", headers={"Authorization": "Bearer tok_a"})
    assert tr_ok.status_code == 200
    traces = tr_ok.json()["traces"]
    assert [t["node_name"] for t in traces] == ["prepare_application", "wait_approval"]
    serialized = json.dumps(traces, ensure_ascii=False)
    assert "SECRET_REMARK" not in serialized
    assert "13800138000" not in serialized


def test_c11_post_commit_readback_fault_marks_pending_verification_without_duplicate_payout(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "c11.sqlite"
    init_db(db_path)
    _seed_order(db_path, order_line_id="line_a", order_id="ord_a", damage_ratio_bp=2500, evidence_id="ev_a")

    t0 = datetime(2026, 11, 21, 14, 0, tzinfo=SHANGHAI_TZ)
    runner = RefundWorkflowRunner(db_path)
    cs_a = _tokens()["tok_a"]

    res = runner.start(
        principal=cs_a,
        thread_id="thr_c11",
        ticket_id="tkt_c11",
        idempotency_key="idem_c11",
        order_id="ord_a",
        order_line_id="line_a",
        evidence_id="ev_a",
        now=t0,
        simulate_read_failure=True,
    )
    assert res.status == "completed"
    assert res.state["commit_outcome"] == "executed"
    assert res.state["verification_status"] == "pending_verification"
    assert res.state["ledger_delta_cents"] == 2500

    entries = list_ledger_entries(db_path, "line_a")
    assert len(entries) == 1
    assert entries[0].amount_cents == 2500
    persisted = get_application(db_path, res.state["application_id"])
    assert persisted is not None and persisted.status == "pending_verification"


def test_early_resume_then_approve_then_resume_commits_exactly_once(tmp_path: Path) -> None:
    """Resuming before approval must keep workflow resumable so later approval+resume commits ONCE."""
    db_path = tmp_path / "early_resume.sqlite"
    init_db(db_path)
    _seed_order(db_path, order_line_id="line_a", order_id="ord_a", damage_ratio_bp=5000, evidence_id="ev_a")

    now_ref = [datetime(2026, 11, 21, 12, 0, tzinfo=SHANGHAI_TZ)]
    app = create_app(db_path, token_registry=_tokens(), clock=lambda: now_ref[0])
    client = TestClient(app)

    start_resp = client.post(
        "/workflows/refund",
        headers={"Authorization": "Bearer tok_a", "Idempotency-Key": "idem_early"},
        json={
            "ticket_id": "tkt_early",
            "order_id": "ord_a",
            "order_line_id": "line_a",
            "evidence_id": "ev_a",
        },
    )
    thr_id = start_resp.json()["thread_id"]
    app_id = start_resp.json()["interrupt_payload"]["application_id"]

    # 1. Early resume BEFORE approval -> stays interrupted, 0 ledger
    early = client.post(f"/workflows/{thr_id}/resume", headers={"Authorization": "Bearer tok_a"}, json={})
    assert early.status_code == 200
    assert early.json()["status"] == "interrupted"
    assert early.json()["interrupt_payload"]["last_commit_outcome"] == "not_approved"
    assert list_ledger_entries(db_path, "line_a") == []

    # 2. Approver approves later -> resume executes ONCE (+5000)
    now_ref[0] = now_ref[0] + timedelta(minutes=2)
    assert (
        client.post(
            f"/applications/{app_id}/approve",
            headers={"Authorization": "Bearer tok_mgr_a"},
            json={"decision": "approved"},
        ).status_code
        == 200
    )
    res = client.post(f"/workflows/{thr_id}/resume", headers={"Authorization": "Bearer tok_a"}, json={})
    assert res.status_code == 200
    assert res.json()["status"] == "completed"
    assert res.json()["state"]["commit_outcome"] == "executed"
    assert res.json()["state"]["ledger_delta_cents"] == 5000
    assert len(list_ledger_entries(db_path, "line_a")) == 1

    # 3. Duplicate resume after execution -> already_completed, still 1 ledger entry
    dup = client.post(f"/workflows/{thr_id}/resume", headers={"Authorization": "Bearer tok_a"}, json={})
    assert dup.status_code == 200
    assert dup.json()["state"]["commit_outcome"] == "already_completed"
    assert dup.json()["state"]["ledger_delta_cents"] == 0
    assert len(list_ledger_entries(db_path, "line_a")) == 1


def test_restart_checkpoint_loss_reports_checkpoint_lost_not_already_completed(tmp_path: Path) -> None:
    """Across process restart (new MemorySaver), resuming a non-terminal thread must return 409 checkpoint_lost."""
    db_path = tmp_path / "restart.sqlite"
    init_db(db_path)
    _seed_order(db_path, order_line_id="line_a", order_id="ord_a", damage_ratio_bp=5000, evidence_id="ev_a")

    t0 = datetime(2026, 11, 21, 12, 0, tzinfo=SHANGHAI_TZ)
    app1 = create_app(db_path, token_registry=_tokens(), clock=lambda: t0)
    client1 = TestClient(app1)

    start_resp = client1.post(
        "/workflows/refund",
        headers={"Authorization": "Bearer tok_a", "Idempotency-Key": "idem_restart"},
        json={
            "ticket_id": "tkt_restart",
            "order_id": "ord_a",
            "order_line_id": "line_a",
            "evidence_id": "ev_a",
        },
    )
    thr_id = start_resp.json()["thread_id"]
    app_id = start_resp.json()["interrupt_payload"]["application_id"]
    assert (
        client1.post(
            f"/applications/{app_id}/approve",
            headers={"Authorization": "Bearer tok_mgr_a"},
            json={"decision": "approved"},
        ).status_code
        == 200
    )

    # Simulate process restart: create a brand-new FastAPI app pointing at the same SQLite DB
    app2 = create_app(db_path, token_registry=_tokens(), clock=lambda: t0 + timedelta(minutes=1))
    client2 = TestClient(app2)
    res = client2.post(f"/workflows/{thr_id}/resume", headers={"Authorization": "Bearer tok_a"}, json={})
    assert res.status_code == 409
    body = res.json()
    assert body["status"] == "checkpoint_lost"
    assert body["state"]["commit_outcome"] == "checkpoint_lost"
    assert list_ledger_entries(db_path, "line_a") == []


def test_thread_id_hijack_and_owner_overwrite_blocked(tmp_path: Path) -> None:
    """Existing thread_id cannot be hijacked by another principal or duplicated; owner_user_id is immutable."""
    db_path = tmp_path / "hijack.sqlite"
    init_db(db_path)
    _seed_order(db_path, order_line_id="line_a", order_id="ord_a", owner_user_id="user_a", evidence_id="ev_a")
    _seed_order(db_path, order_line_id="line_b", order_id="ord_b", owner_user_id="user_b", evidence_id="ev_b")

    t0 = datetime(2026, 11, 21, 12, 0, tzinfo=SHANGHAI_TZ)
    runner = RefundWorkflowRunner(db_path)
    tokens = _tokens()

    runner.start(
        principal=tokens["tok_a"],
        thread_id="thr_fixed",
        ticket_id="tkt_a",
        idempotency_key="idem_a",
        order_id="ord_a",
        order_line_id="line_a",
        evidence_id="ev_a",
        now=t0,
    )

    # Foreign principal trying to start/overwrite same thread_id -> ForbiddenError
    with pytest.raises(ForbiddenError):
        runner.start(
            principal=tokens["tok_b"],
            thread_id="thr_fixed",
            ticket_id="tkt_b",
            idempotency_key="idem_b",
            order_id="ord_b",
            order_line_id="line_b",
            evidence_id="ev_b",
            now=t0,
        )

    # Same principal trying to start duplicate thread_id -> ConflictError
    with pytest.raises(ConflictError):
        runner.start(
            principal=tokens["tok_a"],
            thread_id="thr_fixed",
            ticket_id="tkt_a2",
            idempotency_key="idem_a2",
            order_id="ord_a",
            order_line_id="line_a",
            evidence_id="ev_a",
            now=t0,
        )

    # Low-level upsert_workflow_thread cannot overwrite bound owner_user_id
    upsert_workflow_thread(
        db_path,
        thread_id="thr_fixed",
        ticket_id="tkt_a",
        creator_principal_id="cs_bob",
        owner_user_id="user_b",
        application_id="app_evil",
        status="hijacked",
        now=t0,
    )
    meta = get_workflow_thread(db_path, "thr_fixed")
    assert meta is not None
    assert meta["owner_user_id"] == "user_a"
    assert meta["creator_principal_id"] == "cs_alice"

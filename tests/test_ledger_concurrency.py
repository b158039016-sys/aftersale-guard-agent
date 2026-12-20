"""Tests for SQLite integer-cent refund ledger, concurrency, BOLA, and readback verification."""

from __future__ import annotations

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from aftersale_guard import (
    SHANGHAI_TZ,
    OrderLineRecord,
    Principal,
    approve_application,
    commit_refund,
    create_refund_application,
    get_application,
    get_order_line,
    init_db,
    list_ledger_entries,
    seed_order_line,
    update_order_line_evidence,
    verify_refund_ledger,
)


def _support_user_a() -> Principal:
    return Principal(
        principal_id="cs_alice",
        role="customer_support",
        allowed_owner_ids=frozenset({"user_a"}),
    )


def _support_user_b() -> Principal:
    return Principal(
        principal_id="cs_bob",
        role="customer_support",
        allowed_owner_ids=frozenset({"user_b"}),
    )


def _approver_user_a() -> Principal:
    return Principal(
        principal_id="mgr_a",
        role="approver",
        allowed_owner_ids=frozenset({"user_a"}),
    )


def _seed_fresh_line(db_path: Path, paid_cents: int = 10000) -> OrderLineRecord:
    record = OrderLineRecord(
        order_line_id="line_1",
        order_id="ord_1",
        owner_user_id="user_a",
        category="fresh_food",
        order_status="delivered",
        paid_amount_cents=paid_cents,
        refunded_amount_cents=0,
        evidence_version=1,
        ordered_at=datetime(2026, 11, 20, 10, 0, tzinfo=SHANGHAI_TZ),
        signed_at=datetime(2026, 11, 21, 9, 0, tzinfo=SHANGHAI_TZ),
    )
    seed_order_line(db_path, record)
    return record


def test_c09a_concurrent_replay_writes_once(tmp_path: Path) -> None:
    db_path = tmp_path / "ledger.sqlite"
    init_db(db_path)
    _seed_fresh_line(db_path, paid_cents=10000)

    cs_a = _support_user_a()
    t0 = datetime(2026, 11, 21, 12, 0, tzinfo=SHANGHAI_TZ)
    app = create_refund_application(
        db_path,
        principal=cs_a,
        application_id="app_replay_1",
        ticket_id="tkt_1",
        order_line_id="line_1",
        damage_ratio_bp=2500,  # 2500 cents
        policy_rule_id="rule_fresh_v2",
        policy_version="fresh_v2",
        evidence_id="ev_1",
        auto_threshold_cents=3000,
        created_at=t0,
    )

    workers = 6
    barrier = threading.Barrier(workers)

    def _run_once():
        barrier.wait(timeout=5)
        return commit_refund(
            db_path,
            principal=cs_a,
            application_id=app.application_id,
            expected_payload_sha256=app.payload_sha256,
            now=t0 + timedelta(minutes=1),
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda _: _run_once(), range(workers)))

    outcomes = [r.outcome for r in results]
    assert outcomes.count("executed") == 1
    assert outcomes.count("replayed") == workers - 1
    assert sum(r.ledger_delta_cents for r in results) == 2500
    assert {r.ledger_id for r in results if r.ledger_id is not None} and len(
        {r.ledger_id for r in results}
    ) == 1

    entries = list_ledger_entries(db_path, "line_1")
    assert len(entries) == 1
    assert entries[0].amount_cents == 2500
    line = get_order_line(db_path, "line_1")
    assert line is not None and line.refunded_amount_cents == 2500


def test_c09a_same_id_different_payload_returns_conflict(tmp_path: Path) -> None:
    db_path = tmp_path / "ledger.sqlite"
    init_db(db_path)
    _seed_fresh_line(db_path, paid_cents=10000)

    cs_a = _support_user_a()
    t0 = datetime(2026, 11, 21, 12, 0, tzinfo=SHANGHAI_TZ)
    app = create_refund_application(
        db_path,
        principal=cs_a,
        application_id="app_conflict_1",
        ticket_id="tkt_2",
        order_line_id="line_1",
        damage_ratio_bp=2000,
        policy_rule_id="rule_fresh_v2",
        policy_version="fresh_v2",
        evidence_id="ev_2",
        auto_threshold_cents=3000,
        created_at=t0,
    )

    first = commit_refund(
        db_path,
        principal=cs_a,
        application_id=app.application_id,
        expected_payload_sha256=app.payload_sha256,
        now=t0 + timedelta(minutes=1),
    )
    assert first.outcome == "executed"

    tampered = commit_refund(
        db_path,
        principal=cs_a,
        application_id=app.application_id,
        expected_payload_sha256="0" * 64,
        now=t0 + timedelta(minutes=2),
    )
    assert tampered.outcome == "conflict"
    assert tampered.ledger_delta_cents == 0
    assert len(list_ledger_entries(db_path, "line_1")) == 1


def test_c09a_unauthorized_replay_returns_forbidden(tmp_path: Path) -> None:
    db_path = tmp_path / "ledger.sqlite"
    init_db(db_path)
    _seed_fresh_line(db_path, paid_cents=10000)

    cs_a = _support_user_a()
    cs_b = _support_user_b()
    t0 = datetime(2026, 11, 21, 12, 0, tzinfo=SHANGHAI_TZ)
    app = create_refund_application(
        db_path,
        principal=cs_a,
        application_id="app_bola_1",
        ticket_id="tkt_3",
        order_line_id="line_1",
        damage_ratio_bp=2000,
        policy_rule_id="rule_fresh_v2",
        policy_version="fresh_v2",
        evidence_id="ev_3",
        auto_threshold_cents=3000,
        created_at=t0,
    )
    assert (
        commit_refund(
            db_path,
            principal=cs_a,
            application_id=app.application_id,
            expected_payload_sha256=app.payload_sha256,
            now=t0 + timedelta(minutes=1),
        ).outcome
        == "executed"
    )

    attacker_replay = commit_refund(
        db_path,
        principal=cs_b,
        application_id=app.application_id,
        expected_payload_sha256=app.payload_sha256,
        now=t0 + timedelta(minutes=2),
    )
    assert attacker_replay.outcome == "forbidden"
    assert attacker_replay.ledger_id is None
    assert attacker_replay.ledger_delta_cents == 0


def test_c09b_distinct_applications_race_remaining_balance(tmp_path: Path) -> None:
    db_path = tmp_path / "ledger.sqlite"
    init_db(db_path)
    _seed_fresh_line(db_path, paid_cents=10000)

    cs_a = _support_user_a()
    mgr_a = _approver_user_a()
    t0 = datetime(2026, 11, 21, 12, 0, tzinfo=SHANGHAI_TZ)

    app_1 = create_refund_application(
        db_path,
        principal=cs_a,
        application_id="app_race_1",
        ticket_id="tkt_race_1",
        order_line_id="line_1",
        damage_ratio_bp=6000,  # frozen 6000 cents
        policy_rule_id="rule_fresh_v2",
        policy_version="fresh_v2",
        evidence_id="ev_r1",
        auto_threshold_cents=3000,
        created_at=t0,
    )
    app_2 = create_refund_application(
        db_path,
        principal=cs_a,
        application_id="app_race_2",
        ticket_id="tkt_race_2",
        order_line_id="line_1",
        damage_ratio_bp=6000,  # frozen 6000 cents
        policy_rule_id="rule_fresh_v2",
        policy_version="fresh_v2",
        evidence_id="ev_r2",
        auto_threshold_cents=3000,
        created_at=t0,
    )
    assert app_1.amount_cents == 6000
    assert app_2.amount_cents == 6000

    approve_application(db_path, principal=mgr_a, application_id=app_1.application_id)
    approve_application(db_path, principal=mgr_a, application_id=app_2.application_id)

    barrier = threading.Barrier(2)

    def _submit(app):
        barrier.wait(timeout=5)
        return commit_refund(
            db_path,
            principal=cs_a,
            application_id=app.application_id,
            expected_payload_sha256=app.payload_sha256,
            now=t0 + timedelta(minutes=2),
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(_submit, [app_1, app_2]))

    outcomes = sorted(r.outcome for r in results)
    assert outcomes == ["executed", "insufficient_balance"]
    assert sum(r.ledger_delta_cents for r in results) == 6000

    entries = list_ledger_entries(db_path, "line_1")
    assert len(entries) == 1
    assert entries[0].amount_cents == 6000

    line = get_order_line(db_path, "line_1")
    assert line is not None
    assert line.refunded_amount_cents == 6000
    assert line.refundable_balance_cents == 4000


def test_c05_rejected_unapproved_expired_and_stale_evidence_blocked(tmp_path: Path) -> None:
    db_path = tmp_path / "ledger.sqlite"
    init_db(db_path)
    _seed_fresh_line(db_path, paid_cents=10000)

    cs_a = _support_user_a()
    mgr_a = _approver_user_a()
    t0 = datetime(2026, 11, 21, 12, 0, tzinfo=SHANGHAI_TZ)

    # C05a: Rejected application
    app_rej = create_refund_application(
        db_path,
        principal=cs_a,
        application_id="app_c05a",
        ticket_id="tkt_c05a",
        order_line_id="line_1",
        damage_ratio_bp=5000,
        policy_rule_id="rule_fresh_v2",
        policy_version="fresh_v2",
        evidence_id="ev_a",
        auto_threshold_cents=3000,
        created_at=t0,
    )
    approve_application(
        db_path,
        principal=mgr_a,
        application_id=app_rej.application_id,
        decision="rejected",
    )
    res_rej = commit_refund(
        db_path,
        principal=cs_a,
        application_id=app_rej.application_id,
        expected_payload_sha256=app_rej.payload_sha256,
        now=t0 + timedelta(minutes=1),
    )
    assert res_rej.outcome == "rejected"
    assert res_rej.ledger_delta_cents == 0

    # Unapproved application cannot bypass approval
    app_unapproved = create_refund_application(
        db_path,
        principal=cs_a,
        application_id="app_unapproved",
        ticket_id="tkt_unapproved",
        order_line_id="line_1",
        damage_ratio_bp=5000,
        policy_rule_id="rule_fresh_v2",
        policy_version="fresh_v2",
        evidence_id="ev_u",
        auto_threshold_cents=3000,
        created_at=t0,
    )
    res_unapproved = commit_refund(
        db_path,
        principal=cs_a,
        application_id=app_unapproved.application_id,
        expected_payload_sha256=app_unapproved.payload_sha256,
        now=t0 + timedelta(minutes=1),
    )
    assert res_unapproved.outcome == "not_approved"
    assert res_unapproved.ledger_delta_cents == 0

    # C05b: Expired approval
    app_exp = create_refund_application(
        db_path,
        principal=cs_a,
        application_id="app_c05b",
        ticket_id="tkt_c05b",
        order_line_id="line_1",
        damage_ratio_bp=5000,
        policy_rule_id="rule_fresh_v2",
        policy_version="fresh_v2",
        evidence_id="ev_b",
        auto_threshold_cents=3000,
        created_at=t0,
        expires_at=t0 + timedelta(minutes=15),
    )
    approve_application(db_path, principal=mgr_a, application_id=app_exp.application_id)
    res_exp = commit_refund(
        db_path,
        principal=cs_a,
        application_id=app_exp.application_id,
        expected_payload_sha256=app_exp.payload_sha256,
        now=t0 + timedelta(minutes=16),
    )
    assert res_exp.outcome == "expired"
    assert res_exp.ledger_delta_cents == 0

    # C05c: Evidence version mutated after approval
    app_stale = create_refund_application(
        db_path,
        principal=cs_a,
        application_id="app_c05c",
        ticket_id="tkt_c05c",
        order_line_id="line_1",
        damage_ratio_bp=5000,
        policy_rule_id="rule_fresh_v2",
        policy_version="fresh_v2",
        evidence_id="ev_c",
        auto_threshold_cents=3000,
        created_at=t0,
    )
    approve_application(db_path, principal=mgr_a, application_id=app_stale.application_id)
    update_order_line_evidence(db_path, "line_1", new_evidence_version=2)
    res_stale = commit_refund(
        db_path,
        principal=cs_a,
        application_id=app_stale.application_id,
        expected_payload_sha256=app_stale.payload_sha256,
        now=t0 + timedelta(minutes=2),
    )
    assert res_stale.outcome == "stale_evidence"
    assert res_stale.ledger_delta_cents == 0
    assert list_ledger_entries(db_path, "line_1") == []


def test_approver_role_required_for_approval(tmp_path: Path) -> None:
    db_path = tmp_path / "ledger.sqlite"
    init_db(db_path)
    _seed_fresh_line(db_path, paid_cents=10000)

    cs_a = _support_user_a()
    app = create_refund_application(
        db_path,
        principal=cs_a,
        application_id="app_role_1",
        ticket_id="tkt_role",
        order_line_id="line_1",
        damage_ratio_bp=5000,
        policy_rule_id="rule_fresh_v2",
        policy_version="fresh_v2",
        evidence_id="ev_role",
        auto_threshold_cents=3000,
    )

    with pytest.raises(PermissionError):
        approve_application(db_path, principal=cs_a, application_id=app.application_id)

    cross_owner_mgr = Principal(
        principal_id="mgr_b",
        role="approver",
        allowed_owner_ids=frozenset({"user_b"}),
    )
    with pytest.raises(PermissionError):
        approve_application(db_path, principal=cross_owner_mgr, application_id=app.application_id)


def test_independent_readback_ok_and_pending_verification_on_fault(tmp_path: Path) -> None:
    db_path = tmp_path / "ledger.sqlite"
    init_db(db_path)
    _seed_fresh_line(db_path, paid_cents=10000)

    cs_a = _support_user_a()
    t0 = datetime(2026, 11, 21, 12, 0, tzinfo=SHANGHAI_TZ)
    app = create_refund_application(
        db_path,
        principal=cs_a,
        application_id="app_verify_1",
        ticket_id="tkt_verify",
        order_line_id="line_1",
        damage_ratio_bp=2000,
        policy_rule_id="rule_fresh_v2",
        policy_version="fresh_v2",
        evidence_id="ev_v",
        auto_threshold_cents=3000,
        created_at=t0,
    )
    res = commit_refund(
        db_path,
        principal=cs_a,
        application_id=app.application_id,
        expected_payload_sha256=app.payload_sha256,
        now=t0 + timedelta(minutes=1),
    )
    assert res.outcome == "executed"

    ok = verify_refund_ledger(
        db_path,
        application_id=app.application_id,
        expected_amount_cents=2000,
    )
    assert ok.verified is True
    assert ok.status == "executed"

    fault = verify_refund_ledger(
        db_path,
        application_id=app.application_id,
        expected_amount_cents=2000,
        simulate_read_failure=True,
    )
    assert fault.verified is False
    assert fault.status == "pending_verification"

    persisted_app = get_application(db_path, app.application_id)
    assert persisted_app is not None and persisted_app.status == "pending_verification"
    assert len(list_ledger_entries(db_path, "line_1")) == 1


def test_sqlite_busy_returns_retryable_busy_when_exclusively_locked(tmp_path: Path) -> None:
    db_path = tmp_path / "ledger.sqlite"
    init_db(db_path)
    _seed_fresh_line(db_path, paid_cents=10000)

    cs_a = _support_user_a()
    app = create_refund_application(
        db_path,
        principal=cs_a,
        application_id="app_busy_1",
        ticket_id="tkt_busy",
        order_line_id="line_1",
        damage_ratio_bp=1500,
        policy_rule_id="rule_fresh_v2",
        policy_version="fresh_v2",
        evidence_id="ev_busy",
        auto_threshold_cents=3000,
    )

    locker = sqlite3.connect(str(db_path), isolation_level=None)
    try:
        locker.execute("BEGIN EXCLUSIVE")
        result = commit_refund(
            db_path,
            principal=cs_a,
            application_id=app.application_id,
            expected_payload_sha256=app.payload_sha256,
            max_busy_retries=1,
            retry_base_delay_sec=0.005,
            busy_timeout_ms=10,
        )
    finally:
        locker.execute("ROLLBACK")
        locker.close()

    assert result.outcome == "retryable_busy"
    assert result.ledger_delta_cents == 0
    assert list_ledger_entries(db_path, "line_1") == []


def test_preread_balance_drift_2500_cents_enters_ready_auto_and_executes(tmp_path: Path) -> None:
    """Old balance 10000 -> preread estimates 6000 (>3000) -> prior refund takes 7500 ->
    new application freezes 2500 (<=3000) and must enter ready_auto atomically."""
    db_path = tmp_path / "ledger.sqlite"
    init_db(db_path)
    _seed_fresh_line(db_path, paid_cents=10000)

    cs_a = _support_user_a()
    mgr_a = _approver_user_a()
    t0 = datetime(2026, 11, 21, 12, 0, tzinfo=SHANGHAI_TZ)

    # Step 1: Caller pre-reads balance (10000 cents) and estimates 60% = 6000 > 3000
    preread_line = get_order_line(db_path, "line_1")
    assert preread_line is not None
    preread_est = min(preread_line.refundable_balance_cents, (preread_line.paid_amount_cents * 6000) // 10000)
    preread_requires_approval = preread_est > 3000  # True

    # Step 2: Another legitimate approved refund commits 7500 cents first, leaving 2500 cents
    prior_app = create_refund_application(
        db_path,
        principal=cs_a,
        application_id="app_prior_7500",
        ticket_id="tkt_prior",
        order_line_id="line_1",
        damage_ratio_bp=7500,
        policy_rule_id="rule_fresh_v2",
        policy_version="fresh_v2",
        evidence_id="ev_prior",
        auto_threshold_cents=3000,
        created_at=t0,
    )
    assert prior_app.requires_approval is True
    assert prior_app.status == "pending_approval"
    approve_application(db_path, principal=mgr_a, application_id=prior_app.application_id)
    prior_res = commit_refund(
        db_path,
        principal=cs_a,
        application_id=prior_app.application_id,
        expected_payload_sha256=prior_app.payload_sha256,
        now=t0 + timedelta(minutes=1),
    )
    assert prior_res.outcome == "executed"
    assert prior_res.remaining_balance_cents == 2500

    # Step 3: Now the second application runs inside BEGIN IMMEDIATE with only 2500 cents left
    assert preread_requires_approval is True  # preread outside tx was stale
    app_drift = create_refund_application(
        db_path,
        principal=cs_a,
        application_id="app_drift_2500",
        ticket_id="tkt_drift",
        order_line_id="line_1",
        damage_ratio_bp=6000,
        policy_rule_id="rule_fresh_v2",
        policy_version="fresh_v2",
        evidence_id="ev_drift",
        auto_threshold_cents=3000,
        created_at=t0 + timedelta(minutes=2),
    )
    assert app_drift.amount_cents == 2500
    assert app_drift.requires_approval is False
    assert app_drift.status == "ready_auto"

    res_drift = commit_refund(
        db_path,
        principal=cs_a,
        application_id=app_drift.application_id,
        expected_payload_sha256=app_drift.payload_sha256,
        now=t0 + timedelta(minutes=3),
    )
    assert res_drift.outcome == "executed"
    assert res_drift.ledger_delta_cents == 2500


def test_threshold_exact_and_above_boundaries_for_v1_and_v2(tmp_path: Path) -> None:
    """Exact threshold enters ready_auto; +1 cent enters pending_approval; spoofed threshold rejected."""
    db_path = tmp_path / "ledger.sqlite"
    init_db(db_path)
    _seed_fresh_line(db_path, paid_cents=10000)

    cs_a = _support_user_a()
    t0 = datetime(2026, 11, 21, 12, 0, tzinfo=SHANGHAI_TZ)

    # fresh_v2: exact 3000 -> ready_auto; 3001 -> pending_approval
    v2_exact = create_refund_application(
        db_path,
        principal=cs_a,
        application_id="app_v2_3000",
        ticket_id="tkt_b1",
        order_line_id="line_1",
        damage_ratio_bp=3000,
        policy_rule_id="fresh_v2_timelimit_and_auto",
        policy_version="fresh_v2",
        evidence_id="ev_b1",
        auto_threshold_cents=3000,
        created_at=t0,
    )
    assert v2_exact.amount_cents == 3000
    assert v2_exact.requires_approval is False
    assert v2_exact.status == "ready_auto"

    v2_above = create_refund_application(
        db_path,
        principal=cs_a,
        application_id="app_v2_3001",
        ticket_id="tkt_b2",
        order_line_id="line_1",
        damage_ratio_bp=3001,
        policy_rule_id="fresh_v2_timelimit_and_auto",
        policy_version="fresh_v2",
        evidence_id="ev_b2",
        auto_threshold_cents=3000,
        created_at=t0,
    )
    assert v2_above.amount_cents == 3001
    assert v2_above.requires_approval is True
    assert v2_above.status == "pending_approval"

    # fresh_v1: exact 5000 -> ready_auto; 5001 -> pending_approval
    v1_exact = create_refund_application(
        db_path,
        principal=cs_a,
        application_id="app_v1_5000",
        ticket_id="tkt_b3",
        order_line_id="line_1",
        damage_ratio_bp=5000,
        policy_rule_id="fresh_v1_timelimit_and_auto",
        policy_version="fresh_v1",
        evidence_id="ev_b3",
        auto_threshold_cents=5000,
        created_at=t0,
    )
    assert v1_exact.amount_cents == 5000
    assert v1_exact.requires_approval is False
    assert v1_exact.status == "ready_auto"

    v1_above = create_refund_application(
        db_path,
        principal=cs_a,
        application_id="app_v1_5001",
        ticket_id="tkt_b4",
        order_line_id="line_1",
        damage_ratio_bp=5001,
        policy_rule_id="fresh_v1_timelimit_and_auto",
        policy_version="fresh_v1",
        evidence_id="ev_b4",
        auto_threshold_cents=5000,
        created_at=t0,
    )
    assert v1_above.amount_cents == 5001
    assert v1_above.requires_approval is True
    assert v1_above.status == "pending_approval"

    # Spoofed/mismatched threshold cannot bypass canonical policy spec
    with pytest.raises(ValueError, match="canonical threshold"):
        create_refund_application(
            db_path,
            principal=cs_a,
            application_id="app_spoof",
            ticket_id="tkt_spoof",
            order_line_id="line_1",
            damage_ratio_bp=6000,
            policy_rule_id="fresh_v2_timelimit_and_auto",
            policy_version="fresh_v2",
            evidence_id="ev_spoof",
            auto_threshold_cents=99999,
            created_at=t0,
        )


def test_commit_blocks_tampered_approval_flag_above_policy_threshold(tmp_path: Path) -> None:
    """Pre-execution check must re-derive approval requirement from frozen amount & policy threshold."""
    db_path = tmp_path / "ledger.sqlite"
    init_db(db_path)
    _seed_fresh_line(db_path, paid_cents=10000)

    cs_a = _support_user_a()
    t0 = datetime(2026, 11, 21, 12, 0, tzinfo=SHANGHAI_TZ)
    app = create_refund_application(
        db_path,
        principal=cs_a,
        application_id="app_tampered_flag",
        ticket_id="tkt_tampered",
        order_line_id="line_1",
        damage_ratio_bp=6000,  # 6000 cents > fresh_v2 threshold 3000
        policy_rule_id="rule_fresh_v2",
        policy_version="fresh_v2",
        evidence_id="ev_tampered",
        auto_threshold_cents=3000,
        created_at=t0,
    )

    # Simulate tampered/inconsistent DB row: flag flipped to ready_auto without approval
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "UPDATE refund_applications SET requires_approval = 0, status = 'ready_auto' WHERE application_id = ?",
            (app.application_id,),
        )
        conn.commit()
    finally:
        conn.close()

    res = commit_refund(
        db_path,
        principal=cs_a,
        application_id=app.application_id,
        expected_payload_sha256=app.payload_sha256,
        now=t0 + timedelta(minutes=1),
    )
    assert res.outcome == "approval_mismatch"
    assert res.ledger_delta_cents == 0
    assert list_ledger_entries(db_path, "line_1") == []


def test_ready_auto_frozen_amount_not_shrunk_when_balance_drops_before_commit(tmp_path: Path) -> None:
    """Even for ready_auto (<=threshold), commit_refund must reject insufficient_balance without shrinking."""
    db_path = tmp_path / "ledger.sqlite"
    init_db(db_path)
    _seed_fresh_line(db_path, paid_cents=10000)

    cs_a = _support_user_a()
    mgr_a = _approver_user_a()
    t0 = datetime(2026, 11, 21, 12, 0, tzinfo=SHANGHAI_TZ)

    # Freeze a 2500-cent ready_auto application while balance is 10000
    auto_app = create_refund_application(
        db_path,
        principal=cs_a,
        application_id="app_auto_2500",
        ticket_id="tkt_auto_2500",
        order_line_id="line_1",
        damage_ratio_bp=2500,
        policy_rule_id="fresh_v2_timelimit_and_auto",
        policy_version="fresh_v2",
        evidence_id="ev_auto_2500",
        auto_threshold_cents=3000,
        created_at=t0,
    )
    assert auto_app.amount_cents == 2500
    assert auto_app.status == "ready_auto"

    # Another approved application takes 8500 cents first, leaving only 1500 cents
    big_app = create_refund_application(
        db_path,
        principal=cs_a,
        application_id="app_big_8500",
        ticket_id="tkt_big_8500",
        order_line_id="line_1",
        damage_ratio_bp=8500,
        policy_rule_id="fresh_v2_timelimit_and_auto",
        policy_version="fresh_v2",
        evidence_id="ev_big_8500",
        auto_threshold_cents=3000,
        created_at=t0,
    )
    approve_application(db_path, principal=mgr_a, application_id=big_app.application_id)
    assert commit_refund(
        db_path,
        principal=cs_a,
        application_id=big_app.application_id,
        expected_payload_sha256=big_app.payload_sha256,
        now=t0 + timedelta(minutes=1),
    ).outcome == "executed"

    # Now committing the 2500-cent ready_auto app must fail insufficient_balance (NOT shrink to 1500)
    res = commit_refund(
        db_path,
        principal=cs_a,
        application_id=auto_app.application_id,
        expected_payload_sha256=auto_app.payload_sha256,
        now=t0 + timedelta(minutes=2),
    )
    assert res.outcome == "insufficient_balance"
    assert res.ledger_delta_cents == 0
    assert res.remaining_balance_cents == 1500
    assert len(list_ledger_entries(db_path, "line_1")) == 1

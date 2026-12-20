"""SQLite integer-cent refund ledger with concurrency and BOLA guards."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path

from .models import (
    SHANGHAI_TZ,
    EvidenceRecord,
    IdempotentApplicationResult,
    LedgerEntryRecord,
    LedgerVerificationResult,
    OrderLineRecord,
    Principal,
    RefundApplicationRecord,
    RefundCommitResult,
)
from .policy import POLICY_SPECS

DEFAULT_ACTION = "order_line_partial_refund"
DEFAULT_APPROVAL_TTL_MINUTES = 15


def _lookup_policy_threshold_cents(policy_version: str) -> int | None:
    """Return canonical auto-approval threshold in cents for a registered policy version."""
    for spec in POLICY_SPECS:
        if spec.policy_version == policy_version:
            return spec.auto_approval_threshold_cents
    return None

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS order_lines (
    order_line_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL,
    owner_user_id TEXT NOT NULL,
    category TEXT NOT NULL,
    order_status TEXT NOT NULL,
    paid_amount_cents INTEGER NOT NULL CHECK (paid_amount_cents >= 0),
    refunded_amount_cents INTEGER NOT NULL DEFAULT 0 CHECK (
        refunded_amount_cents >= 0 AND refunded_amount_cents <= paid_amount_cents
    ),
    evidence_version INTEGER NOT NULL DEFAULT 1 CHECK (evidence_version >= 1),
    ordered_at TEXT NOT NULL,
    signed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS refund_applications (
    application_id TEXT PRIMARY KEY,
    ticket_id TEXT NOT NULL,
    order_line_id TEXT NOT NULL REFERENCES order_lines(order_line_id),
    action TEXT NOT NULL,
    amount_cents INTEGER NOT NULL CHECK (amount_cents > 0),
    policy_rule_id TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    evidence_id TEXT NOT NULL,
    evidence_version INTEGER NOT NULL CHECK (evidence_version >= 1),
    payload_sha256 TEXT NOT NULL,
    requires_approval INTEGER NOT NULL CHECK (requires_approval IN (0, 1)),
    status TEXT NOT NULL,
    approver_id TEXT,
    expires_at TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ledger_entries (
    ledger_id TEXT PRIMARY KEY,
    application_id TEXT NOT NULL UNIQUE REFERENCES refund_applications(application_id),
    order_line_id TEXT NOT NULL REFERENCES order_lines(order_line_id),
    amount_cents INTEGER NOT NULL CHECK (amount_cents > 0),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evidence_records (
    evidence_id TEXT PRIMARY KEY,
    order_line_id TEXT NOT NULL REFERENCES order_lines(order_line_id),
    evidence_type TEXT NOT NULL,
    verified INTEGER NOT NULL CHECK (verified IN (0, 1)),
    damage_ratio_bp INTEGER NOT NULL CHECK (damage_ratio_bp >= 0 AND damage_ratio_bp <= 10000),
    evidence_version INTEGER NOT NULL DEFAULT 1 CHECK (evidence_version >= 1)
);

CREATE TABLE IF NOT EXISTS ticket_submissions (
    ticket_id TEXT PRIMARY KEY,
    owner_user_id TEXT NOT NULL,
    order_id TEXT NOT NULL,
    order_line_id TEXT NOT NULL REFERENCES order_lines(order_line_id),
    first_valid_submitted_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS submission_idempotency (
    idempotency_key TEXT PRIMARY KEY,
    owner_user_id TEXT NOT NULL,
    request_fingerprint TEXT NOT NULL,
    application_id TEXT NOT NULL UNIQUE REFERENCES refund_applications(application_id),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS workflow_threads (
    thread_id TEXT PRIMARY KEY,
    ticket_id TEXT NOT NULL,
    creator_principal_id TEXT NOT NULL,
    owner_user_id TEXT,
    application_id TEXT,
    status TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS trace_events (
    trace_id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL,
    node_name TEXT NOT NULL,
    outcome TEXT NOT NULL,
    application_id TEXT,
    policy_version TEXT,
    amount_cents INTEGER,
    created_at TEXT NOT NULL
);
"""


def _ensure_shanghai_dt(dt: datetime) -> datetime:
    """Normalize a datetime to Asia/Shanghai timezone."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=SHANGHAI_TZ)
    return dt.astimezone(SHANGHAI_TZ)


def _format_dt(dt: datetime) -> str:
    """Serialize datetime as an ISO-8601 string in Asia/Shanghai."""
    return _ensure_shanghai_dt(dt).isoformat()


def _parse_dt(raw: str) -> datetime:
    """Parse an ISO-8601 string into an Asia/Shanghai datetime."""
    return _ensure_shanghai_dt(datetime.fromisoformat(raw))


def _now_shanghai(now: datetime | None) -> datetime:
    """Return normalized current or provided Asia/Shanghai timestamp."""
    if now is None:
        return datetime.now(SHANGHAI_TZ)
    return _ensure_shanghai_dt(now)


def _connect(db_path: str | Path, busy_timeout_ms: int = 500) -> sqlite3.Connection:
    """Open an independent SQLite connection with autocommit for manual transactions."""
    conn = sqlite3.connect(
        str(db_path),
        timeout=max(busy_timeout_ms, 1) / 1000.0,
        isolation_level=None,
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)};")
    return conn


def _is_busy_error(exc: sqlite3.OperationalError) -> bool:
    """Check whether a SQLite OperationalError indicates lock contention."""
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


def _row_to_order_line(row: sqlite3.Row) -> OrderLineRecord:
    return OrderLineRecord(
        order_line_id=row["order_line_id"],
        order_id=row["order_id"],
        owner_user_id=row["owner_user_id"],
        category=row["category"],
        order_status=row["order_status"],
        paid_amount_cents=row["paid_amount_cents"],
        refunded_amount_cents=row["refunded_amount_cents"],
        evidence_version=row["evidence_version"],
        ordered_at=_parse_dt(row["ordered_at"]),
        signed_at=_parse_dt(row["signed_at"]),
    )


def _row_to_application(row: sqlite3.Row) -> RefundApplicationRecord:
    return RefundApplicationRecord(
        application_id=row["application_id"],
        ticket_id=row["ticket_id"],
        order_line_id=row["order_line_id"],
        action=row["action"],
        amount_cents=row["amount_cents"],
        policy_rule_id=row["policy_rule_id"],
        policy_version=row["policy_version"],
        evidence_id=row["evidence_id"],
        evidence_version=row["evidence_version"],
        payload_sha256=row["payload_sha256"],
        requires_approval=bool(row["requires_approval"]),
        status=row["status"],
        approver_id=row["approver_id"],
        expires_at=_parse_dt(row["expires_at"]),
        created_at=_parse_dt(row["created_at"]),
    )


def compute_application_hash(
    *,
    application_id: str,
    ticket_id: str,
    order_line_id: str,
    action: str,
    amount_cents: int,
    policy_rule_id: str,
    policy_version: str,
    evidence_id: str,
    evidence_version: int,
    owner_user_id: str,
) -> str:
    """Compute canonical SHA256 digest binding immutable application attributes."""
    canonical = json.dumps(
        {
            "action": action,
            "amount_cents": amount_cents,
            "application_id": application_id,
            "evidence_id": evidence_id,
            "evidence_version": evidence_version,
            "order_line_id": order_line_id,
            "owner_user_id": owner_user_id,
            "policy_rule_id": policy_rule_id,
            "policy_version": policy_version,
            "ticket_id": ticket_id,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def init_db(db_path: str | Path) -> None:
    """Initialize SQLite schema and enable WAL mode for concurrent access."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = _connect(path, busy_timeout_ms=5000)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.executescript(SCHEMA_SQL)
    finally:
        conn.close()


def seed_order_line(db_path: str | Path, record: OrderLineRecord) -> None:
    """Insert or replace an order-line row for local demo or test fixtures."""
    conn = _connect(db_path, busy_timeout_ms=2000)
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """
            INSERT INTO order_lines (
                order_line_id, order_id, owner_user_id, category, order_status,
                paid_amount_cents, refunded_amount_cents, evidence_version,
                ordered_at, signed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.order_line_id,
                record.order_id,
                record.owner_user_id,
                record.category,
                record.order_status,
                record.paid_amount_cents,
                record.refunded_amount_cents,
                record.evidence_version,
                _format_dt(record.ordered_at),
                _format_dt(record.signed_at),
            ),
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def update_order_line_evidence(
    db_path: str | Path,
    order_line_id: str,
    new_evidence_version: int,
) -> None:
    """Bump evidence_version on an order line to simulate post-approval evidence changes."""
    conn = _connect(db_path, busy_timeout_ms=2000)
    try:
        conn.execute("BEGIN IMMEDIATE")
        cur = conn.execute(
            "UPDATE order_lines SET evidence_version = ? WHERE order_line_id = ?",
            (new_evidence_version, order_line_id),
        )
        if cur.rowcount == 0:
            raise KeyError(f"Unknown order_line_id: {order_line_id}")
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def get_order_line(db_path: str | Path, order_line_id: str) -> OrderLineRecord | None:
    """Fetch an order line by ID."""
    conn = _connect(db_path, busy_timeout_ms=2000)
    try:
        row = conn.execute(
            "SELECT * FROM order_lines WHERE order_line_id = ?",
            (order_line_id,),
        ).fetchone()
        return _row_to_order_line(row) if row is not None else None
    finally:
        conn.close()


def get_application(db_path: str | Path, application_id: str) -> RefundApplicationRecord | None:
    """Fetch a refund application by ID."""
    conn = _connect(db_path, busy_timeout_ms=2000)
    try:
        row = conn.execute(
            "SELECT * FROM refund_applications WHERE application_id = ?",
            (application_id,),
        ).fetchone()
        return _row_to_application(row) if row is not None else None
    finally:
        conn.close()


def list_ledger_entries(db_path: str | Path, order_line_id: str | None = None) -> list[LedgerEntryRecord]:
    """List simulated ledger entries, optionally filtered by order_line_id."""
    conn = _connect(db_path, busy_timeout_ms=2000)
    try:
        if order_line_id is None:
            rows = conn.execute("SELECT * FROM ledger_entries ORDER BY created_at, ledger_id").fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM ledger_entries WHERE order_line_id = ? ORDER BY created_at, ledger_id",
                (order_line_id,),
            ).fetchall()
        return [
            LedgerEntryRecord(
                ledger_id=r["ledger_id"],
                application_id=r["application_id"],
                order_line_id=r["order_line_id"],
                amount_cents=r["amount_cents"],
                created_at=_parse_dt(r["created_at"]),
            )
            for r in rows
        ]
    finally:
        conn.close()


def create_refund_application(
    db_path: str | Path,
    *,
    principal: Principal,
    application_id: str,
    ticket_id: str,
    order_line_id: str,
    damage_ratio_bp: int,
    policy_rule_id: str,
    policy_version: str,
    evidence_id: str,
    auto_threshold_cents: int,
    created_at: datetime | None = None,
    expires_at: datetime | None = None,
    action: str = DEFAULT_ACTION,
) -> RefundApplicationRecord:
    """Compute and freeze integer-cent refund amount and approval requirement atomically."""
    if not (0 <= damage_ratio_bp <= 10000):
        raise ValueError("damage_ratio_bp must be between 0 and 10000")
    if auto_threshold_cents < 0:
        raise ValueError("auto_threshold_cents must be non-negative")
    canonical_threshold = _lookup_policy_threshold_cents(policy_version)
    if canonical_threshold is None:
        raise ValueError(f"Unknown policy_version: {policy_version}")
    if auto_threshold_cents != canonical_threshold:
        raise ValueError(
            f"auto_threshold_cents ({auto_threshold_cents}) does not match "
            f"{policy_version} canonical threshold ({canonical_threshold})"
        )

    now_dt = _now_shanghai(created_at)
    exp_dt = _ensure_shanghai_dt(expires_at) if expires_at is not None else now_dt + timedelta(
        minutes=DEFAULT_APPROVAL_TTL_MINUTES
    )

    conn = _connect(db_path, busy_timeout_ms=2000)
    try:
        conn.execute("BEGIN IMMEDIATE")
        line_row = conn.execute(
            "SELECT * FROM order_lines WHERE order_line_id = ?",
            (order_line_id,),
        ).fetchone()
        if line_row is None:
            raise KeyError(f"Unknown order_line_id: {order_line_id}")

        line = _row_to_order_line(line_row)
        if not principal.can_access_owner(line.owner_user_id):
            raise PermissionError("Principal is not authorized for this order line")

        computed_cents = min(
            line.refundable_balance_cents,
            (line.paid_amount_cents * damage_ratio_bp) // 10000,
        )
        if computed_cents <= 0:
            raise ValueError("Computed refund amount must be greater than 0 cents")

        digest = compute_application_hash(
            application_id=application_id,
            ticket_id=ticket_id,
            order_line_id=order_line_id,
            action=action,
            amount_cents=computed_cents,
            policy_rule_id=policy_rule_id,
            policy_version=policy_version,
            evidence_id=evidence_id,
            evidence_version=line.evidence_version,
            owner_user_id=line.owner_user_id,
        )
        requires_approval = computed_cents > auto_threshold_cents
        status = "pending_approval" if requires_approval else "ready_auto"
        conn.execute(
            """
            INSERT INTO refund_applications (
                application_id, ticket_id, order_line_id, action, amount_cents,
                policy_rule_id, policy_version, evidence_id, evidence_version,
                payload_sha256, requires_approval, status, approver_id,
                expires_at, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
            """,
            (
                application_id,
                ticket_id,
                order_line_id,
                action,
                computed_cents,
                policy_rule_id,
                policy_version,
                evidence_id,
                line.evidence_version,
                digest,
                1 if requires_approval else 0,
                status,
                _format_dt(exp_dt),
                _format_dt(now_dt),
            ),
        )
        row = conn.execute(
            "SELECT * FROM refund_applications WHERE application_id = ?",
            (application_id,),
        ).fetchone()
        conn.execute("COMMIT")
        return _row_to_application(row)
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def approve_application(
    db_path: str | Path,
    *,
    principal: Principal,
    application_id: str,
    decision: str = "approved",
) -> RefundApplicationRecord:
    """Record an approver decision after enforcing approver role and object scope."""
    if principal.role != "approver":
        raise PermissionError("Only principals with role='approver' can approve or reject applications")
    if decision not in ("approved", "rejected"):
        raise ValueError("decision must be 'approved' or 'rejected'")

    conn = _connect(db_path, busy_timeout_ms=2000)
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            """
            SELECT a.*, o.owner_user_id
            FROM refund_applications a
            JOIN order_lines o ON a.order_line_id = o.order_line_id
            WHERE a.application_id = ?
            """,
            (application_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Unknown application_id: {application_id}")
        if not principal.can_access_owner(row["owner_user_id"]):
            raise PermissionError("Approver is not authorized for this order owner")
        if row["status"] != "pending_approval":
            raise ValueError(f"Application status '{row['status']}' cannot be decided")

        conn.execute(
            "UPDATE refund_applications SET status = ?, approver_id = ? WHERE application_id = ?",
            (decision, principal.principal_id, application_id),
        )
        updated = conn.execute(
            "SELECT * FROM refund_applications WHERE application_id = ?",
            (application_id,),
        ).fetchone()
        conn.execute("COMMIT")
        return _row_to_application(updated)
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def _commit_refund_in_tx(
    conn: sqlite3.Connection,
    *,
    principal: Principal,
    application_id: str,
    expected_payload_sha256: str,
    now_dt: datetime,
) -> RefundCommitResult:
    """Execute all authorization, consistency, replay, and ledger writes inside BEGIN IMMEDIATE."""
    app_row = conn.execute(
        "SELECT * FROM refund_applications WHERE application_id = ?",
        (application_id,),
    ).fetchone()
    if app_row is None:
        conn.execute("ROLLBACK")
        return RefundCommitResult(
            outcome="not_found",
            application_id=application_id,
            ledger_id=None,
            amount_cents=0,
            ledger_delta_cents=0,
            remaining_balance_cents=None,
            detail="Refund application does not exist",
        )

    app = _row_to_application(app_row)
    line_row = conn.execute(
        "SELECT * FROM order_lines WHERE order_line_id = ?",
        (app.order_line_id,),
    ).fetchone()
    line = _row_to_order_line(line_row)

    # 1. Object-level authorization (BOLA) check before exposing any state or replay result.
    if not principal.can_access_owner(line.owner_user_id):
        conn.execute("ROLLBACK")
        return RefundCommitResult(
            outcome="forbidden",
            application_id=application_id,
            ledger_id=None,
            amount_cents=0,
            ledger_delta_cents=0,
            remaining_balance_cents=None,
            detail="Principal is not authorized for this order line",
        )

    # 2. Canonical payload digest verification (also catches same-ID different-payload replay).
    recomputed_hash = compute_application_hash(
        application_id=app.application_id,
        ticket_id=app.ticket_id,
        order_line_id=app.order_line_id,
        action=app.action,
        amount_cents=app.amount_cents,
        policy_rule_id=app.policy_rule_id,
        policy_version=app.policy_version,
        evidence_id=app.evidence_id,
        evidence_version=app.evidence_version,
        owner_user_id=line.owner_user_id,
    )
    if expected_payload_sha256 != app.payload_sha256 or recomputed_hash != app.payload_sha256:
        conn.execute("ROLLBACK")
        return RefundCommitResult(
            outcome="conflict",
            application_id=application_id,
            ledger_id=None,
            amount_cents=app.amount_cents,
            ledger_delta_cents=0,
            remaining_balance_cents=line.refundable_balance_cents,
            detail="Payload SHA256 mismatch against immutable application",
        )

    # 3. Idempotent replay check (C09A).
    existing_ledger = conn.execute(
        "SELECT * FROM ledger_entries WHERE application_id = ?",
        (application_id,),
    ).fetchone()
    if existing_ledger is not None:
        conn.execute("ROLLBACK")
        return RefundCommitResult(
            outcome="replayed",
            application_id=application_id,
            ledger_id=existing_ledger["ledger_id"],
            amount_cents=existing_ledger["amount_cents"],
            ledger_delta_cents=0,
            remaining_balance_cents=line.refundable_balance_cents,
            detail="Application already committed; returning original ledger result",
        )

    # 4. Re-verify stored approval flag against frozen amount & canonical policy threshold,
    #    then enforce approval state before execution.
    canonical_threshold = _lookup_policy_threshold_cents(app.policy_version)
    if canonical_threshold is None:
        conn.execute("ROLLBACK")
        return RefundCommitResult(
            outcome="unknown_policy_version",
            application_id=application_id,
            ledger_id=None,
            amount_cents=app.amount_cents,
            ledger_delta_cents=0,
            remaining_balance_cents=line.refundable_balance_cents,
            detail=f"Unregistered policy_version '{app.policy_version}' on application",
        )
    expected_requires_approval = app.amount_cents > canonical_threshold
    if app.requires_approval != expected_requires_approval:
        conn.execute("ROLLBACK")
        return RefundCommitResult(
            outcome="approval_mismatch",
            application_id=application_id,
            ledger_id=None,
            amount_cents=app.amount_cents,
            ledger_delta_cents=0,
            remaining_balance_cents=line.refundable_balance_cents,
            detail=(
                f"Stored requires_approval={app.requires_approval} contradicts "
                f"frozen amount {app.amount_cents} vs {app.policy_version} threshold {canonical_threshold}"
            ),
        )

    if app.status == "rejected":
        conn.execute("ROLLBACK")
        return RefundCommitResult(
            outcome="rejected",
            application_id=application_id,
            ledger_id=None,
            amount_cents=app.amount_cents,
            ledger_delta_cents=0,
            remaining_balance_cents=line.refundable_balance_cents,
            detail="Application was rejected",
        )
    allowed_statuses = ("approved",) if expected_requires_approval else ("ready_auto", "approved")
    if app.status not in allowed_statuses:
        conn.execute("ROLLBACK")
        return RefundCommitResult(
            outcome="not_approved",
            application_id=application_id,
            ledger_id=None,
            amount_cents=app.amount_cents,
            ledger_delta_cents=0,
            remaining_balance_cents=line.refundable_balance_cents,
            detail=f"Application status '{app.status}' is not eligible for payout",
        )

    # 5. Expiration check (single P0 expires_at).
    if now_dt > app.expires_at:
        conn.execute(
            "UPDATE refund_applications SET status = 'expired' WHERE application_id = ?",
            (application_id,),
        )
        conn.execute("COMMIT")
        return RefundCommitResult(
            outcome="expired",
            application_id=application_id,
            ledger_id=None,
            amount_cents=app.amount_cents,
            ledger_delta_cents=0,
            remaining_balance_cents=line.refundable_balance_cents,
            detail="Application expired before execution",
        )

    # 6. Evidence version consistency check (C05c).
    if line.evidence_version != app.evidence_version:
        conn.execute("ROLLBACK")
        return RefundCommitResult(
            outcome="stale_evidence",
            application_id=application_id,
            ledger_id=None,
            amount_cents=app.amount_cents,
            ledger_delta_cents=0,
            remaining_balance_cents=line.refundable_balance_cents,
            detail="Order line evidence changed after application was prepared",
        )

    # 7. Remaining balance guard: verify frozen amount_cents without shrinking (C09B).
    remaining = line.refundable_balance_cents
    if app.amount_cents > remaining:
        conn.execute(
            "UPDATE refund_applications SET status = 'failed_insufficient_balance' WHERE application_id = ?",
            (application_id,),
        )
        conn.execute("COMMIT")
        return RefundCommitResult(
            outcome="insufficient_balance",
            application_id=application_id,
            ledger_id=None,
            amount_cents=app.amount_cents,
            ledger_delta_cents=0,
            remaining_balance_cents=remaining,
            detail="Insufficient refundable balance for frozen application amount",
        )

    # 8. Atomic ledger insert and order-line balance update.
    ledger_id = f"ldg_{uuid.uuid4().hex[:12]}"
    new_refunded = line.refunded_amount_cents + app.amount_cents
    conn.execute(
        """
        INSERT INTO ledger_entries (ledger_id, application_id, order_line_id, amount_cents, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (ledger_id, app.application_id, app.order_line_id, app.amount_cents, _format_dt(now_dt)),
    )
    conn.execute(
        "UPDATE order_lines SET refunded_amount_cents = ? WHERE order_line_id = ?",
        (new_refunded, app.order_line_id),
    )
    conn.execute(
        "UPDATE refund_applications SET status = 'executed' WHERE application_id = ?",
        (app.application_id,),
    )
    conn.execute("COMMIT")

    return RefundCommitResult(
        outcome="executed",
        application_id=app.application_id,
        ledger_id=ledger_id,
        amount_cents=app.amount_cents,
        ledger_delta_cents=app.amount_cents,
        remaining_balance_cents=line.paid_amount_cents - new_refunded,
        detail="Refund committed atomically",
    )


def commit_refund(
    db_path: str | Path,
    *,
    principal: Principal,
    application_id: str,
    expected_payload_sha256: str,
    now: datetime | None = None,
    max_busy_retries: int = 8,
    retry_base_delay_sec: float = 0.01,
    busy_timeout_ms: int = 500,
) -> RefundCommitResult:
    """Commit a frozen refund application using SQLite BEGIN IMMEDIATE and bounded busy retries."""
    now_dt = _now_shanghai(now)

    for attempt in range(max_busy_retries + 1):
        conn = _connect(db_path, busy_timeout_ms=busy_timeout_ms)
        in_tx = False
        try:
            conn.execute("BEGIN IMMEDIATE")
            in_tx = True
            return _commit_refund_in_tx(
                conn,
                principal=principal,
                application_id=application_id,
                expected_payload_sha256=expected_payload_sha256,
                now_dt=now_dt,
            )
        except sqlite3.OperationalError as exc:
            if in_tx:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
            if _is_busy_error(exc) and attempt < max_busy_retries:
                time.sleep(retry_base_delay_sec * (attempt + 1))
                continue
            if _is_busy_error(exc):
                return RefundCommitResult(
                    outcome="retryable_busy",
                    application_id=application_id,
                    ledger_id=None,
                    amount_cents=0,
                    ledger_delta_cents=0,
                    remaining_balance_cents=None,
                    detail="SQLite write lock contention persisted after bounded retries",
                )
            raise
        except Exception:
            if in_tx:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
            raise
        finally:
            conn.close()

    return RefundCommitResult(
        outcome="retryable_busy",
        application_id=application_id,
        ledger_id=None,
        amount_cents=0,
        ledger_delta_cents=0,
        remaining_balance_cents=None,
        detail="SQLite write lock contention persisted",
    )


def verify_refund_ledger(
    db_path: str | Path,
    *,
    application_id: str,
    expected_amount_cents: int,
    simulate_read_failure: bool = False,
) -> LedgerVerificationResult:
    """Explicit post-commit ledger verification using a fresh independent connection.

    If verification fails or readback errors out, mark the application as
    'pending_verification' without mutating ledger entries or issuing a duplicate refund.
    """
    conn = _connect(db_path, busy_timeout_ms=2000)
    try:
        if simulate_read_failure:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "UPDATE refund_applications SET status = 'pending_verification' WHERE application_id = ?",
                (application_id,),
            )
            conn.execute("COMMIT")
            return LedgerVerificationResult(
                verified=False,
                application_id=application_id,
                ledger_id=None,
                status="pending_verification",
                detail="Ledger readback failed; marked pending_verification for query-only follow-up",
            )

        entry = conn.execute(
            "SELECT * FROM ledger_entries WHERE application_id = ?",
            (application_id,),
        ).fetchone()
        if entry is None or entry["amount_cents"] != expected_amount_cents:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "UPDATE refund_applications SET status = 'pending_verification' WHERE application_id = ?",
                (application_id,),
            )
            conn.execute("COMMIT")
            return LedgerVerificationResult(
                verified=False,
                application_id=application_id,
                ledger_id=entry["ledger_id"] if entry is not None else None,
                status="pending_verification",
                detail="Ledger entry missing or amount mismatch; marked pending_verification",
            )

        line = conn.execute(
            "SELECT paid_amount_cents, refunded_amount_cents FROM order_lines WHERE order_line_id = ?",
            (entry["order_line_id"],),
        ).fetchone()
        sum_row = conn.execute(
            "SELECT COALESCE(SUM(amount_cents), 0) AS total_refunded FROM ledger_entries WHERE order_line_id = ?",
            (entry["order_line_id"],),
        ).fetchone()

        consistent = (
            line is not None
            and line["refunded_amount_cents"] == sum_row["total_refunded"]
            and line["refunded_amount_cents"] <= line["paid_amount_cents"]
        )
        if not consistent:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "UPDATE refund_applications SET status = 'pending_verification' WHERE application_id = ?",
                (application_id,),
            )
            conn.execute("COMMIT")
            return LedgerVerificationResult(
                verified=False,
                application_id=application_id,
                ledger_id=entry["ledger_id"],
                status="pending_verification",
                detail="Order line balance inconsistent with ledger sum; marked pending_verification",
            )

        return LedgerVerificationResult(
            verified=True,
            application_id=application_id,
            ledger_id=entry["ledger_id"],
            status="executed",
            detail="Independent ledger readback verified",
        )
    finally:
        conn.close()


def _row_to_evidence(row: sqlite3.Row) -> EvidenceRecord:
    return EvidenceRecord(
        evidence_id=row["evidence_id"],
        order_line_id=row["order_line_id"],
        evidence_type=row["evidence_type"],
        verified=bool(row["verified"]),
        damage_ratio_bp=row["damage_ratio_bp"],
        evidence_version=row["evidence_version"],
    )


def seed_evidence_record(db_path: str | Path, record: EvidenceRecord) -> None:
    """Insert or replace a server-side trusted evidence record for an order line."""
    conn = _connect(db_path, busy_timeout_ms=2000)
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """
            INSERT OR REPLACE INTO evidence_records (
                evidence_id, order_line_id, evidence_type, verified,
                damage_ratio_bp, evidence_version
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                record.evidence_id,
                record.order_line_id,
                record.evidence_type,
                1 if record.verified else 0,
                record.damage_ratio_bp,
                record.evidence_version,
            ),
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def get_evidence_record(db_path: str | Path, evidence_id: str) -> EvidenceRecord | None:
    """Fetch a trusted evidence record by evidence_id."""
    conn = _connect(db_path, busy_timeout_ms=2000)
    try:
        row = conn.execute(
            "SELECT * FROM evidence_records WHERE evidence_id = ?",
            (evidence_id,),
        ).fetchone()
        return _row_to_evidence(row) if row is not None else None
    finally:
        conn.close()


def get_latest_evidence_for_order_line(db_path: str | Path, order_line_id: str) -> EvidenceRecord | None:
    """Fetch the latest-version evidence record associated with an order line."""
    conn = _connect(db_path, busy_timeout_ms=2000)
    try:
        row = conn.execute(
            """
            SELECT * FROM evidence_records
            WHERE order_line_id = ?
            ORDER BY evidence_version DESC, evidence_id DESC
            LIMIT 1
            """,
            (order_line_id,),
        ).fetchone()
        return _row_to_evidence(row) if row is not None else None
    finally:
        conn.close()


def list_applications_for_order_line(
    db_path: str | Path,
    order_line_id: str | None = None,
) -> list[RefundApplicationRecord]:
    """List refund applications, optionally filtered by order_line_id."""
    conn = _connect(db_path, busy_timeout_ms=2000)
    try:
        if order_line_id is None:
            rows = conn.execute(
                "SELECT * FROM refund_applications ORDER BY created_at, application_id"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM refund_applications WHERE order_line_id = ? ORDER BY created_at, application_id",
                (order_line_id,),
            ).fetchall()
        return [_row_to_application(r) for r in rows]
    finally:
        conn.close()


def record_or_get_first_valid_submitted_at(
    db_path: str | Path,
    *,
    principal: Principal,
    ticket_id: str,
    order_id: str,
    order_line_id: str,
    now: datetime,
) -> datetime:
    """Persist first_valid_submitted_at ONCE when order_id & order_line_id are complete.

    Subsequent retries, approvals, or resumes for the same ticket_id reuse the original timestamp.
    """
    now_dt = _now_shanghai(now)
    conn = _connect(db_path, busy_timeout_ms=2000)
    try:
        conn.execute("BEGIN IMMEDIATE")
        line_row = conn.execute(
            "SELECT * FROM order_lines WHERE order_line_id = ?",
            (order_line_id,),
        ).fetchone()
        if line_row is None:
            raise KeyError(f"Unknown order_line_id: {order_line_id}")
        line = _row_to_order_line(line_row)
        if not principal.can_access_owner(line.owner_user_id):
            raise PermissionError("Principal is not authorized for this order line")
        if line.order_id != order_id:
            raise ValueError(f"order_id '{order_id}' does not match order_line_id '{order_line_id}'")

        existing = conn.execute(
            "SELECT * FROM ticket_submissions WHERE ticket_id = ?",
            (ticket_id,),
        ).fetchone()
        if existing is not None:
            if not principal.can_access_owner(existing["owner_user_id"]):
                raise PermissionError("Principal is not authorized for this ticket")
            conn.execute("COMMIT")
            return _parse_dt(existing["first_valid_submitted_at"])

        conn.execute(
            """
            INSERT INTO ticket_submissions (
                ticket_id, owner_user_id, order_id, order_line_id, first_valid_submitted_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (ticket_id, line.owner_user_id, order_id, order_line_id, _format_dt(now_dt)),
        )
        conn.execute("COMMIT")
        return now_dt
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def compute_submission_fingerprint(
    *,
    ticket_id: str,
    order_id: str,
    order_line_id: str,
    evidence_id: str,
    action: str = DEFAULT_ACTION,
) -> str:
    """Compute a deterministic fingerprint strictly from client business inputs.

    Mutable server state (balances, computed refund amounts, wall-clock timestamps) is excluded.
    """
    canonical = json.dumps(
        {
            "action": action,
            "evidence_id": evidence_id,
            "order_id": order_id,
            "order_line_id": order_line_id,
            "ticket_id": ticket_id,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def lookup_idempotent_application(
    db_path: str | Path,
    *,
    principal: Principal,
    idempotency_key: str,
    request_fingerprint: str,
) -> IdempotentApplicationResult | None:
    """Check whether an idempotency_key already maps to an application (BOLA-first)."""
    conn = _connect(db_path, busy_timeout_ms=2000)
    try:
        row = conn.execute(
            "SELECT * FROM submission_idempotency WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if row is None:
            return None
        if not principal.can_access_owner(row["owner_user_id"]):
            return IdempotentApplicationResult(
                outcome="forbidden",
                application=None,
                idempotency_key=idempotency_key,
                detail="Principal is not authorized for this idempotency key",
            )
        if row["request_fingerprint"] != request_fingerprint:
            return IdempotentApplicationResult(
                outcome="conflict",
                application=None,
                idempotency_key=idempotency_key,
                detail="Idempotency key already used with different request parameters",
            )
        app_row = conn.execute(
            "SELECT * FROM refund_applications WHERE application_id = ?",
            (row["application_id"],),
        ).fetchone()
        return IdempotentApplicationResult(
            outcome="replayed",
            application=_row_to_application(app_row) if app_row is not None else None,
            idempotency_key=idempotency_key,
            detail="Replayed existing refund application for idempotency key",
        )
    finally:
        conn.close()


def create_refund_application_idempotent(
    db_path: str | Path,
    *,
    principal: Principal,
    idempotency_key: str,
    request_fingerprint: str,
    ticket_id: str,
    order_line_id: str,
    evidence_id: str,
    expected_evidence_version: int,
    policy_rule_id: str,
    policy_version: str,
    auto_threshold_cents: int,
    created_at: datetime | None = None,
    expires_at: datetime | None = None,
    action: str = DEFAULT_ACTION,
    max_busy_retries: int = 8,
    retry_base_delay_sec: float = 0.01,
    busy_timeout_ms: int = 1000,
) -> IdempotentApplicationResult:
    """Atomically create (or idempotently replay) a refund application in ONE BEGIN IMMEDIATE tx.

    Enforces inside the same write transaction:
    1. BOLA object authorization (both on target order line and any existing idempotency mapping);
    2. Explicit idempotency_key deduplication (same fingerprint -> replay; different -> conflict);
    3. Trusted evidence lookup & version match against order_lines.evidence_version (prevents TOCTOU);
    4. Atomic integer-cent freeze + approval threshold calculation + UNIQUE idempotency insert.
    """
    if not idempotency_key.strip():
        raise ValueError("idempotency_key must be non-empty")
    if auto_threshold_cents < 0:
        raise ValueError("auto_threshold_cents must be non-negative")
    canonical_threshold = _lookup_policy_threshold_cents(policy_version)
    if canonical_threshold is None:
        raise ValueError(f"Unknown policy_version: {policy_version}")
    if auto_threshold_cents != canonical_threshold:
        raise ValueError(
            f"auto_threshold_cents ({auto_threshold_cents}) does not match "
            f"{policy_version} canonical threshold ({canonical_threshold})"
        )

    now_dt = _now_shanghai(created_at)
    exp_dt = _ensure_shanghai_dt(expires_at) if expires_at is not None else now_dt + timedelta(
        minutes=DEFAULT_APPROVAL_TTL_MINUTES
    )

    for attempt in range(max_busy_retries + 1):
        conn = _connect(db_path, busy_timeout_ms=busy_timeout_ms)
        try:
            conn.execute("BEGIN IMMEDIATE")

            line_row = conn.execute(
                "SELECT * FROM order_lines WHERE order_line_id = ?",
                (order_line_id,),
            ).fetchone()
            if line_row is None:
                conn.execute("ROLLBACK")
                raise KeyError(f"Unknown order_line_id: {order_line_id}")
            line = _row_to_order_line(line_row)

            # 1. Object-level BOLA check before exposing or mutating anything
            if not principal.can_access_owner(line.owner_user_id):
                conn.execute("ROLLBACK")
                return IdempotentApplicationResult(
                    outcome="forbidden",
                    application=None,
                    idempotency_key=idempotency_key,
                    detail="Principal is not authorized for this order line",
                )

            # 2. Check existing idempotency_key atomically inside write lock
            existing_idem = conn.execute(
                "SELECT * FROM submission_idempotency WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing_idem is not None:
                if not principal.can_access_owner(existing_idem["owner_user_id"]):
                    conn.execute("ROLLBACK")
                    return IdempotentApplicationResult(
                        outcome="forbidden",
                        application=None,
                        idempotency_key=idempotency_key,
                        detail="Principal is not authorized for this idempotency key",
                    )
                if existing_idem["request_fingerprint"] != request_fingerprint:
                    conn.execute("ROLLBACK")
                    return IdempotentApplicationResult(
                        outcome="conflict",
                        application=None,
                        idempotency_key=idempotency_key,
                        detail="Idempotency key already used with different request parameters",
                    )
                app_row = conn.execute(
                    "SELECT * FROM refund_applications WHERE application_id = ?",
                    (existing_idem["application_id"],),
                ).fetchone()
                conn.execute("COMMIT")
                return IdempotentApplicationResult(
                    outcome="replayed",
                    application=_row_to_application(app_row),
                    idempotency_key=idempotency_key,
                    detail="Replayed existing refund application for idempotency key",
                )

            # 3. Verify trusted evidence & version consistency inside the same transaction
            ev_row = conn.execute(
                "SELECT * FROM evidence_records WHERE evidence_id = ?",
                (evidence_id,),
            ).fetchone()
            if (
                ev_row is None
                or ev_row["order_line_id"] != order_line_id
                or not bool(ev_row["verified"])
                or ev_row["evidence_version"] != line.evidence_version
                or line.evidence_version != expected_evidence_version
            ):
                conn.execute("ROLLBACK")
                return IdempotentApplicationResult(
                    outcome="stale_evidence",
                    application=None,
                    idempotency_key=idempotency_key,
                    detail=(
                        f"Evidence '{evidence_id}' version mismatch or unverified inside transaction "
                        f"(expected v{expected_evidence_version}, order_line v{line.evidence_version})"
                    ),
                )

            damage_ratio_bp = int(ev_row["damage_ratio_bp"])
            computed_cents = min(
                line.refundable_balance_cents,
                (line.paid_amount_cents * damage_ratio_bp) // 10000,
            )
            if computed_cents <= 0:
                conn.execute("ROLLBACK")
                raise ValueError("Computed refund amount must be greater than 0 cents")

            application_id = f"app_{uuid.uuid4().hex[:12]}"
            digest = compute_application_hash(
                application_id=application_id,
                ticket_id=ticket_id,
                order_line_id=order_line_id,
                action=action,
                amount_cents=computed_cents,
                policy_rule_id=policy_rule_id,
                policy_version=policy_version,
                evidence_id=evidence_id,
                evidence_version=line.evidence_version,
                owner_user_id=line.owner_user_id,
            )
            requires_approval = computed_cents > auto_threshold_cents
            status = "pending_approval" if requires_approval else "ready_auto"

            conn.execute(
                """
                INSERT INTO refund_applications (
                    application_id, ticket_id, order_line_id, action, amount_cents,
                    policy_rule_id, policy_version, evidence_id, evidence_version,
                    payload_sha256, requires_approval, status, approver_id,
                    expires_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
                """,
                (
                    application_id,
                    ticket_id,
                    order_line_id,
                    action,
                    computed_cents,
                    policy_rule_id,
                    policy_version,
                    evidence_id,
                    line.evidence_version,
                    digest,
                    1 if requires_approval else 0,
                    status,
                    _format_dt(exp_dt),
                    _format_dt(now_dt),
                ),
            )
            conn.execute(
                """
                INSERT INTO submission_idempotency (
                    idempotency_key, owner_user_id, request_fingerprint, application_id, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    idempotency_key,
                    line.owner_user_id,
                    request_fingerprint,
                    application_id,
                    _format_dt(now_dt),
                ),
            )
            row = conn.execute(
                "SELECT * FROM refund_applications WHERE application_id = ?",
                (application_id,),
            ).fetchone()
            conn.execute("COMMIT")
            return IdempotentApplicationResult(
                outcome="created",
                application=_row_to_application(row),
                idempotency_key=idempotency_key,
                detail="Created refund application atomically",
            )
        except sqlite3.OperationalError as exc:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            if _is_busy_error(exc) and attempt < max_busy_retries:
                time.sleep(retry_base_delay_sec * (2**attempt))
                continue
            raise
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    raise RuntimeError("Exceeded max_busy_retries while creating idempotent refund application")


def upsert_workflow_thread(
    db_path: str | Path,
    *,
    thread_id: str,
    ticket_id: str,
    creator_principal_id: str,
    owner_user_id: str | None,
    application_id: str | None,
    status: str,
    now: datetime | None = None,
) -> None:
    """Persist or update workflow thread ownership metadata for BOLA enforcement."""
    now_dt = _now_shanghai(now)
    conn = _connect(db_path, busy_timeout_ms=2000)
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """
            INSERT INTO workflow_threads (
                thread_id, ticket_id, creator_principal_id, owner_user_id,
                application_id, status, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(thread_id) DO UPDATE SET
                owner_user_id = COALESCE(workflow_threads.owner_user_id, excluded.owner_user_id),
                application_id = COALESCE(workflow_threads.application_id, excluded.application_id),
                status = excluded.status,
                updated_at = excluded.updated_at
            """,
            (
                thread_id,
                ticket_id,
                creator_principal_id,
                owner_user_id,
                application_id,
                status,
                _format_dt(now_dt),
            ),
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def get_workflow_thread(db_path: str | Path, thread_id: str) -> dict | None:
    """Fetch workflow thread ownership metadata."""
    conn = _connect(db_path, busy_timeout_ms=2000)
    try:
        row = conn.execute(
            "SELECT * FROM workflow_threads WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
        return dict(row) if row is not None else None
    finally:
        conn.close()


def append_trace_event(
    db_path: str | Path,
    *,
    thread_id: str,
    node_name: str,
    outcome: str,
    application_id: str | None = None,
    policy_version: str | None = None,
    amount_cents: int | None = None,
    now: datetime | None = None,
) -> str:
    """Append a whitelist-only sanitized trace event (never stores raw user remarks or PII)."""
    now_dt = _now_shanghai(now)
    trace_id = f"trc_{uuid.uuid4().hex[:12]}"
    conn = _connect(db_path, busy_timeout_ms=2000)
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """
            INSERT INTO trace_events (
                trace_id, thread_id, node_name, outcome,
                application_id, policy_version, amount_cents, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trace_id,
                thread_id,
                node_name,
                outcome,
                application_id,
                policy_version,
                amount_cents,
                _format_dt(now_dt),
            ),
        )
        conn.execute("COMMIT")
        return trace_id
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def list_trace_events(db_path: str | Path, thread_id: str) -> list[dict]:
    """List sanitized whitelist trace events for a workflow thread."""
    conn = _connect(db_path, busy_timeout_ms=2000)
    try:
        rows = conn.execute(
            "SELECT * FROM trace_events WHERE thread_id = ? ORDER BY rowid ASC",
            (thread_id,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()

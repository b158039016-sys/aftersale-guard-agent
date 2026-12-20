"""Domain models for AfterSaleGuard P0."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from zoneinfo import ZoneInfo

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")

PrincipalRole = Literal["customer_support", "approver"]
ApplicationStatus = Literal[
    "ready_auto",
    "pending_approval",
    "approved",
    "rejected",
    "executed",
    "pending_verification",
    "expired",
    "failed_insufficient_balance",
]


@dataclass(frozen=True)
class Principal:
    """Server-resolved identity and object access scope mapped from a Bearer token."""

    principal_id: str
    role: PrincipalRole
    allowed_owner_ids: frozenset[str]

    def can_access_owner(self, owner_user_id: str) -> bool:
        """Return whether this principal is authorized for the target owner."""
        return owner_user_id in self.allowed_owner_ids


@dataclass(frozen=True)
class OrderLineRecord:
    """Persisted order-line state with integer-cent payment and refund totals."""

    order_line_id: str
    order_id: str
    owner_user_id: str
    category: str
    order_status: str
    paid_amount_cents: int
    refunded_amount_cents: int
    evidence_version: int
    ordered_at: datetime
    signed_at: datetime

    @property
    def refundable_balance_cents(self) -> int:
        """Return remaining refundable amount in integer cents."""
        return self.paid_amount_cents - self.refunded_amount_cents


@dataclass(frozen=True)
class RefundApplicationRecord:
    """Immutable normalized refund application created by server-side rules."""

    application_id: str
    ticket_id: str
    order_line_id: str
    action: str
    amount_cents: int
    policy_rule_id: str
    policy_version: str
    evidence_id: str
    evidence_version: int
    payload_sha256: str
    requires_approval: bool
    status: str
    approver_id: str | None
    expires_at: datetime
    created_at: datetime


@dataclass(frozen=True)
class LedgerEntryRecord:
    """Immutable simulated ledger row."""

    ledger_id: str
    application_id: str
    order_line_id: str
    amount_cents: int
    created_at: datetime


@dataclass(frozen=True)
class RefundCommitResult:
    """Outcome of executing a refund application inside a SQLite transaction."""

    outcome: str
    application_id: str
    ledger_id: str | None
    amount_cents: int
    ledger_delta_cents: int
    remaining_balance_cents: int | None
    detail: str


@dataclass(frozen=True)
class LedgerVerificationResult:
    """Outcome of the explicit post-commit ledger readback node."""

    verified: bool
    application_id: str
    ledger_id: str | None
    status: str
    detail: str


EvidenceType = Literal["photo_spoiled", "photo_damaged", "none"]
PolicyDecisionKind = Literal["auto_refund", "require_approval", "reject", "escalate_human"]


@dataclass(frozen=True)
class EvidenceRecord:
    """Server-side trusted evidence record bound to an order line and evidence version."""

    evidence_id: str
    order_line_id: str
    evidence_type: EvidenceType
    verified: bool
    damage_ratio_bp: int
    evidence_version: int = 1


@dataclass(frozen=True)
class PolicyDecision:
    """Deterministic eligibility and compound-split adjudication result."""

    eligible: bool
    decision: PolicyDecisionKind
    policy_version: str | None
    policy_rule_id: str | None
    auto_threshold_cents: int | None
    estimated_refund_cents: int
    reason_code: str
    detail: str
    extra_claims_escalated: tuple[str, ...] = ()


@dataclass(frozen=True)
class IdempotentApplicationResult:
    """Outcome of creating or replaying a refund application with an explicit idempotency key."""

    outcome: Literal["created", "replayed", "conflict", "forbidden", "stale_evidence"]
    application: RefundApplicationRecord | None
    idempotency_key: str
    detail: str

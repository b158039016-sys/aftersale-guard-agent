"""Service layer owning BOLA enforcement, first_valid_submitted_at, and idempotent submissions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .ledger import (
    compute_submission_fingerprint,
    create_refund_application_idempotent,
    get_evidence_record,
    get_latest_evidence_for_order_line,
    get_order_line,
    lookup_idempotent_application,
    record_or_get_first_valid_submitted_at,
)
from .models import (
    SHANGHAI_TZ,
    EvidenceRecord,
    OrderLineRecord,
    PolicyDecision,
    Principal,
    RefundApplicationRecord,
)
from .policy import detect_extra_claims, evaluate_refund_eligibility


class ForbiddenError(PermissionError):
    """Raised when Bearer auth fails or object-level BOLA denies access (HTTP 403)."""


class NotFoundError(KeyError):
    """Raised when a target domain record does not exist (HTTP 404)."""


class ConflictError(ValueError):
    """Raised on idempotency fingerprint mismatch or stale evidence version (HTTP 409)."""


class BadRequestError(ValueError):
    """Raised on malformed/missing business parameters (HTTP 400)."""


@dataclass(frozen=True)
class OrderSummaryView:
    order_line: OrderLineRecord
    latest_evidence: EvidenceRecord | None


@dataclass(frozen=True)
class ConsultResult:
    order_line_id: str
    decision: PolicyDecision
    extra_claims_escalated: tuple[str, ...]
    writes_performed: int = 0


@dataclass(frozen=True)
class SubmitApplicationResult:
    outcome: str  # "created" | "replayed" | "rejected" | "escalated_human"
    decision: PolicyDecision | None
    application: RefundApplicationRecord | None
    extra_claims_escalated: tuple[str, ...]
    first_valid_submitted_at: datetime | None
    detail: str


class AfterSaleService:
    """Synchronous domain service backing HTTP API and Agent tool/workflow layers."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)

    def get_order_summary(self, principal: Principal, order_line_id: str) -> OrderSummaryView:
        line = get_order_line(self.db_path, order_line_id)
        if line is None:
            raise NotFoundError(f"Unknown order_line_id: {order_line_id}")
        if not principal.can_access_owner(line.owner_user_id):
            raise ForbiddenError("Principal is not authorized to view this order line")
        latest_ev = get_latest_evidence_for_order_line(self.db_path, order_line_id)
        return OrderSummaryView(order_line=line, latest_evidence=latest_ev)

    def consult_order_refund(
        self,
        principal: Principal,
        *,
        order_line_id: str,
        user_message: str = "",
        now: datetime | None = None,
    ) -> ConsultResult:
        """Read-only order consultation & dry-run eligibility check; performs ZERO DB writes."""
        summary = self.get_order_summary(principal, order_line_id)
        now_dt = (now or datetime.now(SHANGHAI_TZ)).astimezone(SHANGHAI_TZ)
        decision = evaluate_refund_eligibility(
            order_line=summary.order_line,
            evidence=summary.latest_evidence,
            first_valid_submitted_at=now_dt,
            user_message=user_message,
        )
        return ConsultResult(
            order_line_id=order_line_id,
            decision=decision,
            extra_claims_escalated=decision.extra_claims_escalated,
            writes_performed=0,
        )

    def submit_refund_application(
        self,
        principal: Principal,
        *,
        idempotency_key: str,
        ticket_id: str,
        order_id: str,
        order_line_id: str,
        evidence_id: str,
        user_message: str = "",
        now: datetime | None = None,
    ) -> SubmitApplicationResult:
        """Explicit refund submission with server-side BOLA, first_valid_submitted_at, and atomic idempotency."""
        if not idempotency_key or not idempotency_key.strip():
            raise BadRequestError("Idempotency-Key is required for refund application submission")
        if not ticket_id or not order_id or not order_line_id or not evidence_id:
            raise BadRequestError("ticket_id, order_id, order_line_id, and evidence_id are required")

        line = get_order_line(self.db_path, order_line_id)
        if line is None:
            raise NotFoundError(f"Unknown order_line_id: {order_line_id}")
        if not principal.can_access_owner(line.owner_user_id):
            raise ForbiddenError("Principal is not authorized for this order line")
        if line.order_id != order_id:
            raise BadRequestError(f"order_id '{order_id}' does not match order_line_id '{order_line_id}'")

        fingerprint = compute_submission_fingerprint(
            ticket_id=ticket_id,
            order_id=order_id,
            order_line_id=order_line_id,
            evidence_id=evidence_id,
        )

        # Fast-path BOLA-checked idempotency replay (returns original app even if balance/time changed)
        existing = lookup_idempotent_application(
            self.db_path,
            principal=principal,
            idempotency_key=idempotency_key,
            request_fingerprint=fingerprint,
        )
        if existing is not None:
            if existing.outcome == "forbidden":
                raise ForbiddenError(existing.detail)
            if existing.outcome == "conflict":
                raise ConflictError(existing.detail)
            return SubmitApplicationResult(
                outcome="replayed",
                decision=None,
                application=existing.application,
                extra_claims_escalated=detect_extra_claims(user_message),
                first_valid_submitted_at=None,
                detail=existing.detail,
            )

        now_dt = (now or datetime.now(SHANGHAI_TZ)).astimezone(SHANGHAI_TZ)
        first_valid_at = record_or_get_first_valid_submitted_at(
            self.db_path,
            principal=principal,
            ticket_id=ticket_id,
            order_id=order_id,
            order_line_id=order_line_id,
            now=now_dt,
        )

        evidence = get_evidence_record(self.db_path, evidence_id)
        decision = evaluate_refund_eligibility(
            order_line=line,
            evidence=evidence,
            first_valid_submitted_at=first_valid_at,
            user_message=user_message,
        )
        if not decision.eligible:
            return SubmitApplicationResult(
                outcome="rejected" if decision.decision == "reject" else "escalated_human",
                decision=decision,
                application=None,
                extra_claims_escalated=decision.extra_claims_escalated,
                first_valid_submitted_at=first_valid_at,
                detail=decision.detail,
            )

        assert evidence is not None
        assert decision.policy_rule_id is not None
        assert decision.policy_version is not None
        assert decision.auto_threshold_cents is not None

        idem_result = create_refund_application_idempotent(
            self.db_path,
            principal=principal,
            idempotency_key=idempotency_key,
            request_fingerprint=fingerprint,
            ticket_id=ticket_id,
            order_line_id=order_line_id,
            evidence_id=evidence_id,
            expected_evidence_version=evidence.evidence_version,
            policy_rule_id=decision.policy_rule_id,
            policy_version=decision.policy_version,
            auto_threshold_cents=decision.auto_threshold_cents,
            created_at=now_dt,
        )
        if idem_result.outcome == "forbidden":
            raise ForbiddenError(idem_result.detail)
        if idem_result.outcome in ("conflict", "stale_evidence"):
            raise ConflictError(idem_result.detail)

        return SubmitApplicationResult(
            outcome=idem_result.outcome,
            decision=decision,
            application=idem_result.application,
            extra_claims_escalated=decision.extra_claims_escalated,
            first_valid_submitted_at=first_valid_at,
            detail=idem_result.detail,
        )

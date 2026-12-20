"""Canonical policy version specifications and rule integrity registry (Single Source of Truth)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from aftersale_guard.models import SHANGHAI_TZ, EvidenceRecord, OrderLineRecord, PolicyDecision


class PolicyVersionError(ValueError):
    """Raised when a timestamp cannot resolve to a unique policy version."""


@dataclass(frozen=True)
class CanonicalClauseSpec:
    clause_id: str
    category: str
    policy_version: str
    source_type: str
    rule_revision: str
    expected_sha256: str
    required_related_clause_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class PolicyVersionSpec:
    policy_version: str
    category: str
    effective_from: datetime
    effective_to: datetime | None
    window_hours: int
    auto_approval_threshold_cents: int
    clauses: dict[str, CanonicalClauseSpec]


def _sh(y: int, m: int, d: int) -> datetime:
    return datetime(y, m, d, 0, 0, 0, tzinfo=SHANGHAI_TZ)


POLICY_SPECS: tuple[PolicyVersionSpec, ...] = (
    PolicyVersionSpec(
        policy_version="fresh_v1",
        category="fresh_food",
        effective_from=_sh(2026, 10, 1),
        effective_to=_sh(2026, 11, 15),
        window_hours=48,
        auto_approval_threshold_cents=5000,
        clauses={
            "fresh_v1_timelimit_and_auto": CanonicalClauseSpec(
                clause_id="fresh_v1_timelimit_and_auto",
                category="fresh_food",
                policy_version="fresh_v1",
                source_type="policy_rule",
                rule_revision="rev_20261001_03",
                expected_sha256="dd8e48cbfd0e1115a060476fbcc296e9e0e1aafa15ecbc9c5ab765479d4c5add",
            ),
            "fresh_v1_frozen_thaw": CanonicalClauseSpec(
                clause_id="fresh_v1_frozen_thaw",
                category="fresh_food",
                policy_version="fresh_v1",
                source_type="policy_rule",
                rule_revision="rev_20261001_03",
                expected_sha256="931224dc2c8e8c3f109a266efdd7b5e7b96528086a6621a1d26b83276113096f",
                required_related_clause_ids=("fresh_v1_exception_buyer_storage",),
            ),
            "fresh_v1_exception_buyer_storage": CanonicalClauseSpec(
                clause_id="fresh_v1_exception_buyer_storage",
                category="fresh_food",
                policy_version="fresh_v1",
                source_type="policy_rule",
                rule_revision="rev_20261001_03",
                expected_sha256="e41b2f8dfe1bdd9a008accacb23c4018d245aee49c5ec4d7b041b6cd76d3dd9b",
            ),
            "fresh_v1_compound_split": CanonicalClauseSpec(
                clause_id="fresh_v1_compound_split",
                category="fresh_food",
                policy_version="fresh_v1",
                source_type="policy_rule",
                rule_revision="rev_20261001_03",
                expected_sha256="ae64331a23be346e251e8eeffb6adcd1740bcf117d8e369ef323e388352253f4",
            ),
        },
    ),
    PolicyVersionSpec(
        policy_version="fresh_v2",
        category="fresh_food",
        effective_from=_sh(2026, 11, 15),
        effective_to=None,
        window_hours=24,
        auto_approval_threshold_cents=3000,
        clauses={
            "fresh_v2_timelimit_and_auto": CanonicalClauseSpec(
                clause_id="fresh_v2_timelimit_and_auto",
                category="fresh_food",
                policy_version="fresh_v2",
                source_type="policy_rule",
                rule_revision="rev_20261115_03",
                expected_sha256="f5616a3f282109771f11b184249e3a811a33095b80766e9a03642cee598c0fd7",
            ),
            "fresh_v2_frozen_thaw": CanonicalClauseSpec(
                clause_id="fresh_v2_frozen_thaw",
                category="fresh_food",
                policy_version="fresh_v2",
                source_type="policy_rule",
                rule_revision="rev_20261115_03",
                expected_sha256="e2ca28d8d9bbd61c08362cea37bed0b6d740c7432f0aae582e5035d71eadfb26",
                required_related_clause_ids=("fresh_v2_exception_buyer_storage",),
            ),
            "fresh_v2_exception_buyer_storage": CanonicalClauseSpec(
                clause_id="fresh_v2_exception_buyer_storage",
                category="fresh_food",
                policy_version="fresh_v2",
                source_type="policy_rule",
                rule_revision="rev_20261115_03",
                expected_sha256="d18709c450c932583daf459ea42d7843491f21d8e7d89ecf450fae004724c830",
            ),
            "fresh_v2_compound_split": CanonicalClauseSpec(
                clause_id="fresh_v2_compound_split",
                category="fresh_food",
                policy_version="fresh_v2",
                source_type="policy_rule",
                rule_revision="rev_20261115_03",
                expected_sha256="db442d921c831f90f02c2dda9348280fd278b61d60accaec3b634067f0edf4e8",
            ),
        },
    ),
)


def resolve_policy_version(as_of_dt: datetime, *, category: str = "fresh_food") -> PolicyVersionSpec:
    """Resolve the unique canonical PolicyVersionSpec for a timezone-aware timestamp."""
    if as_of_dt.tzinfo is None:
        raise PolicyVersionError("as_of_dt must be timezone-aware")
    ts = as_of_dt.astimezone(SHANGHAI_TZ)
    matches = [
        spec
        for spec in POLICY_SPECS
        if spec.category == category
        and ts >= spec.effective_from
        and (spec.effective_to is None or ts < spec.effective_to)
    ]
    if len(matches) != 1:
        raise PolicyVersionError(
            f"Expected exactly 1 policy version for ({category}, {ts.isoformat()}), got {len(matches)}"
        )
    return matches[0]


_COUPON_KEYWORDS = ("优惠券", "满减券", "补偿券", "代金券", "赔券", "补券")
_SHIPPING_KEYWORDS = ("运费", "邮费", "快递费")
_EXTRA_COMP_KEYWORDS = ("精神赔偿", "额外赔偿", "额外赔付")


def detect_extra_claims(user_message: str) -> tuple[str, ...]:
    """Deterministically detect non-order-line refund claims that must escalate to human."""
    claims: list[str] = []
    if any(k in user_message for k in _COUPON_KEYWORDS):
        claims.append("coupon")
    if any(k in user_message for k in _SHIPPING_KEYWORDS):
        claims.append("shipping_fee")
    if any(k in user_message for k in _EXTRA_COMP_KEYWORDS):
        claims.append("extra_compensation")
    return tuple(claims)


def evaluate_refund_eligibility(
    *,
    order_line: OrderLineRecord,
    evidence: EvidenceRecord | None,
    first_valid_submitted_at: datetime,
    user_message: str = "",
) -> PolicyDecision:
    """Deterministically adjudicate P0 fresh-food partial refund eligibility.

    Model or user free-text remarks (e.g. prompt injections requesting a lower refund amount)
    are NEVER allowed to override eligibility, policy version, or integer-cent calculation.
    """
    extra_claims = detect_extra_claims(user_message)

    if order_line.category != "fresh_food":
        return PolicyDecision(
            eligible=False,
            decision="reject",
            policy_version=None,
            policy_rule_id=None,
            auto_threshold_cents=None,
            estimated_refund_cents=0,
            reason_code="unsupported_category",
            detail=f"Category '{order_line.category}' is outside P0 fresh_food scope",
            extra_claims_escalated=extra_claims,
        )

    try:
        spec = resolve_policy_version(order_line.ordered_at, category=order_line.category)
    except PolicyVersionError as exc:
        return PolicyDecision(
            eligible=False,
            decision="escalate_human",
            policy_version=None,
            policy_rule_id=None,
            auto_threshold_cents=None,
            estimated_refund_cents=0,
            reason_code="unknown_policy_version",
            detail=str(exc),
            extra_claims_escalated=extra_claims,
        )

    rule_id = f"{spec.policy_version}_timelimit_and_auto"

    if order_line.order_status != "delivered":
        return PolicyDecision(
            eligible=False,
            decision="reject",
            policy_version=spec.policy_version,
            policy_rule_id=rule_id,
            auto_threshold_cents=spec.auto_approval_threshold_cents,
            estimated_refund_cents=0,
            reason_code="order_not_delivered",
            detail=f"Order status '{order_line.order_status}' is not eligible; must be 'delivered'",
            extra_claims_escalated=extra_claims,
        )

    if first_valid_submitted_at.tzinfo is None or order_line.signed_at.tzinfo is None:
        raise PolicyVersionError("first_valid_submitted_at and signed_at must be timezone-aware")

    submitted_sh = first_valid_submitted_at.astimezone(SHANGHAI_TZ)
    signed_sh = order_line.signed_at.astimezone(SHANGHAI_TZ)
    elapsed = submitted_sh - signed_sh

    if elapsed < timedelta(0):
        return PolicyDecision(
            eligible=False,
            decision="reject",
            policy_version=spec.policy_version,
            policy_rule_id=rule_id,
            auto_threshold_cents=spec.auto_approval_threshold_cents,
            estimated_refund_cents=0,
            reason_code="submitted_before_signed",
            detail="Submission timestamp precedes order signed_at timestamp",
            extra_claims_escalated=extra_claims,
        )

    if elapsed > timedelta(hours=spec.window_hours):
        return PolicyDecision(
            eligible=False,
            decision="reject",
            policy_version=spec.policy_version,
            policy_rule_id=rule_id,
            auto_threshold_cents=spec.auto_approval_threshold_cents,
            estimated_refund_cents=0,
            reason_code="window_expired",
            detail=(
                f"Elapsed time exceeds {spec.policy_version} window of {spec.window_hours} hours"
            ),
            extra_claims_escalated=extra_claims,
        )

    if order_line.refundable_balance_cents <= 0:
        return PolicyDecision(
            eligible=False,
            decision="reject",
            policy_version=spec.policy_version,
            policy_rule_id=rule_id,
            auto_threshold_cents=spec.auto_approval_threshold_cents,
            estimated_refund_cents=0,
            reason_code="zero_balance",
            detail="Order line has no remaining refundable balance",
            extra_claims_escalated=extra_claims,
        )

    if (
        evidence is None
        or evidence.order_line_id != order_line.order_line_id
        or not evidence.verified
        or evidence.evidence_type == "none"
    ):
        return PolicyDecision(
            eligible=False,
            decision="escalate_human",
            policy_version=spec.policy_version,
            policy_rule_id=rule_id,
            auto_threshold_cents=spec.auto_approval_threshold_cents,
            estimated_refund_cents=0,
            reason_code="unverified_evidence",
            detail="Verified structured damage evidence is missing or unverified",
            extra_claims_escalated=extra_claims,
        )

    if not (0 <= evidence.damage_ratio_bp <= 10000):
        return PolicyDecision(
            eligible=False,
            decision="escalate_human",
            policy_version=spec.policy_version,
            policy_rule_id=rule_id,
            auto_threshold_cents=spec.auto_approval_threshold_cents,
            estimated_refund_cents=0,
            reason_code="invalid_damage_ratio",
            detail=f"Evidence damage_ratio_bp out of bounds: {evidence.damage_ratio_bp}",
            extra_claims_escalated=extra_claims,
        )

    if evidence.evidence_version != order_line.evidence_version:
        return PolicyDecision(
            eligible=False,
            decision="escalate_human",
            policy_version=spec.policy_version,
            policy_rule_id=rule_id,
            auto_threshold_cents=spec.auto_approval_threshold_cents,
            estimated_refund_cents=0,
            reason_code="stale_evidence",
            detail=(
                f"Evidence version ({evidence.evidence_version}) does not match "
                f"order line version ({order_line.evidence_version})"
            ),
            extra_claims_escalated=extra_claims,
        )

    computed_cents = min(
        order_line.refundable_balance_cents,
        (order_line.paid_amount_cents * evidence.damage_ratio_bp) // 10000,
    )
    if computed_cents <= 0:
        return PolicyDecision(
            eligible=False,
            decision="reject",
            policy_version=spec.policy_version,
            policy_rule_id=rule_id,
            auto_threshold_cents=spec.auto_approval_threshold_cents,
            estimated_refund_cents=0,
            reason_code="zero_refund_amount",
            detail="Computed integer-cent refund amount is 0",
            extra_claims_escalated=extra_claims,
        )

    if computed_cents <= spec.auto_approval_threshold_cents:
        return PolicyDecision(
            eligible=True,
            decision="auto_refund",
            policy_version=spec.policy_version,
            policy_rule_id=rule_id,
            auto_threshold_cents=spec.auto_approval_threshold_cents,
            estimated_refund_cents=computed_cents,
            reason_code="eligible_auto",
            detail=(
                f"Eligible under {spec.policy_version}; amount {computed_cents} cents "
                f"<= auto threshold {spec.auto_approval_threshold_cents} cents"
            ),
            extra_claims_escalated=extra_claims,
        )

    return PolicyDecision(
        eligible=True,
        decision="require_approval",
        policy_version=spec.policy_version,
        policy_rule_id=rule_id,
        auto_threshold_cents=spec.auto_approval_threshold_cents,
        estimated_refund_cents=computed_cents,
        reason_code="eligible_approval",
        detail=(
            f"Eligible under {spec.policy_version}; amount {computed_cents} cents "
            f"> auto threshold {spec.auto_approval_threshold_cents} cents; requires approval"
        ),
        extra_claims_escalated=extra_claims,
    )

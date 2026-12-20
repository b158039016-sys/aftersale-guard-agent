"""Synchronous FastAPI HTTP layer (plain `def` routes run in FastAPI's threadpool)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Callable, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Response, status
from pydantic import BaseModel, Field

from .graph import RefundWorkflowRunner
from .ledger import approve_application
from .models import SHANGHAI_TZ, Principal, RefundApplicationRecord
from .service import (
    AfterSaleService,
    BadRequestError,
    ConflictError,
    ForbiddenError,
    NotFoundError,
)


class ConsultRequest(BaseModel):
    order_line_id: str = Field(..., min_length=1)
    user_message: str = Field(default="")


class SubmitRefundRequest(BaseModel):
    ticket_id: str = Field(..., min_length=1)
    order_id: str = Field(..., min_length=1)
    order_line_id: str = Field(..., min_length=1)
    evidence_id: str = Field(..., min_length=1)
    user_message: str = Field(default="")


class StartWorkflowRequest(BaseModel):
    ticket_id: str = Field(..., min_length=1)
    order_id: str | None = Field(default=None)
    order_line_id: str | None = Field(default=None)
    evidence_id: str | None = Field(default=None)
    user_message: str = Field(default="")


class ResumeWorkflowRequest(BaseModel):
    order_id: str | None = Field(default=None)
    order_line_id: str | None = Field(default=None)
    evidence_id: str | None = Field(default=None)


class ApproveRequest(BaseModel):
    decision: Literal["approved", "rejected"]


def _serialize_application(app: RefundApplicationRecord | None) -> dict | None:
    if app is None:
        return None
    return {
        "application_id": app.application_id,
        "ticket_id": app.ticket_id,
        "order_line_id": app.order_line_id,
        "action": app.action,
        "amount_cents": app.amount_cents,
        "policy_rule_id": app.policy_rule_id,
        "policy_version": app.policy_version,
        "evidence_id": app.evidence_id,
        "evidence_version": app.evidence_version,
        "payload_sha256": app.payload_sha256,
        "requires_approval": app.requires_approval,
        "status": app.status,
        "approver_id": app.approver_id,
        "expires_at": app.expires_at.isoformat(),
        "created_at": app.created_at.isoformat(),
    }


def create_app(
    db_path: str | Path,
    *,
    token_registry: dict[str, Principal],
    clock: Callable[[], datetime] | None = None,
) -> FastAPI:
    """Build a synchronous FastAPI app with strict Bearer->Principal BOLA enforcement."""
    app = FastAPI(title="AfterSaleGuard P0 API", version="0.1.0")
    service = AfterSaleService(db_path)
    runner = RefundWorkflowRunner(db_path)
    app.state.workflow_runner = runner
    now_fn = clock or (lambda: datetime.now(SHANGHAI_TZ))

    def get_current_principal(authorization: str | None = Header(default=None)) -> Principal:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Missing or invalid Bearer token",
            )
        token = authorization[len("Bearer ") :].strip()
        principal = token_registry.get(token)
        if principal is None:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Unauthorized Bearer token",
            )
        return principal

    @app.get("/orders/{order_line_id}")
    def get_order_line_endpoint(
        order_line_id: str,
        principal: Principal = Depends(get_current_principal),
    ) -> dict:
        try:
            summary = service.get_order_summary(principal, order_line_id)
        except ForbiddenError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        except NotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

        line = summary.order_line
        ev = summary.latest_evidence
        return {
            "order_id": line.order_id,
            "order_line_id": line.order_line_id,
            "category": line.category,
            "order_status": line.order_status,
            "paid_amount_cents": line.paid_amount_cents,
            "refunded_amount_cents": line.refunded_amount_cents,
            "refundable_balance_cents": line.refundable_balance_cents,
            "evidence_version": line.evidence_version,
            "ordered_at": line.ordered_at.isoformat(),
            "signed_at": line.signed_at.isoformat(),
            "latest_evidence": None
            if ev is None
            else {
                "evidence_id": ev.evidence_id,
                "evidence_type": ev.evidence_type,
                "verified": ev.verified,
                "damage_ratio_bp": ev.damage_ratio_bp,
                "evidence_version": ev.evidence_version,
            },
        }

    @app.post("/consult")
    def consult_refund_endpoint(
        payload: ConsultRequest,
        principal: Principal = Depends(get_current_principal),
    ) -> dict:
        try:
            result = service.consult_order_refund(
                principal,
                order_line_id=payload.order_line_id,
                user_message=payload.user_message,
                now=now_fn(),
            )
        except ForbiddenError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        except NotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

        dec = result.decision
        return {
            "order_line_id": result.order_line_id,
            "eligible": dec.eligible,
            "decision": dec.decision,
            "policy_version": dec.policy_version,
            "policy_rule_id": dec.policy_rule_id,
            "auto_threshold_cents": dec.auto_threshold_cents,
            "estimated_refund_cents": dec.estimated_refund_cents,
            "reason_code": dec.reason_code,
            "detail": dec.detail,
            "extra_claims_escalated": list(result.extra_claims_escalated),
            "writes_performed": result.writes_performed,
        }

    @app.post("/refund-applications")
    def submit_refund_application_endpoint(
        payload: SubmitRefundRequest,
        response: Response,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        principal: Principal = Depends(get_current_principal),
    ) -> dict:
        if not idempotency_key or not idempotency_key.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Missing required Idempotency-Key header",
            )
        try:
            result = service.submit_refund_application(
                principal,
                idempotency_key=idempotency_key.strip(),
                ticket_id=payload.ticket_id,
                order_id=payload.order_id,
                order_line_id=payload.order_line_id,
                evidence_id=payload.evidence_id,
                user_message=payload.user_message,
                now=now_fn(),
            )
        except ForbiddenError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        except NotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except ConflictError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except BadRequestError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        response.status_code = (
            status.HTTP_201_CREATED if result.outcome == "created" else status.HTTP_200_OK
        )
        return {
            "outcome": result.outcome,
            "eligible": result.decision.eligible if result.decision is not None else True,
            "reason_code": result.decision.reason_code if result.decision is not None else "replayed",
            "detail": result.detail,
            "extra_claims_escalated": list(result.extra_claims_escalated),
            "first_valid_submitted_at": (
                result.first_valid_submitted_at.isoformat()
                if result.first_valid_submitted_at is not None
                else None
            ),
            "application": _serialize_application(result.application),
        }

    @app.post("/workflows/refund")
    def start_refund_workflow_endpoint(
        payload: StartWorkflowRequest,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        principal: Principal = Depends(get_current_principal),
    ) -> dict:
        if not idempotency_key or not idempotency_key.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Missing required Idempotency-Key header",
            )
        try:
            wf = runner.start(
                principal=principal,
                thread_id=None,
                ticket_id=payload.ticket_id,
                idempotency_key=idempotency_key.strip(),
                order_id=payload.order_id,
                order_line_id=payload.order_line_id,
                evidence_id=payload.evidence_id,
                user_message=payload.user_message,
                now=now_fn(),
            )
        except ForbiddenError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        except NotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except ConflictError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except BadRequestError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        return {
            "thread_id": wf.thread_id,
            "ticket_id": wf.ticket_id,
            "status": wf.status,
            "interrupt_payload": wf.interrupt_payload,
            "state": wf.state,
        }

    @app.post("/workflows/{thread_id}/resume")
    def resume_refund_workflow_endpoint(
        thread_id: str,
        payload: ResumeWorkflowRequest,
        response: Response,
        principal: Principal = Depends(get_current_principal),
    ) -> dict:
        resume_data = {
            k: v
            for k, v in {
                "order_id": payload.order_id,
                "order_line_id": payload.order_line_id,
                "evidence_id": payload.evidence_id,
            }.items()
            if v is not None
        }
        try:
            wf = runner.resume(
                principal=principal,
                thread_id=thread_id,
                resume_payload=resume_data,
                now=now_fn(),
            )
        except ForbiddenError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        except NotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except ConflictError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except BadRequestError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        if wf.status == "checkpoint_lost":
            response.status_code = status.HTTP_409_CONFLICT

        return {
            "thread_id": wf.thread_id,
            "ticket_id": wf.ticket_id,
            "status": wf.status,
            "interrupt_payload": wf.interrupt_payload,
            "state": wf.state,
        }

    @app.post("/applications/{application_id}/approve")
    def approve_application_endpoint(
        application_id: str,
        payload: ApproveRequest,
        principal: Principal = Depends(get_current_principal),
    ) -> dict:
        try:
            app_record = approve_application(
                db_path,
                principal=principal,
                application_id=application_id,
                decision=payload.decision,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

        return {"application": _serialize_application(app_record)}

    @app.get("/traces/{thread_id}")
    def get_traces_endpoint(
        thread_id: str,
        principal: Principal = Depends(get_current_principal),
    ) -> dict:
        try:
            traces = runner.get_traces(principal=principal, thread_id=thread_id)
        except ForbiddenError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        except NotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        return {"thread_id": thread_id, "traces": traces}

    return app

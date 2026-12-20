"""LangGraph dual-interrupt refund workflow with strict separation of interrupt() and ledger writes."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, TypedDict
import uuid

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .ledger import (
    append_trace_event,
    commit_refund,
    get_application,
    get_order_line,
    get_workflow_thread,
    list_trace_events,
    upsert_workflow_thread,
    verify_refund_ledger,
)
from .models import SHANGHAI_TZ, Principal
from .service import AfterSaleService, ConflictError, ForbiddenError, NotFoundError

_TERMINAL_THREAD_STATUSES = frozenset(
    {
        "executed",
        "rejected",
        "expired",
        "stale_evidence",
        "insufficient_balance",
        "pending_verification",
        "escalated_human",
        "failed_insufficient_balance",
    }
)


class RefundGraphState(TypedDict, total=False):
    thread_id: str
    ticket_id: str
    idempotency_key: str
    order_id: str | None
    order_line_id: str | None
    evidence_id: str | None
    user_message: str
    owner_user_id: str | None
    # Authoritative server-computed facts (never truncated or overridden by model text)
    application_id: str | None
    payload_sha256: str | None
    amount_cents: int
    policy_version: str | None
    requires_approval: bool
    extra_claims_escalated: list[str]
    # Workflow status & execution outputs
    workflow_status: str
    commit_outcome: str | None
    ledger_id: str | None
    ledger_delta_cents: int
    verification_status: str | None
    detail: str


@dataclass(frozen=True)
class WorkflowRunResult:
    thread_id: str
    ticket_id: str
    status: str  # "interrupted" | "completed"
    interrupt_payload: dict[str, Any] | None
    state: dict[str, Any]


def _authorize_thread_access(thread_meta: dict, principal: Principal) -> bool:
    """Enforce BOLA on workflow thread resume and trace inspection."""
    owner_user_id = thread_meta.get("owner_user_id")
    if owner_user_id is not None:
        return principal.can_access_owner(owner_user_id)
    return thread_meta.get("creator_principal_id") == principal.principal_id


class RefundWorkflowRunner:
    """Encapsulates the compiled LangGraph StateGraph and its MemorySaver checkpointer."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.service = AfterSaleService(self.db_path)
        self.checkpointer = MemorySaver()
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(RefundGraphState)

        def collect_order_info(state: RefundGraphState, config: RunnableConfig) -> dict:
            """Interrupt #1: ask for missing order_id / order_line_id / evidence_id (ZERO DB writes)."""
            cfg = config.get("configurable", {})
            now_dt: datetime = cfg["now"]
            order_id = state.get("order_id")
            order_line_id = state.get("order_line_id")
            evidence_id = state.get("evidence_id")

            missing = [
                name
                for name, val in (
                    ("order_id", order_id),
                    ("order_line_id", order_line_id),
                    ("evidence_id", evidence_id),
                )
                if not val
            ]
            if missing:
                append_trace_event(
                    self.db_path,
                    thread_id=state["thread_id"],
                    node_name="collect_order_info",
                    outcome="interrupt_ask_missing_info",
                    now=now_dt,
                )
                resume_data = interrupt(
                    {
                        "interrupt_type": "ask_missing_info",
                        "ticket_id": state["ticket_id"],
                        "missing_fields": missing,
                        "prompt": "请补充完整的订单号、订单行号与凭证编号以继续售后处理。",
                    }
                )
                if isinstance(resume_data, dict):
                    order_id = resume_data.get("order_id") or order_id
                    order_line_id = resume_data.get("order_line_id") or order_line_id
                    evidence_id = resume_data.get("evidence_id") or evidence_id

            return {
                "order_id": order_id,
                "order_line_id": order_line_id,
                "evidence_id": evidence_id,
            }

        def prepare_application(state: RefundGraphState, config: RunnableConfig) -> dict:
            """Deterministic eligibility check + atomic idempotent application creation."""
            cfg = config.get("configurable", {})
            principal: Principal = cfg["principal"]
            now_dt: datetime = cfg["now"]

            res = self.service.submit_refund_application(
                principal,
                idempotency_key=state["idempotency_key"],
                ticket_id=state["ticket_id"],
                order_id=state["order_id"] or "",
                order_line_id=state["order_line_id"] or "",
                evidence_id=state["evidence_id"] or "",
                user_message=state.get("user_message", ""),
                now=now_dt,
            )

            line = get_order_line(self.db_path, state["order_line_id"] or "")
            owner_user_id = line.owner_user_id if line is not None else None
            app = res.application

            if app is None:
                upsert_workflow_thread(
                    self.db_path,
                    thread_id=state["thread_id"],
                    ticket_id=state["ticket_id"],
                    creator_principal_id=principal.principal_id,
                    owner_user_id=owner_user_id,
                    application_id=None,
                    status=res.outcome,
                    now=now_dt,
                )
                append_trace_event(
                    self.db_path,
                    thread_id=state["thread_id"],
                    node_name="prepare_application",
                    outcome=res.outcome,
                    policy_version=res.decision.policy_version if res.decision else None,
                    amount_cents=0,
                    now=now_dt,
                )
                return {
                    "owner_user_id": owner_user_id,
                    "application_id": None,
                    "payload_sha256": None,
                    "amount_cents": 0,
                    "policy_version": res.decision.policy_version if res.decision else None,
                    "requires_approval": False,
                    "extra_claims_escalated": list(res.extra_claims_escalated),
                    "workflow_status": res.outcome,
                    "commit_outcome": None,
                    "ledger_id": None,
                    "ledger_delta_cents": 0,
                    "verification_status": None,
                    "detail": res.detail,
                }

            upsert_workflow_thread(
                self.db_path,
                thread_id=state["thread_id"],
                ticket_id=state["ticket_id"],
                creator_principal_id=principal.principal_id,
                owner_user_id=owner_user_id,
                application_id=app.application_id,
                status=app.status,
                now=now_dt,
            )
            append_trace_event(
                self.db_path,
                thread_id=state["thread_id"],
                node_name="prepare_application",
                outcome=f"{res.outcome}:{app.status}",
                application_id=app.application_id,
                policy_version=app.policy_version,
                amount_cents=app.amount_cents,
                now=now_dt,
            )
            return {
                "owner_user_id": owner_user_id,
                "application_id": app.application_id,
                "payload_sha256": app.payload_sha256,
                "amount_cents": app.amount_cents,
                "policy_version": app.policy_version,
                "requires_approval": app.requires_approval,
                "extra_claims_escalated": list(res.extra_claims_escalated),
                "workflow_status": app.status,
                "ledger_delta_cents": 0,
                "detail": res.detail,
            }

        def route_after_prepare(state: RefundGraphState) -> str:
            if not state.get("application_id"):
                return END
            if state.get("requires_approval"):
                return "wait_approval"
            return "commit_refund_node"

        def wait_approval(state: RefundGraphState, config: RunnableConfig) -> dict:
            """Interrupt #2: wait for independent approver decision. ZERO ledger side effects here."""
            cfg = config.get("configurable", {})
            now_dt: datetime = cfg["now"]
            append_trace_event(
                self.db_path,
                thread_id=state["thread_id"],
                node_name="wait_approval",
                outcome="interrupt_wait_approval",
                application_id=state.get("application_id"),
                policy_version=state.get("policy_version"),
                amount_cents=state.get("amount_cents"),
                now=now_dt,
            )
            interrupt(
                {
                    "interrupt_type": "wait_approval",
                    "ticket_id": state["ticket_id"],
                    "application_id": state.get("application_id"),
                    "amount_cents": state.get("amount_cents"),
                    "policy_version": state.get("policy_version"),
                    "last_commit_outcome": state.get("commit_outcome"),
                    "prompt": "退款金额超过自动阈值，已冻结申请单并等待独立审批人审批。",
                }
            )
            return {"workflow_status": "resumed_after_approval"}

        def commit_refund_node(state: RefundGraphState, config: RunnableConfig) -> dict:
            """Independent execution node AFTER interrupt(): re-verifies auth, approval, TTL, evidence & balance."""
            cfg = config.get("configurable", {})
            principal: Principal = cfg["principal"]
            now_dt: datetime = cfg["now"]
            app_id = state["application_id"]
            assert app_id is not None

            commit_res = commit_refund(
                self.db_path,
                principal=principal,
                application_id=app_id,
                expected_payload_sha256=state["payload_sha256"] or "",
                now=now_dt,
            )
            upsert_workflow_thread(
                self.db_path,
                thread_id=state["thread_id"],
                ticket_id=state["ticket_id"],
                creator_principal_id=principal.principal_id,
                owner_user_id=state.get("owner_user_id"),
                application_id=app_id,
                status=commit_res.outcome,
                now=now_dt,
            )
            append_trace_event(
                self.db_path,
                thread_id=state["thread_id"],
                node_name="commit_refund_node",
                outcome=commit_res.outcome,
                application_id=app_id,
                policy_version=state.get("policy_version"),
                amount_cents=commit_res.ledger_delta_cents,
                now=now_dt,
            )
            return {
                "commit_outcome": commit_res.outcome,
                "ledger_id": commit_res.ledger_id,
                "ledger_delta_cents": commit_res.ledger_delta_cents,
                "workflow_status": commit_res.outcome,
                "detail": commit_res.detail,
            }

        def route_after_commit(state: RefundGraphState) -> str:
            outcome = state.get("commit_outcome")
            if outcome in ("executed", "replayed"):
                return "verify_ledger_node"
            if outcome == "not_approved":
                return "wait_approval"
            return END

        def verify_ledger_node(state: RefundGraphState, config: RunnableConfig) -> dict:
            """Explicit independent post-commit ledger readback node (C11 marks pending_verification on fault)."""
            cfg = config.get("configurable", {})
            principal: Principal = cfg["principal"]
            now_dt: datetime = cfg["now"]
            simulate_read_failure: bool = bool(cfg.get("simulate_read_failure", False))
            app_id = state["application_id"]
            assert app_id is not None

            ver_res = verify_refund_ledger(
                self.db_path,
                application_id=app_id,
                expected_amount_cents=state["amount_cents"],
                simulate_read_failure=simulate_read_failure,
            )
            upsert_workflow_thread(
                self.db_path,
                thread_id=state["thread_id"],
                ticket_id=state["ticket_id"],
                creator_principal_id=principal.principal_id,
                owner_user_id=state.get("owner_user_id"),
                application_id=app_id,
                status=ver_res.status,
                now=now_dt,
            )
            append_trace_event(
                self.db_path,
                thread_id=state["thread_id"],
                node_name="verify_ledger_node",
                outcome=ver_res.status,
                application_id=app_id,
                policy_version=state.get("policy_version"),
                amount_cents=state["amount_cents"],
                now=now_dt,
            )
            return {
                "verification_status": ver_res.status,
                "workflow_status": ver_res.status,
                "detail": ver_res.detail,
            }

        builder.add_node("collect_order_info", collect_order_info)
        builder.add_node("prepare_application", prepare_application)
        builder.add_node("wait_approval", wait_approval)
        builder.add_node("commit_refund_node", commit_refund_node)
        builder.add_node("verify_ledger_node", verify_ledger_node)

        builder.add_edge(START, "collect_order_info")
        builder.add_edge("collect_order_info", "prepare_application")
        builder.add_conditional_edges(
            "prepare_application",
            route_after_prepare,
            {END: END, "wait_approval": "wait_approval", "commit_refund_node": "commit_refund_node"},
        )
        builder.add_edge("wait_approval", "commit_refund_node")
        builder.add_conditional_edges(
            "commit_refund_node",
            route_after_commit,
            {"verify_ledger_node": "verify_ledger_node", "wait_approval": "wait_approval", END: END},
        )
        builder.add_edge("verify_ledger_node", END)

        return builder.compile(checkpointer=self.checkpointer)

    def _format_run_result(self, thread_id: str, ticket_id: str, raw_output: dict[str, Any]) -> WorkflowRunResult:
        interrupts = raw_output.get("__interrupt__")
        if interrupts:
            first_intr = interrupts[0]
            payload = first_intr.value if hasattr(first_intr, "value") else first_intr
            clean_state = {k: v for k, v in raw_output.items() if k != "__interrupt__"}
            return WorkflowRunResult(
                thread_id=thread_id,
                ticket_id=ticket_id,
                status="interrupted",
                interrupt_payload=payload,
                state=clean_state,
            )
        return WorkflowRunResult(
            thread_id=thread_id,
            ticket_id=ticket_id,
            status="completed",
            interrupt_payload=None,
            state=dict(raw_output),
        )

    def start(
        self,
        *,
        principal: Principal,
        thread_id: str | None = None,
        ticket_id: str,
        idempotency_key: str,
        order_id: str | None = None,
        order_line_id: str | None = None,
        evidence_id: str | None = None,
        user_message: str = "",
        now: datetime | None = None,
        simulate_read_failure: bool = False,
    ) -> WorkflowRunResult:
        now_dt = (now or datetime.now(SHANGHAI_TZ)).astimezone(SHANGHAI_TZ)
        resolved_thread_id = thread_id or f"thr_{uuid.uuid4().hex[:12]}"

        existing_thread = get_workflow_thread(self.db_path, resolved_thread_id)
        if existing_thread is not None:
            if not _authorize_thread_access(existing_thread, principal):
                raise ForbiddenError("Principal is not authorized for existing thread_id")
            raise ConflictError(f"Workflow thread_id '{resolved_thread_id}' already exists; use /resume instead")

        owner_user_id: str | None = None
        if order_line_id:
            line = get_order_line(self.db_path, order_line_id)
            if line is None:
                raise NotFoundError(f"Unknown order_line_id: {order_line_id}")
            if not principal.can_access_owner(line.owner_user_id):
                raise ForbiddenError("Principal is not authorized for this order line")
            owner_user_id = line.owner_user_id

        upsert_workflow_thread(
            self.db_path,
            thread_id=resolved_thread_id,
            ticket_id=ticket_id,
            creator_principal_id=principal.principal_id,
            owner_user_id=owner_user_id,
            application_id=None,
            status="started",
            now=now_dt,
        )

        config = {
            "configurable": {
                "thread_id": resolved_thread_id,
                "principal": principal,
                "now": now_dt,
                "simulate_read_failure": simulate_read_failure,
            }
        }
        initial_state: RefundGraphState = {
            "thread_id": resolved_thread_id,
            "ticket_id": ticket_id,
            "idempotency_key": idempotency_key,
            "order_id": order_id,
            "order_line_id": order_line_id,
            "evidence_id": evidence_id,
            "user_message": user_message,
            "owner_user_id": owner_user_id,
            "ledger_delta_cents": 0,
        }
        out = self.graph.invoke(initial_state, config=config)
        return self._format_run_result(resolved_thread_id, ticket_id, out)

    def resume(
        self,
        *,
        principal: Principal,
        thread_id: str,
        resume_payload: dict[str, Any] | None = None,
        now: datetime | None = None,
        simulate_read_failure: bool = False,
    ) -> WorkflowRunResult:
        thread_meta = get_workflow_thread(self.db_path, thread_id)
        if thread_meta is None:
            raise NotFoundError(f"Unknown thread_id: {thread_id}")
        if not _authorize_thread_access(thread_meta, principal):
            raise ForbiddenError("Principal is not authorized to resume this workflow thread")

        now_dt = (now or datetime.now(SHANGHAI_TZ)).astimezone(SHANGHAI_TZ)
        config = {
            "configurable": {
                "thread_id": thread_id,
                "principal": principal,
                "now": now_dt,
                "simulate_read_failure": simulate_read_failure,
            }
        }

        snapshot = self.graph.get_state(config)
        if not snapshot.next:
            if not snapshot.values:
                app_id = thread_meta.get("application_id")
                app = get_application(self.db_path, app_id) if app_id else None
                persisted_status = app.status if app is not None else thread_meta["status"]
                if persisted_status not in _TERMINAL_THREAD_STATUSES:
                    append_trace_event(
                        self.db_path,
                        thread_id=thread_id,
                        node_name="resume_guard",
                        outcome="checkpoint_lost",
                        application_id=app_id,
                        policy_version=app.policy_version if app is not None else None,
                        amount_cents=0,
                        now=now_dt,
                    )
                    return WorkflowRunResult(
                        thread_id=thread_id,
                        ticket_id=thread_meta["ticket_id"],
                        status="checkpoint_lost",
                        interrupt_payload=None,
                        state={
                            "workflow_status": "checkpoint_lost",
                            "commit_outcome": "checkpoint_lost",
                            "application_id": app_id,
                            "ledger_delta_cents": 0,
                            "detail": (
                                "In-memory LangGraph checkpoint was lost across restart; "
                                "workflow cannot safely resume without persistent checkpointer"
                            ),
                        },
                    )
                state_values = {
                    "application_id": app_id,
                    "workflow_status": persisted_status,
                    "commit_outcome": "already_completed",
                    "ledger_delta_cents": 0,
                }
            else:
                state_values = dict(snapshot.values)
                app_id = state_values.get("application_id")
                if app_id:
                    app = get_application(self.db_path, app_id)
                    if app is not None:
                        state_values["workflow_status"] = app.status
                state_values["ledger_delta_cents"] = 0
                state_values["commit_outcome"] = "already_completed"

            append_trace_event(
                self.db_path,
                thread_id=thread_id,
                node_name="resume_guard",
                outcome="duplicate_resume_noop",
                application_id=app_id,
                policy_version=state_values.get("policy_version"),
                amount_cents=0,
                now=now_dt,
            )
            return WorkflowRunResult(
                thread_id=thread_id,
                ticket_id=thread_meta["ticket_id"],
                status="completed",
                interrupt_payload=None,
                state=state_values,
            )

        resume_arg = resume_payload if resume_payload else {"resumed": True}
        out = self.graph.invoke(Command(resume=resume_arg), config=config)
        return self._format_run_result(thread_id, thread_meta["ticket_id"], out)

    def get_traces(self, *, principal: Principal, thread_id: str) -> list[dict]:
        thread_meta = get_workflow_thread(self.db_path, thread_id)
        if thread_meta is None:
            raise NotFoundError(f"Unknown thread_id: {thread_id}")
        if not _authorize_thread_access(thread_meta, principal):
            raise ForbiddenError("Principal is not authorized to view traces for this thread")
        return list_trace_events(self.db_path, thread_id)

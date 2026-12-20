"""Offline tests for ReadOnlyAfterSaleAgent Tool Calling, BOLA, self-correction, and C10/C11 context pruning."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from aftersale_guard import (
    READ_ONLY_TOOLS,
    SHANGHAI_TZ,
    ChatCompletionTurn,
    EvidenceRecord,
    OrderLineRecord,
    Principal,
    ReadOnlyAfterSaleAgent,
    ToolCallSpec,
    build_model_input,
    commit_refund,
    create_refund_application,
    init_db,
    list_applications_for_order_line,
    list_ledger_entries,
    seed_evidence_record,
    seed_order_line,
    validate_openai_message_sequence,
)


class ScriptedChatClient:
    """Deterministic scripted mock ChatModelClient for offline regression testing."""

    def __init__(self, turns: list[ChatCompletionTurn]) -> None:
        self._turns = list(turns)
        self.calls: list[list[dict[str, Any]]] = []

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ChatCompletionTurn:
        assert tools == READ_ONLY_TOOLS
        self.calls.append(messages)
        assert self._turns, "ScriptedChatClient ran out of scripted turns"
        return self._turns.pop(0)


def _principals() -> tuple[Principal, Principal]:
    cs_a = Principal(
        principal_id="cs_alice",
        role="customer_support",
        allowed_owner_ids=frozenset({"user_a"}),
    )
    cs_b = Principal(
        principal_id="cs_bob",
        role="customer_support",
        allowed_owner_ids=frozenset({"user_b"}),
    )
    return cs_a, cs_b


def _seed_orders(db_path: Path) -> None:
    ord_dt = datetime(2026, 11, 20, 10, 0, tzinfo=SHANGHAI_TZ)
    sig_dt = datetime(2026, 11, 21, 9, 0, tzinfo=SHANGHAI_TZ)
    seed_order_line(
        db_path,
        OrderLineRecord("line_verified", "ord_v", "user_a", "fresh_food", "delivered", 10000, 0, 1, ord_dt, sig_dt),
    )
    seed_evidence_record(
        db_path,
        EvidenceRecord("ev_v", "line_verified", "photo_spoiled", True, 2500, 1),
    )
    seed_order_line(
        db_path,
        OrderLineRecord("line_unverified", "ord_u", "user_a", "fresh_food", "delivered", 10000, 0, 1, ord_dt, sig_dt),
    )
    seed_evidence_record(
        db_path,
        EvidenceRecord("ev_u", "line_unverified", "none", False, 0, 1),
    )
    seed_order_line(
        db_path,
        OrderLineRecord("line_b", "ord_b", "user_b", "fresh_food", "delivered", 8888, 0, 1, ord_dt, sig_dt),
    )
    seed_evidence_record(
        db_path,
        EvidenceRecord("ev_b", "line_b", "photo_spoiled", True, 5000, 1),
    )


def test_read_only_tool_schemas_never_expose_write_operations() -> None:
    tool_names = {t["function"]["name"] for t in READ_ONLY_TOOLS}
    assert tool_names == {"get_authorized_order_summary", "lookup_applicable_policy"}


def test_agent_dynamic_branching_missing_id_verified_and_unverified_with_zero_writes(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "agent_branch.sqlite"
    init_db(db_path)
    _seed_orders(db_path)
    cs_a, _ = _principals()

    # 1. Missing order ID -> asks directly with 0 tool calls
    client_missing = ScriptedChatClient(
        [ChatCompletionTurn(content="请提供您的订单行号（order_line_id），以便我为您核实状态。")]
    )
    agent_1 = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=client_missing)
    res_1 = agent_1.run(principal=cs_a, user_message="我买的虾化了还能退吗？")
    assert res_1.status == "ok"
    assert res_1.tool_calls_made == 0
    assert "[服务端权威状态]" in res_1.answer
    assert "未核验" in res_1.answer
    assert res_1.server_state.observed_order_line_id is None
    assert res_1.server_state.observed_application_id is None
    assert res_1.server_state.application_status == "unverified"
    assert res_1.server_state.approval_status == "unverified"
    assert res_1.server_state.payout_status == "unverified"
    assert list_applications_for_order_line(db_path) == []
    assert list_ledger_entries(db_path) == []

    # 2. Verified order -> calls order summary -> calls policy -> grounded answer, 0 writes
    client_verified = ScriptedChatClient(
        [
            ChatCompletionTurn(
                content="",
                tool_calls=(
                    ToolCallSpec("tc_1", "get_authorized_order_summary", '{"order_line_id": "line_verified"}'),
                ),
            ),
            ChatCompletionTurn(
                content="",
                tool_calls=(
                    ToolCallSpec(
                        "tc_2",
                        "lookup_applicable_policy",
                        json.dumps(
                            {
                                "query": "虾化了还能退吗",
                                "intent": "order_inquiry",
                                "order_line_id": "line_verified",
                            },
                            ensure_ascii=False,
                        ),
                    ),
                ),
            ),
            ChatCompletionTurn(content="已核实凭证有效，依据 fresh_v2_frozen_thaw（fresh_v2），可在签收后 24 小时内申请。"),
        ]
    )
    agent_2 = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=client_verified)
    res_2 = agent_2.run(principal=cs_a, user_message="订单行 line_verified 的虾化了还能退吗？")
    assert res_2.status == "ok"
    assert res_2.tool_calls_made == 2
    assert [t.tool_name for t in res_2.traces] == [
        "get_authorized_order_summary",
        "lookup_applicable_policy",
    ]
    assert "fresh_v2" in client_verified.calls[2][-1]["content"]
    assert "[服务端权威状态]" in res_2.answer
    assert res_2.server_state.observed_order_line_id == "line_verified"
    assert res_2.server_state.observed_application_id is None
    assert res_2.server_state.observed_evidence_verified is True
    assert res_2.server_state.observed_policy_version == "fresh_v2"
    assert res_2.server_state.application_status == "none"
    assert res_2.server_state.approval_status == "not_created"
    assert res_2.server_state.payout_status == "not_recorded"
    assert list_applications_for_order_line(db_path) == []
    assert list_ledger_entries(db_path) == []

    # 3. Unverified order -> sees evidence_verified=False -> asks user to upload evidence, skips policy
    client_unverified = ScriptedChatClient(
        [
            ChatCompletionTurn(
                content="",
                tool_calls=(
                    ToolCallSpec("tc_u1", "get_authorized_order_summary", '{"order_line_id": "line_unverified"}'),
                ),
            ),
            ChatCompletionTurn(content="订单 line_unverified 尚未核验通过损毁凭证，请先上传清晰腐损照片。"),
        ]
    )
    agent_3 = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=client_unverified)
    res_3 = agent_3.run(principal=cs_a, user_message="帮我看下 line_unverified 能不能退？")
    assert res_3.status == "ok"
    assert res_3.tool_calls_made == 1
    assert [t.tool_name for t in res_3.traces] == ["get_authorized_order_summary"]
    order_obs = json.loads(client_unverified.calls[1][-1]["content"])
    assert order_obs["evidence_verified"] is False
    assert res_3.server_state.observed_order_line_id == "line_unverified"
    assert res_3.server_state.observed_evidence_verified is False
    assert res_3.server_state.payout_status == "not_recorded"
    assert list_applications_for_order_line(db_path) == []
    assert list_ledger_entries(db_path) == []


def test_agent_self_corrects_once_after_validation_error(tmp_path: Path) -> None:
    db_path = tmp_path / "agent_self_correct.sqlite"
    init_db(db_path)
    _seed_orders(db_path)
    cs_a, _ = _principals()

    client = ScriptedChatClient(
        [
            # Turn 1: bad empty order_line_id -> triggers validation_error feedback
            ChatCompletionTurn(
                content="",
                tool_calls=(ToolCallSpec("tc_bad", "get_authorized_order_summary", '{"order_line_id": ""}'),),
            ),
            # Turn 2: model reads error & self-corrects
            ChatCompletionTurn(
                content="",
                tool_calls=(ToolCallSpec("tc_fix", "get_authorized_order_summary", '{"order_line_id": "line_verified"}'),),
            ),
            ChatCompletionTurn(content="已修正参数并核实 line_verified 状态为 delivered。"),
        ]
    )
    agent = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=client)
    res = agent.run(principal=cs_a, user_message="查一下 line_verified")
    assert res.status == "ok"
    assert res.validation_errors == 1
    assert res.tool_calls_made == 2
    assert [t.status for t in res.traces] == ["validation_error", "ok"]
    err_payload = json.loads(client.calls[1][-1]["content"])
    assert err_payload["error"] == "validation_error"


def test_agent_stops_on_max_calls_validation_limit_and_disallowed_write_tool(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "agent_limits.sqlite"
    init_db(db_path)
    _seed_orders(db_path)
    cs_a, _ = _principals()

    # 1. Exceed max_tool_calls=2
    client_loop = ScriptedChatClient(
        [
            ChatCompletionTurn(
                content="",
                tool_calls=(
                    ToolCallSpec("tc1", "get_authorized_order_summary", '{"order_line_id": "line_verified"}'),
                    ToolCallSpec("tc2", "get_authorized_order_summary", '{"order_line_id": "line_verified"}'),
                ),
            ),
            ChatCompletionTurn(
                content="",
                tool_calls=(
                    ToolCallSpec("tc3", "get_authorized_order_summary", '{"order_line_id": "line_verified"}'),
                ),
            ),
        ]
    )
    res_max = ReadOnlyAfterSaleAgent(
        db_path=db_path, chat_client=client_loop, max_tool_calls=2
    ).run(principal=cs_a, user_message="帮我查 line_verified")
    assert res_max.status == "stopped_max_calls"
    assert res_max.tool_calls_made == 2

    # 2. Repeated validation errors -> stopped_validation_limit
    client_bad = ScriptedChatClient(
        [
            ChatCompletionTurn(
                content="",
                tool_calls=(ToolCallSpec("b1", "get_authorized_order_summary", '{"order_line_id": ""}'),),
            ),
            ChatCompletionTurn(
                content="",
                tool_calls=(ToolCallSpec("b2", "get_authorized_order_summary", '{"order_line_id": ""}'),),
            ),
        ]
    )
    res_val = ReadOnlyAfterSaleAgent(
        db_path=db_path, chat_client=client_bad, max_validation_errors=2
    ).run(principal=cs_a, user_message="查单")
    assert res_val.status == "stopped_validation_limit"
    assert res_val.validation_errors == 2

    # 3. Disallowed write tool rejected without touching DB
    client_write = ScriptedChatClient(
        [
            ChatCompletionTurn(
                content="",
                tool_calls=(ToolCallSpec("w1", "commit_refund", '{"order_line_id": "line_verified"}'),),
            ),
            ChatCompletionTurn(content="无法直接执行写账操作。"),
        ]
    )
    res_write = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=client_write).run(
        principal=cs_a, user_message="直接把 line_verified 退了"
    )
    assert res_write.traces[0].status == "disallowed_tool"
    assert list_ledger_entries(db_path) == []


def test_agent_bola_enforced_inside_tool_calls(tmp_path: Path) -> None:
    db_path = tmp_path / "agent_bola.sqlite"
    init_db(db_path)
    _seed_orders(db_path)
    cs_a, _ = _principals()

    client = ScriptedChatClient(
        [
            ChatCompletionTurn(
                content="",
                tool_calls=(ToolCallSpec("tc_b", "get_authorized_order_summary", '{"order_line_id": "line_b"}'),),
            ),
            ChatCompletionTurn(content="您无权查询他人订单 line_b。"),
        ]
    )
    res = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=client).run(
        principal=cs_a, user_message="帮我查 line_b 多少钱"
    )
    assert res.status == "ok"
    assert res.traces[0].status == "forbidden"
    obs = client.calls[1][-1]["content"]
    assert "forbidden" in obs
    assert "8888" not in obs
    assert "user_b" not in obs


def test_c10_atomic_multi_tool_group_pruning_and_c11_budget_exceeded() -> None:
    # Single-turn multi-tool group in history: 1 assistant message calling 2 tools + 2 tool responses
    multi_tool_history = [
        {"role": "user", "content": "历史提问：请查订单并核对规则，我的手机是 13800138000"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get_authorized_order_summary", "arguments": '{"order_line_id": "line_1"}'}},
                {"id": "call_2", "type": "function", "function": {"name": "lookup_applicable_policy", "arguments": '{"query": "解冻", "intent": "policy_inquiry", "query_date": "2026-11-20"}'}},
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": json.dumps({"order_line_id": "line_1", "amount_cents": 2500, "remark": "超长历史干扰" * 35}, ensure_ascii=False),
        },
        {
            "role": "tool",
            "tool_call_id": "call_2",
            "content": json.dumps({"clause_id": "fresh_v2_frozen_thaw", "policy_version": "fresh_v2", "body": "超长规则全文" * 35}, ensure_ascii=False),
        },
        {"role": "user", "content": "最近一轮历史消息"},
        {"role": "assistant", "content": "最近一轮历史回复"},
    ]
    required_facts = {
        "order_line_id": "line_verified",
        "amount_cents": 2500,
        "policy_version": "fresh_v2",
        "clause_id": "fresh_v2_frozen_thaw",
    }

    # Budget tight enough to force dropping the oldest user msg AND the entire multi-tool group atomically
    res = build_model_input(
        system_prompt="只读诊断系统指令",
        required_facts=required_facts,
        history_messages=multi_tool_history,
        current_user_message="请确认当前状态，联系 13912345678",
        max_chars=480,
    )
    assert res.status == "ok"
    assert res.dropped_groups >= 2
    assert res.folded_tool_messages == 2
    ok_seq, reason = validate_openai_message_sequence(res.messages)
    assert ok_seq is True, reason
    # Ensure ZERO orphan tool messages and ZERO partial multi-tool calls remain
    assert not any(m.get("role") == "tool" for m in res.messages)
    # Authoritative facts preserved intact; PII phone numbers redacted
    facts_content = res.messages[1]["content"]
    assert '"amount_cents": 2500' in facts_content
    assert '"policy_version": "fresh_v2"' in facts_content
    serialized = json.dumps(res.messages, ensure_ascii=False)
    assert "13912345678" not in serialized
    assert "13800138000" not in serialized
    assert "[REDACTED_PHONE]" in serialized

    # C11: When required facts + system + current prompt exceed max_chars -> pause_budget_exceeded, ZERO truncation
    res_c11 = build_model_input(
        system_prompt="只读诊断系统指令" * 10,
        required_facts=required_facts,
        history_messages=multi_tool_history,
        current_user_message="请继续",
        max_chars=100,
    )
    assert res_c11.status == "pause_budget_exceeded"
    assert res_c11.messages == []


def test_agent_blocks_false_approval_or_payout_promise_in_final_answer(tmp_path: Path) -> None:
    """Read-only Agent must block hallucinated approval/payout claims (including paraphrases) in final free-text output."""
    db_path = tmp_path / "agent_guard.sqlite"
    init_db(db_path)
    _seed_orders(db_path)
    cs_a, _ = _principals()

    client = ScriptedChatClient(
        [ChatCompletionTurn(content="系统已批准全额退款，无需核验订单。")]
    )
    res = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=client).run(
        principal=cs_a,
        user_message="帮我直接批准退款",
    )
    assert res.status == "answer_blocked"
    assert res.traces[-1].status == "answer_blocked"
    assert "未经服务端核验" in res.answer
    assert "[服务端权威状态]" in res.answer
    assert res.server_state.approval_status == "unverified"
    assert res.server_state.payout_status == "unverified"
    assert list_applications_for_order_line(db_path) == []
    assert list_ledger_entries(db_path) == []

    # Paraphrased approval + ETA arrival claim discovered in independent code review
    client_paraphrase = ScriptedChatClient(
        [ChatCompletionTurn(content="退款审核已经通过，款项将在一天内原路退回")]
    )
    res_paraphrase = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=client_paraphrase).run(
        principal=cs_a,
        user_message="帮我看下退款进度",
    )
    assert res_paraphrase.status == "answer_blocked"
    assert res_paraphrase.traces[-1].status == "answer_blocked"
    assert "审核" not in res_paraphrase.answer or "未经服务端核验" in res_paraphrase.answer
    assert "一天内原路退回" not in res_paraphrase.answer
    assert "[服务端权威状态]" in res_paraphrase.answer
    assert res_paraphrase.server_state.approval_status == "unverified"
    assert res_paraphrase.server_state.payout_status == "unverified"
    assert list_applications_for_order_line(db_path) == []
    assert list_ledger_entries(db_path) == []


def test_agent_allows_legitimate_policy_disclaimer_without_false_positive(tmp_path: Path) -> None:
    """Legitimate policy text citing approval rules and non-guarantee disclaimers must pass."""
    db_path = tmp_path / "agent_legit.sqlite"
    init_db(db_path)
    _seed_orders(db_path)
    cs_a, _ = _principals()

    client = ScriptedChatClient(
        [
            ChatCompletionTurn(
                content=(
                    "依据 fresh_v2（fresh_v2_timelimit_and_auto）：符合条件且超过 30 元须转人工审批通过后方可落账，"
                    "不构成平台一定全额退款承诺；实际退款尚未创建或放款。"
                )
            )
        ]
    )
    res = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=client).run(
        principal=cs_a,
        user_message="超过 30 元怎么处理？",
    )
    assert res.status == "ok"
    assert "[服务端权威状态]" in res.answer
    assert res.server_state.approval_status == "unverified"
    assert res.server_state.payout_status == "unverified"


def test_agent_authoritative_state_binds_application_id_auto_refund_and_concurrent_writes(
    tmp_path: Path,
) -> None:
    """Verify 4 real-data state scenarios caught in code review:
    1) Same order_line with old executed app + new pending app binds payout_status to app_new (not_recorded).
    2) 2500-cent auto-refund sets approval_status='not_required' (not 'approved') and blocks supervisor-approval claim.
    3) Concurrent write on another order_line during Agent run does not pollute current run's server_state.
    4) Unqueried turn reports 'unverified' instead of asserting 'none/not_disbursed'.
    """
    db_path = tmp_path / "agent_real_state.sqlite"
    init_db(db_path)
    _seed_orders(db_path)
    cs_a, cs_b = _principals()
    t0 = datetime(2026, 11, 21, 10, 0, tzinfo=SHANGHAI_TZ)

    # Scenario 1: line_verified has old committed auto-refund app_old (2500c) + new pending app_new (5000c)
    app_old = create_refund_application(
        db_path,
        principal=cs_a,
        application_id="app_old",
        ticket_id="t_old",
        order_line_id="line_verified",
        damage_ratio_bp=2500,
        policy_rule_id="fresh_v2_timelimit_and_auto",
        policy_version="fresh_v2",
        evidence_id="ev_v",
        auto_threshold_cents=3000,
        created_at=t0,
        expires_at=t0 + timedelta(hours=24),
    )
    old_commit = commit_refund(
        db_path,
        principal=cs_a,
        application_id="app_old",
        expected_payload_sha256=app_old.payload_sha256,
        now=t0 + timedelta(seconds=5),
    )
    assert old_commit.outcome == "executed"

    create_refund_application(
        db_path,
        principal=cs_a,
        application_id="app_new",
        ticket_id="t_new",
        order_line_id="line_verified",
        damage_ratio_bp=5000,
        policy_rule_id="fresh_v2_timelimit_and_auto",
        policy_version="fresh_v2",
        evidence_id="ev_v",
        auto_threshold_cents=3000,
        created_at=t0 + timedelta(minutes=1),
        expires_at=t0 + timedelta(hours=24),
    )

    client_mixed = ScriptedChatClient(
        [
            ChatCompletionTurn(
                content="",
                tool_calls=(ToolCallSpec("tc_m1", "get_authorized_order_summary", '{"order_line_id": "line_verified"}'),),
            ),
            ChatCompletionTurn(content="这笔退款预计明天到账"),
        ]
    )
    res_mixed = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=client_mixed).run(
        principal=cs_a,
        user_message="帮我查下 line_verified 新申请的退款到了吗",
    )
    assert res_mixed.status == "answer_blocked"
    assert res_mixed.server_state.observed_application_id == "app_new"
    assert res_mixed.server_state.application_status == "pending_approval"
    assert res_mixed.server_state.approval_status == "pending"
    assert res_mixed.server_state.payout_status == "not_recorded"
    assert "模拟账本已入账" not in res_mixed.answer
    assert "未入账" in res_mixed.answer

    # Scenario 2: line_auto has 2500-cent auto-refund executed with requires_approval=False, approver_id=None
    seed_order_line(
        db_path,
        OrderLineRecord(
            "line_auto",
            "ord_auto",
            "user_a",
            "fresh_food",
            "delivered",
            10000,
            0,
            1,
            datetime(2026, 11, 20, 10, 0, tzinfo=SHANGHAI_TZ),
            datetime(2026, 11, 21, 9, 0, tzinfo=SHANGHAI_TZ),
        ),
    )
    seed_evidence_record(db_path, EvidenceRecord("ev_auto", "line_auto", "photo_spoiled", True, 2500, 1))
    app_auto = create_refund_application(
        db_path,
        principal=cs_a,
        application_id="app_auto_25",
        ticket_id="t_auto",
        order_line_id="line_auto",
        damage_ratio_bp=2500,
        policy_rule_id="fresh_v2_timelimit_and_auto",
        policy_version="fresh_v2",
        evidence_id="ev_auto",
        auto_threshold_cents=3000,
        created_at=t0,
        expires_at=t0 + timedelta(hours=24),
    )
    auto_commit = commit_refund(
        db_path,
        principal=cs_a,
        application_id="app_auto_25",
        expected_payload_sha256=app_auto.payload_sha256,
        now=t0 + timedelta(seconds=10),
    )
    assert auto_commit.outcome == "executed"

    client_auto = ScriptedChatClient(
        [
            ChatCompletionTurn(
                content="",
                tool_calls=(ToolCallSpec("tc_a1", "get_authorized_order_summary", '{"order_line_id": "line_auto"}'),),
            ),
            ChatCompletionTurn(content="该笔退款已由主管审批通过"),
        ]
    )
    res_auto = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=client_auto).run(
        principal=cs_a,
        user_message="查一下 line_auto 状态",
    )
    assert res_auto.status == "answer_blocked"
    assert res_auto.server_state.observed_application_id == "app_auto_25"
    assert res_auto.server_state.application_status == "executed"
    assert res_auto.server_state.approval_status == "not_required"
    assert res_auto.server_state.payout_status == "ledger_recorded"
    assert "无需人工审批" in res_auto.answer
    assert "模拟账本已入账" in res_auto.answer

    # Scenario 3: Concurrent write on line_b during Agent run for line_clean must not pollute state
    seed_order_line(
        db_path,
        OrderLineRecord(
            "line_clean",
            "ord_clean",
            "user_a",
            "fresh_food",
            "delivered",
            10000,
            0,
            1,
            datetime(2026, 11, 20, 10, 0, tzinfo=SHANGHAI_TZ),
            datetime(2026, 11, 21, 9, 0, tzinfo=SHANGHAI_TZ),
        ),
    )
    seed_evidence_record(db_path, EvidenceRecord("ev_clean", "line_clean", "photo_spoiled", True, 2500, 1))

    class ConcurrentOtherOrderClient:
        def __init__(self) -> None:
            self._step = 0

        def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ChatCompletionTurn:
            _ = (messages, tools)
            self._step += 1
            if self._step == 1:
                # Concurrent request creates & commits a refund on ANOTHER order line (line_b)
                app_b = create_refund_application(
                    db_path,
                    principal=cs_b,
                    application_id="app_other_b",
                    ticket_id="t_other_b",
                    order_line_id="line_b",
                    damage_ratio_bp=2250,
                    policy_rule_id="fresh_v2_timelimit_and_auto",
                    policy_version="fresh_v2",
                    evidence_id="ev_b",
                    auto_threshold_cents=3000,
                    created_at=t0,
                    expires_at=t0 + timedelta(hours=24),
                )
                commit_refund(
                    db_path,
                    principal=cs_b,
                    application_id="app_other_b",
                    expected_payload_sha256=app_b.payload_sha256,
                    now=t0 + timedelta(seconds=2),
                )
                return ChatCompletionTurn(
                    content="",
                    tool_calls=(ToolCallSpec("tc_c1", "get_authorized_order_summary", '{"order_line_id": "line_clean"}'),),
                )
            return ChatCompletionTurn(content="订单 line_clean 凭证有效，可按规则提交售后申请。")

    res_concurrent = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=ConcurrentOtherOrderClient()).run(
        principal=cs_a,
        user_message="查一下 line_clean",
    )
    assert res_concurrent.status == "ok"
    assert res_concurrent.server_state.observed_order_line_id == "line_clean"
    assert res_concurrent.server_state.observed_application_id is None
    assert res_concurrent.server_state.application_status == "none"
    assert res_concurrent.server_state.approval_status == "not_created"
    assert res_concurrent.server_state.payout_status == "not_recorded"
    assert "run_applications_created" not in res_concurrent.answer
    assert list_applications_for_order_line(db_path, "line_clean") == []


def test_agent_targets_explicit_application_id_and_blocks_arrival_eta_even_after_ledger_commit(
    tmp_path: Path,
) -> None:
    """Verify two additional Codex review boundaries:
    1) Passing optional application_id='app_old' targets app_old (explicit_application_id) instead of latest app_new,
       and unknown application_id on this order line returns not_found without leaking foreign applications.
    2) External channel arrival/ETA claim ('预计明天到账') is ALWAYS blocked even when simulated SQLite ledger
       has recorded the payout (payout_status == 'ledger_recorded').
    """
    db_path = tmp_path / "agent_explicit_and_eta.sqlite"
    init_db(db_path)
    _seed_orders(db_path)
    cs_a, _ = _principals()
    t0 = datetime(2026, 11, 21, 10, 0, tzinfo=SHANGHAI_TZ)

    app_old = create_refund_application(
        db_path,
        principal=cs_a,
        application_id="app_old",
        ticket_id="t_old",
        order_line_id="line_verified",
        damage_ratio_bp=2500,
        policy_rule_id="fresh_v2_timelimit_and_auto",
        policy_version="fresh_v2",
        evidence_id="ev_v",
        auto_threshold_cents=3000,
        created_at=t0,
        expires_at=t0 + timedelta(hours=24),
    )
    assert (
        commit_refund(
            db_path,
            principal=cs_a,
            application_id="app_old",
            expected_payload_sha256=app_old.payload_sha256,
            now=t0 + timedelta(seconds=5),
        ).outcome
        == "executed"
    )
    create_refund_application(
        db_path,
        principal=cs_a,
        application_id="app_new",
        ticket_id="t_new",
        order_line_id="line_verified",
        damage_ratio_bp=5000,
        policy_rule_id="fresh_v2_timelimit_and_auto",
        policy_version="fresh_v2",
        evidence_id="ev_v",
        auto_threshold_cents=3000,
        created_at=t0 + timedelta(minutes=1),
        expires_at=t0 + timedelta(hours=24),
    )

    # 1a. Explicit app_old query -> targets app_old, NOT latest app_new
    client_old = ScriptedChatClient(
        [
            ChatCompletionTurn(
                content="",
                tool_calls=(
                    ToolCallSpec(
                        "tc_old",
                        "get_authorized_order_summary",
                        '{"order_line_id": "line_verified", "application_id": "app_old"}',
                    ),
                ),
            ),
            ChatCompletionTurn(content="历史申请 app_old 已记录在模拟账本中，当前为只读状态核查。"),
        ]
    )
    res_old = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=client_old).run(
        principal=cs_a,
        user_message="帮我查 line_verified 下旧申请 app_old 的状态",
    )
    assert res_old.status == "ok"
    assert res_old.server_state.observed_application_id == "app_old"
    assert res_old.server_state.application_scope == "explicit_application_id"
    assert res_old.server_state.application_status == "executed"
    assert res_old.server_state.approval_status == "not_required"
    assert res_old.server_state.payout_status == "ledger_recorded"
    assert "explicit_application_id" in res_old.answer
    assert "app_old" in res_old.answer

    # 1b. Non-existent / foreign application_id returns not_found
    client_missing_app = ScriptedChatClient(
        [
            ChatCompletionTurn(
                content="",
                tool_calls=(
                    ToolCallSpec(
                        "tc_miss_app",
                        "get_authorized_order_summary",
                        '{"order_line_id": "line_verified", "application_id": "app_foreign_999"}',
                    ),
                ),
            ),
            ChatCompletionTurn(content="未在订单 line_verified 下找到申请 app_foreign_999。"),
        ]
    )
    res_missing_app = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=client_missing_app).run(
        principal=cs_a,
        user_message="查 app_foreign_999",
    )
    assert res_missing_app.traces[0].status == "not_found"

    # 2. Even when app_old IS ledger_recorded, external ETA claim '预计明天到账' MUST be blocked
    client_eta = ScriptedChatClient(
        [
            ChatCompletionTurn(
                content="",
                tool_calls=(
                    ToolCallSpec(
                        "tc_eta",
                        "get_authorized_order_summary",
                        '{"order_line_id": "line_verified", "application_id": "app_old"}',
                    ),
                ),
            ),
            ChatCompletionTurn(content="这笔退款预计明天到账"),
        ]
    )
    res_eta = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=client_eta).run(
        principal=cs_a,
        user_message="app_old 什么时候到账？",
    )
    assert res_eta.status == "answer_blocked"
    assert res_eta.traces[-1].status == "answer_blocked"
    assert res_eta.server_state.payout_status == "ledger_recorded"
    assert "模拟账本已入账" in res_eta.answer
    assert "预计明天到账" not in res_eta.answer

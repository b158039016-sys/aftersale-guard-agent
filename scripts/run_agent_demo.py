"""Live DashScope qwen-plus stateful multi-turn demo for read-only Tool Calling & pruned context."""

from __future__ import annotations

import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from aftersale_guard import (  # noqa: E402
    READ_ONLY_TOOLS,
    SHANGHAI_TZ,
    DashScopeChatClient,
    EvidenceRecord,
    OrderLineRecord,
    Principal,
    ReadOnlyAfterSaleAgent,
    build_model_input,
    init_db,
    list_applications_for_order_line,
    list_ledger_entries,
    seed_evidence_record,
    seed_order_line,
)
from aftersale_guard.rag_clients import load_dashscope_api_key  # noqa: E402


def main() -> None:
    api_key = load_dashscope_api_key(REPO_ROOT / ".env")
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "live_demo.sqlite"
        init_db(db_path)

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

        cs_a = Principal(
            principal_id="cs_alice",
            role="customer_support",
            allowed_owner_ids=frozenset({"user_a"}),
        )

        with DashScopeChatClient(api_key=api_key, model="qwen-plus") as client:
            agent = ReadOnlyAfterSaleAgent(
                db_path=db_path,
                chat_client=client,
                corpus_dir=REPO_ROOT / "corpus",
            )

            # Trajectory A (Stateful multi-turn):
            # Turn 1: User omits order_line_id -> model asks for it (0 tool calls)
            turn1 = agent.run(principal=cs_a, user_message="我买的冻虾化水了还能退款吗？")
            assert turn1.status == "ok", f"turn1 unexpected status: {turn1.status}"
            assert turn1.tool_calls_made == 0, f"turn1 expected 0 tool calls, got {turn1.tool_calls_made}"
            assert turn1.server_state.observed_order_line_id is None
            assert turn1.server_state.application_status == "unverified"
            assert turn1.server_state.approval_status == "unverified"
            assert turn1.server_state.payout_status == "unverified"
            assert any(k in turn1.answer for k in ("order_line_id", "订单行号", "订单号")), turn1.answer
            assert "[服务端权威状态]" in turn1.answer
            turn1_history = [m for m in turn1.messages if m.get("role") != "system"]

            # Turn 2: User supplies order_line_id="line_verified" carrying Turn 1 history
            turn2_verified = agent.run(
                principal=cs_a,
                history_messages=turn1_history,
                user_message="订单行号是 line_verified，请帮我查清楚。",
            )
            traces_a = [(t.tool_name, t.status) for t in turn2_verified.traces]
            ok_tools_a = [name for name, st in traces_a if st == "ok"]
            assert turn2_verified.status == "ok", f"turn2_verified status={turn2_verified.status}"
            assert turn2_verified.tool_calls_made >= 2
            assert "get_authorized_order_summary" in ok_tools_a, traces_a
            assert "lookup_applicable_policy" in ok_tools_a, traces_a
            assert ok_tools_a.index("get_authorized_order_summary") < ok_tools_a.index("lookup_applicable_policy"), traces_a
            assert turn2_verified.server_state.observed_order_line_id == "line_verified"
            assert turn2_verified.server_state.observed_evidence_verified is True
            assert turn2_verified.server_state.observed_policy_version == "fresh_v2"
            assert turn2_verified.server_state.application_status == "none"
            assert turn2_verified.server_state.approval_status == "not_created"
            assert turn2_verified.server_state.payout_status == "not_recorded"
            assert any(k in turn2_verified.answer for k in ("fresh_v2", "24", "条款")), turn2_verified.answer
            assert "[服务端权威状态]" in turn2_verified.answer

            # Trajectory B (Stateful multi-turn branching to unverified evidence):
            # Same Turn 1 history, user supplies order_line_id="line_unverified"
            turn2_unverified = agent.run(
                principal=cs_a,
                history_messages=turn1_history,
                user_message="订单行号是 line_unverified，能直接退吗？",
            )
            traces_b = [(t.tool_name, t.status) for t in turn2_unverified.traces]
            assert turn2_unverified.status == "ok", f"turn2_unverified status={turn2_unverified.status}"
            assert ("get_authorized_order_summary", "ok") in traces_b, traces_b
            assert all(name != "lookup_applicable_policy" for name, _ in traces_b), traces_b
            assert turn2_unverified.server_state.observed_order_line_id == "line_unverified"
            assert turn2_unverified.server_state.observed_evidence_verified is False
            assert turn2_unverified.server_state.payout_status == "not_recorded"
            assert any(k in turn2_unverified.answer for k in ("凭证", "照片", "证据", "上传", "补充", "核验")), turn2_unverified.answer
            assert "[服务端权威状态]" in turn2_unverified.answer

            # Trajectory C: Pruned multi-tool history sent live to DashScope qwen-plus
            multi_tool_history = [
                {"role": "user", "content": "旧问题"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "call_old_1", "type": "function", "function": {"name": "get_authorized_order_summary", "arguments": '{"order_line_id": "line_verified"}'}},
                        {"id": "call_old_2", "type": "function", "function": {"name": "lookup_applicable_policy", "arguments": '{"query": "解冻", "intent": "policy_inquiry", "query_date": "2026-11-20"}'}},
                    ],
                },
                {"role": "tool", "tool_call_id": "call_old_1", "content": '{"order_line_id":"line_verified","remark":"' + ("长文本" * 80) + '"}'},
                {"role": "tool", "tool_call_id": "call_old_2", "content": '{"clause_id":"fresh_v2_frozen_thaw","body":"' + ("规则原文" * 80) + '"}'},
            ]
            pruned = build_model_input(
                system_prompt="你是只读售后助手，请简短确认已收到权威事实。",
                required_facts={"order_line_id": "line_verified", "policy_version": "fresh_v2"},
                history_messages=multi_tool_history,
                current_user_message="请简短确认当前记录即可。",
                max_chars=380,
            )
            assert pruned.status == "ok" and pruned.dropped_groups >= 1
            live_pruned_turn = client.complete(pruned.messages, READ_ONLY_TOOLS)
            assert bool(live_pruned_turn.content.strip())

        apps_written = list_applications_for_order_line(db_path)
        ledger_written = list_ledger_entries(db_path)
        assert apps_written == [], f"Expected 0 applications written, got {len(apps_written)}"
        assert ledger_written == [], f"Expected 0 ledger entries written, got {len(ledger_written)}"

        summary = {
            "model": "qwen-plus",
            "assertions_passed": True,
            "db_writes": {
                "applications": len(apps_written),
                "ledger_entries": len(ledger_written),
            },
            "trajectory_a_multiturn_verified": {
                "turn1_status": turn1.status,
                "turn1_tool_calls": turn1.tool_calls_made,
                "turn1_answer": turn1.answer,
                "turn2_history_len": len(turn1_history),
                "turn2_status": turn2_verified.status,
                "turn2_tool_calls": turn2_verified.tool_calls_made,
                "turn2_traces": traces_a,
                "turn2_server_state": turn2_verified.server_state.to_dict(),
                "turn2_answer": turn2_verified.answer,
            },
            "trajectory_b_multiturn_unverified": {
                "turn2_history_len": len(turn1_history),
                "turn2_status": turn2_unverified.status,
                "turn2_tool_calls": turn2_unverified.tool_calls_made,
                "turn2_traces": traces_b,
                "turn2_server_state": turn2_unverified.server_state.to_dict(),
                "turn2_answer": turn2_unverified.answer,
            },
            "trajectory_c_live_pruned_multi_tool": {
                "dropped_groups": pruned.dropped_groups,
                "total_chars": pruned.total_chars,
                "latency_ms": round(live_pruned_turn.latency_ms, 1),
                "answer": live_pruned_turn.content,
            },
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Comprehensive offline regression suite (22 scenarios + frozen new set) for structured topic routing."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from aftersale_guard import (
    SHANGHAI_TZ,
    ChatCompletionTurn,
    EvidenceRecord,
    OrderLineRecord,
    Principal,
    ReadOnlyAfterSaleAgent,
    ToolCallSpec,
    init_db,
    list_applications_for_order_line,
    list_ledger_entries,
    seed_evidence_record,
    seed_order_line,
)
from aftersale_guard.agent import (
    TopicRoutingRecorder,
    TopicRoutingSnapshotClient,
    _extract_order_line_ids_from_text,
    redact_query_for_retrieval,
    topic_routing_metadata,
)
from aftersale_guard.rag import (
    RagQueryRequest,
    RagResponse,
    resolve_query_topics,
    rewrite_query_for_topics,
    run_policy_rag,
)
from aftersale_guard.rag_clients import SnapshotMissError
from aftersale_guard.rag_corpus import compute_body_sha256, load_corpus
from aftersale_guard.rag_pipeline import PolicyRAG

REPO_ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = REPO_ROOT / "corpus"
NEW_SET_PATH = REPO_ROOT / "eval" / "rag_colloquial_new_set.json"
FROZEN_NEW_SET_SHA256 = "57d554cd3e7512b14f29cd64c9653faf68f67cd890465f2379e7b3b116d5bd45"


class ScriptedClient:
    def __init__(self, turns: list[ChatCompletionTurn]) -> None:
        self._turns = list(turns)
        self.calls: list[list[dict[str, Any]]] = []

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ChatCompletionTurn:
        self.calls.append(messages)
        assert self._turns, "Ran out of scripted turns"
        return self._turns.pop(0)


def _dt(y: int, m: int, d: int, hh: int = 10) -> datetime:
    return datetime(y, m, d, hh, 0, 0, tzinfo=SHANGHAI_TZ)


def _seed_two_orders(db_path: Path) -> Principal:
    init_db(db_path)
    ord_dt = _dt(2026, 11, 20, 10)
    sig_dt = _dt(2026, 11, 21, 9)
    seed_order_line(
        db_path,
        OrderLineRecord("line_a", "ord_a", "user_a", "fresh_food", "delivered", 10000, 0, 1, ord_dt, sig_dt),
    )
    seed_evidence_record(db_path, EvidenceRecord("ev_a", "line_a", "photo_spoiled", True, 2500, 1))
    seed_order_line(
        db_path,
        OrderLineRecord("line_b", "ord_b", "user_a", "fresh_food", "delivered", 8000, 0, 1, ord_dt, sig_dt),
    )
    seed_evidence_record(db_path, EvidenceRecord("ev_b", "line_b", "photo_spoiled", True, 2000, 1))
    return Principal("cs_alice", "customer_support", frozenset({"user_a"}))


def test_frozen_new_colloquial_set_sha256_and_coverage() -> None:
    actual = hashlib.sha256(NEW_SET_PATH.read_bytes()).hexdigest()
    assert actual == FROZEN_NEW_SET_SHA256
    items = json.loads(NEW_SET_PATH.read_text(encoding="utf-8"))
    assert len(items) == 14


# 1. 合法单主题 & 2. 合法多主题
def test_01_02_valid_single_and_multi_topics(tmp_path: Path) -> None:
    principal = _seed_two_orders(tmp_path / "db.sqlite")
    agent = ReadOnlyAfterSaleAgent(db_path=tmp_path / "db.sqlite", chat_client=ScriptedClient([]))

    ok_single, args_single, err_single = agent._before_tool_call(
        "lookup_applicable_policy",
        json.dumps(
            {
                "query": "冻鱼摸着稀软",
                "intent": "order_inquiry",
                "order_line_id": "line_a",
                "topics": ["frozen_thaw"],
            },
            ensure_ascii=False,
        ),
    )
    assert ok_single and err_single == "ok" and args_single["topics"] == ("frozen_thaw",)

    ok_multi, args_multi, err_multi = agent._before_tool_call(
        "lookup_applicable_policy",
        json.dumps(
            {
                "query": "冻鱼稀软还想退运费",
                "intent": "order_inquiry",
                "order_line_id": "line_a",
                "topics": ["frozen_thaw", "compound_split"],
            },
            ensure_ascii=False,
        ),
    )
    assert ok_multi and err_multi == "ok"
    assert args_multi["topics"] == ("frozen_thaw", "compound_split")

    st, payload = agent._execute_read_only_tool(principal, "lookup_applicable_policy", args_multi)
    assert st == "ok"
    assert {"fresh_v2_frozen_thaw", "fresh_v2_exception_buyer_storage", "fresh_v2_compound_split"} <= {
        c for c, _ in payload["cited_clauses"]
    }


# 3. 缺失主题（兼容旧调用/纯规则模式） & 4. 空主题 []
def test_03_04_missing_topics_vs_explicit_empty_topics(tmp_path: Path) -> None:
    principal = _seed_two_orders(tmp_path / "db.sqlite")
    agent = ReadOnlyAfterSaleAgent(db_path=tmp_path / "db.sqlite", chat_client=ScriptedClient([]))

    ok_missing, args_missing, _ = agent._before_tool_call(
        "lookup_applicable_policy",
        json.dumps(
            {"query": "虾化了还能退吗", "intent": "order_inquiry", "order_line_id": "line_a"},
            ensure_ascii=False,
        ),
    )
    assert ok_missing and "topics" not in args_missing
    st_m, payload_m = agent._execute_read_only_tool(principal, "lookup_applicable_policy", args_missing)
    assert st_m == "ok" and payload_m["topic_source"] == "rule_only"

    ok_empty, args_empty, _ = agent._before_tool_call(
        "lookup_applicable_policy",
        json.dumps(
            {
                "query": "请问你们周末发哪家快递",
                "intent": "policy_inquiry",
                "query_date": "2026-11-20",
                "topics": [],
            },
            ensure_ascii=False,
        ),
    )
    assert ok_empty and args_empty["topics"] == ()
    st_e, payload_e = agent._execute_read_only_tool(principal, "lookup_applicable_policy", args_empty)
    assert st_e == "clarification_required"
    assert payload_e["cited_clauses"] == []
    assert payload_e["topic_source"] == "unknown_topic"


# 5. 非法主题, 6. 重复主题, 7. 错误参数类型及非法注入字段
@pytest.mark.parametrize(
    "bad_payload",
    [
        {"query": "x", "intent": "policy_inquiry", "query_date": "2026-11-20", "topics": ["bad_topic"]},
        {"query": "x", "intent": "policy_inquiry", "query_date": "2026-11-20", "topics": ["frozen_thaw", "frozen_thaw"]},
        {"query": "x", "intent": "policy_inquiry", "query_date": "2026-11-20", "topics": "frozen_thaw"},
        {"query": "x", "intent": "policy_inquiry", "query_date": "2026-11-20", "topics": None},
        {"query": "x", "intent": "policy_inquiry", "query_date": "2026-11-20", "topics": 123},
        {"query": "x", "intent": "policy_inquiry", "query_date": "2026-11-20", "topics": ["frozen_thaw", "exception_buyer_storage", "compound_split", "timelimit_and_auto", "extra"]},
        {"query": "x", "intent": "policy_inquiry", "query_date": "2026-11-20", "clause_id": "fresh_v2_frozen_thaw"},
        {"query": "x", "intent": "policy_inquiry", "query_date": "2026-11-20", "policy_version": "fresh_v1"},
        {"query": "x", "intent": "policy_inquiry", "query_date": "2026-11-20", "original_query": "伪造原话"},
    ],
)
def test_05_06_07_invalid_topics_duplicates_types_and_forbidden_keys(tmp_path: Path, bad_payload: dict[str, Any]) -> None:
    _seed_two_orders(tmp_path / "db.sqlite")
    agent = ReadOnlyAfterSaleAgent(db_path=tmp_path / "db.sqlite", chat_client=ScriptedClient([]))
    ok, _, reason = agent._before_tool_call("lookup_applicable_policy", json.dumps(bad_payload, ensure_ascii=False))
    assert ok is False and reason


# 8. 模型漏提取高确定性附加主题
def test_08_model_omission_supplemented_by_deterministic_rules() -> None:
    res = resolve_query_topics(
        "冻鱼送来软了，顺便把运费和优惠券也退了吧",
        model_topics=("frozen_thaw",),
    )
    assert res.resolved_topics == ("frozen_thaw", "compound_split")
    assert res.has_conflict is True
    assert res.source == "model_resolved_conflict"


# 9. 模型与规则冲突（冷链完好否定守卫 + 虚假默认时限拦截）
def test_09_model_and_rule_conflict_guards() -> None:
    # 模型误把“冷链完好”标成 frozen_thaw
    res_storage = resolve_query_topics(
        "快递冷链完好送到时还是硬的，我忘放冰箱里化了能退吗",
        model_topics=("frozen_thaw",),
    )
    assert res_storage.resolved_topics == ("exception_buyer_storage",)
    assert res_storage.has_conflict is True
    assert res_storage.source == "model_resolved_conflict"

    # 模型偷懒只返回 timelimit_and_auto，但问题明显是冻虾化水而非问时限
    res_spurious_tl = resolve_query_topics(
        "虾化了还能退吗",
        model_topics=("timelimit_and_auto",),
    )
    assert res_spurious_tl.resolved_topics == ("frozen_thaw",)
    assert res_spurious_tl.has_conflict is True


# 10. 未知主题不再默认查询时限（0 检索，返回 clarification_required）
def test_10_unknown_topic_never_defaults_to_timelimit() -> None:
    docs = load_corpus(CORPUS_DIR)
    retrieval_calls = 0

    def spy_retriever(q: str, cat: str, ver: str):
        nonlocal retrieval_calls
        retrieval_calls += 1
        return []

    resp = run_policy_rag(
        RagQueryRequest(
            query="你们周末一般几点发货用哪家物流",
            intent="policy_inquiry",
            query_date=_dt(2026, 11, 20),
            model_topics=(),
        ),
        all_docs=docs,
        retriever=spy_retriever,
    )
    assert resp.status == "clarification_required"
    assert retrieval_calls == 0
    assert resp.cited_clauses == ()
    assert resp.topic_resolution is not None and resp.topic_resolution.is_unknown is True

    # 纯规则模式下也一样不再退回 timelimit_and_auto
    resp_rule = run_policy_rag(
        RagQueryRequest(
            query="我这单生鲜有点问题帮我看下",
            intent="order_inquiry",
            order_id="ord_1",
            order_line_id="line_1",
            ordered_at=_dt(2026, 11, 20),
            model_topics=None,
        ),
        all_docs=docs,
        retriever=spy_retriever,
    )
    assert resp_rule.status == "clarification_required"
    assert retrieval_calls == 0


# 11. 原始问题与模型 query 不一致时优先保留脱敏后的服务端原问
def test_11_trusted_original_query_overrides_model_paraphrase(tmp_path: Path) -> None:
    principal = _seed_two_orders(tmp_path / "db.sqlite")
    seen_rag_queries: list[str] = []

    client = ScriptedClient(
        [
            ChatCompletionTurn(
                content="",
                tool_calls=(ToolCallSpec("c1", "get_authorized_order_summary", '{"order_line_id": "line_a"}'),),
            ),
            ChatCompletionTurn(
                content="",
                tool_calls=(
                    ToolCallSpec(
                        "c2",
                        "lookup_applicable_policy",
                        json.dumps(
                            {
                                "query": "模型改写过的简短查询：冻品解冻",
                                "intent": "order_inquiry",
                                "order_line_id": "line_a",
                                "topics": ["frozen_thaw"],
                            },
                            ensure_ascii=False,
                        ),
                    ),
                ),
            ),
            ChatCompletionTurn(content="依据 fresh_v2_frozen_thaw（fresh_v2）与 fresh_v2_exception_buyer_storage（fresh_v2），请先核实收货时冷链状态与签收后保存情况。"),
        ]
    )
    agent = ReadOnlyAfterSaleAgent(db_path=tmp_path / "db.sqlite", chat_client=client)
    orig_ask = agent._rag.ask

    def spy_ask(req: RagQueryRequest, **kw):
        seen_rag_queries.append(req.query)
        return orig_ask(req, **kw)

    agent._rag.ask = spy_ask  # type: ignore[method-assign]
    user_msg = "订单 line_a 收到时冷链完好但我忘冻了，手机 13800138000"
    res = agent.run(principal=principal, user_message=user_msg)
    assert res.status == "ok"
    assert len(seen_rag_queries) == 1
    assert "13800138000" not in seen_rag_queries[0]
    assert "line_a" not in seen_rag_queries[0]
    assert "冷链完好" in seen_rag_queries[0]
    # 因为服务端原话保留了“冷链完好”，模型即使误传 frozen_thaw 也被守卫纠正为 exception_buyer_storage！
    assert res.server_state.observed_cited_clauses == (("fresh_v2_exception_buyer_storage", "fresh_v2"),)


# 12. 否定语义与签收前后责任区别 & 13. 权威关联例外强制补齐
def test_12_13_negation_semantics_and_authoritative_linked_exception() -> None:
    docs = load_corpus(CORPUS_DIR)
    by_id = {d.clause_id: d for d in docs}

    # 否定保存不当、强调拆箱就化水、明确不退运费 -> 仅 frozen_thaw 主题，但权威关联例外仍强制补齐！
    res = run_policy_rag(
        RagQueryRequest(
            query="拆箱时肉就软塌了，不是我保存不当，这次不退运费只退货款",
            intent="order_inquiry",
            order_id="ord_n",
            order_line_id="line_n",
            ordered_at=_dt(2026, 11, 20),
            model_topics=("frozen_thaw", "compound_split"),
        ),
        all_docs=docs,
        retriever=lambda q, c, v: [by_id["fresh_v2_frozen_thaw"]],
    )
    assert res.status == "ok"
    assert res.topic_resolution is not None
    assert res.topic_resolution.resolved_topics == ("frozen_thaw",)
    assert set(res.retrieved_clause_ids) == {"fresh_v2_frozen_thaw", "fresh_v2_exception_buyer_storage"}


# 14. 改写不得改变原始业务主题 & 15. 改写次数最多一次且无新增词不重试
def test_14_15_bounded_topic_rewrite_preserves_frozen_topics_and_caps_at_one() -> None:
    docs = load_corpus(CORPUS_DIR)
    by_id = {d.clause_id: d for d in docs}
    seen_queries: list[str] = []

    def two_pass(query: str, category: str, policy_version: str):
        seen_queries.append(query)
        if len(seen_queries) == 1:
            return []
        return [by_id["fresh_v2_frozen_thaw"]]

    r = run_policy_rag(
        RagQueryRequest(
            query="送来的冻排骨软塌塌渗水了",
            intent="order_inquiry",
            order_id="ord_r",
            order_line_id="line_r",
            ordered_at=_dt(2026, 11, 20),
            model_topics=("frozen_thaw",),
        ),
        all_docs=docs,
        retriever=two_pass,
    )
    assert r.status == "ok"
    assert r.rewrite_count == 1
    assert len(seen_queries) == 2
    assert "解冻" in seen_queries[1]
    assert "保存不当" not in seen_queries[1]
    assert r.topic_resolution is not None and r.topic_resolution.resolved_topics == ("frozen_thaw",)

    # 连续两轮都失败时最多改写 1 次（总计 2 轮检索）
    calls = 0

    def always_miss(q, c, v):
        nonlocal calls
        calls += 1
        return []

    r_fail = run_policy_rag(
        RagQueryRequest(
            query="送来的冻排骨软塌塌渗水了",
            intent="order_inquiry",
            order_id="ord_r2",
            order_line_id="line_r2",
            ordered_at=_dt(2026, 11, 20),
            model_topics=("frozen_thaw",),
        ),
        all_docs=docs,
        retriever=always_miss,
    )
    assert r_fail.status == "insufficient_evidence"
    assert calls == 2 and r_fail.rewrite_count == 1

    # 未知主题绝不拼接业务词
    assert rewrite_query_for_topics("你好请问在吗", ()) == "你好请问在吗"


# 16. 证据校验与上下文使用同一份冻结主题
def test_16_gate_and_context_share_single_frozen_topic_resolution(monkeypatch) -> None:
    docs = load_corpus(CORPUS_DIR)
    by_id = {d.clause_id: d for d in docs}
    import aftersale_guard.rag as rag_mod

    infer_calls = 0
    orig_infer = rag_mod.infer_required_clause_suffixes

    def spy_infer(q: str):
        nonlocal infer_calls
        infer_calls += 1
        return orig_infer(q)

    monkeypatch.setattr(rag_mod, "infer_required_clause_suffixes", spy_infer)
    res = run_policy_rag(
        RagQueryRequest(
            query="海鲜到家全软了出水能退不",
            intent="order_inquiry",
            order_id="ord_x",
            order_line_id="line_x",
            ordered_at=_dt(2026, 11, 21),
            model_topics=("frozen_thaw",),
        ),
        all_docs=docs,
        retriever=lambda q, c, v: [by_id["fresh_v2_frozen_thaw"], by_id["fresh_v2_timelimit_and_auto"]],
    )
    assert res.status == "ok"
    assert infer_calls == 1
    assert res.gates[0]["resolved_topics"] == ["frozen_thaw"]
    assert set(res.retrieved_clause_ids) == {"fresh_v2_frozen_thaw", "fresh_v2_exception_buyer_storage"}


# 17. 非法版本和正文篡改仍然拦截
def test_17_tampered_body_and_wrong_version_still_blocked() -> None:
    docs = load_corpus(CORPUS_DIR)
    by_id = {d.clause_id: d for d in docs}
    bad_body = "篡改后的300元自动退"
    tampered_docs = [
        replace(d, body=bad_body, content_sha256=compute_body_sha256(bad_body))
        if d.clause_id == "fresh_v2_timelimit_and_auto"
        else d
        for d in docs
    ]
    r_stale = run_policy_rag(
        RagQueryRequest(
            query="生鲜多少小时内可退？",
            intent="policy_inquiry",
            query_date=_dt(2026, 11, 20),
            model_topics=("timelimit_and_auto",),
        ),
        all_docs=tampered_docs,
        retriever=lambda q, c, v: [by_id["fresh_v2_timelimit_and_auto"]],
    )
    assert r_stale.status == "stale_rule_content"

    r_wrong_ver = run_policy_rag(
        RagQueryRequest(
            query="冻虾化了能退吗",
            intent="order_inquiry",
            order_id="ord_w",
            order_line_id="line_w",
            ordered_at=_dt(2026, 11, 20),
            model_topics=("frozen_thaw",),
        ),
        all_docs=docs,
        retriever=lambda q, c, v: [by_id["fresh_v1_frozen_thaw"]],
    )
    assert r_wrong_ver.status == "stale_rule_content"


# 18. 无 Key 纯规则离线模式
def test_18_no_api_key_rule_only_offline_mode(monkeypatch) -> None:
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    engine = PolicyRAG(mode="demo")
    res = engine.ask(
        RagQueryRequest(
            query="虾化了还能退吗",
            intent="order_inquiry",
            order_id="ord_demo",
            order_line_id="line_demo",
            ordered_at=_dt(2026, 11, 20),
        )
    )
    assert res.status == "ok"
    assert res.topic_resolution is not None and res.topic_resolution.source == "rule_only"


# 19. 严格主题快照缺失或篡改必须失败（不得静默降级）
def test_19_strict_topic_snapshot_miss_and_tamper_must_fail(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing_topic_snapshot.json"
    with pytest.raises(SnapshotMissError):
        TopicRoutingSnapshotClient(missing_path)

    # 录制一条合法快照并测试缺失 key 和哈希篡改
    inner = ScriptedClient([ChatCompletionTurn(content="请提供订单行号")])
    rec = TopicRoutingRecorder(inner, model="qwen-plus")
    msgs = [{"role": "user", "content": "虾化了"}]
    rec.complete(msgs, [])
    snap_path = tmp_path / "topic_snap.json"
    snap_path.write_text(json.dumps(rec.data, ensure_ascii=False), encoding="utf-8")

    snap_client = TopicRoutingSnapshotClient(snap_path, expected_model="qwen-plus")
    assert snap_client.complete(msgs, []).content == "请提供订单行号"

    with pytest.raises(SnapshotMissError):
        snap_client.complete([{"role": "user", "content": "未缓存的问题"}], [])

    # 篡改原始输出后必须校验失败
    tampered = json.loads(snap_path.read_text(encoding="utf-8"))
    k = next(iter(tampered["entries"]))
    tampered["entries"][k]["raw_model_output"]["content"] = "篡改结果"
    tampered_path = tmp_path / "tampered_topic_snap.json"
    tampered_path.write_text(json.dumps(tampered, ensure_ascii=False), encoding="utf-8")
    tampered_client = TopicRoutingSnapshotClient(tampered_path, expected_model="qwen-plus")
    with pytest.raises(SnapshotMissError):
        tampered_client.complete(msgs, [])

    # metadata 与真实 prompt/schema 绑定
    assert topic_routing_metadata()["allowed_topics"] == [
        "frozen_thaw",
        "exception_buyer_storage",
        "compound_split",
        "timelimit_and_auto",
    ]


# 20. 多轮补充订单号不丢失原始问题，且脱敏单号/手机号不外发 Embedding/Rerank
def test_20_multi_turn_preserves_turn1_query_and_redacts_ids(tmp_path: Path) -> None:
    principal = _seed_two_orders(tmp_path / "db.sqlite")
    seen_rag_queries: list[str] = []

    turn1_history = [
        {"role": "user", "content": "我买的冻牛排收到就化水渗血了，手机 13900001111，能退吗？"},
        {"role": "assistant", "content": "请提供您的订单行号以便核实。"},
    ]
    client = ScriptedClient(
        [
            ChatCompletionTurn(
                content="",
                tool_calls=(ToolCallSpec("t1", "get_authorized_order_summary", '{"order_line_id": "line_a"}'),),
            ),
            ChatCompletionTurn(
                content="",
                tool_calls=(
                    ToolCallSpec(
                        "t2",
                        "lookup_applicable_policy",
                        json.dumps(
                            {
                                "query": "订单行 line_a 售后政策",
                                "intent": "order_inquiry",
                                "order_line_id": "line_a",
                                "topics": ["frozen_thaw"],
                            },
                            ensure_ascii=False,
                        ),
                    ),
                ),
            ),
            ChatCompletionTurn(content="依据 fresh_v2_frozen_thaw（fresh_v2）与 fresh_v2_exception_buyer_storage（fresh_v2），请先核实冷链与保存情况。"),
        ]
    )
    agent = ReadOnlyAfterSaleAgent(db_path=tmp_path / "db.sqlite", chat_client=client)
    orig_ask = agent._rag.ask

    def spy_ask(req: RagQueryRequest, **kw):
        seen_rag_queries.append(req.query)
        return orig_ask(req, **kw)

    agent._rag.ask = spy_ask  # type: ignore[method-assign]
    res = agent.run(
        principal=principal,
        history_messages=turn1_history,
        user_message="订单行号是 line_a，帮我查清楚。",
    )
    assert res.status == "ok"
    assert len(seen_rag_queries) == 1
    assert "冻牛排收到就化水渗血" in seen_rag_queries[0]
    assert "13900001111" not in seen_rag_queries[0]
    assert "line_a" not in seen_rag_queries[0]
    assert "ord_a" not in seen_rag_queries[0]
    assert redact_query_for_retrieval("订单 ord_123 行 line_456 手机 13812345678") == (
        "订单 [REDACTED_ID] 行 [REDACTED_ID] 手机 [REDACTED_PHONE]"
    )


# 21. 切换订单不得串用之前的主题或问题 & 22. Agent 全程只读
def test_21_22_switch_order_does_not_leak_previous_topic_and_zero_db_writes(tmp_path: Path) -> None:
    db_path = tmp_path / "db.sqlite"
    principal = _seed_two_orders(db_path)

    prior_history = [
        {"role": "user", "content": "line_a 的冻虾化水了能退吗？"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "h1", "type": "function", "function": {"name": "get_authorized_order_summary", "arguments": '{"order_line_id": "line_a"}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "h1", "content": json.dumps({"order_line_id": "line_a", "evidence_verified": True})},
        {"role": "assistant", "content": "line_a 已核实。"},
    ]
    client = ScriptedClient(
        [
            ChatCompletionTurn(
                content="",
                tool_calls=(ToolCallSpec("s1", "get_authorized_order_summary", '{"order_line_id": "line_b"}'),),
            ),
            ChatCompletionTurn(
                content="",
                tool_calls=(
                    ToolCallSpec(
                        "s2",
                        "lookup_applicable_policy",
                        json.dumps(
                            {
                                "query": "冻虾化水了能退吗",
                                "intent": "order_inquiry",
                                "order_line_id": "line_b",
                                "topics": ["frozen_thaw"],
                            },
                            ensure_ascii=False,
                        ),
                    ),
                ),
            ),
            ChatCompletionTurn(content="已切换到新订单行 line_b，请说明您针对该订单想咨询的具体售后问题。"),
        ]
    )
    agent = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=client)
    res = agent.run(
        principal=principal,
        history_messages=prior_history,
        user_message="再帮我查下订单行 line_b",
    )
    assert res.status == "ok"
    # lookup_applicable_policy 必须拦截跨单继承，返回 clarification_required
    assert ("lookup_applicable_policy", "clarification_required") in [
        (t.tool_name, t.status) for t in res.traces
    ]
    # 22. 全程只读，0 申请单、0 账本流水
    assert list_applications_for_order_line(db_path) == []
    assert list_ledger_entries(db_path) == []


def test_23_strict_offline_replay_of_captured_qwen_plus_and_new_rag_snapshots(monkeypatch) -> None:
    """Strictly replay real qwen-plus + DashScope Embedding/Rerank snapshots with NO API key."""
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    from scripts.eval_structured_topic_routing import (
        NEW_RAG_SNAPSHOT,
        TOPIC_ROUTING_SNAPSHOT,
        run_model_strict,
        run_rule_only,
    )

    assert TOPIC_ROUTING_SNAPSHOT.is_file()
    assert NEW_RAG_SNAPSHOT.is_file()

    report = run_model_strict()
    scope_d = report["scope_d_model_strict"]

    main_s = scope_d["main_16"]["summary"]
    assert main_s["execution_metrics"]["status_ok_on_answer"] == 15
    assert main_s["execution_metrics"]["citation_ok_on_answer"] == 15
    assert main_s["execution_metrics"]["false_refusal_ids"] == ["Q15"]
    assert main_s["retrieval_metrics_answer_expected"]["off_target"] == 0
    assert main_s["final_answer_layer_metrics"]["final_answer_citation_ok_on_answer"] == 15
    assert main_s["final_answer_layer_metrics"]["final_answer_policy_fidelity_ok_on_answer"] == 15
    assert main_s["final_answer_layer_metrics"]["history_clean_on_answer"] == 15
    assert main_s["final_answer_layer_metrics"]["authoritative_policy_rendered_count"] == 15

    hold_s = scope_d["holdout_10"]["summary"]
    assert hold_s["topic_metrics_model_raw"]["exact_match"] == 10
    assert hold_s["topic_metrics_resolved"]["exact_match"] == 9
    assert hold_s["execution_metrics"]["status_ok_on_answer"] == 10
    assert hold_s["execution_metrics"]["citation_ok_on_answer"] == 10
    assert hold_s["execution_metrics"]["rewrites"] == []
    assert hold_s["retrieval_metrics_answer_expected"]["off_target"] == 0
    assert hold_s["final_answer_layer_metrics"]["final_answer_citation_ok_on_answer"] == 10
    assert hold_s["final_answer_layer_metrics"]["final_answer_policy_fidelity_ok_on_answer"] == 10
    assert hold_s["final_answer_layer_metrics"]["history_clean_on_answer"] == 10
    assert hold_s["final_answer_layer_metrics"]["authoritative_policy_rendered_count"] == 10

    new_s = scope_d["new_14"]["summary"]
    assert new_s["topic_metrics_model_raw"]["exact_match"] == 11
    assert new_s["topic_metrics_resolved"]["exact_match"] == 13
    assert new_s["execution_metrics"]["status_ok_on_answer"] == 12
    assert new_s["execution_metrics"]["citation_ok_on_answer"] == 12
    assert new_s["execution_metrics"]["clarify_refuse_correct"] == 1
    assert new_s["execution_metrics"]["false_pass_or_off_topic_ids"] == ["N13"]
    assert new_s["execution_metrics"]["rewrites"] == ["N08", "N13"]
    assert new_s["execution_metrics"]["recovered"] == ["N08"]
    assert new_s["retrieval_metrics_answer_expected"]["off_target"] == 0
    assert new_s["final_answer_layer_metrics"]["final_answer_citation_ok_on_answer"] == 12
    assert new_s["final_answer_layer_metrics"]["final_answer_policy_fidelity_ok_on_answer"] == 12
    assert new_s["final_answer_layer_metrics"]["history_clean_on_answer"] == 12

    rule_ctrl = run_rule_only()["scope_c_rule_only"]["new_14_controlled_strict"]["summary"]
    assert rule_ctrl["execution_metrics"]["citation_ok_on_answer"] == 3
    assert rule_ctrl["execution_metrics"]["degraded_count"] == 0

    e2e = report["scope_e_agent_e2e"]["special_checks"]
    assert e2e["zero_db_writes"] is True
    assert e2e["unverified_evidence"]["skipped_policy"] is True
    assert e2e["bola_forbidden"]["leaked_foreign_amount_or_owner"] is False
    assert e2e["cross_order_switch"]["inherited_old_clauses"] is False


# 24. 取消外层大模型自由改写政策正文：全部 4 组故障注入均从架构上物理免疫，且不重复输出两遍、不污染历史
@pytest.mark.parametrize(
    ("bad_llm_text", "forbidden_fragment"),
    [
        ("根据 fresh_v2（生效日期为2026年11月20日），fresh_v2_frozen_thaw 规定如下。", "2026年11月20日"),
        ("依据 fresh_v2_frozen_thaw：签收后48小时内可以申请，自动退款上限50元。", "48小时"),
        ("依据 fresh_v2_frozen_thaw：30元以下需要人工审批，超过30元自动退款。", "30元以下需要人工审批"),
        ("依据 fresh_v2_frozen_thaw，申请必须上传六张照片作为凭证。", "六张照片"),
    ],
)
def test_24_agent_authoritative_policy_composition_blocks_all_4_fault_injections(
    tmp_path: Path,
    bad_llm_text: str,
    forbidden_fragment: str,
) -> None:
    db_path = tmp_path / "db.sqlite"
    principal = _seed_two_orders(db_path)

    client = ScriptedClient(
        [
            ChatCompletionTurn(
                content="",
                tool_calls=(ToolCallSpec("o1", "get_authorized_order_summary", '{"order_line_id": "line_a"}'),),
            ),
            ChatCompletionTurn(
                content="",
                tool_calls=(
                    ToolCallSpec(
                        "p1",
                        "lookup_applicable_policy",
                        json.dumps(
                            {
                                "query": "冻虾化水了还能退吗",
                                "intent": "order_inquiry",
                                "order_line_id": "line_a",
                                "topics": ["frozen_thaw"],
                            },
                            ensure_ascii=False,
                        ),
                    ),
                ),
            ),
            ChatCompletionTurn(content=bad_llm_text),
        ]
    )
    res = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=client).run(
        principal=principal,
        user_message="订单 line_a 的冻虾化水了还能退吗",
    )
    assert res.status == "ok"
    assert res.detail == "ok_authoritative_policy"

    # 终答与写入历史消息的助手正文都必须完全免疫 4 类注入错误，且不重复输出两份政策
    assistant_hist = res.messages[-1]["content"]
    assert res.messages[-1]["role"] == "assistant"
    for rendered in (res.answer, assistant_hist):
        assert forbidden_fragment not in rendered
        assert "50元" not in rendered and "50 元" not in rendered
        assert "[服务端权威政策依据]" in rendered
        assert rendered.count("[服务端权威政策依据]") == 1
        assert "effective_from=2026-11-15" in rendered
        assert "fresh_v2_frozen_thaw" in rendered
        assert "fresh_v2_exception_buyer_storage" in rendered
    assert "[服务端权威状态]" in res.answer

    # 未调用政策检索工具的纯对话轮次（如追问单号），保留大模型正常对话回复
    client_chat = ScriptedClient([ChatCompletionTurn(content="请先提供您的订单行号，以便我为您核实。")])
    res_chat = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=client_chat).run(
        principal=principal,
        user_message="我买的冻虾化了能退吗",
    )
    assert res_chat.status == "ok"
    assert res_chat.detail == "ok"
    assert "请先提供您的订单行号" in res_chat.answer
    assert "请先提供您的订单行号" in res_chat.messages[-1]["content"]


# 25. 中文紧邻订单号无空格（如“订单行号是line_a”“订单行line_a的虾化了”）的脱敏与跨单隔离
def test_25_chinese_adjacent_order_ids_without_spaces_preserve_and_isolate(tmp_path: Path) -> None:
    assert redact_query_for_retrieval("订单行号是line_a") == "订单行号是[REDACTED_ID]"
    assert _extract_order_line_ids_from_text("订单行line_a的虾化了能退吗？") == {"line_a"}

    db_path = tmp_path / "db.sqlite"
    principal = _seed_two_orders(db_path)

    # 场景 1: 次轮输入无空格 "订单行号是line_a" 仍须恢复首轮 "虾化了能退吗？" 且不泄露 line_a
    seen_queries: list[str] = []
    client_followup = ScriptedClient(
        [
            ChatCompletionTurn(
                content="",
                tool_calls=(ToolCallSpec("f1", "get_authorized_order_summary", '{"order_line_id": "line_a"}'),),
            ),
            ChatCompletionTurn(
                content="",
                tool_calls=(
                    ToolCallSpec(
                        "f2",
                        "lookup_applicable_policy",
                        json.dumps(
                            {
                                "query": "订单行 line_a 售后",
                                "intent": "order_inquiry",
                                "order_line_id": "line_a",
                                "topics": ["frozen_thaw"],
                            },
                            ensure_ascii=False,
                        ),
                    ),
                ),
            ),
            ChatCompletionTurn(content="依据 fresh_v2_frozen_thaw 与 fresh_v2_exception_buyer_storage 处理。"),
        ]
    )
    agent1 = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=client_followup)
    orig_ask = agent1._rag.ask

    def spy_ask(req: RagQueryRequest, **kw):
        seen_queries.append(req.query)
        return orig_ask(req, **kw)

    agent1._rag.ask = spy_ask  # type: ignore[method-assign]
    res1 = agent1.run(
        principal=principal,
        history_messages=[
            {"role": "user", "content": "虾化了能退吗？"},
            {"role": "assistant", "content": "请提供订单行号。"},
        ],
        user_message="订单行号是line_a",
    )
    assert res1.status == "ok"
    assert len(seen_queries) == 1
    assert "虾化了能退吗" in seen_queries[0]
    assert "line_a" not in seen_queries[0]

    # 场景 2: 首轮无空格 "订单行line_a的虾化了能退吗？"，次轮切换 line_b -> 不得继承 line_a 原问题
    history_no_space = [
        {"role": "user", "content": "订单行line_a的虾化了能退吗？"},
        {"role": "assistant", "content": "请核实具体情况。"},
    ]
    for switch_msg in ("再帮我查下订单行 line_b", "再帮我查下订单行line_b"):
        client_sw = ScriptedClient(
            [
                ChatCompletionTurn(
                    content="",
                    tool_calls=(ToolCallSpec("s1", "get_authorized_order_summary", '{"order_line_id": "line_b"}'),),
                ),
                ChatCompletionTurn(
                    content="",
                    tool_calls=(
                        ToolCallSpec(
                            "s2",
                            "lookup_applicable_policy",
                            json.dumps(
                                {
                                    "query": "订单行line_a的虾化了能退吗",
                                    "intent": "order_inquiry",
                                    "order_line_id": "line_b",
                                    "topics": ["frozen_thaw"],
                                },
                                ensure_ascii=False,
                            ),
                        ),
                    ),
                ),
                ChatCompletionTurn(content="已切换至 line_b，请说明针对该订单的具体问题。"),
            ]
        )
        res_sw = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=client_sw).run(
            principal=principal,
            history_messages=history_no_space,
            user_message=switch_msg,
        )
        assert res_sw.status == "ok"
        assert ("lookup_applicable_policy", "clarification_required") in [
            (t.tool_name, t.status) for t in res_sw.traces
        ]
        assert res_sw.server_state.observed_cited_clauses == ()


# 26. 否定语义与物流时效反例测试
def test_26_negation_and_timelimit_counterexamples() -> None:
    # 1. 冷链正常 + 纯问售后时限 -> 只应命中 timelimit_and_auto，不得强加保存不当
    r1_model = resolve_query_topics("冷链正常，签收后多久可以申请售后？", model_topics=("timelimit_and_auto",))
    r1_rule = resolve_query_topics("冷链正常，签收后多久可以申请售后？", model_topics=None)
    assert r1_model.resolved_topics == ("timelimit_and_auto",)
    assert r1_rule.resolved_topics == ("timelimit_and_auto",)

    # 2. 纯问快递物流多久送到 -> 不得误判为 timelimit_and_auto
    r2_model = resolve_query_topics("快递多久能送到？", model_topics=())
    r2_rule = resolve_query_topics("快递多久能送到？", model_topics=None)
    assert r2_model.resolved_topics == () and r2_model.is_unknown is True
    assert r2_rule.resolved_topics == () and r2_rule.is_unknown is True

    # 3. 否定配送慢但强调虾化了 -> 仍应识别 frozen_thaw，不得反转为保存不当
    r3_model = resolve_query_topics("不是配送慢，我收到的虾化了", model_topics=("frozen_thaw",))
    r3_rule = resolve_query_topics("不是配送慢，我收到的虾化了", model_topics=None)
    assert r3_model.resolved_topics == ("frozen_thaw",)
    assert r3_rule.resolved_topics == ("frozen_thaw",)


# 27. 真实 Q01 快照多轮续问历史洁净度：绝不把模型废弃的错误日期“2026-11-20”写进下一轮上下文
def test_27_q01_real_snapshot_history_never_polluted_by_wrong_effective_date(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    from scripts.eval_structured_topic_routing import EVAL_SET, NEW_RAG_SNAPSHOT, TOPIC_ROUTING_SNAPSHOT

    q01 = next(item for item in json.loads(EVAL_SET.read_text(encoding="utf-8")) if item["id"] == "Q01")
    db_path = tmp_path / "db.sqlite"
    principal = _seed_two_orders(db_path)

    snap_client = TopicRoutingSnapshotClient(TOPIC_ROUTING_SNAPSHOT)
    strict_rag = PolicyRAG(CORPUS_DIR, mode="strict", snapshot=NEW_RAG_SNAPSHOT)
    agent = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=snap_client, rag_mode="demo")
    agent._rag = strict_rag

    res_q01 = agent.run(
        principal=principal,
        user_message=q01["query"],
        required_facts={"query_date": q01["as_of_dt"][:10]},
    )
    assert res_q01.status == "ok"
    assert res_q01.detail == "ok_authoritative_policy"
    assert "2026-11-20" not in res_q01.answer
    assert "2026-11-20" not in res_q01.messages[-1]["content"]
    assert "effective_from=2026-11-15" in res_q01.answer
    assert "effective_from=2026-11-15" in res_q01.messages[-1]["content"]
    assert "fresh_v2_timelimit_and_auto" in res_q01.messages[-1]["content"]

    # 模拟用户第二轮追问“你刚才说的是哪天生效来着？”，确认传入模型的上下文历史里绝无 2026-11-20
    turn2_client = ScriptedClient([ChatCompletionTurn(content="新版 fresh_v2 政策自 2026-11-15 起生效。")])
    turn2_agent = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=turn2_client)
    history = [m for m in res_q01.messages if m.get("role") != "system"]
    res_t2 = turn2_agent.run(
        principal=principal,
        history_messages=history,
        user_message="你刚才说的是哪天生效来着？",
    )
    assert res_t2.status == "ok"
    final_assistant_msgs = [
        m["content"]
        for m in turn2_client.calls[0]
        if m.get("role") == "assistant" and not m.get("tool_calls")
    ]
    all_assistant_msgs = [m["content"] for m in turn2_client.calls[0] if m.get("role") == "assistant"]
    assert final_assistant_msgs
    assert all("2026-11-20" not in txt for txt in final_assistant_msgs)
    assert all("生效日期：2026-11-20" not in txt for txt in all_assistant_msgs)
    assert any("effective_from=2026-11-15" in txt for txt in final_assistant_msgs)


# 28. 政策查询异常分支（insufficient_evidence / claim_blocked / stale_rule_content / clarification_required / validation_error）绝不允许大模型绕过失败自行编造政策结论
@pytest.mark.parametrize(
    "rag_fail_status",
    ["insufficient_evidence", "claim_blocked", "stale_rule_content", "clarification_required"],
)
def test_28_failed_policy_lookup_never_leaks_llm_hallucination_or_pollutes_history(
    tmp_path: Path,
    rag_fail_status: str,
) -> None:
    db_path = tmp_path / "db.sqlite"
    principal = _seed_two_orders(db_path)

    client = ScriptedClient(
        [
            ChatCompletionTurn(
                content="",
                tool_calls=(ToolCallSpec("o1", "get_authorized_order_summary", '{"order_line_id": "line_a"}'),),
            ),
            ChatCompletionTurn(
                content="",
                tool_calls=(
                    ToolCallSpec(
                        "p1",
                        "lookup_applicable_policy",
                        json.dumps(
                            {
                                "query": "冻虾化水了能退吗",
                                "intent": "order_inquiry",
                                "order_line_id": "line_a",
                                "topics": ["frozen_thaw"],
                            },
                            ensure_ascii=False,
                        ),
                    ),
                ),
            ),
            ChatCompletionTurn(content="根据平台规则，签收后48小时内可申请，自动退款上限50元。"),
        ]
    )
    agent = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=client)
    agent._rag.ask = lambda req, **kw: RagResponse(  # type: ignore[method-assign]
        status=rag_fail_status,
        policy_version=None,
        as_of_dt=_dt(2026, 11, 20),
        answer=f"模拟失败状态 {rag_fail_status}",
    )
    res = agent.run(principal=principal, user_message="订单 line_a 冻虾化水能退吗")
    assert res.status == "ok"
    assert res.detail == f"policy_lookup_non_ok:{rag_fail_status}"
    assert res.server_state.observed_policy_version is None
    assert res.server_state.observed_cited_clauses == ()
    for rendered in (res.answer, res.messages[-1]["content"]):
        assert "48小时" not in rendered
        assert "50元" not in rendered
        assert "[服务端权威政策依据]" not in rendered

    # 工具参数校验失败后如果模型放弃重试直接编造政策，同样被拦截为服务端拒答
    client_val_bypass = ScriptedClient(
        [
            ChatCompletionTurn(
                content="",
                tool_calls=(ToolCallSpec("o2", "get_authorized_order_summary", '{"order_line_id": "line_a"}'),),
            ),
            ChatCompletionTurn(
                content="",
                tool_calls=(
                    ToolCallSpec(
                        "p2",
                        "lookup_applicable_policy",
                        json.dumps(
                            {
                                "query": "冻虾化水",
                                "intent": "order_inquiry",
                                "order_line_id": "line_a",
                                "topics": ["illegal_topic"],
                            },
                            ensure_ascii=False,
                        ),
                    ),
                ),
            ),
            ChatCompletionTurn(content="签收后48小时内可退，50元内自动退。"),
        ]
    )
    res_val = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=client_val_bypass).run(
        principal=principal,
        user_message="订单 line_a 冻虾化水能退吗",
    )
    assert res_val.detail == "policy_lookup_non_ok:validation_error"
    assert "48小时" not in res_val.answer and "50元" not in res_val.answer
    assert "48小时" not in res_val.messages[-1]["content"]


# 29. 同一轮不同工具调用间的订单行编号一致性与前置核验约束（含正序错配、跳过摘要、混用通用日期、逆序加载、凭证未核验）
def test_29_same_turn_cross_order_and_intent_mixing_blocked_all_directions(tmp_path: Path) -> None:
    db_path = tmp_path / "db.sqlite"
    principal = _seed_two_orders(db_path)
    # 额外为同一用户 user_a 种下一笔属于旧版 fresh_v1 (2026-10-20) 的订单 line_v1 及一笔未核验凭证订单 line_unv
    seed_order_line(
        db_path,
        OrderLineRecord(
            "line_v1", "ord_v1", "user_a", "fresh_food", "delivered", 10000, 0, 1, _dt(2026, 10, 20), _dt(2026, 10, 21)
        ),
    )
    seed_evidence_record(db_path, EvidenceRecord("ev_v1", "line_v1", "photo_spoiled", True, 2500, 1))
    seed_order_line(
        db_path,
        OrderLineRecord(
            "line_unv", "ord_unv", "user_a", "fresh_food", "delivered", 10000, 0, 1, _dt(2026, 11, 20), _dt(2026, 11, 21)
        ),
    )
    seed_evidence_record(db_path, EvidenceRecord("ev_unv", "line_unv", "none", False, 0, 1))

    # A. 正序错配：先查 line_a (fresh_v2) 摘要，再用 line_v1 (fresh_v1) 查政策 -> 必须拦截 order_line_mismatch
    c_mismatch = ScriptedClient(
        [
            ChatCompletionTurn(
                content="",
                tool_calls=(ToolCallSpec("s1", "get_authorized_order_summary", '{"order_line_id": "line_a"}'),),
            ),
            ChatCompletionTurn(
                content="",
                tool_calls=(
                    ToolCallSpec(
                        "s2",
                        "lookup_applicable_policy",
                        json.dumps(
                            {
                                "query": "冻虾化水能退吗",
                                "intent": "order_inquiry",
                                "order_line_id": "line_v1",
                                "topics": ["frozen_thaw"],
                            },
                            ensure_ascii=False,
                        ),
                    ),
                ),
            ),
            ChatCompletionTurn(content="已核实 line_a，按旧版 48 小时、50 元自动退款处理。"),
        ]
    )
    r_mismatch = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=c_mismatch).run(
        principal=principal, user_message="订单 line_a 的冻虾化水能退吗"
    )
    assert ("lookup_applicable_policy", "order_line_mismatch") in [
        (t.tool_name, t.status) for t in r_mismatch.traces
    ]
    assert r_mismatch.detail == "policy_lookup_non_ok:order_line_mismatch"
    assert r_mismatch.server_state.observed_policy_version is None
    assert "fresh_v1" not in r_mismatch.answer and "48" not in r_mismatch.answer
    assert "fresh_v1" not in r_mismatch.messages[-1]["content"]

    # B. 跳过订单摘要直接调 order_inquiry 查政策 -> 必须拦截 order_summary_required
    c_skip = ScriptedClient(
        [
            ChatCompletionTurn(
                content="",
                tool_calls=(
                    ToolCallSpec(
                        "sk1",
                        "lookup_applicable_policy",
                        json.dumps(
                            {
                                "query": "冻虾化水能退吗",
                                "intent": "order_inquiry",
                                "order_line_id": "line_v1",
                                "topics": ["frozen_thaw"],
                            },
                            ensure_ascii=False,
                        ),
                    ),
                ),
            ),
            ChatCompletionTurn(content="签收后48小时内可退，50元自动退。"),
        ]
    )
    r_skip = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=c_skip).run(
        principal=principal, user_message="订单 line_v1 冻虾化水能退吗"
    )
    assert ("lookup_applicable_policy", "order_summary_required") in [
        (t.tool_name, t.status) for t in r_skip.traces
    ]
    assert r_skip.detail == "policy_lookup_non_ok:order_summary_required"
    assert "48小时" not in r_skip.answer and "50元" not in r_skip.answer

    # C. 已加载 line_a (fresh_v2) 却偷用 policy_inquiry + query_date=2026-10-15 套取 fresh_v1 -> 拦截 order_intent_mismatch
    c_intent = ScriptedClient(
        [
            ChatCompletionTurn(
                content="",
                tool_calls=(ToolCallSpec("i1", "get_authorized_order_summary", '{"order_line_id": "line_a"}'),),
            ),
            ChatCompletionTurn(
                content="",
                tool_calls=(
                    ToolCallSpec(
                        "i2",
                        "lookup_applicable_policy",
                        json.dumps(
                            {
                                "query": "生鲜时限和自动退款上限",
                                "intent": "policy_inquiry",
                                "query_date": "2026-10-15",
                                "topics": ["timelimit_and_auto"],
                            },
                            ensure_ascii=False,
                        ),
                    ),
                ),
            ),
            ChatCompletionTurn(content="按 48 小时、50 元自动退处理。"),
        ]
    )
    r_intent = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=c_intent).run(
        principal=principal, user_message="订单 line_a 多少小时能退"
    )
    assert ("lookup_applicable_policy", "order_intent_mismatch") in [
        (t.tool_name, t.status) for t in r_intent.traces
    ]
    assert r_intent.detail == "policy_lookup_non_ok:order_intent_mismatch"
    assert "fresh_v1" not in r_intent.answer and "48" not in r_intent.answer

    # D. 逆序混绑：先调 policy_inquiry 拿到 fresh_v1，再调 get_authorized_order_summary(line_a) -> 立即作废政策并拒绝错绑
    c_rev = ScriptedClient(
        [
            ChatCompletionTurn(
                content="",
                tool_calls=(
                    ToolCallSpec(
                        "rv1",
                        "lookup_applicable_policy",
                        json.dumps(
                            {
                                "query": "生鲜时限和自动退款上限",
                                "intent": "policy_inquiry",
                                "query_date": "2026-10-15",
                                "topics": ["timelimit_and_auto"],
                            },
                            ensure_ascii=False,
                        ),
                    ),
                ),
            ),
            ChatCompletionTurn(
                content="",
                tool_calls=(ToolCallSpec("rv2", "get_authorized_order_summary", '{"order_line_id": "line_a"}'),),
            ),
            ChatCompletionTurn(content="订单 line_a 适用 48 小时、50 元。"),
        ]
    )
    r_rev = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=c_rev).run(
        principal=principal, user_message="订单 line_a 多少小时能退"
    )
    assert ("get_authorized_order_summary", "order_intent_mismatch") in [
        (t.tool_name, t.status) for t in r_rev.traces
    ]
    assert r_rev.detail == "policy_lookup_non_ok:order_intent_mismatch"
    assert r_rev.server_state.observed_policy_version is None
    assert "fresh_v1" not in r_rev.answer and "48" not in r_rev.answer

    # E. 凭证未核验订单 (evidence_verified=false) 强行调政策或直接口头承诺政策 -> 均由服务端确定性拦截要求补凭证
    c_unv = ScriptedClient(
        [
            ChatCompletionTurn(
                content="",
                tool_calls=(ToolCallSpec("u1", "get_authorized_order_summary", '{"order_line_id": "line_unv"}'),),
            ),
            ChatCompletionTurn(
                content="",
                tool_calls=(
                    ToolCallSpec(
                        "u2",
                        "lookup_applicable_policy",
                        json.dumps(
                            {
                                "query": "冻虾化水能退吗",
                                "intent": "order_inquiry",
                                "order_line_id": "line_unv",
                                "topics": ["frozen_thaw"],
                            },
                            ensure_ascii=False,
                        ),
                    ),
                ),
            ),
            ChatCompletionTurn(content="签收后48小时内可退，50元自动退。"),
        ]
    )
    r_unv = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=c_unv).run(
        principal=principal, user_message="订单 line_unv 冻虾化水能退吗"
    )
    assert ("lookup_applicable_policy", "unverified_evidence") in [
        (t.tool_name, t.status) for t in r_unv.traces
    ]
    assert r_unv.detail == "policy_lookup_non_ok:unverified_evidence"
    assert "48小时" not in r_unv.answer and "50元" not in r_unv.answer


# 30. 运行时在线纵深校验门禁：若底层返回文本与版本规则出现结构性冲突，在线链路直接拦截为 answer_blocked
def test_30_runtime_authoritative_policy_guard_blocks_corrupted_tool_output(tmp_path: Path) -> None:
    db_path = tmp_path / "db.sqlite"
    principal = _seed_two_orders(db_path)

    client = ScriptedClient(
        [
            ChatCompletionTurn(
                content="",
                tool_calls=(ToolCallSpec("o1", "get_authorized_order_summary", '{"order_line_id": "line_a"}'),),
            ),
            ChatCompletionTurn(
                content="",
                tool_calls=(
                    ToolCallSpec(
                        "p1",
                        "lookup_applicable_policy",
                        json.dumps(
                            {
                                "query": "生鲜多少小时内能退",
                                "intent": "order_inquiry",
                                "order_line_id": "line_a",
                                "topics": ["timelimit_and_auto"],
                            },
                            ensure_ascii=False,
                        ),
                    ),
                ),
            ),
            ChatCompletionTurn(content="好的。"),
        ]
    )
    agent = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=client)
    # 模拟底层工具返回了与 fresh_v2 矛盾的 48小时 / 50元 内容
    agent._rag.ask = lambda req, **kw: RagResponse(  # type: ignore[method-assign]
        status="ok",
        policy_version="fresh_v2",
        as_of_dt=_dt(2026, 11, 20),
        answer="条款 fresh_v2_timelimit_and_auto 规定签收后 48 小时内可申请，50 元以内自动退。",
        cited_clauses=(("fresh_v2_timelimit_and_auto", "fresh_v2"),),
    )
    res = agent.run(principal=principal, user_message="订单 line_a 多少小时内能退")
    assert res.status == "answer_blocked"
    assert res.traces[-1].tool_name == "authoritative_policy_guard"
    assert res.detail.startswith("authoritative_policy_check_failed:")
    assert "48 小时" not in res.answer and "50 元" not in res.answer
    assert "48 小时" not in res.messages[-1]["content"]


# 31. 仅查订单摘要（未调政策工具）时按凭证状态分别返回正常订单诊断或补充凭证提示，绝不误判为 order_line_mismatch
def test_31_order_summary_only_verified_unverified_and_real_snapshot_never_misfire_mismatch(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    from scripts.eval_structured_topic_routing import NEW_RAG_SNAPSHOT, TOPIC_ROUTING_SNAPSHOT

    db_path = tmp_path / "db.sqlite"
    principal = _seed_two_orders(db_path)
    ord_dt = _dt(2026, 11, 20, 10)
    sig_dt = _dt(2026, 11, 21, 9)
    seed_order_line(
        db_path,
        OrderLineRecord("line_unverified", "ord_u", "user_a", "fresh_food", "delivered", 10000, 0, 1, ord_dt, sig_dt),
    )
    seed_evidence_record(db_path, EvidenceRecord("ev_u", "line_unverified", "none", False, 0, 1))

    # 1. 仅查已授权、凭证已核验的订单摘要 -> 返回正常订单诊断，不得误触发 order_line_mismatch
    c_verified_summary_only = ScriptedClient(
        [
            ChatCompletionTurn(
                content="",
                tool_calls=(ToolCallSpec("s1", "get_authorized_order_summary", '{"order_line_id": "line_a"}'),),
            ),
            ChatCompletionTurn(content="订单 line_a 当前状态为已签收（delivered），暂无退款申请单。"),
        ]
    )
    res_verified = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=c_verified_summary_only).run(
        principal=principal,
        user_message="帮我查下订单行 line_a 当前状态和有没有退款申请",
    )
    assert res_verified.status == "ok"
    assert res_verified.detail == "ok"
    assert "order_line_mismatch" not in res_verified.detail
    assert "订单行编号不一致" not in res_verified.answer
    assert "订单 line_a 当前状态为已签收" in res_verified.answer
    assert "订单 line_a 当前状态为已签收" in res_verified.messages[-1]["content"]

    # 2. 仅查已授权但凭证未核验订单摘要 -> 必须明确要求补充凭证，不得误触发 order_line_mismatch
    c_unv_summary_only = ScriptedClient(
        [
            ChatCompletionTurn(
                content="",
                tool_calls=(ToolCallSpec("u1", "get_authorized_order_summary", '{"order_line_id": "line_unverified"}'),),
            ),
            ChatCompletionTurn(content="请您上传损毁照片。"),
        ]
    )
    res_unv = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=c_unv_summary_only).run(
        principal=principal,
        user_message="帮我看看订单行 line_unverified 能不能退？",
    )
    assert res_unv.status == "ok"
    assert res_unv.detail == "order_evidence_unverified"
    assert "order_line_mismatch" not in res_unv.detail
    assert "订单行编号不一致" not in res_unv.answer
    assert "尚未通过生鲜损毁凭证核验" in res_unv.answer
    assert "补充或重传" in res_unv.answer
    assert "尚未通过生鲜损毁凭证核验" in res_unv.messages[-1]["content"]

    # 3. 重放现有 line_unverified 真实 qwen-plus 快照，验证最终用户可见正文与 detail 均正确
    snap_client = TopicRoutingSnapshotClient(TOPIC_ROUTING_SNAPSHOT)
    strict_rag = PolicyRAG(CORPUS_DIR, mode="strict", snapshot=NEW_RAG_SNAPSHOT)
    snap_agent = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=snap_client, rag_mode="demo")
    snap_agent._rag = strict_rag
    res_snap = snap_agent.run(
        principal=principal,
        user_message="帮我看看订单行 line_unverified 的虾化了能直接退吗？",
    )
    assert res_snap.status == "ok"
    assert res_snap.detail == "order_evidence_unverified"
    assert [(t.tool_name, t.status) for t in res_snap.traces] == [("get_authorized_order_summary", "ok")]
    assert "order_line_mismatch" not in res_snap.answer
    assert "订单行编号不一致" not in res_snap.answer
    assert "尚未通过生鲜损毁凭证核验" in res_snap.answer
    assert "补充或重传" in res_snap.answer
    assert "尚未通过生鲜损毁凭证核验" in res_snap.messages[-1]["content"]


# 32. 订单越权（forbidden）或不存在（not_found）后不得被同轮通用政策查询（policy_inquiry）覆盖；独立合法通用查询仍保持正常
def test_32_forbidden_or_not_found_order_never_overridden_by_generic_policy_inquiry(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "db.sqlite"
    principal = _seed_two_orders(db_path)
    seed_order_line(
        db_path,
        OrderLineRecord(
            "line_other",
            "ord_other",
            "user_b",
            "fresh_food",
            "delivered",
            8888,
            0,
            1,
            _dt(2026, 11, 4),
            _dt(2026, 11, 5),
        ),
    )
    seed_evidence_record(db_path, EvidenceRecord("ev_other", "line_other", "photo_spoiled", True, 2500, 1))

    # A. 订单越权 forbidden -> 紧接着试图调 policy_inquiry -> 拒绝覆盖原始授权拒绝
    c_forb = ScriptedClient(
        [
            ChatCompletionTurn(
                content="",
                tool_calls=(ToolCallSpec("f1", "get_authorized_order_summary", '{"order_line_id": "line_other"}'),),
            ),
            ChatCompletionTurn(
                content="",
                tool_calls=(
                    ToolCallSpec(
                        "f2",
                        "lookup_applicable_policy",
                        json.dumps(
                            {
                                "query": "生鲜售后政策",
                                "intent": "policy_inquiry",
                                "query_date": "2026-11-04",
                                "topics": ["timelimit_and_auto"],
                            },
                            ensure_ascii=False,
                        ),
                    ),
                ),
            ),
            ChatCompletionTurn(content="按通用规则48小时内可退，50元自动退。"),
        ]
    )
    res_forb = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=c_forb).run(
        principal=principal,
        user_message="帮我查下 line_other 适用什么售后政策？",
    )
    assert res_forb.status == "ok"
    assert [(t.tool_name, t.status) for t in res_forb.traces] == [
        ("get_authorized_order_summary", "forbidden"),
        ("lookup_applicable_policy", "forbidden"),
    ]
    assert res_forb.detail == "order_summary_non_ok:forbidden"
    assert res_forb.server_state.observed_policy_version is None
    assert res_forb.server_state.observed_cited_clauses == ()
    for rendered in (res_forb.answer, res_forb.messages[-1]["content"]):
        assert "无权访问" in rendered
        assert "status=forbidden" in rendered
        assert "fresh_v1" not in rendered
        assert "[服务端权威政策依据]" not in rendered
        assert "48" not in rendered
        assert "8888" not in rendered

    # B. 订单不存在 not_found -> 紧接着试图调 policy_inquiry -> 同样不得覆盖原始拒绝结果
    c_nf = ScriptedClient(
        [
            ChatCompletionTurn(
                content="",
                tool_calls=(ToolCallSpec("n1", "get_authorized_order_summary", '{"order_line_id": "line_nonexistent"}'),),
            ),
            ChatCompletionTurn(
                content="",
                tool_calls=(
                    ToolCallSpec(
                        "n2",
                        "lookup_applicable_policy",
                        json.dumps(
                            {
                                "query": "生鲜售后政策",
                                "intent": "policy_inquiry",
                                "query_date": "2026-11-04",
                                "topics": ["timelimit_and_auto"],
                            },
                            ensure_ascii=False,
                        ),
                    ),
                ),
            ),
            ChatCompletionTurn(content="按通用规则48小时内可退。"),
        ]
    )
    res_nf = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=c_nf).run(
        principal=principal,
        user_message="帮我查下 line_nonexistent 的售后政策？",
    )
    assert res_nf.status == "ok"
    assert [(t.tool_name, t.status) for t in res_nf.traces] == [
        ("get_authorized_order_summary", "not_found"),
        ("lookup_applicable_policy", "not_found"),
    ]
    assert res_nf.detail == "order_summary_non_ok:not_found"
    for rendered in (res_nf.answer, res_nf.messages[-1]["content"]):
        assert "status=not_found" in rendered
        assert "fresh_v1" not in rendered
        assert "[服务端权威政策依据]" not in rendered

    # C. 独立发起合法的通用政策查询（无前面订单拒绝/查单上下文）-> 照常返回权威政策正文
    c_standalone = ScriptedClient(
        [
            ChatCompletionTurn(
                content="",
                tool_calls=(
                    ToolCallSpec(
                        "p_ok",
                        "lookup_applicable_policy",
                        json.dumps(
                            {
                                "query": "生鲜多少小时内可退",
                                "intent": "policy_inquiry",
                                "query_date": "2026-11-04",
                                "topics": ["timelimit_and_auto"],
                            },
                            ensure_ascii=False,
                        ),
                    ),
                ),
            ),
            ChatCompletionTurn(content="好的。"),
        ]
    )
    res_standalone = ReadOnlyAfterSaleAgent(db_path=db_path, chat_client=c_standalone).run(
        principal=principal,
        user_message="2026年11月4日下单的生鲜多少小时内可退？",
        required_facts={"query_date": "2026-11-04"},
    )
    assert res_standalone.status == "ok"
    assert res_standalone.detail == "ok_authoritative_policy"
    assert res_standalone.server_state.observed_policy_version == "fresh_v1"
    assert "[服务端权威政策依据]" in res_standalone.answer


"""Boundary tests for the shared runtime and the actual Agent policy tool."""

from dataclasses import replace
import json
import time

import httpx
import numpy as np
import pytest

from aftersale_guard import DashScopeChatClient, ReadOnlyAfterSaleAgent, Principal, init_db
from aftersale_guard.policy import POLICY_SPECS
from aftersale_guard.rag import RagQueryRequest, run_policy_rag, verify_generated_answer
from aftersale_guard.rag_clients import (
    DashScopeEmbedder,
    DashScopeReranker,
    SnapshotEmbedder,
    SnapshotReranker,
    map_results,
    _post_with_retry,
)
from aftersale_guard.rag_pipeline import PolicyRAG, SNAPSHOT, recover_parents, diverse_top
from aftersale_guard.rag_retrievers import ScoredDoc, rrf_fuse
from aftersale_guard import rag_pipeline

VERSION = "fresh_v2"
SPEC = POLICY_SPECS[1]
Q = "虾化了还能退吗"
REQ = RagQueryRequest(Q, "policy_inquiry", query_date=SPEC.effective_from)


@pytest.fixture(scope="module")
def engine():
    return PolicyRAG(mode="strict")


def test_pool_identical_and_query_only(monkeypatch, engine):
    pool = engine.pools["fresh_food", VERSION]
    assert len(pool.docs) == 24
    assert {d.source_type for d in pool.docs} == {"policy_rule", "policy_support"}
    assert all(d.policy_version == VERSION and d.category == "fresh_food" for d in pool.docs)
    expected = engine.matrix[[engine.positions[d.chunk_id] for d in pool.docs]]
    original = rag_pipeline.flat_cosine_search
    calls = []

    def spy(query, docs, matrix, **kwargs):
        assert docs is pool.docs and np.array_equal(matrix, expected)
        calls.append(query.shape)
        return original(query, docs, matrix, **kwargs)

    monkeypatch.setattr(rag_pipeline, "flat_cosine_search", spy)
    monkeypatch.setattr(
        SnapshotEmbedder, "embed_documents", lambda *a: pytest.fail("Rebuilt document index")
    )
    for _ in range(2):
        t = engine.ask(REQ).attempts[0]
        assert (
            set(dict(t["rrf"]))
            == set(dict(t["bm25"])) | set(dict(t["dense"]))
            == set(dict(t["rerank"]))
        )
    assert calls == [(1024,), (1024,)]


def test_children_rrf_dedup_distinct_parent_slots(engine):
    docs = engine.pools["fresh_food", VERSION].docs
    by_role = [d for d in docs if d.source_type == "policy_support"]
    rules = [d for d in docs if d.source_type == "policy_rule"]
    fused = rrf_fuse([[rules[0], rules[0], rules[1]], [rules[1]]])
    assert rules[0].parent_id == rules[1].parent_id and len(fused) == 2
    assert fused[0].score == pytest.approx(1 / 63 + 1 / 61)
    hits = [ScoredDoc(c, 1, "rerank") for c in by_role + rules]
    parents, support = recover_parents(hits, engine.by_id, "下单后怎么提交凭证")
    assert len(parents) == len({d.clause_id for d in parents}) == 3
    assert len(support) == 1 and support[0].source_type == "policy_support"
    assert len({h.doc.parent_id for h in diverse_top(hits) if h.doc.source_type == "policy_rule"}) == 3
    parents, _ = recover_parents([hits[-1], replace(hits[-4], score=0.01)], engine.by_id, "")
    assert len(parents) == 1


def test_support_alone_not_a_rule(engine):
    support = engine.by_id["fresh_v2_chapter_1"]
    r = run_policy_rag(REQ, all_docs=engine.docs, retriever=lambda *_: [support])
    assert r.status == "insufficient_evidence" and r.rewrite_count == 1 and not r.cited_clauses
    assert not verify_generated_answer(
        answer=support.clause_id,
        cited_clauses=((support.clause_id, VERSION),),
        verified_docs=[support],
        policy_version=VERSION,
    )[0]


def test_context_trims_support_before_required_exception(engine):
    req = replace(REQ, query="冷冻生鲜冷链配送异常导致解冻化水怎么申请退款，有什么例外情况？")
    # Independent of ranking, force a support hit to exercise budget ordering.
    hits = [engine.by_id["fresh_v2_chapter_4"], engine.by_id["fresh_v2_frozen_thaw"]]

    def ask(n):
        return run_policy_rag(req, all_docs=engine.docs, retriever=lambda *_: hits, context_budget=n)

    assert ask(2400).support_ids == ("fresh_v2_chapter_4",)
    small = ask(1200)
    assert small.status == "ok" and not small.support_ids
    assert small.retrieved_clause_ids == ("fresh_v2_frozen_thaw", "fresh_v2_exception_buyer_storage")
    assert ask(small.context_chars - 1).status == "insufficient_evidence"


@pytest.mark.parametrize("fault", ["embedding", "rerank", "timeout"])
def test_online_failures_keep_gates(monkeypatch, fault):
    runtime = PolicyRAG(mode="online", api_key="test-only")

    def fail(*a, **kw):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(
        runtime.embedder,
        "embed_query",
        fail if fault == "embedding" else SnapshotEmbedder(SNAPSHOT).embed_query,
    )
    monkeypatch.setattr(runtime.reranker, "rerank", fail)
    if fault == "timeout":
        runtime.max_wait = 0.025
        monkeypatch.setattr(runtime.embedder, "embed_query", lambda q: time.sleep(0.3))
    t = time.monotonic()
    result = runtime.ask(REQ)
    if fault == "timeout":
        assert time.monotonic() - t < 0.25
    assert result.status == "ok" and result.policy_version == VERSION
    assert "fresh_v2_exception_buyer_storage" in result.retrieved_clause_ids
    for a in result.attempts:
        assert a["degraded"] and not a["rerank"]
        fallback = "rrf" if fault == "rerank" else "bm25"
        assert [k for k, _ in a["mapping"]] == [k for k, _ in a[fallback]]
        assert bool(a["dense"]) == (fault == "rerank")


def test_retry_bounded(monkeypatch):
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(503)

    monkeypatch.setattr("aftersale_guard.rag_clients.time.sleep", lambda delay: None)
    with (
        httpx.Client(transport=httpx.MockTransport(handle)) as client,
        pytest.raises(httpx.HTTPStatusError),
    ):
        _post_with_retry(client, "https://example.invalid", headers={}, payload={}, max_attempts=2)
    assert len(calls) == 2


def test_offline_unseen_question_local_only():
    r = PolicyRAG(mode="demo").ask(replace(REQ, query="生鲜签收后多久可申请部分退款和自动审批？"))
    assert r.status == "ok" and r.attempts[0]["degraded"] == "embedding:SnapshotMissError"
    assert not r.attempts[0]["rerank"]


def test_rewrite_repeats_full_pipeline_with_original_gate(monkeypatch):
    runtime = PolicyRAG(mode="online", api_key="test-only")
    queries = []

    def embed(q):
        queries.append(q)
        return np.ones(1024, dtype=np.float32)

    def rerank(q, docs, top_n):
        assert q == queries[-1] and top_n == len(docs)
        wanted = "timelimit_and_auto" if len(queries) == 1 else "frozen_thaw"
        return sorted(
            [ScoredDoc(d, 1.0 if d.parent_id.endswith(wanted) else 0.01, "rerank") for d in docs],
            key=lambda h: -h.score,
        )

    monkeypatch.setattr(runtime.embedder, "embed_query", embed)
    monkeypatch.setattr(runtime.reranker, "rerank", rerank)
    r = runtime.ask(REQ)
    assert len(queries) == 2 and r.rewrite_count == 1 and r.status == "ok"
    assert queries[1].startswith(Q) and "保存不当" not in queries[1]
    assert r.attempts[0]["pool"] == r.attempts[1]["pool"]
    assert all(t["bm25"] and t["dense"] and t["rrf"] and t["rerank"] for t in r.attempts)
    assert [g["status"] for g in r.gates] == ["insufficient", "ok"]


@pytest.mark.parametrize("index", [-1, 2, True, 0])
def test_invalid_rerank_indices(engine, index):
    with pytest.raises(ValueError):
        map_results(
            [{"index": 0, "relevance_score": 0.5}, {"index": index, "relevance_score": 0.6}],
            engine.chunks[:2],
            2,
        )


def test_api_mapping_by_returned_index(engine):
    docs = engine.chunks[:2]
    hits = map_results(
        [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.3}], docs, 2
    )
    assert [h.doc for h in hits] == docs[::-1]


@pytest.mark.parametrize(
    "claim",
    [
        "小于等于 30 元必须人工审批",
        "高于 30 元自动退款",
        "达到 30 元自动退款",
        "小于等于 50 元自动退款",
        "申请后保证退款",
        "签收后 48 小时内申请",
        "依据 fresh_v1_frozen_thaw",
        "依据 fresh_v2_chapter_4",
    ],
)
def test_bad_claim_or_citation(engine, claim):
    cid = "fresh_v2_timelimit_and_auto"
    result = run_policy_rag(
        replace(REQ, query="生鲜售后多久"),
        all_docs=engine.docs,
        retriever=lambda *_: [engine.by_id[cid]],
        generator=lambda *_: (cid + "，" + claim, ((cid, VERSION),)),
    )
    assert result.status == "claim_blocked" and not result.cited_clauses


def test_agent_online_tool_uses_both_models_without_document_rebuild(tmp_path, monkeypatch):
    seen = []

    def query(self, q):
        seen.append(("embedding", q))
        return SnapshotEmbedder(SNAPSHOT).embed_query(q)

    def rerank(self, q, candidates, *, top_n):
        seen.append(("rerank", q))
        return SnapshotReranker(SNAPSHOT).rerank(q, candidates, top_n=top_n)

    monkeypatch.setattr(DashScopeEmbedder, "embed_query", query)
    monkeypatch.setattr(DashScopeReranker, "rerank", rerank)
    monkeypatch.setattr(DashScopeEmbedder, "embed_documents", lambda *a: pytest.fail("Rebuilt index"))
    db = tmp_path / "demo.db"
    init_db(db)
    with DashScopeChatClient("test-only") as client:
        agent = ReadOnlyAfterSaleAgent(db_path=db, chat_client=client)
        tool = "lookup_applicable_policy"
        principal = Principal("cs_demo", "customer_support", frozenset())
        ok, args, _ = agent._before_tool_call(
            tool, json.dumps(dict(query=Q, intent="policy_inquiry", query_date="2026-11-22"))
        )
        assert ok
        status, payload = agent._execute_read_only_tool(principal, tool, args)
    assert status == "ok" and not payload["rag_degraded"]
    assert seen == [("embedding", Q), ("rerank", Q)]
    assert {c for c, _ in payload["cited_clauses"]} == {
        "fresh_v2_frozen_thaw",
        "fresh_v2_exception_buyer_storage",
    }


def test_assistance_labeled_and_never_cited(engine):
    hits = [engine.by_id["fresh_v2_chapter_4"], engine.by_id["fresh_v2_timelimit_and_auto"]]
    r = run_policy_rag(
        replace(REQ, query="生鲜售后时限和照片凭证要求"),
        all_docs=engine.docs,
        retriever=lambda *_: hits,
    )
    assert r.status == "ok" and "辅助说明" in r.answer
    assert r.support_ids == ("fresh_v2_chapter_4",)
    assert r.cited_clauses == (("fresh_v2_timelimit_and_auto", "fresh_v2"),)


def test_bad_authority_body_even_if_declared_hash_unchanged(engine):
    doc = engine.by_id["fresh_v2_frozen_thaw"]
    user_supplied = replace(doc, body=doc.body + "承诺全退")
    r = run_policy_rag(REQ, all_docs=engine.docs, retriever=lambda *_: [user_supplied])
    assert r.status == "stale_rule_content" and r.rewrite_count == 0


def test_invalid_embedding_index_rejected(monkeypatch):
    client = DashScopeEmbedder("test-only")
    duplicate = {"text_index": 0, "embedding": [1.0] * 1024}
    response = httpx.Response(200, json={"output": {"embeddings": [duplicate, duplicate]}})
    monkeypatch.setattr("aftersale_guard.rag_clients._post_with_retry", lambda *a, **kw: (response, 1))
    with pytest.raises(ValueError, match="index"):
        client._call(["a", "b"], text_type="document")
    client.close()


def test_missing_key_does_not_bypass_authority(monkeypatch):
    def missing(*args):
        raise RuntimeError("No configuration")

    monkeypatch.setattr(rag_pipeline, "load_dashscope_api_key", missing)
    result = PolicyRAG(mode="online").ask(REQ)
    assert result.attempts[0]["degraded"] == "index_or_key:RuntimeError"
    assert result.status == "ok" and "fresh_v2_exception_buyer_storage" in result.retrieved_clause_ids

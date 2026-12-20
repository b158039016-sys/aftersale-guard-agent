"""Shared retrieval for the read-only Agent, capture, replay and local demonstration."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import replace
from pathlib import Path

from .policy import POLICY_SPECS
from .rag import RagQueryRequest, RagResponse, run_policy_rag
from .rag_chunker import build_chunks
from .rag_clients import (
    DashScopeEmbedder,
    DashScopeReranker,
    SnapshotEmbedder,
    SnapshotReranker,
    SnapshotMissError,
    load_dashscope_api_key,
    checked,
    DEFAULT_EMBED_DIM,
    MODEL_DEADLINE,
)
from .rag_corpus import load_corpus, valid_support, CorpusValidationError
from .rag_retrievers import (
    BM25Retriever,
    filter_chunks_by_metadata,
    flat_cosine_search,
    rrf_fuse,
    tokenize_zh,
)

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "tests/fixtures/dashscope_snapshot.json"
MODELS = ThreadPoolExecutor(max_workers=4, thread_name_prefix="rag")
TOP_K = 10
MAX_WAIT = 10.0


def bounded_call(deadline, fn, *args, **kwargs):
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("Model budget exhausted")
    future = MODELS.submit(copy_context().run, fn, *args, **kwargs)
    try:
        return future.result(timeout=left)
    finally:
        future.cancel()


def diverse_top(rows):
    """Keep top ten intact. Extend if repeated children crowd out rule parents."""
    out = rows[:TOP_K]
    seen = {r.doc.parent_id for r in out if r.doc.source_type == "policy_rule"}
    for r in rows[TOP_K:]:
        if len(seen) >= 3:
            break
        if r.doc.source_type == "policy_rule" and r.doc.parent_id not in seen:
            seen.add(r.doc.parent_id)
            out.append(r)
    return out


def recover_parents(rows, by_id, query):
    # Match auxiliary subject matter separately. A high score for generic manual
    # language alone does not justify including a support chapter.
    subjects = {
        "chapter_1": ("下单", "适用", "版本", "生效", "切换", "现在", "旧版", "新版"),
        "chapter_4": ("凭证", "图片", "照片", "视频", "开箱", "冰袋", "取证", "验货", "拍摄"),
        "chapter_7": ("工单", "物流", "发票", "隐私", "留痕", "客服", "备注", "配送进度"),
    }
    best_rule = next((r.score for r in rows if r.doc.source_type == "policy_rule"), 0)

    rules = []
    support = []
    seen = set()
    for hit in rows:
        child = hit.doc
        if child.parent_id in seen:
            continue
        parent = by_id[child.parent_id]
        if (
            not child.chunk_id
            or child.document_id != parent.document_id
            or child.body not in parent.body
            or (child.category, child.policy_version, child.source_type)
            != (parent.category, parent.policy_version, parent.source_type)
        ):
            raise CorpusValidationError("Invalid child-parent mapping")
        seen.add(parent.clause_id)
        # Discard the weak tail, without changing ranking or reserving slots by topic.
        floor = {"rerank": 0.75, "bm25": 0.25, "rrf": 0.48}[hit.channel] * best_rule
        if hit.score < floor:
            continue
        if parent.source_type == "policy_rule" and len(rules) < 3:
            rules.append(parent)
        elif not support and valid_support(parent):
            subject = parent.clause_id.removeprefix(parent.policy_version + "_")
            if any(term in query for term in subjects.get(subject, ())):
                support.append(parent)
    return rules, support


def ranking(rows):
    return [(r.doc.chunk_id, round(r.score, 8)) for r in rows]


class PolicyRAG:
    def __init__(
        self,
        corpus_dir=ROOT / "corpus",
        *,
        mode="demo",
        snapshot=SNAPSHOT,
        api_key=None,
        recorder=None,
        max_wait=MAX_WAIT,
    ):
        if mode not in {"online", "strict", "demo", "capture"}:
            raise ValueError("Unknown RAG mode")
        self.mode = mode
        self.max_wait = max_wait
        self.failure = None
        self.pools = {}
        self.matrix = None
        try:
            self.docs = load_corpus(corpus_dir)
        except (ValueError, KeyError, OSError, TypeError) as exc:
            if mode in {"strict", "capture"}:
                raise
            self.docs = []
            self.failure = type(exc).__name__
            return
        self.by_id = {d.clause_id: d for d in self.docs}
        self.chunks = build_chunks([d for d in self.docs if d.body])
        self.positions = {d.chunk_id: i for i, d in enumerate(self.chunks)}
        self.token_index = {d.chunk_id: tokenize_zh(f"{d.title} {d.body}") for d in self.chunks}
        for spec in POLICY_SPECS:
            pool = filter_chunks_by_metadata(
                self.chunks, category=spec.category, policy_version=spec.policy_version
            )
            self.pools[spec.category, spec.policy_version] = BM25Retriever(
                pool, token_index=self.token_index
            )
        try:
            frozen = SnapshotEmbedder(snapshot)
            matrix = frozen.embed_documents(self.chunks)
            if mode == "online":
                key = api_key or load_dashscope_api_key(ROOT / ".env")
                self.embedder = DashScopeEmbedder(key)
                self.reranker = DashScopeReranker(key)
            elif mode == "capture":
                if recorder is None:
                    raise ValueError("Capture requires live clients")
                self.embedder = self.reranker = recorder
            else:
                self.embedder = frozen
                self.reranker = SnapshotReranker(frozen)
            self.matrix = matrix
        except (SnapshotMissError, RuntimeError) as exc:
            if mode in {"strict", "capture"}:
                raise
            self.failure = "index_or_key:" + type(exc).__name__

    def _retrieve(self, query, category, version, deadline, trace):
        pool = self.pools[category, version]
        docs = pool.docs
        trace.update(
            pool=[d.chunk_id for d in docs], bm25=[], dense=[], rrf=[], rerank=[], degraded=self.failure
        )
        bm = diverse_top(pool.search(query, top_k=len(docs)))
        trace["bm25"] = ranking(bm)
        ranked = bm
        if self.matrix is not None and docs:
            stage = "embedding"
            try:
                t = time.monotonic()
                q = bounded_call(deadline, self.embedder.embed_query, query)
                trace["embedding_ms"] = round(1000 * (time.monotonic() - t), 2)
                vectors = self.matrix[[self.positions[d.chunk_id] for d in docs]]
                dense = diverse_top(
                    flat_cosine_search(checked(q, (DEFAULT_EMBED_DIM,)), docs, vectors, top_k=len(docs))
                )
                trace["dense"] = ranking(dense)
                fused = rrf_fuse(
                    [[r.doc for r in channel] for channel in (bm, dense)], k=60, top_k=len(docs)
                )
                trace["rrf"] = ranking(fused)
                ranked = fused
                candidates = [r.doc for r in fused]
                stage = "rerank"
                t = time.monotonic()
                result = bounded_call(
                    deadline, self.reranker.rerank, query, candidates, top_n=len(candidates)
                )
                trace["rerank_ms"] = round(1000 * (time.monotonic() - t), 2)
                if len(result) != len(candidates) or {r.doc for r in result} != set(candidates):
                    raise ValueError("Invalid candidate permutation")
                trace["rerank"] = ranking(result)
                ranked = result
            except Exception as exc:
                if self.mode in {"strict", "capture"}:
                    raise
                if self.mode == "demo":
                    ranked = bm
                trace["degraded"] = stage + ":" + type(exc).__name__
        rules, support = recover_parents(ranked, self.by_id, query)
        trace.update(
            mapping=[(r.doc.chunk_id, r.doc.parent_id) for r in ranked],
            rules=[d.clause_id for d in rules],
            support=[d.clause_id for d in support],
        )
        return rules + support

    def close(self):
        if self.mode == "online" and self.matrix is not None:
            self.embedder.close()
            self.reranker.close()

    def ask(self, request: RagQueryRequest, *, context_budget: int = 2400) -> RagResponse:
        attempts = []
        deadline = time.monotonic() + self.max_wait

        def retrieve(query, category, version):
            trace = {"category": category, "version": version}
            attempts.append(trace)
            return self._retrieve(query, category, version, deadline, trace)

        token = MODEL_DEADLINE.set(deadline)
        try:
            response = run_policy_rag(
                request, all_docs=self.docs, retriever=retrieve, context_budget=context_budget
            )
        finally:
            MODEL_DEADLINE.reset(token)
        return replace(response, attempts=tuple(attempts))

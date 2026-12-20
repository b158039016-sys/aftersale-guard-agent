"""Metadata pre-filtering, BM25, Flat vector retrieval, RRF, and linked exception expansion."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import jieba
import numpy as np

from aftersale_guard.policy import CanonicalClauseSpec
from aftersale_guard.rag_corpus import PolicyDocument, valid_rule

_TOKEN_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9_]+")


@dataclass(frozen=True)
class ScoredDoc:
    doc: PolicyDocument
    score: float
    channel: str


def tokenize_zh(text: str) -> list[str]:
    """Tokenize Chinese/alphanumeric text with jieba for Okapi BM25."""
    tokens: list[str] = []
    for raw in jieba.cut_for_search(text):
        cleaned = raw.strip().lower()
        if cleaned and _TOKEN_RE.fullmatch(cleaned):
            tokens.append(cleaned)
    return tokens


# 第 1 块：元数据前置硬过滤
def filter_chunks_by_metadata(
    docs: list[PolicyDocument],
    *,
    category: str,
    policy_version: str,
    source_types: tuple[str, ...] = ("policy_rule", "policy_support"),
) -> list[PolicyDocument]:
    """Pre-filter documents by server-trusted category, policy_version, and source_types."""
    result: list[PolicyDocument] = []
    for doc in docs:
        if (
            doc.category == category
            and doc.policy_version == policy_version
            and doc.source_type in source_types
        ):
            result.append(doc)
    return result


def rrf_fuse(
    ranked_lists: list[list[PolicyDocument]],
    *,
    k: int = 60,
    top_k: int = 6,
) -> list[ScoredDoc]:
    """Fuse multiple ranked candidate lists via Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    docs_by_id: dict[str, PolicyDocument] = {}
    for ranked in ranked_lists:
        seen_in_channel: set[str] = set()
        for rank, doc in enumerate(ranked, start=1):
            cid = doc.index_id
            if cid in seen_in_channel:
                continue
            seen_in_channel.add(cid)
            docs_by_id[cid] = doc
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)

    fused = [
        ScoredDoc(doc=docs_by_id[cid], score=score, channel="rrf") for cid, score in scores.items()
    ]
    fused.sort(key=lambda item: (-item.score, item.doc.index_id))
    return fused[:top_k]


# 第 2 块：双路召回（BM25 关键词 + Flat 余弦向量）
# 2A · BM25 路
class BM25Retriever:
    """Lightweight Okapi BM25 over a pre-filtered document slice."""

    def __init__(
        self,
        docs: list[PolicyDocument],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        token_index: dict[str, list[str]] | None = None,
    ) -> None:
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.tokenized = [
            token_index[d.index_id] if token_index is not None else tokenize_zh(f"{d.title} {d.body}")
            for d in docs
        ]
        self.term_freqs = [Counter(tokens) for tokens in self.tokenized]
        self.doc_freqs: Counter[str] = Counter()
        for toks in self.tokenized:
            for term in set(toks):
                self.doc_freqs[term] += 1
        self.avgdl = (sum(len(t) for t in self.tokenized) / len(docs)) if docs else 1.0

    def search(self, query: str, *, top_k: int = 6) -> list[ScoredDoc]:
        q_tokens = tokenize_zh(query)
        n_docs = len(self.docs)
        if not q_tokens or n_docs == 0:
            return []
        scored: list[ScoredDoc] = []
        for doc, d_tokens, tf in zip(self.docs, self.tokenized, self.term_freqs, strict=True):
            dl = len(d_tokens)
            score = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                df = self.doc_freqs.get(term, 0)
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                score += idf * (freq * (self.k1 + 1.0)) / denom
            if score > 0.0:
                scored.append(ScoredDoc(doc=doc, score=score, channel="bm25"))
        scored.sort(key=lambda x: (-x.score, x.doc.index_id))
        return scored[:top_k]


##2B · Flat 向量路
def flat_cosine_search(
    query_vec: np.ndarray,
    docs: list[PolicyDocument],
    doc_vectors: np.ndarray,
    *,
    top_k: int = 6,
) -> list[ScoredDoc]:
    """Exact Flat cosine search via L2-normalized dot product."""
    if doc_vectors.shape != (len(docs), query_vec.size):
        raise ValueError("Flat index row or dimension mismatch")
    if not docs or doc_vectors.size == 0:
        return []
    q_norm = np.linalg.norm(query_vec)
    if q_norm == 0:
        return []
    q_unit = query_vec / q_norm
    d_norms = np.linalg.norm(doc_vectors, axis=1, keepdims=True)
    d_unit = np.divide(doc_vectors, d_norms, out=np.zeros_like(doc_vectors), where=d_norms != 0)
    sims = d_unit @ q_unit
    scored = [ScoredDoc(doc=doc, score=float(sim), channel="dense") for doc, sim in zip(docs, sims)]
    scored.sort(key=lambda x: (-x.score, x.doc.index_id))
    return scored[:top_k]


def expand_related_clauses(
    primary_docs: list[PolicyDocument],
    all_docs_by_id: dict[str, PolicyDocument],
    *,
    expected_category: str,
    expected_version: str,
    canonical_clauses: dict[str, CanonicalClauseSpec],
) -> tuple[list[PolicyDocument], list[str], list[str]]:
    """Expand verified same-version linked exceptions with dedup and integrity checks.

    Returns (expanded_docs, missing_reasons, integrity_errors).
    """
    expanded: list[PolicyDocument] = []
    seen: set[str] = set()
    missing_reasons: list[str] = []
    integrity_errors: list[str] = []

    for doc in primary_docs:
        if doc.clause_id not in seen:
            expanded.append(doc)
            seen.add(doc.clause_id)

        spec = canonical_clauses.get(doc.clause_id)
        required_ids = spec.required_related_clause_ids if spec is not None else ()

        if doc.related_clause_ids != required_ids:
            missing_reasons.append(f"Invalid required links on {doc.clause_id}")
            continue

        for link_id in required_ids:
            linked = all_docs_by_id.get(link_id)
            if linked is None:
                missing_reasons.append(f"Linked clause '{link_id}' not found")
                continue
            if (
                linked.category != expected_category
                or linked.policy_version != expected_version
                or linked.source_type != "policy_rule"
            ):
                missing_reasons.append(
                    f"Rejected invalid linked clause '{link_id}' "
                    f"(got {linked.category}/{linked.policy_version}/{linked.source_type})"
                )
                continue
            link_spec = canonical_clauses.get(link_id)
            if link_spec is None:
                missing_reasons.append(f"Unregistered linked clause '{link_id}'")
                continue
            if (
                not valid_rule(linked, link_spec)
                or linked.related_clause_ids != link_spec.required_related_clause_ids
            ):
                integrity_errors.append(f"Integrity mismatch on linked clause '{link_id}'")
                continue
            if linked.clause_id not in seen:
                expanded.append(linked)
                seen.add(linked.clause_id)

    return expanded, missing_reasons, integrity_errors

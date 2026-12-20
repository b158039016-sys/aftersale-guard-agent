"""Diagnostics for staged semantic retrieval on the 16-query set and real capture/replay for the 10-query holdout set."""

from __future__ import annotations

# ruff: noqa: E402
import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aftersale_guard.rag import RagQueryRequest
from aftersale_guard.rag_chunker import OVERLAP, WINDOW, build_chunks
from aftersale_guard.rag_clients import (
    DashScopeEmbedder,
    DashScopeReranker,
    SnapshotEmbedder,
    digest,
    doc_embed_key,
    load_dashscope_api_key,
    rerank_cache_key,
    results_digest,
    vector_entry,
)
from aftersale_guard.rag_corpus import load_corpus
from aftersale_guard.rag_pipeline import PolicyRAG, SNAPSHOT
from aftersale_guard.rag_retrievers import filter_chunks_by_metadata

HOLDOUT_SET = ROOT / "eval/rag_holdout_set.json"
HOLDOUT_SNAPSHOT = ROOT / "tests/fixtures/dashscope_holdout_snapshot.json"
EVAL_SET = ROOT / "eval/rag_eval_set.json"


class HoldoutRecorder:
    def __init__(self, key: str, data: dict) -> None:
        self.embedding = DashScopeEmbedder(key)
        self.ranking = DashScopeReranker(key)
        self.data = data

    def embed_query(self, query: str):
        v = self.embedding.embed_query(query)
        k = digest(query)
        self.data["query_embeddings"][k] = vector_entry(k, v)
        return v

    def rerank(self, query: str, candidates, *, top_n: int):
        hits = self.ranking.rerank(query, candidates, top_n=top_n)
        key = rerank_cache_key(query, candidates)
        self.data["rerank_cache"][key] = entry = {
            "order": [doc_embed_key(d) for d in candidates],
            "results": [{"index": candidates.index(r.doc), "relevance_score": r.score} for r in hits],
        }
        entry["sha256"] = results_digest(key, entry["results"])
        return hits


def request_for(item: dict) -> RagQueryRequest:
    dt = datetime.fromisoformat(item["as_of_dt"])
    fields = (
        {"query_date": dt}
        if item["intent"] == "policy_inquiry"
        else {"order_id": "sim-order", "order_line_id": "sim-line", "ordered_at": dt}
    )
    return RagQueryRequest(item["query"], item["intent"], item["category"], **fields)


def first_child_rank(stage_rows: list[tuple[str, float]], primary: set[str]) -> int:
    for idx, (cid, _) in enumerate(stage_rows, 1):
        parent = cid.split("#", 1)[0]
        if parent in primary:
            return idx
    return 0


def first_parent_rank(stage_rows: list[tuple[str, float]], primary: set[str]) -> int:
    seen: list[str] = []
    for cid, _ in stage_rows:
        parent = cid.split("#", 1)[0]
        if parent not in seen:
            seen.append(parent)
            if parent in primary:
                return len(seen)
    return 0


def first_rule_parent_rank(stage_rows: list[tuple[str, float]], primary: set[str], by_id: dict) -> int:
    seen: list[str] = []
    for cid, _ in stage_rows:
        parent = cid.split("#", 1)[0]
        doc = by_id.get(parent)
        if doc is not None and doc.source_type == "policy_rule" and parent not in seen:
            seen.append(parent)
            if parent in primary:
                return len(seen)
    return 0


def evaluate_set(engine: PolicyRAG, items: list[dict]) -> list[dict]:
    rows = []
    for item in items:
        req = request_for(item)
        t0 = time.perf_counter()
        res = engine.ask(req)
        ms = round((time.perf_counter() - t0) * 1000, 2)
        if res.status == "clarification_required" and not res.attempts:
            rows.append(
                {
                    "id": item["id"],
                    "query": item["query"],
                    "version": res.policy_version,
                    "status": res.status,
                    "detail": res.detail,
                    "rewrite": res.rewrite_count,
                    "rewritten_query": res.rewritten_query,
                    "child_hit3": False,
                    "bm25_child_rank": 0,
                    "dense_child_rank": 0,
                    "rrf_child_rank": 0,
                    "rerank_child_rank": 0,
                    "bm25_rule_parent_rank": 0,
                    "dense_rule_parent_rank": 0,
                    "rrf_rule_parent_rank": 0,
                    "rerank_rule_parent_rank": 0,
                    "formal_top3_rank": 0,
                    "formal_any_rank": 0,
                    "rules": [],
                    "support": [],
                    "direct_complete": False,
                    "first_gate_complete": False,
                    "final_complete": False,
                    "gates": [],
                    "citation_ok": False,
                    "cited": [],
                    "off": 0,
                    "slots": 0,
                    "context_chars": res.context_chars,
                    "ms": ms,
                    "embedding_ms": 0.0,
                    "rerank_ms": 0.0,
                }
            )
            continue
        if not res.attempts or any(a["degraded"] or not a["rerank"] for a in res.attempts):
            raise RuntimeError(f"Degraded or incomplete strict replay on {item['id']}: {res.attempts}")
        primary = set(item["primary_clause_ids"])
        required = set(item["required_clause_ids"])
        first = res.attempts[0]
        recovered_rules = first["rules"]
        formal_top3_rank = next((i for i, c in enumerate(recovered_rules[:3], 1) if c in primary), 0)
        formal_any_rank = next((i for i, c in enumerate(recovered_rules, 1) if c in primary), 0)
        direct_child_hit = any(p.split("#", 1)[0] in primary for p, _ in first["mapping"][:3])
        cited_ids = {cid for cid, _ in res.cited_clauses}
        slots = [
            engine.by_id[c]
            for a in res.attempts
            for c in a["rules"] + a["support"]
        ]
        off = sum(
            d.category != item["category"]
            or d.policy_version != item["expected_version"]
            or d.source_type not in {"policy_rule", "policy_support"}
            for d in slots
        )
        cited_ok = (
            res.status == "ok"
            and bool(cited_ids)
            and required <= cited_ids
            and cited_ids == set(res.retrieved_clause_ids)
            and all(
                ver == item["expected_version"]
                and engine.by_id[cid].policy_version == ver
                and engine.by_id[cid].source_type == "policy_rule"
                and cid in res.answer
                for cid, ver in res.cited_clauses
            )
        )
        rows.append(
            {
                "id": item["id"],
                "query": item["query"],
                "version": res.policy_version,
                "status": res.status,
                "detail": res.detail,
                "rewrite": res.rewrite_count,
                "rewritten_query": res.rewritten_query,
                "child_hit3": direct_child_hit,
                "bm25_child_rank": first_child_rank(first["bm25"], primary),
                "dense_child_rank": first_child_rank(first["dense"], primary),
                "rrf_child_rank": first_child_rank(first["rrf"], primary),
                "rerank_child_rank": first_child_rank(first["rerank"], primary),
                "bm25_rule_parent_rank": first_rule_parent_rank(first["bm25"], primary, engine.by_id),
                "dense_rule_parent_rank": first_rule_parent_rank(first["dense"], primary, engine.by_id),
                "rrf_rule_parent_rank": first_rule_parent_rank(first["rrf"], primary, engine.by_id),
                "rerank_rule_parent_rank": first_rule_parent_rank(first["rerank"], primary, engine.by_id),
                "formal_top3_rank": formal_top3_rank,
                "formal_any_rank": formal_any_rank,
                "rules": recovered_rules,
                "support": first["support"],
                "direct_complete": required <= set(recovered_rules),
                "first_gate_complete": required <= set(res.gates[0]["expanded"]),
                "final_complete": required <= set(res.gates[-1]["expanded"]),
                "gates": [g["status"] for g in res.gates],
                "citation_ok": cited_ok,
                "cited": sorted(cited_ids),
                "off": off,
                "slots": len(slots),
                "context_chars": res.context_chars,
                "ms": ms,
                "embedding_ms": round(sum(a.get("embedding_ms", 0.0) for a in res.attempts), 2),
                "rerank_ms": round(sum(a.get("rerank_ms", 0.0) for a in res.attempts), 2),
            }
        )
    return rows


def summarize(rows: list[dict], live_ms: dict | None = None) -> dict:
    n = len(rows)
    times = [live_ms[r["id"]]["total"] for r in rows] if live_ms else [r["ms"] for r in rows]
    return {
        "n": n,
        "child_hit3": sum(r["child_hit3"] for r in rows),
        "top1": sum(r["formal_top3_rank"] == 1 for r in rows),
        "recall3": sum(bool(r["formal_top3_rank"]) for r in rows),
        "mrr3": round(sum(1 / r["formal_top3_rank"] for r in rows if r["formal_top3_rank"]) / n, 4),
        "off": sum(r["off"] for r in rows),
        "slots": sum(r["slots"] for r in rows),
        "direct_complete": sum(r["direct_complete"] for r in rows),
        "first_complete": sum(r["first_gate_complete"] for r in rows),
        "final_complete": sum(r["final_complete"] for r in rows),
        "ok_count": sum(r["status"] == "ok" for r in rows),
        "citation_ok": sum(r["citation_ok"] for r in rows),
        "rewrites": [r["id"] for r in rows if r["rewrite"]],
        "recovered": [r["id"] for r in rows if r["rewrite"] and r["status"] == "ok"],
        "max_chars": max(r["context_chars"] for r in rows),
        "avg_ms": round(mean(times), 2),
        "median_ms": round(median(times), 2),
        "max_ms": round(max(times), 2),
    }


def capture_holdout(key: str) -> list[dict]:
    items = json.loads(HOLDOUT_SET.read_text(encoding="utf-8"))
    base = SnapshotEmbedder(SNAPSHOT).data
    data = {
        "metadata": base["metadata"],
        "row_order": base["row_order"],
        "doc_embeddings": base["doc_embeddings"],
        "query_embeddings": {},
        "rerank_cache": {},
    }
    with TemporaryDirectory(dir=HOLDOUT_SNAPSHOT.parent) as temp:
        pending = Path(temp) / HOLDOUT_SNAPSHOT.name
        pending.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        recorder = HoldoutRecorder(key, data)
        try:
            live = PolicyRAG(mode="capture", snapshot=pending, recorder=recorder)
            rows = evaluate_set(live, items)
        finally:
            recorder.embedding.close()
            recorder.ranking.close()
        data["live_ms"] = {
            r["id"]: {"total": r["ms"], "embedding": r["embedding_ms"], "rerank": r["rerank_ms"]}
            for r in rows
        }
        data["eval_sha256"] = digest(HOLDOUT_SET.read_text(encoding="utf-8"))
        pending.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        replay_rows = evaluate_set(PolicyRAG(mode="strict", snapshot=pending), items)
        for a, b in zip(rows, replay_rows, strict=True):
            for k in ("status", "rules", "support", "cited", "gates", "rewrite"):
                if a[k] != b[k]:
                    raise RuntimeError(f"Holdout live/replay mismatch on {a['id']} field {k}")
        pending.replace(HOLDOUT_SNAPSHOT)
    return rows


def corpus_stats() -> dict:
    docs = load_corpus(ROOT / "corpus")
    chunks = build_chunks(docs)
    nat_paras = sum(len([b.strip() for b in re.split(r"\n[ \t]*\n", d.body) if b.strip()]) for d in docs)
    v1_pool = filter_chunks_by_metadata(chunks, category="fresh_food", policy_version="fresh_v1")
    v2_pool = filter_chunks_by_metadata(chunks, category="fresh_food", policy_version="fresh_v2")
    overlap_chars = 0
    for d in docs:
        for block in re.split(r"\n[ \t]*\n", d.body):
            block = block.strip()
            pieces = []
            for start in range(0, len(block), WINDOW - OVERLAP):
                p = block[start : start + WINDOW].strip()
                if p:
                    pieces.append((start, min(start + WINDOW, len(block))))
                if start + WINDOW >= len(block):
                    break
            for i in range(len(pieces) - 1):
                overlap_chars += max(0, pieces[i][1] - pieces[i + 1][0])
    emb = SnapshotEmbedder(SNAPSHOT)
    mat = emb.embed_documents(chunks)
    return {
        "raw_docs": len({d.document_id for d in docs}),
        "parents": len(docs),
        "natural_paragraphs": nat_paras,
        "chunks": len(chunks),
        "v1_pool_chunks": len(v1_pool),
        "v2_pool_chunks": len(v2_pool),
        "matrix_shape": list(mat.shape),
        "overlap_chars": overlap_chars,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture-holdout", action="store_true")
    args = parser.parse_args()
    if args.capture_holdout:
        capture_holdout(load_dashscope_api_key(ROOT / ".env"))

    eval_items = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    main_engine = PolicyRAG(mode="strict", snapshot=SNAPSHOT)
    main_rows = evaluate_set(main_engine, eval_items)
    main_summary = summarize(main_rows, main_engine.embedder.data["live_ms"])

    holdout_items = json.loads(HOLDOUT_SET.read_text(encoding="utf-8"))
    holdout_engine = PolicyRAG(mode="strict", snapshot=HOLDOUT_SNAPSHOT)
    holdout_rows = evaluate_set(holdout_engine, holdout_items)
    holdout_summary = summarize(holdout_rows, holdout_engine.embedder.data["live_ms"])

    out = {
        "corpus": corpus_stats(),
        "main_16": {"summary": main_summary, "rows": main_rows},
        "holdout_10": {"summary": holdout_summary, "rows": holdout_rows},
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

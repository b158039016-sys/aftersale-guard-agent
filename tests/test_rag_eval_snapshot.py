"""Offline reproducibility, strict snapshot binding, unified ranking locks, and corpus-to-spec sync tests."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from aftersale_guard.policy import POLICY_SPECS
from aftersale_guard.rag_clients import SnapshotEmbedder, SnapshotMissError, SnapshotReranker
from aftersale_guard.rag_corpus import load_corpus, validate_corpus_against_policy_specs

REPO_ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = REPO_ROOT / "corpus"
EVAL_SET_PATH = REPO_ROOT / "eval" / "rag_eval_set.json"
SNAPSHOT_PATH = REPO_ROOT / "tests" / "fixtures" / "dashscope_snapshot.json"


def test_all_canonical_policy_specs_match_disk_corpus_hashes_and_windows() -> None:
    """Every canonical clause in policy.py must match its sealed manual chapter SHA-256 and window."""
    docs = load_corpus(CORPUS_DIR)
    validate_corpus_against_policy_specs(docs)
    docs_by_id = {d.clause_id: d for d in docs}
    for spec in POLICY_SPECS:
        for cid, clause_spec in spec.clauses.items():
            assert cid in docs_by_id, f"Missing corpus file for {cid}"
            doc = docs_by_id[cid]
            assert doc.rule_revision == clause_spec.rule_revision
            assert doc.content_sha256 == clause_spec.expected_sha256


def test_snapshot_clients_enforce_full_sent_text_hash_and_metadata_validation(tmp_path: Path) -> None:
    """Offline snapshot binds title+body sent hash, model, dimension, text_type, and candidate order."""
    docs = load_corpus(CORPUS_DIR)
    from aftersale_guard.rag_chunker import build_chunks

    docs = build_chunks(docs)
    embedder = SnapshotEmbedder(SNAPSHOT_PATH)
    assert embedder.embed_documents(docs).shape == (57, 1024)
    reranker = SnapshotReranker(SNAPSHOT_PATH)

    # 1. Uncached query -> explicit SnapshotMissError
    with pytest.raises(SnapshotMissError):
        embedder.embed_query("一个绝对不在快照里的陌生查询文本")

    # 2. Mutating ONLY title (body & content_sha256 unchanged!) -> explicit SnapshotMissError
    title_mutated = replace(docs[0], title=docs[0].title + "（仅改标题）")
    assert title_mutated.content_sha256 == docs[0].content_sha256
    with pytest.raises(SnapshotMissError):
        embedder.embed_documents([title_mutated, *docs[1:]])

    # 3. Uncached rerank candidate order -> explicit SnapshotMissError
    with pytest.raises(SnapshotMissError):
        reranker.rerank("虾化了还能退吗", [docs[0], docs[1]])

    # 4. Tampered metadata (model or dimension changed in snapshot file) -> rejected on load
    raw = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    bad_model_path = tmp_path / "bad_model_snapshot.json"
    raw_bad_model = json.loads(json.dumps(raw))
    raw_bad_model["metadata"]["embedding_model"] = "text-embedding-fake"
    bad_model_path.write_text(json.dumps(raw_bad_model), encoding="utf-8")
    with pytest.raises(SnapshotMissError):
        SnapshotEmbedder(bad_model_path)

    bad_dim_path = tmp_path / "bad_dim_snapshot.json"
    raw_bad_dim = json.loads(json.dumps(raw))
    raw_bad_dim["metadata"]["embedding_dimension"] = 512
    bad_dim_path.write_text(json.dumps(raw_bad_dim), encoding="utf-8")
    with pytest.raises(SnapshotMissError):
        SnapshotEmbedder(bad_dim_path)



def _assert_report_replay_matches(expected: str, actual: str) -> None:
    """Require exact report structure; tolerate only tiny Dense score rounding drift."""
    expected_lines = expected.splitlines(keepends=True)
    actual_lines = actual.splitlines(keepends=True)
    assert len(expected_lines) == len(actual_lines), "Report line count changed"
    dense_heading = False
    in_dense = False
    row = re.compile(r"^(\s*\d+  \S+  )(-?\d+\.\d{8})(\n?)$")
    for line_number, (want, got) in enumerate(zip(expected_lines, actual_lines, strict=True), 1):
        if in_dense and want.strip() != "~~~":
            left = row.fullmatch(want)
            right = row.fullmatch(got)
            assert left and right, f"Dense row format changed on line {line_number}"
            # Ranking, child ID, whitespace and newline must remain exactly equal.
            assert left.group(1, 3) == right.group(1, 3), f"Dense rank/ID changed on line {line_number}"
            assert float(right[2]) == pytest.approx(float(left[2]), rel=0, abs=1e-6), (
                f"Dense score drift exceeds 1e-6 on line {line_number}"
            )
            continue
        # All non-Dense lines (including BM25/RRF/Rerank, citations, text and metrics)
        # are still checked byte-for-byte, including line endings.
        assert want == got, f"Report text changed on line {line_number}"
        if want.strip() == "**dense**":
            dense_heading = True
        elif dense_heading and want.strip() == "~~~text":
            in_dense = True
            dense_heading = False
        elif in_dense and want.strip() == "~~~":
            in_dense = False
        elif dense_heading and want.strip():
            dense_heading = False
    assert not in_dense, "Unclosed Dense score block"

def test_unified_report_and_all_sixteen_replay(monkeypatch):
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    from run_rag_eval import evaluate, stats, render, stable, REPORT, request_for, digest
    from aftersale_guard.rag_pipeline import PolicyRAG

    items = json.loads(EVAL_SET_PATH.read_text())
    engine = PolicyRAG(mode="strict")
    assert engine.embedder.data["eval_sha256"] == digest(EVAL_SET_PATH.read_text())
    rows = evaluate(engine, items)
    assert stable(rows) == stable(evaluate(engine, items))
    assert stats(rows) == dict(
        n=16,
        child=13,
        top1=13,
        recall=15,
        mrr=0.875,
        off=0,
        slots=33,
        direct=12,
        first=16,
        complete=16,
        triggered=[],
        recovered=[],
        citation=16,
        answers=16,
        max_chars=1262,
    )
    assert [r["id"] for r in rows if r["rank"] != 1] == ["Q02", "Q03", "Q11"]
    assert [r["id"] for r in rows if not r["direct_complete"]] == ["Q05", "Q06", "Q07", "Q11"]
    assert rows[3]["version"] == "fresh_v2" and rows[3]["attempts"][0]["rerank"][0][0].startswith(
        "fresh_v2_chapter_1"
    )
    for r, item in zip(rows, items, strict=True):
        assert r["version"] == item["expected_version"]
        assert set(r["cited"]) == set(item["required_clause_ids"])
        assert r["context_chars"] <= 2400 and not r["rewrite"]
        if "Q05" <= r["id"] <= "Q09":
            assert r["gates"][0]["expanded"].count(r["version"] + "_exception_buyer_storage") == 1
            assert "未核实" in r["answer"] and "冷链" in r["answer"]
    _assert_report_replay_matches(REPORT.read_text(), render(rows, engine.embedder.data["live_ms"]))
    # Exercise the tolerance boundary: tiny numeric drift is allowed only in Dense
    # rows; changed rank/id, non-Dense score, report text, or large drift must fail.
    example = "**dense**\n\n~~~text\n 1  clause#001  0.70000000\n~~~\n引用 clause\n"
    _assert_report_replay_matches(example, example.replace("0.70000000", "0.70000010"))
    for changed in (
        example.replace("0.70000000", "0.70000200"),
        example.replace(" 1  clause#001", " 2  clause#001"),
        example.replace("clause#001", "clause#002"),
        example.replace("引用 clause", "引用 other"),
        example.replace("**dense**", "**bm25**"),
    ):
        with pytest.raises(AssertionError):
            _assert_report_replay_matches(example, changed)
    bm25_example = example.replace("**dense**", "**bm25**")
    with pytest.raises(AssertionError):
        _assert_report_replay_matches(bm25_example, bm25_example.replace("0.70000000", "0.70000010"))
    demo = PolicyRAG(mode="demo")
    for item in items:
        answer = demo.ask(request_for(item))
        assert not answer.attempts[0]["degraded"] and answer.status == "ok"


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "dimension",
        "order",
        "row_swap",
        "query",
        "rerank",
        "model",
        "index",
        "candidate",
        "score",
    ],
)
def test_no_silent_fallback(tmp_path, fault):
    from aftersale_guard.rag_pipeline import PolicyRAG
    from aftersale_guard.rag import RagQueryRequest
    from aftersale_guard.rag_clients import digest
    from datetime import datetime

    data = json.loads(SNAPSHOT_PATH.read_text())
    item = json.loads(EVAL_SET_PATH.read_text())[0]
    path = tmp_path / "snapshot.json"
    keys = data["row_order"]
    table = data["doc_embeddings"]
    if fault == "dimension":
        table[keys[0]]["values"].pop()
    if fault == "order":
        keys.reverse()
    if fault == "row_swap":
        table[keys[0]], table[keys[1]] = table[keys[1]], table[keys[0]]
    if fault == "query":
        del data["query_embeddings"][digest(item["query"])]
    if fault == "rerank":
        data["rerank_cache"].clear()
    if fault == "model":
        data["metadata"]["rerank_model"] = "unknown"
    if fault == "index":
        data["metadata"]["index_version"] = "stale"
    if fault == "score":
        for entry in data["rerank_cache"].values():
            entry["results"][0]["relevance_score"] = 0.99
    if fault == "candidate":
        for entry in data["rerank_cache"].values():
            entry["order"].reverse()
    if fault != "missing":
        path.write_text(json.dumps(data))
    with pytest.raises(SnapshotMissError):
        PolicyRAG(mode="strict", snapshot=path).ask(
            RagQueryRequest(
                item["query"], item["intent"], query_date=datetime.fromisoformat(item["as_of_dt"])
            )
        )


def test_reversing_real_rerank_candidates_fails():
    from aftersale_guard.rag_pipeline import PolicyRAG
    from aftersale_guard.rag_clients import doc_embed_key

    engine = PolicyRAG(mode="strict")
    item = json.loads(EVAL_SET_PATH.read_text())[0]
    by_key = {doc_embed_key(c): c for c in engine.chunks}
    order = next(iter(engine.reranker.data["rerank_cache"].values()))["order"]
    candidates = [by_key[k] for k in order]
    assert engine.reranker.rerank(item["query"], candidates)
    with pytest.raises(SnapshotMissError):
        engine.reranker.rerank(item["query"], candidates[::-1])


def test_atomic_recapture_with_replayed_transport(tmp_path, monkeypatch):
    """Exercise recording and replacement without any billable network access."""
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    import run_rag_eval as runner

    snapshot = tmp_path / "check.json"
    snapshot.write_bytes(SNAPSHOT_PATH.read_bytes())
    items = json.loads(EVAL_SET_PATH.read_text())
    monkeypatch.setattr(
        runner.DashScopeEmbedder,
        "embed_query",
        lambda self, q: SnapshotEmbedder(SNAPSHOT_PATH).embed_query(q),
    )
    ranker = SnapshotReranker(SNAPSHOT_PATH)
    monkeypatch.setattr(
        runner.DashScopeReranker, "rerank", lambda self, *a, **kw: ranker.rerank(*a, **kw)
    )
    rows = runner.capture(items, "test-only", path=snapshot)
    assert len(rows) == 16 and all(row["citation"] for row in rows)
    before = snapshot.read_bytes()

    def fail(*args):
        raise TimeoutError()

    monkeypatch.setattr(runner.DashScopeEmbedder, "embed_query", fail)
    with pytest.raises(TimeoutError):
        runner.capture(items, "test-only", path=snapshot)
    assert snapshot.read_bytes() == before

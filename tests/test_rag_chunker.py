"""Regression checks for both manuals and the single paragraph/window splitter."""

from collections import Counter
from dataclasses import replace
from pathlib import Path
import shutil

import pytest

from aftersale_guard.rag_chunker import build_chunks, load_long_manual, paragraphs
from aftersale_guard.rag_corpus import CorpusValidationError, load_corpus, parse_markdown, valid_support
from aftersale_guard.rag_pipeline import ROOT, PolicyRAG
from aftersale_guard.rag import RagQueryRequest
from aftersale_guard.policy import POLICY_SPECS


def test_all_chapters_registered_and_indexed():
    docs = load_corpus(ROOT / "corpus")
    assert len({d.document_id for d in docs}) == 6
    assert len(docs) == 18
    assert Counter(d.source_type for d in docs) == {
        "policy_rule": 10,
        "case_study": 2,
        "policy_support": 6,
    }
    for spec in POLICY_SPECS:
        manual = load_long_manual(ROOT / "corpus_manuals" / f"{spec.policy_version}_manual.md")
        assert len(manual.sections) == 7 and len(manual.full_text) > 2000
        assert [i for i, d in enumerate(manual.sections, 1) if valid_support(d)] == [1, 4, 7]
        assert {d.clause_id for d in manual.sections if d.source_type == "policy_rule"} == set(
            spec.clauses
        )
        assert len(build_chunks(list(manual.sections))) > 10
    chunks = build_chunks(docs)
    assert len(chunks) == len({c.chunk_id for c in chunks}) == 57
    parents = {d.clause_id: d for d in docs}
    assert set(parents) == {c.parent_clause_id for c in chunks}
    for c in chunks:
        p = parents[c.parent_id]
        assert c.body in p.body and 0 < len(c.body) <= 180
        assert c.heading_path == p.title and c.document_id == p.document_id
        assert c.policy_version == p.policy_version and c.source_type == p.source_type
        assert c.category == p.category and c.rule_revision == p.rule_revision
        assert c.related_clause_ids == p.related_clause_ids


@pytest.mark.parametrize(
    "length,sizes", [(1, [1]), (180, [180]), (181, [180, 61]), (300, [180, 180]), (301, [180, 180, 61])]
)
def test_window_overlap_no_tail_duplicates(length, sizes):
    text = "".join(chr(0x4E00 + i) for i in range(length))
    chunks = list(paragraphs(text + "\n\n \n\n末段"))
    assert chunks[-1] == "末段"
    assert list(map(len, chunks[:-1])) == sizes
    for a, b in zip(chunks[:-2], chunks[1:-1]):
        assert a[-60:] == b[:60]
    assert chunks[0] + "".join(c[60:] for c in chunks[1:-1]) == text


def test_invalid_window_or_parent_rejected():
    with pytest.raises(ValueError):
        list(paragraphs("段落", 12, 12))
    docs = load_corpus(ROOT / "corpus")
    with pytest.raises(ValueError):
        build_chunks(docs + docs)
    with pytest.raises(ValueError):
        build_chunks([replace(docs[0], chunk_id="not_a_parent")])


@pytest.fixture
def manual(tmp_path: Path):
    for folder in ["corpus", "corpus_manuals"]:
        shutil.copytree(ROOT / folder, tmp_path / folder)
    return tmp_path / "corpus_manuals/fresh_v2_manual.md"


@pytest.mark.parametrize(
    "old,new",
    [
        ("canonical_clause_id: fresh_v2_frozen_thaw", "canonical_clause_id: fresh_v1_frozen_thaw"),
        ("related_clause_id: fresh_v2_exception", "related_clause_id: fresh_v1_exception"),
        (
            "related_clause_id: fresh_v2_exception_buyer_storage",
            "related_clause_id: case_v2_frozen_thaw_dispute",
        ),
        ("第三章", "第四章"),
        ("2026-11-15T00:00:00+08:00", "2026-11-15T00:00:00"),
    ],
)
def test_structure_rejects_wrong_ids_links_and_time(manual, old, new):
    manual.write_text(manual.read_text().replace(old, new))
    with pytest.raises(CorpusValidationError):
        parse_markdown(manual)


@pytest.mark.parametrize(
    "old,new",
    [
        ("签收后第 24 小时", "签收后第 48 小时"),
        ("rev_20261115_03", "rev_20261115_01"),
        ("明确不在生鲜售后赔付范围内", "可以自动退款"),
    ],
)
def test_stale_stops_before_network_or_rewrite(manual, old, new):
    manual.write_text(manual.read_text().replace(old, new))
    engine = PolicyRAG(manual.parents[1] / "corpus", mode="demo")
    res = engine.ask(
        RagQueryRequest("虾化了", "policy_inquiry", query_date=POLICY_SPECS[1].effective_from)
    )
    assert res.status == "stale_rule_content" and not res.attempts and not res.rewrite_count


def test_tampered_support_is_dropped_separately(manual):
    manual.write_text(manual.read_text().replace("快反窗口", "错误窗口"))
    engine = PolicyRAG(manual.parents[1] / "corpus")
    assert "fresh_v2_chapter_4" not in engine.by_id
    assert len(engine.by_id) == 17
    res = engine.ask(
        RagQueryRequest("生鲜自动审批时限", "policy_inquiry", query_date=POLICY_SPECS[1].effective_from)
    )
    assert res.status == "ok" and res.attempts[0]["degraded"]
    assert all("chapter" not in cid for cid, _ in res.cited_clauses)

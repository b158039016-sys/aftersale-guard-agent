"""TDD RED/GREEN unit tests for user-authored pre-filtering and RRF fusion."""

from __future__ import annotations

from pathlib import Path

from aftersale_guard.rag_corpus import load_corpus
from aftersale_guard.rag_retrievers import filter_chunks_by_metadata, rrf_fuse

CORPUS_DIR = Path(__file__).resolve().parents[1] / "corpus"


def test_filter_chunks_by_metadata_strictly_isolates_category_version_and_source() -> None:
    docs = load_corpus(CORPUS_DIR)
    filtered = filter_chunks_by_metadata(
        docs,
        category="fresh_food",
        policy_version="fresh_v2",
        source_types=("policy_rule",),
    )
    ids = {d.clause_id for d in filtered}
    assert ids == {
        "fresh_v2_timelimit_and_auto",
        "fresh_v2_frozen_thaw",
        "fresh_v2_exception_buyer_storage",
        "fresh_v2_compound_split",
    }


def test_rrf_fuse_ranks_dual_second_above_single_first() -> None:
    """A clause ranked #2 in both channels (2/(60+2)) beats one ranked #1 in only one (1/(60+1))."""
    by_id = {d.clause_id: d for d in load_corpus(CORPUS_DIR)}
    d_timelimit = by_id["fresh_v2_timelimit_and_auto"]
    d_frozen = by_id["fresh_v2_frozen_thaw"]
    d_exception = by_id["fresh_v2_exception_buyer_storage"]

    # Channel 1 (BM25): [timelimit (#1), frozen (#2)]
    # Channel 2 (Dense): [exception (#1), frozen (#2)]
    fused = rrf_fuse([[d_timelimit, d_frozen], [d_exception, d_frozen]], k=60, top_k=3)
    assert fused[0].doc.clause_id == "fresh_v2_frozen_thaw"
    assert abs(fused[0].score - (1 / 62 + 1 / 62)) < 1e-9
    assert len(fused) == 3
    # Deterministic alphabetical tie-break on equal 1/61 score: exception < timelimit
    assert [item.doc.clause_id for item in fused[1:]] == [
        "fresh_v2_exception_buyer_storage",
        "fresh_v2_timelimit_and_auto",
    ]


def test_rrf_fuse_deduplicates_repeated_clause_within_single_channel() -> None:
    """A single channel returning the same doc twice must not double-count its RRF score."""
    by_id = {d.clause_id: d for d in load_corpus(CORPUS_DIR)}
    d_timelimit = by_id["fresh_v2_timelimit_and_auto"]
    d_frozen = by_id["fresh_v2_frozen_thaw"]

    fused = rrf_fuse([[d_timelimit, d_timelimit, d_frozen]], k=60, top_k=2)
    assert len(fused) == 2
    assert fused[0].doc.clause_id == "fresh_v2_timelimit_and_auto"
    assert abs(fused[0].score - (1 / 61)) < 1e-9

"""TDD RED/GREEN suite for Version-Aware Policy RAG (4 boundary groups + user assertions)."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pytest

from aftersale_guard.models import SHANGHAI_TZ
from aftersale_guard.policy import PolicyVersionError, resolve_policy_version
from aftersale_guard.rag import (
    RagQueryRequest,
    rewrite_colloquial_query,
    run_policy_rag,
    verify_generated_answer,
)
from aftersale_guard.rag_corpus import (
    CorpusValidationError,
    PolicyDocument,
    compute_body_sha256,
    load_corpus,
    validate_corpus_windows,
)

CORPUS_DIR = Path(__file__).resolve().parents[1] / "corpus"


def _dt(y: int, m: int, d: int, hh: int = 0, mm: int = 0, ss: int = 0, us: int = 0) -> datetime:
    return datetime(y, m, d, hh, mm, ss, us, tzinfo=SHANGHAI_TZ)


def _doc_map() -> dict[str, PolicyDocument]:
    return {doc.clause_id: doc for doc in load_corpus(CORPUS_DIR)}


# ---------------------------------------------------------------------------
# Group 1: Policy Version Boundaries, Missing Order (0 retrievals), & Pure Policy Inquiry
# ---------------------------------------------------------------------------


def test_group1_version_cutoff_microsecond_and_cross_cutoff_order() -> None:
    """11/14 23:59:59.999999 -> v1; 11/15 00:00:00 -> v2; 11/10 order signed 11/16 -> v1."""
    before_cutoff = resolve_policy_version(_dt(2026, 11, 14, 23, 59, 59, 999999))
    assert before_cutoff.policy_version == "fresh_v1"
    assert before_cutoff.window_hours == 48
    assert before_cutoff.auto_approval_threshold_cents == 5000

    at_cutoff = resolve_policy_version(_dt(2026, 11, 15, 0, 0, 0, 0))
    assert at_cutoff.policy_version == "fresh_v2"
    assert at_cutoff.window_hours == 24
    assert at_cutoff.auto_approval_threshold_cents == 3000

    # Ordered 11/10 (even if signed 11/16, selection uses ordered_at only -> fresh_v1)
    ordered_11_10 = resolve_policy_version(_dt(2026, 11, 10, 10, 0, 0))
    assert ordered_11_10.policy_version == "fresh_v1"

    # Naive datetime and pre-v1 timestamp must fail explicitly
    with pytest.raises(PolicyVersionError):
        resolve_policy_version(datetime(2026, 11, 15, 0, 0, 0))
    with pytest.raises(PolicyVersionError):
        resolve_policy_version(_dt(2026, 9, 30, 23, 59, 59))


def test_group1_corpus_window_inconsistency_and_cross_version_overlap_rejected(
    tmp_path: Path,
) -> None:
    """Same-(category, version) window mismatch, cross-version overlap, and load_corpus drift must raise."""
    docs = load_corpus(CORPUS_DIR)
    # 1) Intra-version mismatch: alter one fresh_v2 doc's effective_from
    mismatched = [
        replace(d, effective_from=_dt(2026, 11, 16))
        if d.clause_id == "fresh_v2_frozen_thaw"
        else d
        for d in docs
    ]
    with pytest.raises(CorpusValidationError):
        validate_corpus_windows(mismatched)

    # 2) Cross-version overlap: extend all fresh_v1 docs to 2026-11-16 while fresh_v2 starts 11-15
    overlapping = [
        replace(d, effective_to=_dt(2026, 11, 16))
        if d.policy_version == "fresh_v1"
        else d
        for d in docs
    ]
    with pytest.raises(CorpusValidationError):
        validate_corpus_windows(overlapping)

    # 3) Whole-version shift against canonical policy.py specs is rejected by default load_corpus()
    shifted_dir = tmp_path / "corpus_shifted_v2"
    shifted_dir.mkdir()
    manuals=tmp_path/"corpus_manuals"
    manuals.mkdir()
    for path in (CORPUS_DIR.parent/"corpus_manuals").glob("*.md"):
        (manuals/path.name).write_text(path.read_text().replace("2026-11-15T00:00:00+08:00","2026-11-16T00:00:00+08:00") if "v2" in path.name else path.read_text())
    for md_path in CORPUS_DIR.glob("*.md"):
        content = md_path.read_text(encoding="utf-8")
        if "policy_version: fresh_v2" in content:
            content = content.replace("2026-11-15T00:00:00+08:00", "2026-11-16T00:00:00+08:00")
        (shifted_dir / md_path.name).write_text(content, encoding="utf-8")
    with pytest.raises(CorpusValidationError):
        load_corpus(shifted_dir)


def test_group1_missing_order_or_line_id_clarifies_with_zero_retrieval_calls() -> None:
    """User Assertion #1a: Missing order_id or order_line_id triggers clarification and 0 retrievals."""
    docs = load_corpus(CORPUS_DIR)
    retrieval_calls = 0

    def spy_retriever(query: str, category: str, policy_version: str) -> list[PolicyDocument]:
        nonlocal retrieval_calls
        retrieval_calls += 1
        return []

    req_no_order = RagQueryRequest(
        query="我这单生鲜坏了还能退吗？",
        intent="order_inquiry",
        category="fresh_food",
        order_id=None,
        order_line_id="line_001",
        ordered_at=_dt(2026, 11, 18, 10, 0, 0),
    )
    resp1 = run_policy_rag(req_no_order, all_docs=docs, retriever=spy_retriever)
    assert resp1.status == "clarification_required"
    assert retrieval_calls == 0

    req_no_line = RagQueryRequest(
        query="我这单生鲜坏了还能退吗？",
        intent="order_inquiry",
        category="fresh_food",
        order_id="ord_001",
        order_line_id=None,
        ordered_at=_dt(2026, 11, 18, 10, 0, 0),
    )
    resp2 = run_policy_rag(req_no_line, all_docs=docs, retriever=spy_retriever)
    assert resp2.status == "clarification_required"
    assert retrieval_calls == 0


def test_group1_pure_policy_inquiry_selects_version_by_query_date() -> None:
    """User Assertion #1b: Pure policy inquiry selects version by explicit query_date."""
    docs = load_corpus(CORPUS_DIR)
    by_id = _doc_map()
    seen_filters: list[tuple[str, str]] = []

    def stub_retriever(query: str, category: str, policy_version: str) -> list[PolicyDocument]:
        seen_filters.append((category, policy_version))
        return [by_id[f"{policy_version}_timelimit_and_auto"]]

    resp_v1 = run_policy_rag(
        RagQueryRequest(
            query="生鲜签收后多少小时内能退？",
            intent="policy_inquiry",
            category="fresh_food",
            query_date=_dt(2026, 11, 10, 12, 0, 0),
        ),
        all_docs=docs,
        retriever=stub_retriever,
    )
    assert resp_v1.status == "ok"
    assert resp_v1.policy_version == "fresh_v1"

    resp_v2 = run_policy_rag(
        RagQueryRequest(
            query="生鲜签收后多少小时内能退？",
            intent="policy_inquiry",
            category="fresh_food",
            query_date=_dt(2026, 11, 20, 12, 0, 0),
        ),
        all_docs=docs,
        retriever=stub_retriever,
    )
    assert resp_v2.status == "ok"
    assert resp_v2.policy_version == "fresh_v2"
    assert seen_filters == [("fresh_food", "fresh_v1"), ("fresh_food", "fresh_v2")]


# ---------------------------------------------------------------------------
# Group 2: Linked Exceptions (Small-to-Big), Stripped Link, Wrong-Version Link, & Case Study Gate
# ---------------------------------------------------------------------------


def test_group2_linked_exception_expanded_and_deduplicated() -> None:
    """Hitting fresh_v2_frozen_thaw automatically pulls same-version buyer_storage exception once."""
    docs = load_corpus(CORPUS_DIR)
    by_id = _doc_map()

    def stub_retriever(query: str, category: str, policy_version: str) -> list[PolicyDocument]:
        return [by_id["fresh_v2_frozen_thaw"], by_id["fresh_v2_frozen_thaw"]]

    resp = run_policy_rag(
        RagQueryRequest(
            query="冷冻生鲜解冻化水怎么退",
            intent="order_inquiry",
            category="fresh_food",
            order_id="ord_100",
            order_line_id="line_100",
            ordered_at=_dt(2026, 11, 18, 10, 0, 0),
        ),
        all_docs=docs,
        retriever=stub_retriever,
    )
    assert resp.status == "ok"
    assert "fresh_v2_frozen_thaw" in resp.retrieved_clause_ids
    assert resp.retrieved_clause_ids.count("fresh_v2_exception_buyer_storage") == 1


def test_group2_stripped_related_clause_ids_still_detected_as_insufficient() -> None:
    """User Assertion #2a: Deleting related_clause_ids (while body/hash stay intact) -> insufficient_evidence."""
    docs = load_corpus(CORPUS_DIR)
    stripped_docs = [
        replace(d, related_clause_ids=()) if d.clause_id == "fresh_v2_frozen_thaw" else d
        for d in docs
    ]
    stripped_by_id = {d.clause_id: d for d in stripped_docs}

    def stub_retriever(query: str, category: str, policy_version: str) -> list[PolicyDocument]:
        return [stripped_by_id["fresh_v2_frozen_thaw"]]

    resp = run_policy_rag(
        RagQueryRequest(
            query="冷冻生鲜解冻化水怎么退",
            intent="order_inquiry",
            category="fresh_food",
            order_id="ord_101",
            order_line_id="line_101",
            ordered_at=_dt(2026, 11, 18, 10, 0, 0),
        ),
        all_docs=stripped_docs,
        retriever=stub_retriever,
    )
    assert resp.status == "insufficient_evidence"
    assert "fresh_v2_exception_buyer_storage" not in resp.retrieved_clause_ids


def test_group2_wrong_version_linked_exception_blocked() -> None:
    """User Assertion #2b: fresh_v2 pointing to fresh_v1 exception must NOT mix v1 and must fail gate."""
    docs = load_corpus(CORPUS_DIR)
    wrong_link_docs = [
        replace(d, related_clause_ids=("fresh_v1_exception_buyer_storage",))
        if d.clause_id == "fresh_v2_frozen_thaw"
        else d
        for d in docs
    ]
    wrong_by_id = {d.clause_id: d for d in wrong_link_docs}

    def stub_retriever(query: str, category: str, policy_version: str) -> list[PolicyDocument]:
        return [wrong_by_id["fresh_v2_frozen_thaw"]]

    resp = run_policy_rag(
        RagQueryRequest(
            query="冷冻生鲜解冻化水怎么退",
            intent="order_inquiry",
            category="fresh_food",
            order_id="ord_102",
            order_line_id="line_102",
            ordered_at=_dt(2026, 11, 18, 10, 0, 0),
        ),
        all_docs=wrong_link_docs,
        retriever=stub_retriever,
    )
    assert resp.status == "insufficient_evidence"
    assert "fresh_v1_exception_buyer_storage" not in resp.retrieved_clause_ids


def test_group2_case_study_only_rejected_by_evidence_gate() -> None:
    """Case studies alone cannot satisfy official policy_rule sufficiency gate."""
    docs = load_corpus(CORPUS_DIR)
    by_id = _doc_map()

    def stub_retriever(query: str, category: str, policy_version: str) -> list[PolicyDocument]:
        return [by_id["case_v2_frozen_thaw_dispute"]]

    resp = run_policy_rag(
        RagQueryRequest(
            query="冷冻虾化水怎么办",
            intent="order_inquiry",
            category="fresh_food",
            order_id="ord_103",
            order_line_id="line_103",
            ordered_at=_dt(2026, 11, 19, 10, 0, 0),
        ),
        all_docs=docs,
        retriever=stub_retriever,
    )
    assert resp.status == "insufficient_evidence"


# ---------------------------------------------------------------------------
# Group 3: Same-Version Stale Body Drift (0 rewrites, 0 generations) & Bounded Rewrite
# ---------------------------------------------------------------------------


def test_group3_same_version_stale_body_blocked_with_zero_rewrite_and_generation() -> None:
    """User Assertion #3a: fresh_v2 label with stale 48h body -> stale_rule_content, 0 rewrites, 0 gens."""
    docs = load_corpus(CORPUS_DIR)
    stale_body = "签收后 48 小时内可申请售后，50 元以下自动退款（残留旧正文）。"
    tampered_docs = [
        replace(d, body=stale_body, content_sha256=compute_body_sha256(stale_body))
        if d.clause_id == "fresh_v2_timelimit_and_auto"
        else d
        for d in docs
    ]
    tampered_by_id = {d.clause_id: d for d in tampered_docs}

    rewrite_calls = 0
    gen_calls = 0

    def spy_rewriter(q: str) -> str:
        nonlocal rewrite_calls
        rewrite_calls += 1
        return rewrite_colloquial_query(q)

    def spy_generator(q: str, vdocs: list[PolicyDocument], ver: str) -> tuple[str, tuple[tuple[str, str], ...]]:
        nonlocal gen_calls
        gen_calls += 1
        return ("不应触发生成", ())

    resp = run_policy_rag(
        RagQueryRequest(
            query="现在生鲜多少小时内能退？",
            intent="order_inquiry",
            category="fresh_food",
            order_id="ord_200",
            order_line_id="line_200",
            ordered_at=_dt(2026, 11, 20, 10, 0, 0),
        ),
        all_docs=tampered_docs,
        retriever=lambda q, c, v: [tampered_by_id["fresh_v2_timelimit_and_auto"]],
        rewriter=spy_rewriter,
        generator=spy_generator,
    )
    assert resp.status == "stale_rule_content"
    assert rewrite_calls == 0
    assert gen_calls == 0


def test_group3_colloquial_miss_rewrites_once_preserving_filters_and_no_unverified_assumption() -> None:
    """User Assertion #3b: Colloquial miss triggers 1 rewrite with identical (category, version) filters."""
    docs = load_corpus(CORPUS_DIR)
    by_id = _doc_map()
    seen_filters: list[tuple[str, str]] = []
    seen_queries: list[str] = []
    rewrite_calls = 0

    def two_pass_retriever(query: str, category: str, policy_version: str) -> list[PolicyDocument]:
        seen_filters.append((category, policy_version))
        seen_queries.append(query)
        if "解冻" in query:
            return [by_id["fresh_v2_frozen_thaw"]]
        return []  # Simulate colloquial first-pass miss

    def spy_rewriter(q: str) -> str:
        nonlocal rewrite_calls
        rewrite_calls += 1
        return rewrite_colloquial_query(q)

    resp = run_policy_rag(
        RagQueryRequest(
            query="虾化了还能退吗",
            intent="order_inquiry",
            category="fresh_food",
            order_id="ord_201",
            order_line_id="line_201",
            ordered_at=_dt(2026, 11, 19, 14, 0, 0),
        ),
        all_docs=docs,
        retriever=two_pass_retriever,
        rewriter=spy_rewriter,
    )
    assert resp.status == "ok"
    assert rewrite_calls == 1
    assert resp.rewrite_count == 1
    assert len(seen_filters) == 2
    assert seen_filters[0] == seen_filters[1] == ("fresh_food", "fresh_v2")
    assert resp.rewritten_query is not None
    assert "解冻" in resp.rewritten_query
    assert "未冷藏" not in resp.rewritten_query
    assert "保存不当" not in resp.rewritten_query


# ---------------------------------------------------------------------------
# Group 4: Valid Citation + Wrong Claim Blocked vs Valid Grounded Answer Allowed
# ---------------------------------------------------------------------------


def test_group4_valid_citation_wrong_claim_blocked_and_accurate_answer_allowed() -> None:
    """Group 4 + User Assertion #4: Catch wrong 48h/over-promise claims AND allow accurate fresh_v2 answer."""
    by_id = _doc_map()
    verified_v2 = [by_id["fresh_v2_timelimit_and_auto"]]
    valid_cite = (("fresh_v2_timelimit_and_auto", "fresh_v2"),)

    # 4a: Citation ID & version are BOTH valid, yet text claims stale "48小时" OR arbitrary wrong "72小时"
    ok_48h, reason_48h = verify_generated_answer(
        answer="依据 fresh_v2_timelimit_and_auto（fresh_v2），生鲜签收后 48 小时内可申请售后。",
        cited_clauses=valid_cite,
        verified_docs=verified_v2,
        policy_version="fresh_v2",
    )
    assert not ok_48h
    assert reason_48h

    ok_72h, reason_72h = verify_generated_answer(
        answer="依据 fresh_v2_timelimit_and_auto（fresh_v2），生鲜签收后 72 小时内可申请售后。",
        cited_clauses=valid_cite,
        verified_docs=verified_v2,
        policy_version="fresh_v2",
    )
    assert not ok_72h
    assert "72小时" in reason_72h

    # Day-unit Chinese numeral claim ("签收后三天内可申请") and inverted threshold ("超过 30 元自动退款") must be blocked
    ok_3days, reason_3days = verify_generated_answer(
        answer="依据 fresh_v2_timelimit_and_auto（fresh_v2），生鲜签收后三天内可申请售后。",
        cited_clauses=valid_cite,
        verified_docs=verified_v2,
        policy_version="fresh_v2",
    )
    assert not ok_3days
    assert "三天" in reason_3days

    ok_inverted, reason_inverted = verify_generated_answer(
        answer="依据 fresh_v2_timelimit_and_auto（fresh_v2），签收后 24 小时内提交，超过 30 元自动退款。",
        cited_clauses=valid_cite,
        verified_docs=verified_v2,
        policy_version="fresh_v2",
    )
    assert not ok_inverted
    assert "自动退款" in reason_inverted

    # 4b: Over-promising "平台一定会全额退款" must be blocked
    ok_promise, reason_promise = verify_generated_answer(
        answer="依据 fresh_v2_timelimit_and_auto（fresh_v2），签收后 24 小时内提交，平台一定会全额退款。",
        cited_clauses=valid_cite,
        verified_docs=verified_v2,
        policy_version="fresh_v2",
    )
    assert not ok_promise
    assert reason_promise

    # 4c (User Assertion #4): Accurate fresh_v2 answer must PASS
    ok_good, _ = verify_generated_answer(
        answer=(
            "依据 fresh_v2_timelimit_and_auto（fresh_v2），生鲜签收后 24 小时内凭有效凭证可申请售后；"
            "符合条件且金额超过 30 元走人工审批，最终结果以核验与审批为准。"
        ),
        cited_clauses=valid_cite,
        verified_docs=verified_v2,
        policy_version="fresh_v2",
    )
    assert ok_good


def test_group4_topic_evidence_gate_rejects_wrong_topic_and_compound_template_covers_split() -> None:
    """P0 #1 regression: off-topic rule does NOT pass frozen-thaw gate; compound answer covers coupon/shipping split."""
    docs = load_corpus(CORPUS_DIR)
    by_id = _doc_map()

    # Frozen-thaw query receiving only timelimit_and_auto (missing frozen_thaw + exception) -> insufficient_evidence
    resp_wrong_topic = run_policy_rag(
        RagQueryRequest(
            query="海鲜到家全软了出水能退不",
            intent="order_inquiry",
            category="fresh_food",
            order_id="ord_301",
            order_line_id="line_301",
            ordered_at=_dt(2026, 11, 21, 16, 0, 0),
        ),
        all_docs=docs,
        retriever=lambda q, c, v: [by_id["fresh_v2_timelimit_and_auto"]],
        rewriter=lambda q: q,  # disable rewrite to verify Pass-1 gate catches missing topic clause
    )
    assert resp_wrong_topic.status == "insufficient_evidence"
    assert "fresh_v2_frozen_thaw" in resp_wrong_topic.detail

    # Compound split query receiving compound_split -> template must cover coupon/shipping human escalation
    resp_compound = run_policy_rag(
        RagQueryRequest(
            query="我想退烂掉的生鲜部分金额，同时把满减优惠券和运费也退给我，系统怎么处理？",
            intent="order_inquiry",
            category="fresh_food",
            order_id="ord_302",
            order_line_id="line_302",
            ordered_at=_dt(2026, 11, 23, 11, 0, 0),
        ),
        all_docs=docs,
        retriever=lambda q, c, v: [by_id["fresh_v2_compound_split"]],
    )
    assert resp_compound.status == "ok"
    assert "优惠券" in resp_compound.answer
    assert "运费" in resp_compound.answer
    assert "escalated_human" in resp_compound.answer


def test_group4_topic_gate_general_seafood_timelimit_ok_and_dual_cause_requires_both() -> None:
    """Codex 2nd-round edge cases: general seafood timelimit passes; dual cold-chain/storage query requires both."""
    docs = load_corpus(CORPUS_DIR)
    by_id = _doc_map()

    # 1. "海鲜售后多久可以申请？" asks timelimit only -> timelimit_and_auto is sufficient
    resp_general = run_policy_rag(
        RagQueryRequest(
            query="海鲜售后多久可以申请？",
            intent="policy_inquiry",
            category="fresh_food",
            query_date=_dt(2026, 11, 20, 10, 0, 0),
        ),
        all_docs=docs,
        retriever=lambda q, c, v: [by_id["fresh_v2_timelimit_and_auto"]],
    )
    assert resp_general.status == "ok"

    # 2. "冷冻虾化水是冷链坏了还是保存不当？" asks BOTH cold-chain thaw and buyer storage -> exception alone is insufficient
    resp_dual_missing = run_policy_rag(
        RagQueryRequest(
            query="冷冻虾化水是冷链坏了还是保存不当？",
            intent="order_inquiry",
            category="fresh_food",
            order_id="ord_303",
            order_line_id="line_303",
            ordered_at=_dt(2026, 11, 20, 10, 0, 0),
        ),
        all_docs=docs,
        retriever=lambda q, c, v: [by_id["fresh_v2_exception_buyer_storage"]],
        rewriter=lambda q: q,
    )
    assert resp_dual_missing.status == "insufficient_evidence"
    assert "fresh_v2_frozen_thaw" in resp_dual_missing.detail

    # 3. Citing ONLY buyer_storage exception must NOT make ungrounded cold-chain refund claims
    resp_exc_only = run_policy_rag(
        RagQueryRequest(
            query="买家签收时冷链完好，放客厅一晚上忘放冰箱变臭了能赔吗？",
            intent="order_inquiry",
            category="fresh_food",
            order_id="ord_304",
            order_line_id="line_304",
            ordered_at=_dt(2026, 11, 22, 9, 0, 0),
        ),
        all_docs=docs,
        retriever=lambda q, c, v: [by_id["fresh_v2_exception_buyer_storage"]],
    )
    assert resp_exc_only.status == "ok"
    assert "保存不当" in resp_exc_only.answer
    assert "按损毁比例申请部分退款" not in resp_exc_only.answer
    assert "24 小时" not in resp_exc_only.answer

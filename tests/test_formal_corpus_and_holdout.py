"""Regression checks for formalized manuals, frozen 16-query integrity, and 10-query holdout replay."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from aftersale_guard.rag_clients import digest
from aftersale_guard.rag_pipeline import PolicyRAG

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_SET_PATH = REPO_ROOT / "eval" / "rag_eval_set.json"
HOLDOUT_SET_PATH = REPO_ROOT / "eval" / "rag_holdout_set.json"
HOLDOUT_SNAPSHOT_PATH = REPO_ROOT / "tests" / "fixtures" / "dashscope_holdout_snapshot.json"

FROZEN_EVAL_SHA256 = "fcf39b46237c97385770cd4e21ae0c3dc1e6d48ddd2f063ab178855dddc4d444"
FROZEN_HOLDOUT_SHA256 = "b86645ae57d0aca3004d544781c553e658e8794daaeb3b29e2ff95b2f5925dd8"

# Pre-fix f9651e3 baseline on holdout_10 (retained as immutable historical record):
# - ok_count=8, citation_ok=7 (H01 mis-cited timelimit_and_auto), rewrites=["H05"], failed=["H03", "H05"].
# Under structured-topic-routing pure rule-only fallback (no default timelimit fallback):
# - H01/H03/H05 return clarification_required (0 rewrites, 0 off-target mis-citations),
#   so ok_count=7, citation_ok=7, clarified=["H01", "H03", "H05"].
BASELINE_F9651E3_HOLDOUT = {
    "n": 10,
    "ok_count": 8,
    "citation_ok": 7,
    "rewrites": ["H05"],
    "failed": ["H03", "H05"],
    "mis_cited": ["H01"],
}


def test_original_eval_set_sha256_is_strictly_frozen() -> None:
    actual = hashlib.sha256(EVAL_SET_PATH.read_bytes()).hexdigest()
    assert actual == FROZEN_EVAL_SHA256


def test_formal_manuals_do_not_contain_removed_colloquial_terms() -> None:
    forbidden = ("全软了", "摸着不硬", "虾化了", "冻肉软了", "放客厅", "捂烂")
    for rel in ("corpus_manuals/fresh_v1_manual.md", "corpus_manuals/fresh_v2_manual.md"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        for term in forbidden:
            assert term not in text, f"Found colloquial phrase {term!r} in {rel}"


def test_holdout_set_strict_offline_replay_locks_real_results(monkeypatch) -> None:
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    from run_semantic_diagnostics import evaluate_set, summarize

    assert hashlib.sha256(HOLDOUT_SET_PATH.read_bytes()).hexdigest() == FROZEN_HOLDOUT_SHA256
    items = json.loads(HOLDOUT_SET_PATH.read_text(encoding="utf-8"))
    engine = PolicyRAG(mode="strict", snapshot=HOLDOUT_SNAPSHOT_PATH)
    assert engine.embedder.data["eval_sha256"] == digest(HOLDOUT_SET_PATH.read_text(encoding="utf-8"))
    rows = evaluate_set(engine, items)
    summary = summarize(rows, engine.embedder.data["live_ms"])
    assert summary["n"] == BASELINE_F9651E3_HOLDOUT["n"] == 10
    assert summary["child_hit3"] == 5
    assert summary["top1"] == 5
    assert summary["recall3"] == 6
    assert summary["mrr3"] == 0.55
    assert summary["off"] == 0
    assert summary["ok_count"] == 7
    assert summary["citation_ok"] == 7
    assert summary["rewrites"] == []
    assert [r["id"] for r in rows if r["status"] != "ok"] == ["H01", "H03", "H05"]
    assert all(r["status"] == "clarification_required" for r in rows if r["id"] in ("H01", "H03", "H05"))

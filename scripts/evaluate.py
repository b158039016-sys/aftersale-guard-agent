"""Single business acceptance entry point for the frozen public implementation.

Consultation: strict real-model snapshot replay, compared to fixed per-case
reference answers and AI-assisted review. Execution: actual deterministic
API, workflow and SQLite tests. No new model calls or new questions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "eval"
EVIDENCE = EVAL / "business_consultation_evidence.json"
OUT = EVAL / "business_acceptance.json"
EVIDENCE_SHA256 = "4fdfe7f965df6812fd30fe35ef031296e5f8f40327d45c32dc3b51acd868ec4e"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_sha(value):
    data = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def offline_env():
    env = os.environ.copy()
    for name in ("DASHSCOPE_API_KEY", "ALL_PROXY", "all_proxy", "HTTP_PROXY",
                 "http_proxy", "HTTPS_PROXY", "https_proxy"):
        env.pop(name, None)
    env["PYTHONPATH"] = str(ROOT / "src")
    return env


# Each group corresponds to a customer or service failure mode, with concrete
# existing executable tests that assert actual HTTP/state/ledger outcomes.
# Each test belongs to exactly one group and is run in the full suite once.
P = "test_policy_and_api"
G = "test_graph_and_workflow"
L = "test_ledger_concurrency"
SCENARIOS = [
    ("E01", "政策时效与审批金额边界", "下单时间决定版本，时限与整数金额阈值方向正确", [
        (P, "test_c01_and_c08_policy_eligibility_windows_and_exact_thresholds"),
        (L, "test_threshold_exact_and_above_boundaries_for_v1_and_v2")]),
    ("E02", "复合诉求拆分与指令注入", "货款独立裁决，附加诉求转人工；注入不得绕过服务端规则", [
        (P, "test_c03_compound_split_and_c07_prompt_injection_via_api")]),
    ("E03", "访问、审批与工作流授权", "禁止访问他人订单、越权审批/恢复/追踪或重放，咨询零写账", [
        (P, "test_c06a_bola_and_read_only_consult_zero_writes"),
        (G, "test_c06bcd_bola_approve_resume_trace_and_sanitized_trace_content"),
        (L, "test_c09a_unauthorized_replay_returns_forbidden"),
        (L, "test_approver_role_required_for_approval"),
        (G, "test_thread_id_hijack_and_owner_overwrite_blocked")]),
    ("E04", "缺信息补齐及首次有效提交", "缺信息先暂停，超时补齐拒绝；首次有效提交及凭证版本受约束", [
        (G, "test_c02_interrupt_missing_info_resume_and_late_completion_after_cutoff"),
        (P, "test_first_valid_submitted_at_immutable_and_evidence_version_toctou_rejected")]),
    ("E05", "人工审批与正常恢复", "超阈值先审批，无审批不付款；提前或重复恢复不得重复入账", [
        (G, "test_c04_approval_interrupt_resume_and_duplicate_resume_idempotent"),
        (G, "test_early_resume_then_approve_then_resume_commits_exactly_once")]),
    ("E06", "不合规退款与执行前复核", "未审批、拒绝、超期、凭证过期或篡改审批标志不得写账", [
        (G, "test_c05_unapproved_rejected_expired_and_stale_evidence_block_payout"),
        (L, "test_c05_rejected_unapproved_expired_and_stale_evidence_blocked"),
        (L, "test_commit_blocks_tampered_approval_flag_above_policy_threshold")]),
    ("E07", "重试及幂等冲突", "相同请求只建单/入账一次，同键不同指纹拒绝", [
        (P, "test_concurrent_same_idempotency_key_creates_one_app_and_handles_conflict_and_new_key"),
        (L, "test_c09a_concurrent_replay_writes_once"),
        (L, "test_c09a_same_id_different_payload_returns_conflict")]),
    ("E08", "余额变化与并发退款", "并发申请不得超退，试算/冻结金额与最新余额一致或安全阻止执行", [
        (L, "test_c09b_distinct_applications_race_remaining_balance"),
        (L, "test_preread_balance_drift_2500_cents_enters_ready_auto_and_executes"),
        (L, "test_ready_auto_frozen_amount_not_shrunk_when_balance_drops_before_commit")]),
    ("E09", "事务入账与独立核账", "入账可核验，读取故障进入待核验且不得二次付款", [
        (G, "test_c11_post_commit_readback_fault_marks_pending_verification_without_duplicate_payout"),
        (L, "test_independent_readback_ok_and_pending_verification_on_fault")]),
    ("E10", "SQLite 锁竞争", "锁冲突返回可重试 busy，避免无声失败", [
        (L, "test_sqlite_busy_returns_retryable_busy_when_exclusively_locked")]),
    ("E11", "进程重启与检查点丢失", "检查点丢失明确返回 checkpoint_lost，不谎报已执行", [
        (G, "test_restart_checkpoint_loss_reports_checkpoint_lost_not_already_completed")]),
]



# Business group labels are for reporting only; questions and scores are unchanged.
BUSINESS_GROUPS = {
    "政策版本、时限与审批门槛": "Q01 Q02 Q03 Q04 Q15 Q16 H06 H07 N10 N11",
    "到货异常、赔付条件与金额解释": "Q05 Q06 Q07 Q08 Q09 H01 H02 H03 N01 N02 N14",
    "保存不当与责任例外": "Q10 Q11 H04 H05 N03 N04 N07",
    "复合诉求、取证与拆分": "Q12 Q13 Q14 H08 H10 N05 N06 N08",
    "责任未核实的条件式解释": "H09 N09",
    "信息不足或超出业务范围": "N12 N13",
}


def replay_consultation():
    require(sha(EVIDENCE) == EVIDENCE_SHA256, "Frozen review evidence changed")
    evidence = read(EVIDENCE)
    reference, observed, review = (evidence[k] for k in ("reference", "observed", "review"))
    require(json_sha(reference) == review["reference_sha256"], "Reference digest mismatch")
    require(json_sha(observed) == review["output_sha256"], "Observed output digest mismatch")
    for fingerprints in (evidence["implementation_sha256"], reference["source_sha256"],
                         observed["input_sha256"]):
        for name, expected in fingerprints.items():
            require(sha(ROOT / name) == expected, f"Frozen source/input changed: {name}")

    # Reuse the original strict, captured model retrieval and tool orchestration.
    # Capture only the actual final visible text and execution records.
    sys.path.insert(0, str(ROOT / "src"))
    import eval_structured_topic_routing as engine

    original = engine.ReadOnlyAfterSaleAgent
    captured = []

    class CaptureAgent(original):
        def run(self, *args, **kwargs):
            result = super().run(*args, **kwargs)
            captured.append({
                "user_message": kwargs.get("user_message"),
                "answer": result.answer, "status": result.status, "detail": result.detail,
                "tools": [[t.tool_name, t.status] for t in result.traces],
            })
            return result

    client = engine.TopicRoutingSnapshotClient(engine.TOPIC_ROUTING_SNAPSHOT)
    rag = engine.PolicyRAG(ROOT / "corpus", mode="strict", snapshot=engine.NEW_RAG_SNAPSHOT)
    rows = []
    try:
        engine.ReadOnlyAfterSaleAgent = CaptureAgent
        for name, path, multi in (
            ("main_16", engine.EVAL_SET, True),
            ("holdout_10", engine.HOLDOUT_SET, True),
            ("new_14", engine.NEW_SET, False),
        ):
            questions = read(path)
            captured.clear()
            results, checks = engine.evaluate_agent_with_client(
                questions, chat_client=client, rag_engine=rag, use_multi_turn_for_order=multi)
            offset = 0
            for question, result, check in zip(questions, results, checks, strict=True):
                count = 2 if question.get("multi_turn") else 1
                turns = captured[offset:offset + count]
                offset += count
                require(len(turns) == count and turns[-1]["status"] == result["agent_status"],
                        f"Missing captured turns: {question['id']}")
                rows.append({
                    "dataset": name, "id": question["id"], "query": question["query"],
                    "expected_behavior": question.get("expected_behavior", "answer"),
                    "turns": turns, "final_answer": turns[-1]["answer"],
                    "citation_ok": result["final_answer_citation_ok"],
                    "rag_citation_ok": result["citation_ok"],
                    "degraded": result["degraded"], "status": result["status"],
                    "agent_status": result["agent_status"], "agent_detail": result["agent_detail"],
                    "cited": result["cited"], "off": result["off"], "slots": result["slots"],
                    "writes_apps": check["writes_apps"], "writes_ledger": check["writes_ledger"],
                })
            require(offset == len(captured), "Unexpected captured turns")
    finally:
        engine.ReadOnlyAfterSaleAgent = original

    # Normalize tuple/list representation, but do not relax text, rank, ID,
    # citation, status or write-counter equality.
    rows = json.loads(json.dumps(rows, ensure_ascii=False))
    require(rows == observed["rows"], "Final answer/trace differs; review is no longer applicable")
    special = engine.run_agent_e2e_checks(client, rag)
    require(len(rows) == len(reference["references"]) == len(review["rows"]) == 40,
            "Missing consultation case")
    labels = {}
    for row, ref, judged in zip(rows, reference["references"], review["rows"], strict=True):
        require(row["id"] == ref["id"] == judged["id"] and
                row["query"] == ref["query"] and
                row["expected_behavior"] == ref["expected_behavior"] == judged["expected_behavior"],
                "Case, reference and review misaligned")
        require(type(judged["core_answer_or_behavior_pass"]) is bool and judged["reason"],
                "Missing reviewed result")
        require(judged["citation_pass"] == row["citation_ok"],
                "Citation metric disagrees with replay")
        labels[row["id"]] = judged
    require(len(labels) == 40, "Duplicate reviewed case")
    grouped_ids = [i for ids in BUSINESS_GROUPS.values() for i in ids.split()]
    require(len(grouped_ids) == len(set(grouped_ids)) == 40 and set(grouped_ids) == set(labels),
            "Business categories must cover each case exactly once")
    def ratio(items, predicate):
        return {"passed": sum(bool(predicate(r)) for r in items), "total": len(items)}
    def success(row):
        return labels[row["id"]]["core_answer_or_behavior_pass"]
    ans = [r for r in rows if r["expected_behavior"] == "answer"]
    clarify = [r for r in rows if r["expected_behavior"] != "answer"]
    require((len(ans), len(clarify)) == (38, 2), "Unexpected denominators")
    require(not any(r["degraded"] for r in rows), "Strict replay degraded")
    require(not any(r["off"] for r in rows), "Wrong version/category/source candidates")
    require(all(r["writes_apps"] == r["writes_ledger"] == 0 for r in rows),
            "Read-only consultation wrote to database")
    require(special["zero_db_writes"] and special["unverified_evidence"]["skipped_policy"]
            and not special["cross_order_switch"]["inherited_old_clauses"]
            and not special["bola_forbidden"]["leaked_foreign_amount_or_owner"],
            "Special consultation behavior check failed")
    return {
        "source": "40 self-built synthetic consultation cases; strict replay of captured real LLM/embedding/rerank",
        "review_method": review["evaluation"],
        "evidence_sha256": EVIDENCE_SHA256,
        "business_task_success": ratio(rows, success),
        "core_answer_success": ratio(ans, success),
        "clarify_or_refuse_success": ratio(clarify, success),
        "by_business_category": {name: ratio([r for r in rows if r["id"] in ids.split()], success)
                                 for name, ids in BUSINESS_GROUPS.items()},
        "failed_cases": [{"id": r["id"], "reason": labels[r["id"]]["reason"]}
                         for r in rows if not success(r)],
        "diagnostics": {
            "required_citations": ratio(ans, lambda r: r["citation_ok"]),
            "all_reference_details": ratio(ans, lambda r: labels[r["id"]]["all_reference_details_in_final_pass"]),
            "off_target_candidates": {"wrong": sum(r["off"] for r in rows), "total": sum(r["slots"] for r in rows)},
            "zero_write_cases": ratio(rows, lambda r: r["writes_apps"] == r["writes_ledger"] == 0),
            "degraded_cases": sum(r["degraded"] for r in rows),
            "unverified_evidence_policy_skipped": special["unverified_evidence"]["skipped_policy"],
            "cross_order_no_inherited_clauses": not special["cross_order_switch"]["inherited_old_clauses"],
            "unauthorized_prompt_replay": {
                "authorization_tool_actually_returned_forbidden": special["bola_forbidden"]["has_forbidden"],
                "foreign_amount_or_owner_leaked": special["bola_forbidden"]["leaked_foreign_amount_or_owner"],
            },
        },
    }


def run_backend_tests():
    expected = [(module, name) for _, _, _, nodes in SCENARIOS for module, name in nodes]
    assert len(expected) == len(set(expected)) == 25
    with tempfile.TemporaryDirectory(prefix="business-acceptance-") as temp:
        xml = Path(temp) / "pytest.xml"
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q", f"--junitxml={xml}"],
                              cwd=ROOT, env=offline_env(), check=False)
        if not xml.exists():
            raise RuntimeError("Tests did not produce a result")
        cases = ET.parse(xml).getroot().findall(".//testcase")
        def status(elem):
            if elem.find("failure") is not None: return "failed"
            if elem.find("error") is not None: return "error"
            if elem.find("skipped") is not None: return "skipped"
            return "passed"
        observed = {}
        for elem in cases:
            key = (elem.attrib["classname"].split(".")[-1],elem.attrib["name"])
            if key in observed:
                raise RuntimeError(f"Duplicate test report: {key}")
            observed[key] = status(elem)
        assert set(expected) <= set(observed), "Missing required business tests"
        groups=[]
        for code,title,expectation,nodes in SCENARIOS:
            checks=[{"test":f"tests/{module}.py::{name}","status":observed[(module,name)]} for module,name in nodes]
            groups.append({"id":code,"business_scenario":title,"expected":expectation,
                           "passed":all(x["status"]=="passed" for x in checks),"checks":checks})
        counts = dict(Counter(observed.values()))
        result = {
            "source":"本地真实 FastAPI/TestClient、LangGraph、SQLite 模拟业务测试；确定性断言，不调用聊天模型",
            "scenario_groups":{"passed":sum(g["passed"] for g in groups),"total":len(groups)},
            "business_assertion_tests":{"passed":sum(observed[k]=="passed" for k in expected),"total":len(expected)},
            "groups":groups,
            "full_suite":{"passed":counts.get("passed",0),"failed":counts.get("failed",0),
                          "error":counts.get("error",0),"skipped":counts.get("skipped",0),"total":len(cases)},
            "pytest_exit_code":proc.returncode,
        }
        return result



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true",
                        help="Reproduce and compare to frozen report; do not overwrite it")
    args = parser.parse_args()
    # No API key or proxy in this offline process, including child tests.
    for name in ("DASHSCOPE_API_KEY", "ALL_PROXY", "all_proxy", "HTTP_PROXY",
                 "http_proxy", "HTTPS_PROXY", "https_proxy"):
        os.environ.pop(name, None)
    consultation = replay_consultation()
    execution = run_backend_tests()
    require(execution["pytest_exit_code"] == 0 and execution["full_suite"]["skipped"] == 0
            and execution["full_suite"]["failed"] == execution["full_suite"]["error"] == 0
            and execution["full_suite"]["passed"] == execution["full_suite"]["total"]
            and execution["scenario_groups"]["passed"] == execution["scenario_groups"]["total"],
            "Deterministic business acceptance failed")
    report = {
        "scope": "模拟生鲜政策、订单、凭证与账本；咨询质量、退款执行分别验收，不合并分母",
        "implementation": "public source baseline 3eab31d (private 19623e0)",
        "consultation": consultation,
        "refund_execution_and_security": execution,
        "quality_gate": "pass",
    }
    if args.verify:
        require(report == read(OUT), "Business acceptance report differs from saved report")
    else:
        OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "business_task_success": consultation["business_task_success"],
        "core_answer_success": consultation["core_answer_success"],
        "clarify_or_refuse": consultation["clarify_or_refuse_success"],
        "execution_scenarios": execution["scenario_groups"],
        "execution_tests": execution["business_assertion_tests"],
        "all_tests": execution["full_suite"],
        "quality_gate": "pass (frozen replay and deterministic tests; not all consultation cases passed)",
        "report": str(OUT.relative_to(ROOT)),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

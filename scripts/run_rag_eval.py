"""Capture or strictly replay the same PolicyRAG used by lookup_applicable_policy."""

from __future__ import annotations

# ruff: noqa: E402
import argparse
import json
from datetime import datetime
from pathlib import Path
import sys
import time
from statistics import mean, median
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aftersale_guard.rag import RagQueryRequest
from aftersale_guard.rag_pipeline import PolicyRAG, SNAPSHOT
from aftersale_guard.rag_clients import (
    DashScopeEmbedder,
    DashScopeReranker,
    META,
    doc_embed_key,
    digest,
    rerank_cache_key,
    load_dashscope_api_key,
    vector_entry,
    SnapshotEmbedder,
    results_digest,
)
from aftersale_guard.rag_corpus import load_corpus, valid_rule
from aftersale_guard.rag_chunker import build_chunks
from aftersale_guard.policy import POLICY_SPECS

QUESTIONS = ROOT / "eval/rag_eval_set.json"
REPORT = ROOT / "docs/rag_eval_report.md"


class Recorder:
    """Only the curated evaluation set is recorded. No user/Agent queries go to disk."""

    def __init__(self, key, data):
        self.embedding = DashScopeEmbedder(key)
        self.ranking = DashScopeReranker(key)
        self.data = data

    def embed_query(self, query):
        v = self.embedding.embed_query(query)
        k = digest(query)
        self.data["query_embeddings"][k] = vector_entry(k, v)
        return v

    def rerank(self, query, candidates, *, top_n):
        hits = self.ranking.rerank(query, candidates, top_n=top_n)
        key = rerank_cache_key(query, candidates)
        self.data["rerank_cache"][key] = entry = {
            "order": [doc_embed_key(d) for d in candidates],
            "results": [{"index": candidates.index(r.doc), "relevance_score": r.score} for r in hits],
        }
        entry["sha256"] = results_digest(key, entry["results"])
        return hits


def request_for(item):
    dt = datetime.fromisoformat(item["as_of_dt"])
    fields = (
        {"query_date": dt}
        if item["intent"] == "policy_inquiry"
        else {"order_id": "sim-order", "order_line_id": "sim-line", "ordered_at": dt}
    )
    return RagQueryRequest(item["query"], item["intent"], item["category"], **fields)


def evaluate(engine, items):
    rows = []
    for item in items:
        request = request_for(item)
        start = time.perf_counter()
        result = engine.ask(request)
        ms = round((time.perf_counter() - start) * 1000, 2)
        if not result.attempts or any(a["degraded"] or not a["rerank"] for a in result.attempts):
            raise RuntimeError(f"Incomplete hybrid evaluation: {item['id']} {result.status}")
        primary = set(item["primary_clause_ids"])
        required = set(item["required_clause_ids"])
        first = result.attempts[0]
        parents = first["rules"]
        rank = next((i for i, c in enumerate(parents[:3], 1) if c in primary), 0)
        direct = {parent for _, parent in first["mapping"][:3]}
        slots = [
            engine.by_id[c]
            for attempt in result.attempts
            for c in attempt["rules"] + attempt["support"]
        ]
        wrong = sum(
            d.category != item["category"]
            or d.policy_version != item["expected_version"]
            or d.source_type not in {"policy_rule", "policy_support"}
            for d in slots
        )
        citations = {cid for cid, _ in result.cited_clauses}
        cited_ok = (
            bool(citations)
            and required <= citations
            and citations == set(result.retrieved_clause_ids)
            and all(
                ver == item["expected_version"]
                and engine.by_id[cid].policy_version == ver
                and engine.by_id[cid].source_type == "policy_rule"
                and cid in result.answer
                for cid, ver in result.cited_clauses
            )
        )
        rows.append(
            dict(
                id=item["id"],
                query=item["query"],
                version=result.policy_version,
                as_of=item["as_of_dt"],
                rank=rank,
                child_hit=bool(primary & direct),
                parents=parents,
                required=sorted(required),
                direct_complete=required <= set(parents),
                first_complete=required <= set(result.gates[0]["expanded"]),
                complete=required <= set(result.gates[-1]["expanded"]),
                rewrite=result.rewrite_count,
                rewritten=result.rewritten_query,
                off=wrong,
                slots=len(slots),
                status=result.status,
                citation=cited_ok,
                cited=sorted(citations),
                answer=result.answer,
                attempts=result.attempts,
                gates=result.gates,
                support=result.support_ids,
                context_chars=result.context_chars,
                ms=ms,
            )
        )
    return rows


def stats(rows):
    n = len(rows)
    return dict(
        n=n,
        child=sum(r["child_hit"] for r in rows),
        top1=sum(r["rank"] == 1 for r in rows),
        recall=sum(bool(r["rank"]) for r in rows),
        mrr=round(sum(1 / r["rank"] for r in rows if r["rank"]) / n, 5),
        off=sum(r["off"] for r in rows),
        slots=sum(r["slots"] for r in rows),
        direct=sum(r["direct_complete"] for r in rows),
        first=sum(r["first_complete"] for r in rows),
        complete=sum(r["complete"] for r in rows),
        triggered=[r["id"] for r in rows if r["rewrite"]],
        recovered=[r["id"] for r in rows if r["rewrite"] and not r["first_complete"] and r["complete"]],
        citation=sum(r["citation"] for r in rows),
        answers=sum(r["status"] == "ok" for r in rows),
        max_chars=max(r["context_chars"] for r in rows),
    )


def latency(rows):
    return {
        r["id"]: dict(
            total=r["ms"],
            embedding=sum(a["embedding_ms"] for a in r["attempts"]),
            rerank=sum(a["rerank_ms"] for a in r["attempts"]),
        )
        for r in rows
    }


def stable(rows):
    return [
        {k: v for k, v in r.items() if k not in ("ms", "attempts")}
        | {"attempts": [{k: v for k, v in a.items() if not k.endswith("_ms")} for a in r["attempts"]]}
        for r in rows
    ]


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def build_index(key):
    docs = load_corpus(ROOT / "corpus")
    parents = {d.clause_id: d for d in docs}
    for spec in POLICY_SPECS:
        if any(not valid_rule(parents[c], rule) for c, rule in spec.clauses.items()):
            raise ValueError("Unverified authority")
    chunks = build_chunks(docs)
    keys = [doc_embed_key(c) for c in chunks]
    client = DashScopeEmbedder(key)
    try:
        vectors = client.embed_documents(chunks)
    finally:
        client.close()
    return dict(
        metadata=META,
        row_order=keys,
        doc_embeddings={k: vector_entry(k, v) for k, v in zip(keys, vectors, strict=True)},
    )


def capture(items, key, *, rebuild=False, path=SNAPSHOT):
    data = build_index(key) if rebuild else SnapshotEmbedder(path).data
    data.update(query_embeddings={}, rerank_cache={})
    with TemporaryDirectory(dir=path.parent) as temp:
        pending = Path(temp) / path.name
        save(pending, data)
        recorder = Recorder(key, data)
        try:
            live = PolicyRAG(mode="capture", snapshot=pending, recorder=recorder)
            rows = evaluate(live, items)
        finally:
            recorder.embedding.close()
            recorder.ranking.close()
        data["live_ms"] = latency(rows)
        data["eval_sha256"] = digest(QUESTIONS.read_text(encoding="utf-8"))
        save(pending, data)
        replay = evaluate(PolicyRAG(mode="strict", snapshot=pending), items)
        if stable(rows) != stable(replay):
            raise RuntimeError("Live/replay mismatch, old snapshot preserved")
        pending.replace(path)
    return rows


def show(values):
    return "、".join(values) or "无"


def render(rows, live):
    s = stats(rows)
    n = len(rows)

    def rate(name):
        return f"{s[name]}/{n}（{s[name] / n:.2%}）"

    times = [live[r["id"]]["total"] for r in rows]
    lines = [
        "# AfterSaleGuard 统一 RAG 评测",
        "",
        "原始自建问题，按标注的查询时点或模拟已授权订单的下单时点选版。标注 ID 只参与评分。"
        "模型为 text-embedding-v3（1024 维）和 gte-rerank-v2。每道题都经过真实接口采集，以下结果由严格快照重放生成。",
        "",
        "| 指标 | 结果 | 统计口径 |",
        "|---|---|---|",
        f"| 子块 Hit@3 | {rate('child')} | 首轮精排前三个子块中至少一个属于标注主条款，包含辅助竞争 |",
        f"| Top-1 Hit Rate | {rate('top1')} | 首轮第一条正式父规则正确 |",
        f"| Recall@3 | {rate('recall')} | 每题一个主条款，首轮正式父规则前三，未展开 |",
        f"| MRR@3 | {s['mrr']:.4f} | 首轮正式父规则倒数排名均值，缺失计零 |",
        f"| Off-Target Rate | {s['off']}/{s['slots']}（{s['off'] / s['slots']:.2%}） | 所有轮次实际选入的正式与辅助父节点中，版本、品类或来源不合法的比例 |",
        f"| 直接证据齐全 | {rate('direct')} | 首轮正式父条款覆盖全部必需 ID |",
        f"| 展开后首轮齐全 | {rate('first')} | 含同版关联例外 |",
        f"| Required Completeness | {rate('complete')} | 最后一轮展开后的必需证据齐全率 |",
        f"| Rewrite Recovery | 触发 {len(s['triggered'])}，恢复 {len(s['recovered'])} | 无触发时恢复率不可估计 |",
        f"| Citation Accuracy | {s['citation']}/{s['answers']} | 已回答问题中，引用覆盖必需 ID、属于同版正式上下文并与正文一致 |",
        "| Answer Accuracy | 未测 | 无独立的逐题答案正确性标注，模板输出和引用通过率不能代替 |",
        f"| 在线 RAG 时延 | 均值 {mean(times):.2f} ms，中位数 {median(times):.2f} ms，最大 {max(times):.2f} ms | 采集时每题一次，从 ask 到模板校验结束，不含初始化、建库、聊天模型 |",
        "| Cost | 未测 | 未取得可核对的计费明细 |",
        "",
        "## 逐题明细",
        "",
        "命中列按子块前三、正式主条款名次、展开前齐全、最终齐全排列。耗时单位为毫秒，分别为在线查询向量、精排及端到端。"
        "父条款只显示版本之后的后缀。",
        "",
        "| 题号与原问题 | 版本 | 子块 | 名次 | 直接 | 最终 | 改写 | 引用 | 状态 | 正式父条款顺序 | 辅助 | 字符 | 向量 / 精排 / 总计 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    def yes(value):
        return "是" if value else "否"

    for r in rows:
        t = live[r["id"]]
        parents = show([p.removeprefix(r["version"] + "_") for p in r["parents"]])
        lines.append(
            f"| {r['id']} {r['query']} | {r['version']} | {yes(r['child_hit'])} | {r['rank'] or '未命中'} | {yes(r['direct_complete'])} | {yes(r['complete'])} | {r['rewrite']} | {yes(r['citation'])} | {r['status']} | {parents} | {show(r['support'])} | {r['context_chars']} | {t['embedding']:.2f} / {t['rerank']:.2f} / {t['total']:.2f} |"
        )
    lines += [
        "",
        "首位未命中的题目为 " + show([r["id"] for r in rows if r["rank"] != 1]) + "。"
        "首轮通过关联展开补齐的题目为 "
        + show([r["id"] for r in rows if not r["direct_complete"] and r["first_complete"]])
        + "。",
        "",
        "这是小样本工程回归集，正式手册已按企业业务术语规范化，结果仍不能外推至未见真实客服流量。"
        "分数在各自通道内排序，不能跨通道比较。",
        "",
        "## 脱敏检索轨迹",
        "",
        "子块 ID 的井号前是父 ID。每个阶段按实际顺序列出，分数最多保留八位小数。",
    ]
    for r in rows:
        if r["id"] not in ("Q04", "Q08", "Q09"):
            continue
        lines += [
            "",
            f"### {r['id']}　{r['query']}",
            "",
            f"北京时间 {r['as_of']}，选用 {r['version']}。改写 {r['rewrite']} 次。",
        ]
        for i, (a, g) in enumerate(zip(r["attempts"], r["gates"], strict=True), 1):
            lines += [
                "",
                f"第 {i} 轮使用 " + (r["query"] if i == 1 else r["rewritten"]),
                "",
                f"过滤保留 {a['category']} / {a['version']} / policy_rule + policy_support 共 {len(a['pool'])} 个子块。",
                "",
                "~~~text",
                *a["pool"],
                "~~~",
            ]
            for name in ("bm25", "dense", "rrf", "rerank"):
                lines += [
                    "",
                    f"**{name}**",
                    "",
                    "~~~text",
                    *[f"{j:2d}  {cid}  {score:.8f}" for j, (cid, score) in enumerate(a[name], 1)],
                    "~~~",
                ]
            lines += [
                "",
                "**精排子块与父章节的映射**",
                "",
                "~~~text",
                *[f"{c} -> {p}" for c, p in a["mapping"]],
                "~~~",
                "",
                "- 正式父条款为 " + show(a["rules"]),
                "- 辅助候选为 " + show(a["support"]),
                "- 关联展开新增 "
                + show([c for c in g["expanded"] if c not in a["rules"]])
                + "。展开去重后为 "
                + show(g["expanded"]),
                "- 证据校验结果为 " + g["status"] + "，必需条款为 " + show(r["required"]) + "。",
            ]
        lines += [
            "",
            f"最终上下文 {r['context_chars']} 字符，保留辅助章节 {show(r['support'])}。生成状态为 {r['status']}。",
            "",
            "> " + r["answer"],
            "",
            "正式引用为 " + show(r["cited"]) + "。",
        ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--capture",
        action="store_true",
        help="call real models and atomically replace the verified snapshot",
    )
    parser.add_argument("--rebuild", action="store_true", help="re-embed all chunks with --capture")
    parser.add_argument("--report", action="store_true", help="write docs/rag_eval_report.md")
    args = parser.parse_args()
    if args.rebuild and not args.capture:
        parser.error("--rebuild requires --capture")
    raw = QUESTIONS.read_text(encoding="utf-8")
    items = json.loads(raw)
    if args.capture:
        capture(items, load_dashscope_api_key(ROOT / ".env"), rebuild=args.rebuild)
    engine = PolicyRAG(mode="strict")
    data = engine.embedder.data
    if data.get("eval_sha256") != digest(raw):
        raise ValueError("Evaluation set changed, recapture required")
    rows = evaluate(engine, items)
    print(json.dumps(stats(rows), ensure_ascii=False, indent=2))
    if args.report:
        REPORT.write_text(render(rows, data["live_ms"]), encoding="utf-8")


if __name__ == "__main__":
    main()

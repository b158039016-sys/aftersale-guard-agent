"""Version-Aware Policy RAG orchestrator, gates, bounded rewrite, and claim verification."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Protocol, Sequence

from aftersale_guard.policy import (
    POLICY_SPECS,
    PolicyVersionSpec,
    resolve_policy_version,
    detect_extra_claims,
)
from aftersale_guard.rag_corpus import PolicyDocument, valid_rule, valid_support
from aftersale_guard.models import SHANGHAI_TZ
from aftersale_guard.rag_retrievers import expand_related_clauses

VALID_TOPIC_SUFFIXES: tuple[str, ...] = (
    "frozen_thaw",
    "exception_buyer_storage",
    "compound_split",
    "timelimit_and_auto",
)

TOPIC_REWRITE_TERMS: dict[str, str] = {
    "frozen_thaw": "冷冻生鲜 解冻 化水 冷链异常",
    "exception_buyer_storage": "签收后 保存不当 储存条件 腐损",
    "compound_split": "复合诉求 拆单 运费 优惠券 转人工",
    "timelimit_and_auto": "售后时限 自动退款 审批门槛",
}

_OVERPROMISE_PHRASES = ("一定会全额退款", "一定全额退款", "保证全额退款", "百分百全额退款")
_HOUR_CLAIM_RE = re.compile(r"(\d+)\s*小时")
_DAY_WINDOW_CLAIM_RE = re.compile(
    r"(?:签收后|申请|退[货款]?|售后).{0,6}([一二三四五六七八九十两\d]+)\s*天"
)
_INVERTED_AUTO_THRESHOLD_RE = re.compile(
    r"(?<!不)(?:超过|高于|大于)\s*\d+\s*元.{0,8}(?:自动退款|自动到账|直接自动)"
)
_COLLOQUIAL_EXPANSIONS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("虾化了", "化了", "全软了", "出水", "不硬", "冻肉", "海鲜"), "冷冻生鲜 解冻 化水 售后条件"),
    (("捂烂了", "捂热", "发臭", "忘放冰箱", "忘记放冷冻", "放客厅"), "生鲜 腐损 变质 储存条件 售后"),
    (("优惠券", "邮费", "满减券", "运费"), "复合诉求 拆单 优惠券 运费 转人工"),
)
_NEGATED_EXTRA_CLAIM_RE = re.compile(
    r"(?:不|不要|不用|无需|不涉及|没要求|不要求).{0,4}(?:退|补|赔)?(?:运费|邮费|快递费|优惠券|满减券|补发|补偿|赔付)"
)
_TIME_WINDOW_CUE_RE = re.compile(
    r"(?:过[了]?|签收后|申请|旧版|新版|最晚).{0,6}(?:\d+|[一二三四五六七八九十两半]+)\s*(?:小时|天半?)"
)
_MONEY_THRESHOLD_CONTEXT_RE = re.compile(r"\d+\s*(?:元|块)")


@dataclass(frozen=True)
class TopicResolution:
    """Unified, frozen topic resolution result shared across integrity gating and context building."""

    model_topics: tuple[str, ...] | None
    rule_topics: tuple[str, ...]
    resolved_topics: tuple[str, ...]
    source: str  # "rule_only" | "model_only" | "model_and_rule" | "model_resolved_conflict" | "unknown_topic"
    has_conflict: bool = False
    conflict_detail: str = ""
    is_unknown: bool = False


@dataclass(frozen=True)
class RagQueryRequest:
    query: str
    intent: str  # "policy_inquiry" | "order_inquiry"
    category: str = "fresh_food"
    query_date: datetime | None = None
    order_id: str | None = None
    order_line_id: str | None = None
    ordered_at: datetime | None = None
    model_topics: tuple[str, ...] | None = None
    model_query: str | None = None


@dataclass(frozen=True)
class RagResponse:
    status: str  # "ok" | "clarification_required" | "insufficient_evidence" | "stale_rule_content" | "claim_blocked"
    policy_version: str | None
    as_of_dt: datetime | None
    answer: str
    cited_clauses: tuple[tuple[str, str], ...] = ()
    retrieved_clause_ids: tuple[str, ...] = ()
    rewrite_count: int = 0
    rewritten_query: str | None = None
    detail: str = ""
    attempts: tuple[dict, ...] = ()
    gates: tuple[dict, ...] = ()
    context_chars: int = 0
    support_ids: tuple[str, ...] = ()
    filter_history: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    topic_resolution: TopicResolution | None = None


class RetrieverFn(Protocol):
    def __call__(self, query: str, category: str, policy_version: str) -> list[PolicyDocument]: ...


def _is_pure_buyer_storage_negation(query: str) -> bool:
    """Detect explicit post-delivery storage / cold-chain-intact statements excluding delivery thaw."""
    return any(
        k in query
        for k in (
            "冷链完好",
            "冷链没问题",
            "冷链没有问题",
            "冷链正常",
            "不是冷链",
            "非冷链",
            "不是配送问题",
            "不是配送原因",
            "不是配送异常",
            "并非配送问题",
            "并非配送原因",
            "签收后忘记放冷冻",
            "收货时没化",
            "收到时没化",
            "收货时是冻着",
            "送到时候全冻着",
            "送到时全冻着",
        )
    )


def _has_spoilage_or_storage_fault_cue(query: str) -> bool:
    """Detect explicit thaw/spoilage or post-delivery storage context before inferring buyer-storage exception."""
    return any(
        k in query
        for k in (
            "保存不当",
            "忘放",
            "忘记放",
            "忘冻",
            "忘了冻",
            "未冷藏",
            "忘了冷藏",
            "放客厅",
            "放外头",
            "放外面",
            "放厨房",
            "搁外面",
            "搁外头",
            "一宿",
            "过夜",
            "变质",
            "变臭",
            "发臭",
            "臭了",
            "坏了",
            "化了",
            "化水",
            "化开",
            "融化",
            "解冻",
            "软了",
            "出水",
        )
    )


def _is_negated_buyer_storage(query: str) -> bool:
    """Detect explicit denial of buyer improper storage."""
    return any(
        k in query
        for k in (
            "不是我保存不当",
            "不是保存不当",
            "并非保存不当",
            "没有保存不当",
            "不是我自己保存不当",
            "不是我自己没冻好",
            "并非买家保存不当",
            "不存在保存不当",
        )
    )


def _is_negated_extra_claim(query: str) -> bool:
    """Detect when extra-claim words appear ONLY under explicit negation."""
    if not _NEGATED_EXTRA_CLAIM_RE.search(query):
        return False
    stripped = _NEGATED_EXTRA_CLAIM_RE.sub("", query)
    return not detect_extra_claims(stripped) and "拆单" not in stripped


def _has_timelimit_or_threshold_cue(query: str) -> bool:
    """Detect explicit timelimit or auto-approval threshold intent without triggering on '自动退' alone."""
    normalized = re.sub(r"\s+", "", query)
    if any(
        term in normalized
        for term in (
            "售后时限",
            "时限",
            "窗口期",
            "多少小时",
            "几小时",
            "小时内",
            "48小时",
            "24小时",
            "自动审批",
            "自动退款上限",
            "审批门槛",
            "自动退款门槛",
            "免审",
            "免审批",
            "秒退",
            "人工审",
            "人工审批",
            "要审核",
            "才要审核",
            "需要审核",
        )
    ):
        return True
    if any(k in normalized for k in ("多久", "多长时间")) and any(
        ctx in normalized
        for ctx in ("售后", "退", "申请", "签收", "到货", "收货", "保质", "有效期", "窗口", "过时", "超时", "赔", "审")
    ):
        return True
    if _TIME_WINDOW_CUE_RE.search(normalized):
        return True
    if "多少钱" in normalized and any(k in normalized for k in ("自动", "审批", "审核", "退")):
        return True
    if _MONEY_THRESHOLD_CONTEXT_RE.search(query) and any(
        k in normalized for k in ("自动", "审批", "审核", "到账", "门槛", "上限")
    ):
        return True
    return False


def infer_required_clause_suffixes(query: str) -> tuple[str, ...]:
    """Deterministically infer explicit required official clause topics (NO default timelimit fallback)."""
    required: list[str] = []
    if (detect_extra_claims(query) or "拆单" in query) and not _is_negated_extra_claim(query):
        required.append("compound_split")

    is_pure_storage = _is_pure_buyer_storage_negation(query)
    has_buyer_storage = any(
        k in query for k in ("保存不当", "忘放冰箱", "忘记放冷冻", "放客厅", "未冷藏", "变臭")
    )
    if has_buyer_storage and not _is_negated_buyer_storage(query):
        required.append("exception_buyer_storage")

    has_thaw_symptom = any(
        k in query
        for k in (
            "解冻",
            "化水",
            "化了",
            "全软",
            "软化",
            "出水",
            "不硬",
            "冰袋",
            "冷链坏",
            "冷链异常",
            "冷链失效",
            "冷链配送",
        )
    )
    if has_thaw_symptom and not is_pure_storage:
        required.append("frozen_thaw")

    if _has_timelimit_or_threshold_cue(query):
        required.append("timelimit_and_auto")
    return tuple(required)


def resolve_query_topics(
    query: str,
    *,
    model_topics: Sequence[str] | None = None,
) -> TopicResolution:
    """Resolve authoritative business topics from optional structured model topics + deterministic rules."""
    rule_topics = infer_required_clause_suffixes(query)
    if model_topics is None:
        if not rule_topics:
            return TopicResolution(
                model_topics=None,
                rule_topics=(),
                resolved_topics=(),
                source="unknown_topic",
                is_unknown=True,
            )
        return TopicResolution(
            model_topics=None,
            rule_topics=rule_topics,
            resolved_topics=rule_topics,
            source="rule_only",
        )

    cleaned_model: list[str] = []
    for t in model_topics:
        if t not in VALID_TOPIC_SUFFIXES:
            raise ValueError(f"Unsupported topic suffix: {t!r}")
        if t not in cleaned_model:
            cleaned_model.append(t)
    model_tuple = tuple(cleaned_model)

    resolved = list(cleaned_model)
    conflicts: list[str] = []
    pure_storage = _is_pure_buyer_storage_negation(query)
    negated_storage = _is_negated_buyer_storage(query)
    negated_extra = _is_negated_extra_claim(query)

    if pure_storage:
        suppressed_thaw = False
        if "frozen_thaw" in resolved:
            resolved.remove("frozen_thaw")
            suppressed_thaw = True
            conflicts.append("suppressed frozen_thaw due to explicit cold-chain-intact/post-delivery negation")
        if (suppressed_thaw or _has_spoilage_or_storage_fault_cue(query)) and "exception_buyer_storage" not in resolved:
            resolved.append("exception_buyer_storage")
            conflicts.append("supplemented exception_buyer_storage due to explicit post-delivery negation")

    if negated_extra and "compound_split" in resolved:
        resolved.remove("compound_split")
        conflicts.append("suppressed compound_split due to negated extra claim")

    if (
        model_tuple == ("timelimit_and_auto",)
        and rule_topics
        and "timelimit_and_auto" not in rule_topics
        and not _has_timelimit_or_threshold_cue(query)
    ):
        resolved.remove("timelimit_and_auto")
        conflicts.append("rejected spurious default timelimit_and_auto when explicit domain rule matched")

    for rt in rule_topics:
        if rt == "frozen_thaw" and pure_storage:
            continue
        if rt == "compound_split" and negated_extra:
            continue
        if rt not in resolved:
            resolved.append(rt)
            conflicts.append(f"supplemented rule topic: {rt}")

    if negated_storage and "frozen_thaw" in resolved and "exception_buyer_storage" in resolved and not pure_storage:
        resolved.remove("exception_buyer_storage")
        conflicts.append("removed negated exception_buyer_storage from primary topics (linked check remains authoritative)")

    ordered = tuple(t for t in VALID_TOPIC_SUFFIXES if t in resolved)
    if not ordered:
        return TopicResolution(
            model_topics=model_tuple,
            rule_topics=rule_topics,
            resolved_topics=(),
            source="unknown_topic",
            has_conflict=bool(conflicts),
            conflict_detail="; ".join(conflicts),
            is_unknown=True,
        )

    if conflicts:
        source = "model_resolved_conflict"
    elif not rule_topics:
        source = "model_only"
    else:
        source = "model_and_rule"

    return TopicResolution(
        model_topics=model_tuple,
        rule_topics=rule_topics,
        resolved_topics=ordered,
        source=source,
        has_conflict=bool(conflicts),
        conflict_detail="; ".join(conflicts),
        is_unknown=False,
    )


def rewrite_query_for_topics(query: str, target_topics: Sequence[str]) -> str:
    """Append deduplicated formal policy terms for missing/resolved topics without altering original query."""
    if not target_topics:
        return query
    appended_tokens: list[str] = []
    seen_tokens: set[str] = set()
    for topic in target_topics:
        terms = TOPIC_REWRITE_TERMS.get(topic, "")
        for token in terms.split():
            if token not in query and token not in seen_tokens:
                seen_tokens.add(token)
                appended_tokens.append(token)
    if not appended_tokens:
        return query
    return f"{query} {' '.join(appended_tokens)}"


def rewrite_colloquial_query(query: str) -> str:
    """Rewrite colloquial expressions into neutral policy terms without inventing user facts."""
    appended_tokens: list[str] = []
    seen_tokens: set[str] = set()
    for triggers, formal_terms in _COLLOQUIAL_EXPANSIONS:
        if any(t in query for t in triggers):
            for token in formal_terms.split():
                if token not in query and token not in seen_tokens:
                    seen_tokens.add(token)
                    appended_tokens.append(token)
    if not appended_tokens:
        return query
    return f"{query} {' '.join(appended_tokens)}"


def _build_template_answer(
    query: str,
    verified_docs: list[PolicyDocument],
    spec: PolicyVersionSpec,
) -> tuple[str, tuple[tuple[str, str], ...]]:
    verified_docs = [d for d in verified_docs if d.source_type == "policy_rule"]
    cited = tuple((d.clause_id, d.policy_version) for d in verified_docs)
    cite_str = "、".join(f"{cid}（{ver}）" for cid, ver in cited)
    threshold_yuan = spec.auto_approval_threshold_cents // 100
    clause_ids = {d.clause_id for d in verified_docs}

    has_timelimit = any(
        cid.endswith(("_timelimit_and_auto", "_frozen_thaw", "_compound_split")) for cid in clause_ids
    )
    has_frozen_thaw = any(cid.endswith("_frozen_thaw") for cid in clause_ids)
    has_buyer_exception = any(cid.endswith("_exception_buyer_storage") for cid in clause_ids)
    has_compound = any(cid.endswith("_compound_split") for cid in clause_ids)

    segments: list[str] = []
    if has_timelimit:
        segments.append(
            f"依据 {cite_str}：适用 {spec.policy_version}，须在签收后 {spec.window_hours} 小时内凭有效凭证申请售后；"
            f"符合条件且金额小于等于 {threshold_yuan} 元进入自动退款，超过 {threshold_yuan} 元走人工审批，最终结果以核验与审批为准"
        )
    if has_frozen_thaw:
        segments.append("冷冻生鲜若因冷链配送异常导致收货时即解冻化水，可按损毁比例申请部分退款")
    if has_buyer_exception:
        prefix = "" if segments else f"依据 {cite_str}（适用 {spec.policy_version}）："
        segments.append(
            f"{prefix}经核实因买家签收后保存不当导致解冻或变质的除外，不在生鲜售后赔付范围内；"
            "未核实收货时冷链状态与签收后保存情况前，须先追问核实，不得直接按保存不当拒退"
        )
    if has_compound:
        segments.append(
            "复合诉求须拆单处理：生鲜订单行部分退款按上述时限与审批阈值独立裁决，"
            "附加的优惠券补发、退还运费或额外赔付诉求统一标记转人工处理（escalated_human），不得自动发放"
        )
    return "。".join(segments) + "。", cited


def _spec_by_version(policy_version: str) -> PolicyVersionSpec | None:
    for spec in POLICY_SPECS:
        if spec.policy_version == policy_version:
            return spec
    return None


def verify_generated_answer(
    *,
    answer: str,
    cited_clauses: tuple[tuple[str, str], ...],
    verified_docs: list[PolicyDocument],
    policy_version: str,
) -> tuple[bool, str]:
    """Post-generation verification of citations, structured policy numbers, and over-promising claims."""
    if not cited_clauses:
        return False, "Missing citations in generated answer"
    spec = _spec_by_version(policy_version)
    if spec is None:
        return False, "Unknown version"
    verified_pairs = {
        (d.clause_id, d.policy_version)
        for d in verified_docs
        if valid_rule(d, spec.clauses.get(d.clause_id))
    }
    if set(cited_clauses) != verified_pairs or len(cited_clauses) != len(verified_pairs):
        return False, "Missing or invalid official citation"
    inline = set(re.findall(r"fresh_v\d+_[a-zA-Z0-9_]+", answer))
    if inline != {cid for cid, _ in cited_clauses} or any(
        v != policy_version for v in re.findall(r"fresh_v\d+", answer)
    ):
        return False, "Inline citation mismatch"
    if any(
        (link, policy_version) not in verified_pairs
        for cid, _ in cited_clauses
        for link in spec.clauses[cid].required_related_clause_ids
    ):
        return False, "Missing linked exception"
    if re.search(r"(?:已到账|已退款|退款成功|免审核到账|无条件退款)", answer):
        return False, "Unsupported refund status"
    if re.search(r"(?:肯定|保证|一定|必定|承诺|百分百|100%).{0,8}(?:退|到账|赔付)", answer):
        return False, "Refund promise"
    if re.search(
        r"(?:小于等于|不超过|低于|≤)\s*\d+\s*元.{0,6}人工审批|\d+\s*元(?:以上|起).{0,6}自动|(?:大于等于|≥|>)\s*\d+\s*元.{0,6}自动",
        answer,
    ):
        return False, "Inverted approval threshold"
    for value in re.findall(r"(\d+(?:\.\d+)?)\s*元", answer):
        if value != str(spec.auto_approval_threshold_cents // 100):
            return False, "Invalid refund threshold"
    if re.search(
        r"(?:[零一二三四五六七八九十百两]+|\d+\.\d+)\s*(?:小时|元)|\d+\s*(?:分钟|天|分(?:钱)?|块|h\b)",
        answer,
    ):
        return False, "Unsupported time or money units"
    if any(version != policy_version for _, version in cited_clauses):
        return False, "Wrong citation version"

    for phrase in _OVERPROMISE_PHRASES:
        if phrase in answer:
            return False, f"Blocked over-promising claim: {phrase}"

    day_match = _DAY_WINDOW_CLAIM_RE.search(answer)
    if day_match is not None:
        return (
            False,
            f"Blocked non-hour day window claim '{day_match.group(0)}' under {policy_version}",
        )

    inv_match = _INVERTED_AUTO_THRESHOLD_RE.search(answer)
    if inv_match is not None:
        return (
            False,
            f"Blocked inverted threshold direction '{inv_match.group(0)}' under {policy_version}",
        )

    for match in _HOUR_CLAIM_RE.finditer(answer):
        claimed_hours = int(match.group(1))
        if claimed_hours != spec.window_hours:
            return (
                False,
                f"Blocked mismatched hour claim '{claimed_hours}小时' under {policy_version} (expected {spec.window_hours}小时)",
            )
    for fragment in re.split("[，。；,;]", answer):
        if "元" not in fragment:
            continue
        if "自动" in fragment and not re.search(
            r"(?:小于等于|不超过|≤|<=)\s*\d+\s*元|\d+\s*元(?:及以下|以内)", fragment
        ):
            return False, "Invalid automatic threshold direction"
        if (
            ("审批" in fragment or "人工" in fragment)
            and "自动" not in fragment
            and not re.search(r"(?<!不)(?:超过|高于|大于|>)\s*\d+\s*元", fragment)
        ):
            return False, "Invalid manual threshold direction"
    return True, "ok"


def _check_integrity_and_expand(
    query: str,
    hits: list[PolicyDocument],
    all_docs_by_id: dict[str, PolicyDocument],
    spec: PolicyVersionSpec,
    *,
    required_suffixes: tuple[str, ...] | None = None,
) -> tuple[str, list[PolicyDocument], str]:
    """Return (gate_status, verified_docs, detail). gate_status in {'ok','stale','insufficient'}."""
    official_hits = [
        d
        for d in hits
        if d.source_type == "policy_rule"
        and d.category == spec.category
        and d.policy_version == spec.policy_version
    ]
    if any(d.source_type == "policy_rule" and d not in official_hits for d in hits):
        return "stale", [], "Unexpected rule version or category"
    if not official_hits:
        return "insufficient", [], "No official policy_rule retrieved for resolved version"

    # Pre-generation canonical revision & SHA-256 verification (before any rewrite/generation)
    for doc in official_hits:
        canon = spec.clauses.get(doc.clause_id)
        if canon is None:
            return "stale", [], f"Unregistered clause_id: {doc.clause_id}"
        if not valid_rule(doc, canon):
            return (
                "stale",
                [],
                f"Content integrity mismatch on {doc.clause_id} ({doc.rule_revision})",
            )

    expanded, missing_reasons, integrity_errors = expand_related_clauses(
        official_hits,
        all_docs_by_id,
        expected_category=spec.category,
        expected_version=spec.policy_version,
        canonical_clauses=spec.clauses,
    )
    if integrity_errors:
        return "stale", [], "; ".join(integrity_errors)

    suffixes = required_suffixes if required_suffixes is not None else infer_required_clause_suffixes(query)
    if not suffixes:
        return "insufficient", expanded, "No resolved business topic for query"

    expanded_ids = {d.clause_id for d in expanded}
    for suffix in suffixes:
        req_clause = f"{spec.policy_version}_{suffix}"
        if req_clause in spec.clauses and req_clause not in expanded_ids:
            missing_reasons.append(f"Missing required topic clause '{req_clause}' for query")

    if missing_reasons:
        return "insufficient", expanded, "; ".join(missing_reasons)
    return "ok", expanded, "ok"


def run_policy_rag(
    request: RagQueryRequest,
    *,
    all_docs: list[PolicyDocument],
    retriever: RetrieverFn,
    context_budget: int = 2400,
    rewriter: Callable[[str], str] | None = None,
    generator: Callable[[str, list[PolicyDocument], str], tuple[str, tuple[tuple[str, str], ...]]]
    | None = None,
) -> RagResponse:
    """Execute Version-Aware Policy RAG end-to-end with strict gates.

    P0 production generation is restricted to the deterministic template builder
    (`_build_template_answer`); custom `generator` injection is intended for unit-test spying only.
    """

    if request.intent == "order_inquiry":
        if (
            not request.order_id
            or not request.order_line_id
            or not request.category
            or request.ordered_at is None
        ):
            return RagResponse(
                status="clarification_required",
                policy_version=None,
                as_of_dt=None,
                answer="请补充完整的订单号与订单行编号，以便核实下单时间及适用售后规则。",
                detail="Missing order_id, order_line_id, or server-verified ordered_at",
            )
        as_of_dt = request.ordered_at

    elif request.intent == "policy_inquiry":
        if request.query_date is None:
            return RagResponse(
                status="clarification_required",
                policy_version=None,
                as_of_dt=None,
                answer="请提供查询日期以确定当前适用的规则版本。",
                detail="Missing query_date for policy_inquiry",
            )
        as_of_dt = request.query_date

    else:
        raise ValueError(f"Unsupported intent: {request.intent}")

    spec = resolve_policy_version(as_of_dt, category=request.category)
    as_of_dt = as_of_dt.astimezone(SHANGHAI_TZ)
    by_id = {d.clause_id: d for d in all_docs}
    history = []
    gates = []
    query = request.query

    def respond(status, answer, detail, **kwargs):
        return RagResponse(
            status,
            spec.policy_version,
            as_of_dt,
            answer,
            rewrite_count=max(0, len(history) - 1),
            rewritten_query=query if len(history) > 1 else None,
            detail=detail,
            filter_history=tuple(history),
            gates=tuple(gates),
            **kwargs,
        )

    stale = "检测到规则与权威版本不一致，已暂停自动解释，请联系人工复核。"
    insufficient = "未找到足够的可核验正式规则或必需例外依据，暂不给出确定售后结论。"
    # Check the active registry before sending anything to external models.
    for cid, canon in spec.clauses.items():
        if cid not in by_id or not valid_rule(by_id[cid], canon):
            return respond("stale_rule_content", stale, f"Invalid authority: {cid}")
    if any(
        d.source_type == "policy_rule"
        and d.category == spec.category
        and d.policy_version == spec.policy_version
        and d.clause_id not in spec.clauses
        for d in all_docs
    ):
        return respond("stale_rule_content", stale, "Unregistered official rule")
    if not query.strip():
        empty_res = TopicResolution(
            model_topics=tuple(request.model_topics) if request.model_topics is not None else None,
            rule_topics=(),
            resolved_topics=(),
            source="unknown_topic",
            is_unknown=True,
        )
        return respond("insufficient_evidence", insufficient, "No supported policy topic", topic_resolution=empty_res)

    topic_res = resolve_query_topics(request.query, model_topics=request.model_topics)
    if topic_res.is_unknown:
        clarify_msg = (
            "暂未识别到明确的生鲜售后规则主题（如收货解冻、签收后保存不当、售后时限与自动审批门槛，"
            "或运费/优惠券复合诉求），请补充具体问题以便核对正式条款。"
        )
        return respond(
            "clarification_required",
            clarify_msg,
            topic_res.conflict_detail or "Unknown policy topic; refusing default timelimit fallback",
            topic_resolution=topic_res,
        )
    frozen_topics = topic_res.resolved_topics

    for attempt in range(2):
        history.append((spec.category, spec.policy_version))
        hits = retriever(query, spec.category, spec.policy_version)
        status, verified, detail = _check_integrity_and_expand(
            request.query, hits, by_id, spec, required_suffixes=frozen_topics
        )
        verified_ids = {d.clause_id for d in verified}
        missing_topics = tuple(
            s
            for s in frozen_topics
            if f"{spec.policy_version}_{s}" in spec.clauses
            and f"{spec.policy_version}_{s}" not in verified_ids
        )
        gates.append(
            {
                "status": status,
                "detail": detail,
                "expanded": [d.clause_id for d in verified],
                "resolved_topics": list(frozen_topics),
                "topic_source": topic_res.source,
                "missing_topics": list(missing_topics),
                "has_conflict": topic_res.has_conflict,
            }
        )
        if status == "stale":
            return respond("stale_rule_content", stale, detail, topic_resolution=topic_res)
        if status == "ok":
            break
        if attempt:
            return respond("insufficient_evidence", insufficient, detail, topic_resolution=topic_res)
        if rewriter is not None:
            candidate = rewriter(request.query)
        else:
            target_topics = missing_topics if missing_topics else frozen_topics
            candidate = rewrite_query_for_topics(request.query, target_topics)
            if not candidate or candidate == request.query:
                candidate = rewrite_colloquial_query(request.query)
        if not candidate or candidate == request.query:
            return respond("insufficient_evidence", insufficient, detail, topic_resolution=topic_res)
        query = candidate

    context = build_context(
        request.query, spec, verified, hits, context_budget, required_suffixes=frozen_topics
    )
    if context is None:
        return respond(
            "insufficient_evidence",
            insufficient,
            "Required group exceeds context budget",
            topic_resolution=topic_res,
        )
    rules, support, size = context
    if generator is None:
        answer, cited = _build_template_answer(request.query, rules, spec)
        if any(d.clause_id.endswith("_chapter_4") for d in support) and any(
            term in request.query for term in ("照片", "拍摄", "凭证", "取证")
        ):
            answer += "取证建议（辅助说明）请保留开箱时的包装、冰袋状态和受损商品照片。"
    else:
        answer, cited = generator(request.query, rules, spec.policy_version)
    ok, reason = verify_generated_answer(
        answer=answer, cited_clauses=cited, verified_docs=rules, policy_version=spec.policy_version
    )
    if not ok:
        return respond(
            "claim_blocked",
            "生成的回答未通过引用与口径一致性校验，已拦截输出。",
            reason,
            topic_resolution=topic_res,
        )
    return respond(
        "ok",
        answer,
        "ok",
        cited_clauses=cited,
        retrieved_clause_ids=tuple(d.clause_id for d in rules),
        context_chars=size,
        support_ids=tuple(d.clause_id for d in support),
        topic_resolution=topic_res,
    )


def build_context(query, spec, verified, hits, budget, *, required_suffixes: tuple[str, ...] | None = None):
    """Keep each required rule with its entire exception group, then consider support."""
    suffixes = required_suffixes if required_suffixes is not None else infer_required_clause_suffixes(query)
    required = {spec.policy_version + "_" + s for s in suffixes}
    required.update(
        link for cid in list(required) for link in spec.clauses[cid].required_related_clause_ids
    )
    rules = [d for d in verified if d.clause_id in required]

    def cost(d):
        return len(f"[{d.source_type} {d.clause_id} {d.policy_version}] {d.title}\n{d.body}\n")

    used = sum(map(cost, rules))
    if used > budget or {d.clause_id for d in rules} != required:
        return None
    for d in hits:
        if (
            valid_support(d)
            and d.category == spec.category
            and d.policy_version == spec.policy_version
            and used + cost(d) <= budget
        ):
            return rules, [d], used + cost(d)
    return rules, [], used

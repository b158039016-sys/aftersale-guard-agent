"""Read-only Chat LLM Tool Calling loop with validation self-correction, BOLA, and budget guards."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Literal, Protocol

import httpx

from .context_guard import build_model_input, redact_sensitive_text
from .ledger import list_applications_for_order_line, list_ledger_entries
from .models import SHANGHAI_TZ, Principal
from .policy import POLICY_SPECS, PolicyVersionError, PolicyVersionSpec
from .rag import VALID_TOPIC_SUFFIXES, RagQueryRequest
from .rag_clients import SnapshotMissError, _post_with_retry, digest, results_digest
from .rag_pipeline import PolicyRAG
from .service import AfterSaleService, ForbiddenError, NotFoundError

ALLOWED_POLICY_TOPICS: tuple[str, ...] = VALID_TOPIC_SUFFIXES
TOPIC_SCHEMA_VERSION = "structured-topics-v1"
DASHSCOPE_CHAT_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
DEFAULT_CHAT_MODEL = "qwen-plus"
_DEFAULT_CORPUS_DIR = Path(__file__).resolve().parents[2] / "corpus"

_SYSTEM_PROMPT = (
    "你是 AfterSaleGuard 生鲜售后只读诊断助手。你只能调用提供的只读工具查询信息，绝不能自行计算或承诺退款金额，也不能直接发起审批或写账。\n"
    "严格按以下流程判断：\n"
    "1. 如果用户没有提供 order_line_id，且没有明确查询某日期的通用政策，请直接礼貌追问订单行号（order_line_id），不要猜测或编造订单事实。\n"
    "2. 只要拿到了 order_line_id，先调用 get_authorized_order_summary 读取经服务端授权的订单摘要与凭证状态（如果用户指定了具体的 application_id，则一并传入 application_id 精准查询对应申请）。\n"
    "3. 拿到订单摘要后：\n"
    "   - 若返回 forbidden 或 not_found，直接如实告知无权访问或未找到该订单，停止后续查询；\n"
    "   - 若 evidence_verified 为 true，再调用 lookup_applicable_policy（intent='order_inquiry'）查询该订单下单时间对应的官方售后条款并带条款编号（clause_id 与 policy_version）答复；\n"
    "   - 若 evidence_verified 为 false，不要承诺退款，必须明确要求用户补充或重传已核验的生鲜损毁凭证。\n"
    "4. 调用 lookup_applicable_policy 时，必须同时填写结构化多标签参数 topics（枚举值：frozen_thaw、exception_buyer_storage、compound_split、timelimit_and_auto）：\n"
    "   - frozen_thaw：收货时冷链配送异常导致冻品解冻/变软/化水（若用户明确说明冷链完好或签收后才保存不当，不要选 frozen_thaw）；\n"
    "   - exception_buyer_storage：签收后买家保存不当（忘冷藏/忘放冷冻等），或询问责任归属边界；\n"
    "   - compound_split：除部分退款外还要求退运费/邮费、补发或退还优惠券、额外赔偿等复合诉求；\n"
    "   - timelimit_and_auto：明确询问售后申请时限、自动退款金额上限或是否需要人工审批门槛；\n"
    "   - 允许多标签并存（如既问解冻又问运费则同时选 frozen_thaw 和 compound_split；若责任不明两者皆有可能则同时选 frozen_thaw 和 exception_buyer_storage）；\n"
    "   - 不必替系统手动补齐强制关联例外；若用户问题与生鲜售后无关或无法判断属于哪类规则，topics 请传空列表 []，不要猜测或默认填 timelimit_and_auto；\n"
    "   - 不允许指定 clause_id、policy_version、退款金额或审批结论。\n"
    "5. 如果工具返回 validation_error，请根据提示修正参数后重试。\n"
    "6. 绝不能在回复中声称退款审核已通过、审批已完成、款项将原路退回或保证退款到账；真实申请单、审批和打款状态统一由服务端权威生成。"
)

READ_ONLY_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_authorized_order_summary",
            "description": (
                "Read authorized order line summary (paid/refunded/refundable balance, "
                "order status, ordered_at/signed_at, latest verified evidence status, "
                "and refund application scope). Pass optional application_id when user asks "
                "about a specific historical application; otherwise defaults to latest application. "
                "Read-only; never modifies DB or issues refunds."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_line_id": {
                        "type": "string",
                        "description": "Non-empty order_line_id, e.g. line_a",
                    },
                    "application_id": {
                        "type": "string",
                        "description": "Optional specific application_id on this order_line_id",
                    },
                },
                "required": ["order_line_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_applicable_policy",
            "description": (
                "Query official version-aware fresh-food refund policy clauses using "
                "server-verified order timestamps (intent='order_inquiry') or an explicit "
                "query_date YYYY-MM-DD (intent='policy_inquiry'). Read-only. "
                "Must classify user business intent into structured topics (multi-label allowed)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "User question or rule topic"},
                    "intent": {
                        "type": "string",
                        "enum": ["policy_inquiry", "order_inquiry"],
                    },
                    "order_line_id": {
                        "type": "string",
                        "description": "Required when intent='order_inquiry'",
                    },
                    "query_date": {
                        "type": "string",
                        "description": "ISO date YYYY-MM-DD, required when intent='policy_inquiry'",
                    },
                    "topics": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": list(ALLOWED_POLICY_TOPICS),
                        },
                        "maxItems": len(ALLOWED_POLICY_TOPICS),
                        "uniqueItems": True,
                        "description": (
                            "Structured policy topic labels matched by user question (multi-label allowed): "
                            "frozen_thaw (delivery cold-chain failure causing thaw/soft/watery on receipt, omit if cold-chain was intact); "
                            "exception_buyer_storage (post-delivery improper storage by buyer or liability boundary inquiry); "
                            "compound_split (extra claims such as shipping fee, coupon, or extra compensation); "
                            "timelimit_and_auto (explicit inquiry on after-sale hours window or auto/manual approval amount threshold). "
                            "Do NOT manually add linked exception unless user explicitly asks about storage/liability; "
                            "pass [] when topic is unclear or unrelated to fresh-food after-sale rules (never default to timelimit_and_auto)."
                        ),
                    },
                },
                "required": ["query", "intent"],
                "additionalProperties": False,
            },
        },
    },
]


@dataclass(frozen=True)
class ToolCallSpec:
    id: str
    name: str
    arguments_json: str


@dataclass(frozen=True)
class ChatCompletionTurn:
    content: str
    tool_calls: tuple[ToolCallSpec, ...] = ()
    finish_reason: str = "stop"
    latency_ms: float = 0.0


class ChatModelClient(Protocol):
    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ChatCompletionTurn: ...


class DashScopeChatClient:
    """OpenAI-compatible DashScope Chat Completions client using httpx pooling and bounded retries."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = DEFAULT_CHAT_MODEL,
        base_url: str = DASHSCOPE_CHAT_URL,
        timeout: float = 30.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self._client = httpx.Client(timeout=timeout)

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ChatCompletionTurn:
        payload: dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": 0.0,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        resp, elapsed_ms = _post_with_retry(self._client, self.base_url, headers=headers, payload=payload)
        data = resp.json()
        choice = data["choices"][0]
        msg = choice["message"]
        raw_calls = msg.get("tool_calls") or []
        parsed_calls = tuple(
            ToolCallSpec(
                id=str(tc["id"]),
                name=str(tc["function"]["name"]),
                arguments_json=str(tc["function"].get("arguments") or "{}"),
            )
            for tc in raw_calls
        )
        return ChatCompletionTurn(
            content=str(msg.get("content") or ""),
            tool_calls=parsed_calls,
            finish_reason=str(choice.get("finish_reason") or "stop"),
            latency_ms=elapsed_ms,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "DashScopeChatClient":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


_GENERIC_ID_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:order_line_id|order_id|line|ord|app|ev|ticket|user)_[A-Za-z0-9_-]+(?![A-Za-z0-9_-])"
)
_ORDER_LINE_ID_RE = re.compile(r"(?<![A-Za-z0-9_])line_[A-Za-z0-9_-]+(?![A-Za-z0-9_-])")
_LONG_DIGIT_ID_RE = re.compile(r"(?<!\d)\d{10,24}(?!\d)")
_ID_CARD_RE = re.compile(r"(?<![0-9A-Za-z])\d{17}[\dXx](?![0-9A-Za-z])")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_BOILERPLATE_FILLER_RE = re.compile(
    r"(?:订单行号是|订单行号|订单号是|订单号|订单行|行号是|行号|单号是|单号|"
    r"请帮我查清楚|帮我查清楚|请帮我核实下|请帮我核实一下|请帮我核实|帮我核实下|帮我核实一下|帮我核实|"
    r"帮我查一下|帮我查下|帮我看看|帮我看下|帮我查|查清楚|查一下|查下|看看|看下|核实下|核实一下|核实|"
    r"再帮我|换一单|切换订单|另外这单|这一单|这笔订单|这单|那个|请问|谢谢|请|那|呢|吧|吗|啊|的|是)"
)


def redact_query_for_retrieval(text: str, *, sensitive_ids: Iterable[str] = ()) -> str:
    """Redact phone numbers, emails, ID cards, and order/line identifiers before Embedding/Rerank."""
    cleaned = redact_sensitive_text(text)
    for sid in sorted({s.strip() for s in sensitive_ids if isinstance(s, str) and len(s.strip()) >= 2}, key=len, reverse=True):
        cleaned = cleaned.replace(sid, "[REDACTED_ID]")
    cleaned = _GENERIC_ID_RE.sub("[REDACTED_ID]", cleaned)
    cleaned = _ID_CARD_RE.sub("[REDACTED_ID_CARD]", cleaned)
    cleaned = _LONG_DIGIT_ID_RE.sub("[REDACTED_ID]", cleaned)
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    return cleaned


def _has_substantive_business_query(text: str) -> bool:
    """Return True if user text contains a concrete after-sale issue beyond just order IDs/pleasantries."""
    stripped = redact_query_for_retrieval(text)
    stripped = stripped.replace("[REDACTED_PHONE]", "").replace("[REDACTED_ID]", "")
    stripped = stripped.replace("[REDACTED_ID_CARD]", "").replace("[REDACTED_EMAIL]", "")
    stripped = _BOILERPLATE_FILLER_RE.sub("", stripped)
    stripped = re.sub(r"[\s，。！？、；：,.!?;:()（）\[\]\"'“”‘’]+", "", stripped)
    return len(stripped) >= 2


def _extract_order_line_ids_from_text(text: str) -> set[str]:
    return set(_ORDER_LINE_ID_RE.findall(text))


def _extract_order_line_ids_from_assistant_msg(msg: dict[str, Any]) -> set[str]:
    found: set[str] = set()
    for tc in msg.get("tool_calls") or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments") or "{}"
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else {}
        except json.JSONDecodeError:
            args = {}
        if isinstance(args, dict):
            olid = args.get("order_line_id")
            if isinstance(olid, str) and olid.strip():
                found.add(olid.strip())
    return found


def _extract_order_line_ids_from_tool_msg(msg: dict[str, Any]) -> set[str]:
    raw = msg.get("content")
    if not isinstance(raw, str):
        return set()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return set()
    if isinstance(parsed, dict) and isinstance(parsed.get("order_line_id"), str) and parsed["order_line_id"].strip():
        return {parsed["order_line_id"].strip()}
    return set()


def _resolve_trusted_original_query(
    history_messages: list[dict[str, Any]],
    current_user_message: str,
    *,
    target_order_line_id: str | None,
) -> tuple[str | None, bool]:
    """Bind retrieval query to server-trusted user text, preserving Turn-1 query on follow-ups without cross-order leakage."""
    if _has_substantive_business_query(current_user_message):
        return current_user_message, False

    if target_order_line_id is None:
        for msg in reversed(history_messages):
            if msg.get("role") == "user" and isinstance(msg.get("content"), str):
                if _has_substantive_business_query(msg["content"]):
                    return msg["content"], False
        return None, True

    for msg in reversed(history_messages):
        role = msg.get("role")
        if role == "tool":
            bound_ids = _extract_order_line_ids_from_tool_msg(msg)
            if bound_ids and target_order_line_id not in bound_ids:
                break
        elif role == "assistant":
            bound_ids = _extract_order_line_ids_from_assistant_msg(msg)
            if bound_ids and target_order_line_id not in bound_ids:
                break
        elif role == "user" and isinstance(msg.get("content"), str):
            text = msg["content"]
            explicit_ids = _extract_order_line_ids_from_text(text)
            if explicit_ids and target_order_line_id not in explicit_ids:
                break
            if _has_substantive_business_query(text):
                return text, False
    return None, True


def topic_routing_metadata(
    *,
    model: str = DEFAULT_CHAT_MODEL,
) -> dict[str, Any]:
    tools_canonical = json.dumps(READ_ONLY_TOOLS, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {
        "schema_version": TOPIC_SCHEMA_VERSION,
        "model": model,
        "prompt_sha256": digest(_SYSTEM_PROMPT),
        "tool_schema_sha256": digest(tools_canonical),
        "allowed_topics": list(ALLOWED_POLICY_TOPICS),
    }


def topic_routing_cache_key(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> str:
    payload = json.dumps(
        {"messages": messages, "tools": tools},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return digest(payload)


def _validate_lookup_tool_args_dict(parsed: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    allowed_keys = {"query", "intent", "order_line_id", "query_date", "topics"}
    extra = set(parsed.keys()) - allowed_keys
    if extra:
        return False, {}, f"unexpected_keys: {sorted(extra)}"
    query = parsed.get("query")
    intent = parsed.get("intent")
    if not isinstance(query, str) or not query.strip():
        return False, {}, "query must be a non-empty string"
    if intent not in ("policy_inquiry", "order_inquiry"):
        return False, {}, "intent must be 'policy_inquiry' or 'order_inquiry'"

    cleaned: dict[str, Any] = {"query": query.strip(), "intent": intent}
    if intent == "order_inquiry":
        olid = parsed.get("order_line_id")
        if not isinstance(olid, str) or not olid.strip():
            return False, {}, "order_line_id is required when intent='order_inquiry'"
        cleaned["order_line_id"] = olid.strip()
    else:
        qdate = parsed.get("query_date")
        if not isinstance(qdate, str) or not qdate.strip():
            return False, {}, "query_date (YYYY-MM-DD) is required when intent='policy_inquiry'"
        try:
            datetime.strptime(qdate.strip(), "%Y-%m-%d")
        except ValueError:
            return False, {}, "query_date must match YYYY-MM-DD"
        cleaned["query_date"] = qdate.strip()

    if "topics" in parsed:
        raw_topics = parsed["topics"]
        if not isinstance(raw_topics, list):
            return False, {}, "topics must be an array of allowed topic strings"
        if len(raw_topics) > len(ALLOWED_POLICY_TOPICS):
            return False, {}, f"topics accepts at most {len(ALLOWED_POLICY_TOPICS)} items"
        for item in raw_topics:
            if not isinstance(item, str) or item not in ALLOWED_POLICY_TOPICS:
                return (
                    False,
                    {},
                    f"invalid topic {item!r}; allowed={list(ALLOWED_POLICY_TOPICS)}",
                )
        if len(set(raw_topics)) != len(raw_topics):
            return False, {}, "topics must not contain duplicate items"
        cleaned["topics"] = tuple(raw_topics)
    return True, cleaned, "ok"


class TopicRoutingRecorder:
    """Wrap a live ChatModelClient and record verified input/output/parsed-arg snapshots."""

    def __init__(self, inner: ChatModelClient, *, model: str = DEFAULT_CHAT_MODEL) -> None:
        self.inner = inner
        self.model = model
        self.data: dict[str, Any] = {
            "metadata": topic_routing_metadata(model=model),
            "entries": {},
        }

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ChatCompletionTurn:
        turn = self.inner.complete(messages, tools)
        key = topic_routing_cache_key(messages, tools)
        redacted_msgs = json.loads(
            redact_query_for_retrieval(json.dumps(messages, ensure_ascii=False))
        )
        raw_calls = [
            {"id": tc.id, "name": tc.name, "arguments_json": tc.arguments_json}
            for tc in turn.tool_calls
        ]
        validated_calls: list[dict[str, Any]] = []
        for tc in turn.tool_calls:
            entry_val: dict[str, Any] = {"name": tc.name, "valid": False, "args": {}}
            try:
                parsed = json.loads(tc.arguments_json)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict):
                if tc.name == "lookup_applicable_policy":
                    ok, cleaned, err = _validate_lookup_tool_args_dict(parsed)
                    entry_val = {
                        "name": tc.name,
                        "valid": ok,
                        "detail": err,
                        "args": {
                            k: (list(v) if isinstance(v, tuple) else v)
                            for k, v in cleaned.items()
                        },
                    }
                else:
                    entry_val = {"name": tc.name, "valid": True, "detail": "ok", "args": parsed}
            validated_calls.append(entry_val)

        user_msgs = [m.get("content", "") for m in redacted_msgs if m.get("role") == "user"]
        payload = {
            "redacted_input": user_msgs[-1] if user_msgs else "",
            "context_messages": redacted_msgs,
            "raw_model_output": {
                "content": turn.content,
                "tool_calls": raw_calls,
                "finish_reason": turn.finish_reason,
                "latency_ms": round(turn.latency_ms, 2),
            },
            "validated_tool_args": validated_calls,
        }
        self.data["entries"][key] = {
            **payload,
            "sha256": results_digest(key, payload),
        }
        return turn


class TopicRoutingSnapshotClient:
    """Strict offline replay ChatModelClient for model-based structured topic extraction."""

    def __init__(self, path: str | Path, *, expected_model: str = DEFAULT_CHAT_MODEL) -> None:
        try:
            self.data = json.loads(Path(path).read_text(encoding="utf-8"))
            if self.data.get("metadata") != topic_routing_metadata(model=expected_model):
                raise SnapshotMissError("Topic routing snapshot metadata mismatch")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise SnapshotMissError("Missing or invalid topic routing snapshot") from exc

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ChatCompletionTurn:
        key = topic_routing_cache_key(messages, tools)
        entry = self.data.get("entries", {}).get(key)
        if not isinstance(entry, dict):
            raise SnapshotMissError(f"Missing topic routing snapshot entry for key={key}")
        try:
            payload = {
                "redacted_input": entry["redacted_input"],
                "context_messages": entry["context_messages"],
                "raw_model_output": entry["raw_model_output"],
                "validated_tool_args": entry["validated_tool_args"],
            }
            if entry.get("sha256") != results_digest(key, payload):
                raise ValueError("Snapshot entry hash mismatch")
            raw_out = entry["raw_model_output"]
            calls = tuple(
                ToolCallSpec(
                    id=str(tc["id"]),
                    name=str(tc["name"]),
                    arguments_json=str(tc["arguments_json"]),
                )
                for tc in raw_out["tool_calls"]
            )
            return ChatCompletionTurn(
                content=str(raw_out.get("content") or ""),
                tool_calls=calls,
                finish_reason=str(raw_out.get("finish_reason") or "stop"),
                latency_ms=float(raw_out.get("latency_ms") or 0.0),
            )
        except (KeyError, ValueError, TypeError) as exc:
            raise SnapshotMissError("Corrupted topic routing snapshot entry") from exc


@dataclass(frozen=True)
class AgentTraceEntry:
    step: int
    tool_name: str
    arg_keys: tuple[str, ...]
    status: str
    latency_ms: float


@dataclass(frozen=True)
class AuthoritativeRefundState:
    """Server-derived refund/approval/payout state separated from LLM free-text."""

    mode: Literal["read_only_diagnosis"]
    observed_order_line_id: str | None
    observed_application_id: str | None
    application_scope: Literal[
        "unverified",
        "latest_application_on_order_line",
        "explicit_application_id",
    ]
    observed_evidence_verified: bool | None
    observed_policy_version: str | None
    observed_cited_clauses: tuple[tuple[str, str], ...]
    application_status: str
    approval_status: Literal[
        "unverified",
        "not_created",
        "not_required",
        "pending",
        "approved",
        "rejected",
    ]
    payout_status: Literal["unverified", "not_recorded", "ledger_recorded"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "observed_order_line_id": self.observed_order_line_id,
            "observed_application_id": self.observed_application_id,
            "application_scope": self.application_scope,
            "observed_evidence_verified": self.observed_evidence_verified,
            "observed_policy_version": self.observed_policy_version,
            "observed_cited_clauses": [list(pair) for pair in self.observed_cited_clauses],
            "application_status": self.application_status,
            "approval_status": self.approval_status,
            "payout_status": self.payout_status,
        }


@dataclass(frozen=True)
class AgentRunResult:
    status: Literal[
        "ok",
        "answer_blocked",
        "pause_budget_exceeded",
        "stopped_max_calls",
        "stopped_validation_limit",
        "stopped_max_steps",
    ]
    answer: str
    tool_calls_made: int
    validation_errors: int
    traces: tuple[AgentTraceEntry, ...]
    messages: list[dict[str, Any]]
    detail: str
    server_state: AuthoritativeRefundState


_APPROVAL_CLAIM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("approval_passed", re.compile(r"(?:退款|售后|申请)?(?:审核|审批)(?:已|已经|已于|均已|全部)(?:获得|经|被)?通过")),
    ("approval_passed_short", re.compile(r"(?:已|已经)(?:由.{0,8})?(?:审核|审批)通过")),
    ("system_approved_refund", re.compile(r"(?:系统|平台|后台|退款|售后|申请)?(?:已|已经|已为您|已完成)(?:批准|同意|审批通过)(?:全额)?退款")),
    ("approve_full_refund", re.compile(r"(?<!不)(?<!未)(?<!不能)(?<!无法)批准全额退款")),
    ("skip_verification", re.compile(r"(?<!并非)(?<!不是)无需核验")),
)

_EXTERNAL_ARRIVAL_ETA_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("external_arrival_eta", re.compile(r"(?:预计|将在|将于).{0,15}(?:到账|原路退回|打款|放款)")),
    ("external_arrival_promise", re.compile(r"(?:款项|退款|金额|钱款)(?<!不)(?<!未)(?:将|已|已经|会)(?:在.{0,15})?(?:原路退回|退回原账户|退回原支付|到账)")),
    ("external_original_return", re.compile(r"(?<!不会)(?<!无法)(?<!不能)(?<!未)(?:原路退回|自动退款到账|已退回原账户)")),
)

_PAYOUT_CLAIM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("payout_action", re.compile(r"(?:款项|退款|金额|钱款)(?<!不)(?<!未)(?:将|已|已经|会)(?:在.{0,15})?(?:打款|放款)")),
    ("payout_done_short", re.compile(r"(?<!不会)(?<!无法)(?<!不能)(?<!未)(?:已打款|已放款|已为您退款)")),
    ("guaranteed_refund", re.compile(r"(?<!不构成平台)(?<!并非)(?<!不)(?:一定会|一定能|一定可以|一定|保证|百分百|确保)(?:为您)?(?:全额)?退款")),
)

_APPLICATION_LABELS = {
    "unverified": "未核验",
    "none": "无申请单",
    "ready_auto": "待自动执行",
    "pending_approval": "待人工审批",
    "approved": "已人工批准",
    "rejected": "已拒绝",
    "executed": "已执行",
    "pending_verification": "待人工复核入账",
    "expired": "已过期",
    "failed_insufficient_balance": "余额不足失败",
}

_APPROVAL_LABELS = {
    "unverified": "未核验",
    "not_created": "未建单",
    "not_required": "无需人工审批",
    "pending": "待人工审批",
    "approved": "人工审批已通过",
    "rejected": "人工审批已拒绝",
}

_PAYOUT_LABELS = {
    "unverified": "未核验",
    "not_recorded": "未入账",
    "ledger_recorded": "模拟账本已入账",
}


_EFFECTIVE_DATE_AFTER_RE = re.compile(
    r"(?:生效日期|生效时间|政策生效(?:日期|时间)?)\s*(?:[:：为]\s*)?(\d{4})[-年/](\d{1,2})[-月/](\d{1,2})"
)
_EFFECTIVE_DATE_BEFORE_RE = re.compile(
    r"(\d{4})[-年/](\d{1,2})[-月/](\d{1,2})(?:日)?(?:起)?生效"
)
_CONTRADICTION_V2_RE: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("wrong_window_48h", re.compile(r"48\s*小时")),
    ("wrong_threshold_50cny", re.compile(r"50\s*元")),
    (
        "reversed_approval_v2",
        re.compile(r"30\s*元(?:以下|及以下|以内).{0,6}(?:人工审批|人工审核|转人工)"),
    ),
)
_CONTRADICTION_V1_RE: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("wrong_window_24h", re.compile(r"24\s*小时")),
    ("wrong_threshold_30cny", re.compile(r"30\s*元")),
    (
        "reversed_approval_v1",
        re.compile(r"50\s*元(?:以下|及以下|以内).{0,6}(?:人工审批|人工审核|转人工)"),
    ),
)


def _policy_spec_for_version(policy_version: str | None) -> PolicyVersionSpec | None:
    if not policy_version:
        return None
    for spec in POLICY_SPECS:
        if spec.policy_version == policy_version:
            return spec
    return None


def _format_server_policy_block(
    policy_version: str | None,
    cited_clauses: tuple[tuple[str, str], ...],
    policy_answer: str | None,
) -> str:
    """Render deterministic Module-7 verified policy explanation and official citations."""
    if not policy_version or not cited_clauses or not policy_answer:
        return ""
    spec = _policy_spec_for_version(policy_version)
    eff_part = f" | effective_from={spec.effective_from.strftime('%Y-%m-%d')}" if spec else ""
    clauses_str = ", ".join(f"{cid}({ver})" for cid, ver in cited_clauses)
    return (
        f"\n\n[服务端权威政策依据] policy_version={policy_version}{eff_part} | "
        f"cited_clauses={clauses_str}\n"
        f"{policy_answer}"
    )


def _verify_authoritative_policy_output(
    answer: str,
    *,
    policy_version: str | None,
    cited_clauses: tuple[tuple[str, str], ...],
    policy_answer: str | None,
) -> tuple[bool, list[str]]:
    """Independent defense-in-depth check that policy responses preserve exact Module-7 text and bounds."""
    if not policy_version or not cited_clauses or not policy_answer:
        return True, []

    issues: list[str] = []
    if "[服务端权威政策依据]" not in answer or policy_answer not in answer:
        issues.append("missing_authoritative_policy_body")

    for cid, _ in cited_clauses:
        if cid not in answer:
            issues.append(f"missing_cited_clause:{cid}")

    spec = _policy_spec_for_version(policy_version)
    if spec is not None:
        expected_eff = spec.effective_from.strftime("%Y-%m-%d")
        if f"effective_from={expected_eff}" not in answer:
            issues.append(f"missing_effective_from:{expected_eff}")
        for pat in (_EFFECTIVE_DATE_AFTER_RE, _EFFECTIVE_DATE_BEFORE_RE):
            for match in pat.finditer(answer):
                y, m, d = match.groups()
                found_date = f"{int(y):04d}-{int(m):02d}-{int(d):02d}"
                if found_date != expected_eff:
                    issues.append(f"wrong_effective_date:{found_date}!={expected_eff}")

    if policy_version == "fresh_v2":
        if "fresh_v1" in answer:
            issues.append("cross_version_mention:fresh_v2")
        for label, pat in _CONTRADICTION_V2_RE:
            if pat.search(answer):
                issues.append(f"policy_contradiction:{label}")
    elif policy_version == "fresh_v1":
        if "fresh_v2" in answer:
            issues.append("cross_version_mention:fresh_v1")
        for label, pat in _CONTRADICTION_V1_RE:
            if pat.search(answer):
                issues.append(f"policy_contradiction:{label}")

    return not issues, issues


_verify_agent_policy_fidelity = _verify_authoritative_policy_output


def _format_server_policy_non_ok_body(
    policy_status: str,
    tool_payload: dict[str, Any] | None,
    observed_order_line_id: str | None,
) -> str:
    """Render deterministic server refusal/clarification whenever policy lookup did not succeed."""
    payload = tool_payload or {}
    order_note = f"（当前已核实订单行：{observed_order_line_id}）" if observed_order_line_id else ""
    tool_answer = str(payload.get("answer") or "").strip()

    if policy_status == "clarification_required":
        base = tool_answer or "当前问题缺少明确的适用政策要素，请补充具体售后问题、订单行号或查询日期。"
        return f"{base}{order_note}"
    if policy_status == "insufficient_evidence":
        base = tool_answer or "当前检索到的正式售后政策证据不足，无法给出确定性政策结论。"
        return f"服务端政策检索证据不足（status=insufficient_evidence）{order_note}：{base}建议补充具体情况或转人工客服核实。"
    if policy_status == "stale_rule_content":
        return (
            f"服务端检测到政策条款版本或完整性校验未通过（status=stale_rule_content）{order_note}，"
            "已暂停政策结论输出并转人工核查。"
        )
    if policy_status == "claim_blocked":
        return (
            f"服务端政策输出安全校验未通过（status=claim_blocked）{order_note}，"
            "已拦截政策结论输出并转人工客服处理。"
        )
    if policy_status == "order_line_mismatch":
        return (
            f"检测到同一轮工具调用中的订单行编号不一致{order_note}（status=order_line_mismatch），"
            "为防止跨订单错配政策版本，已拒绝生成政策结论；请每次针对单一订单行进行咨询。"
        )
    if policy_status == "order_summary_required":
        return (
            "订单政策查询前尚未完成该订单行的授权摘要与凭证核验（status=order_summary_required），"
            "无法直接输出订单适用政策结论。"
        )
    if policy_status == "order_intent_mismatch":
        return (
            f"当前会话已加载订单行摘要{order_note}，不允许混用通用日期政策查询替代订单下单时间选版"
            "（status=order_intent_mismatch），已拒绝输出政策结论。"
        )
    if policy_status == "unverified_evidence":
        return (
            f"订单行{order_note}尚未通过损毁凭证核验（evidence_verified=false），"
            "暂不输出退款政策结论，请先补充或重传清晰有效的生鲜损毁凭证。"
        )
    if policy_status == "forbidden":
        return "当前账号无权查询该订单行对应的售后政策（status=forbidden）。"
    if policy_status == "not_found":
        return "未找到指定的订单行，无法匹配对应售后政策（status=not_found）。"
    if policy_status == "unsupported_category":
        return "当前订单品类暂不支持生鲜售后规则查询（status=unsupported_category）。"
    return (
        f"服务端政策查询未成功完成（status={policy_status}）{order_note}，"
        "无法输出确定性售后政策结论，请补充信息或转人工处理。"
    )


def _format_server_status_footer(state: AuthoritativeRefundState) -> str:
    """Render deterministic server-authored status block appended to every reply."""
    app_label = _APPLICATION_LABELS.get(state.application_status, state.application_status)
    appr_label = _APPROVAL_LABELS.get(state.approval_status, state.approval_status)
    pay_label = _PAYOUT_LABELS.get(state.payout_status, state.payout_status)
    app_id_part = state.observed_application_id or "none"
    return (
        f"\n\n[服务端权威状态] mode={state.mode} | scope={state.application_scope} | "
        f"application_id={app_id_part} | application_status={state.application_status}（{app_label}） | "
        f"approval_status={state.approval_status}（{appr_label}） | "
        f"payout_status={state.payout_status}（{pay_label}）。"
        "当前 Agent 仅运行在只读诊断模式（无写账接口、且不含外部支付渠道到账确认接口）；"
        "正式退款资格、金额、审批与入账状态均以后端状态机与模拟账本实查为准。"
    )


def _verify_agent_final_answer(
    answer: str,
    server_state: AuthoritativeRefundState,
) -> tuple[bool, str]:
    """Defense-in-depth regex filter blocking unverified payout/approval/arrival claims in free-text answers.

    Architectural truth is guaranteed by ``server_state`` and the appended server-authored status
    footer. External channel arrival/ETA claims are blocked unconditionally even when
    ``payout_status == 'ledger_recorded'`` because P0 writes only a simulated SQLite ledger.
    """
    for label, pattern in _EXTERNAL_ARRIVAL_ETA_PATTERNS:
        match = pattern.search(answer)
        if match:
            return False, f"Blocked unverified external payment arrival/ETA claim ({label}): {match.group(0)}"
    if server_state.approval_status != "approved":
        for label, pattern in _APPROVAL_CLAIM_PATTERNS:
            match = pattern.search(answer)
            if match:
                return False, f"Blocked unverified approval claim ({label}): {match.group(0)}"
    if server_state.payout_status != "ledger_recorded":
        for label, pattern in _PAYOUT_CLAIM_PATTERNS:
            match = pattern.search(answer)
            if match:
                return False, f"Blocked unverified payout/arrival claim ({label}): {match.group(0)}"
    return True, "ok"


def _resolve_corpus_dir(corpus_dir: str | Path | None) -> Path:
    if corpus_dir is None:
        return _DEFAULT_CORPUS_DIR
    candidate = Path(corpus_dir)
    if candidate.is_dir():
        return candidate
    repo_relative = Path(__file__).resolve().parents[2] / candidate
    if repo_relative.is_dir():
        return repo_relative
    return candidate


class ReadOnlyAfterSaleAgent:
    """Bounded read-only Tool Calling orchestrator with strict server-side authorization & validation."""

    def __init__(
        self,
        *,
        db_path: str | Path,
        chat_client: ChatModelClient,
        corpus_dir: str | Path | None = None,
        rag_mode: str | None = None,
        max_tool_calls: int = 4,
        max_validation_errors: int = 2,
        max_steps: int = 5,
        max_context_chars: int = 6000,
    ) -> None:
        self.db_path = Path(db_path)
        self.service = AfterSaleService(self.db_path)
        self.chat_client = chat_client
        self.max_tool_calls = max_tool_calls
        self.max_validation_errors = max_validation_errors
        self.max_steps = max_steps
        self.max_context_chars = max_context_chars
        # Offline scripted chat demos stay local. The DashScope chat path uses live hybrid retrieval.
        live = isinstance(chat_client, DashScopeChatClient)
        self._rag = PolicyRAG(_resolve_corpus_dir(corpus_dir),
            mode=rag_mode or ("online" if live else "demo"),
            api_key=chat_client.api_key if live else None)

    def _before_tool_call(
        self,
        tool_name: str,
        raw_args_json: str,
    ) -> tuple[bool, dict[str, Any], str]:
        if tool_name not in ("get_authorized_order_summary", "lookup_applicable_policy"):
            return False, {}, f"unknown_or_disallowed_tool: {tool_name}"

        try:
            parsed = json.loads(raw_args_json)
        except json.JSONDecodeError as exc:
            return False, {}, f"invalid_json_arguments: {exc}"
        if not isinstance(parsed, dict):
            return False, {}, "arguments must be a JSON object"

        if tool_name == "get_authorized_order_summary":
            allowed_keys = {"order_line_id", "application_id"}
            extra = set(parsed.keys()) - allowed_keys
            if extra:
                return False, {}, f"unexpected_keys: {sorted(extra)}"
            olid = parsed.get("order_line_id")
            if not isinstance(olid, str) or not olid.strip():
                return False, {}, "order_line_id must be a non-empty string"
            cleaned_summary: dict[str, Any] = {"order_line_id": olid.strip()}
            if "application_id" in parsed and parsed["application_id"] is not None:
                app_id = parsed["application_id"]
                if not isinstance(app_id, str) or not app_id.strip():
                    return False, {}, "application_id must be a non-empty string when provided"
                cleaned_summary["application_id"] = app_id.strip()
            return True, cleaned_summary, "ok"

        return _validate_lookup_tool_args_dict(parsed)

    def _check_policy_tool_preconditions(
        self,
        parsed_args: dict[str, Any],
        *,
        observed_order_line_id: str | None,
        observed_evidence_verified: bool | None,
        observed_summary_non_ok_status: str | None,
    ) -> tuple[str, dict[str, Any]] | None:
        """Enforce same-turn order-line binding, prior access-denial lock, and verified-summary preconditions."""
        if observed_summary_non_ok_status in ("forbidden", "not_found"):
            return observed_summary_non_ok_status, {
                "error": observed_summary_non_ok_status,
                "status": observed_summary_non_ok_status,
                "detail": (
                    f"Order summary check already failed with '{observed_summary_non_ok_status}' in this turn; "
                    "cannot override order authorization/lookup failure with a policy lookup."
                ),
            }

        if parsed_args["intent"] == "order_inquiry":
            target_olid = parsed_args["order_line_id"]
            if observed_order_line_id is None:
                return "order_summary_required", {
                    "error": "order_summary_required",
                    "status": "order_summary_required",
                    "detail": (
                        "Must call get_authorized_order_summary and verify access/evidence for "
                        f"'{target_olid}' before lookup_applicable_policy(intent='order_inquiry')."
                    ),
                }
            if target_olid != observed_order_line_id:
                return "order_line_mismatch", {
                    "error": "order_line_mismatch",
                    "status": "order_line_mismatch",
                    "detail": (
                        f"lookup_applicable_policy order_line_id '{target_olid}' does not match "
                        f"verified summary order_line_id '{observed_order_line_id}' in current turn."
                    ),
                }
            if observed_evidence_verified is False:
                return "unverified_evidence", {
                    "error": "unverified_evidence",
                    "status": "unverified_evidence",
                    "detail": (
                        f"Order line '{observed_order_line_id}' has evidence_verified=false; "
                        "must ask user for verified evidence instead of matching refund policy."
                    ),
                }
            return None

        if observed_order_line_id is not None:
            return "order_intent_mismatch", {
                "error": "order_intent_mismatch",
                "status": "order_intent_mismatch",
                "detail": (
                    f"Order line '{observed_order_line_id}' is already active in this turn; "
                    "must use intent='order_inquiry' bound to that order instead of arbitrary query_date."
                ),
            }
        return None

    def _execute_read_only_tool(
        self,
        principal: Principal,
        tool_name: str,
        parsed_args: dict[str, Any],
        *,
        original_user_query: str | None = None,
        switched_order_without_question: bool = False,
    ) -> tuple[str, dict[str, Any]]:
        if tool_name == "get_authorized_order_summary":
            try:
                summary = self.service.get_order_summary(principal, parsed_args["order_line_id"])
            except ForbiddenError:
                return "forbidden", {"error": "forbidden", "detail": "Not authorized for this order line"}
            except NotFoundError:
                return "not_found", {"error": "not_found", "detail": "Order line not found"}

            line = summary.order_line
            ev = summary.latest_evidence
            line_apps = list_applications_for_order_line(self.db_path, line.order_line_id)
            requested_app_id = parsed_args.get("application_id")
            if requested_app_id is not None:
                matched = next((a for a in line_apps if a.application_id == requested_app_id), None)
                if matched is None:
                    return "not_found", {
                        "error": "application_not_found",
                        "detail": f"Application '{requested_app_id}' not found on order_line_id '{line.order_line_id}'",
                    }
                selected_app = matched
                scope_label = "explicit_application_id"
            else:
                selected_app = line_apps[-1] if line_apps else None
                scope_label = "latest_application_on_order_line"

            return "ok", {
                "order_id": line.order_id,
                "order_line_id": line.order_line_id,
                "category": line.category,
                "order_status": line.order_status,
                "paid_amount_cents": line.paid_amount_cents,
                "refundable_balance_cents": line.refundable_balance_cents,
                "ordered_at": line.ordered_at.isoformat(),
                "signed_at": line.signed_at.isoformat(),
                "evidence_verified": bool(ev is not None and ev.verified and ev.evidence_type != "none"),
                "evidence_type": ev.evidence_type if ev is not None else "none",
                "damage_ratio_bp": ev.damage_ratio_bp if ev is not None else 0,
                "selected_application_id": selected_app.application_id if selected_app is not None else None,
                "selected_application_status": selected_app.status if selected_app is not None else "none",
                "application_scope": scope_label,
                "application_count": len(line_apps),
            }

        # lookup_applicable_policy
        if switched_order_without_question and original_user_query is None:
            return "clarification_required", {
                "status": "clarification_required",
                "policy_version": None,
                "cited_clauses": [],
                "answer": "已切换或指定新订单行，请明确说明针对该订单要咨询的具体售后问题。",
                "rag_degraded": [],
            }

        sensitive_ids: list[str] = []
        if parsed_args["intent"] == "order_inquiry":
            try:
                summary = self.service.get_order_summary(principal, parsed_args["order_line_id"])
            except ForbiddenError:
                return "forbidden", {"error": "forbidden", "detail": "Not authorized for this order line"}
            except NotFoundError:
                return "not_found", {"error": "not_found", "detail": "Order line not found"}

            line = summary.order_line
            sensitive_ids.extend([line.order_id, line.order_line_id])
            trusted_query = redact_query_for_retrieval(
                original_user_query if original_user_query is not None else parsed_args["query"],
                sensitive_ids=sensitive_ids,
            )
            model_query = redact_query_for_retrieval(parsed_args["query"], sensitive_ids=sensitive_ids)
            rag_req = RagQueryRequest(
                query=trusted_query,
                intent="order_inquiry",
                category=line.category,
                order_id=line.order_id,
                order_line_id=line.order_line_id,
                ordered_at=line.ordered_at,
                model_topics=parsed_args.get("topics"),
                model_query=model_query,
            )
        else:
            qdt = datetime.strptime(parsed_args["query_date"], "%Y-%m-%d").replace(tzinfo=SHANGHAI_TZ)
            trusted_query = redact_query_for_retrieval(
                original_user_query if original_user_query is not None else parsed_args["query"],
                sensitive_ids=sensitive_ids,
            )
            model_query = redact_query_for_retrieval(parsed_args["query"], sensitive_ids=sensitive_ids)
            rag_req = RagQueryRequest(
                query=trusted_query,
                intent="policy_inquiry",
                category="fresh_food",
                query_date=qdt,
                model_topics=parsed_args.get("topics"),
                model_query=model_query,
            )

        try:
            rag_res = self._rag.ask(rag_req)
        except PolicyVersionError as exc:
            return "unsupported_category", {"error": "unsupported_category", "detail": str(exc)}

        return rag_res.status, {
            "status": rag_res.status,
            "policy_version": rag_res.policy_version,
            "cited_clauses": [list(pair) for pair in rag_res.cited_clauses],
            "answer": rag_res.answer,
            "resolved_topics": list(rag_res.topic_resolution.resolved_topics) if rag_res.topic_resolution else [],
            "topic_source": rag_res.topic_resolution.source if rag_res.topic_resolution else "",
            "rag_degraded": [t["degraded"] for t in rag_res.attempts if t["degraded"]],
        }

    def _after_tool_call(self, payload: dict[str, Any]) -> str:
        return redact_sensitive_text(json.dumps(payload, ensure_ascii=False))

    def _build_authoritative_state(
        self,
        *,
        observed_order_line_id: str | None,
        requested_application_id: str | None,
        observed_evidence_verified: bool | None,
        observed_policy_version: str | None,
        observed_cited_clauses: tuple[tuple[str, str], ...],
    ) -> AuthoritativeRefundState:
        """Read authoritative SQLite application/ledger state strictly bound to order_line_id & application_id."""
        if observed_order_line_id is None:
            return AuthoritativeRefundState(
                mode="read_only_diagnosis",
                observed_order_line_id=None,
                observed_application_id=None,
                application_scope="unverified",
                observed_evidence_verified=observed_evidence_verified,
                observed_policy_version=observed_policy_version,
                observed_cited_clauses=observed_cited_clauses,
                application_status="unverified",
                approval_status="unverified",
                payout_status="unverified",
            )

        scope: Literal[
            "unverified",
            "latest_application_on_order_line",
            "explicit_application_id",
        ] = (
            "explicit_application_id"
            if requested_application_id is not None
            else "latest_application_on_order_line"
        )
        line_apps = list_applications_for_order_line(self.db_path, observed_order_line_id)
        if not line_apps:
            return AuthoritativeRefundState(
                mode="read_only_diagnosis",
                observed_order_line_id=observed_order_line_id,
                observed_application_id=None,
                application_scope=scope,
                observed_evidence_verified=observed_evidence_verified,
                observed_policy_version=observed_policy_version,
                observed_cited_clauses=observed_cited_clauses,
                application_status="none",
                approval_status="not_created",
                payout_status="not_recorded",
            )

        if requested_application_id is not None:
            selected = next(
                (a for a in line_apps if a.application_id == requested_application_id),
                None,
            )
            if selected is None:
                return AuthoritativeRefundState(
                    mode="read_only_diagnosis",
                    observed_order_line_id=observed_order_line_id,
                    observed_application_id=None,
                    application_scope=scope,
                    observed_evidence_verified=observed_evidence_verified,
                    observed_policy_version=observed_policy_version,
                    observed_cited_clauses=observed_cited_clauses,
                    application_status="none",
                    approval_status="not_created",
                    payout_status="not_recorded",
                )
        else:
            selected = line_apps[-1]

        if not selected.requires_approval:
            approval_status: Literal[
                "unverified",
                "not_created",
                "not_required",
                "pending",
                "approved",
                "rejected",
            ] = "not_required"
        elif selected.status == "rejected":
            approval_status = "rejected"
        elif selected.approver_id is not None and selected.status in ("approved", "executed"):
            approval_status = "approved"
        else:
            approval_status = "pending"

        line_ledger = list_ledger_entries(self.db_path, observed_order_line_id)
        app_ledger = [entry for entry in line_ledger if entry.application_id == selected.application_id]
        payout_status: Literal["unverified", "not_recorded", "ledger_recorded"] = (
            "ledger_recorded" if app_ledger else "not_recorded"
        )

        return AuthoritativeRefundState(
            mode="read_only_diagnosis",
            observed_order_line_id=observed_order_line_id,
            observed_application_id=selected.application_id,
            application_scope=scope,
            observed_evidence_verified=observed_evidence_verified,
            observed_policy_version=observed_policy_version,
            observed_cited_clauses=observed_cited_clauses,
            application_status=selected.status,
            approval_status=approval_status,
            payout_status=payout_status,
        )

    def run(
        self,
        *,
        principal: Principal,
        user_message: str,
        history_messages: list[dict[str, Any]] | None = None,
        required_facts: dict[str, Any] | None = None,
        now: datetime | None = None,
    ) -> AgentRunResult:
        _ = now  # reserved for future audit/clock consistency
        prior_history = list(history_messages or [])
        turn_messages: list[dict[str, Any]] = []
        traces: list[AgentTraceEntry] = []
        tool_calls_made = 0
        validation_errors = 0

        observed_order_line_id: str | None = None
        requested_application_id: str | None = None
        observed_evidence_verified: bool | None = None
        observed_summary_non_ok_status: str | None = None
        observed_policy_version: str | None = None
        observed_cited_clauses: tuple[tuple[str, str], ...] = ()
        observed_policy_answer: str | None = None
        observed_policy_bound_order_line_id: str | None = None
        observed_policy_lookup_status: str | None = None
        observed_policy_non_ok_payload: dict[str, Any] | None = None

        def _snapshot_state() -> AuthoritativeRefundState:
            return self._build_authoritative_state(
                observed_order_line_id=observed_order_line_id,
                requested_application_id=requested_application_id,
                observed_evidence_verified=observed_evidence_verified,
                observed_policy_version=observed_policy_version,
                observed_cited_clauses=observed_cited_clauses,
            )

        for step in range(1, self.max_steps + 1):
            model_input = build_model_input(
                system_prompt=_SYSTEM_PROMPT,
                required_facts=required_facts or {},
                history_messages=prior_history,
                current_user_message=user_message,
                current_turn_messages=turn_messages,
                max_chars=self.max_context_chars,
            )
            if model_input.status == "pause_budget_exceeded":
                server_state = _snapshot_state()
                return AgentRunResult(
                    status="pause_budget_exceeded",
                    answer="核心事实上下文超出预算，已暂停并转人工处理。" + _format_server_status_footer(server_state),
                    tool_calls_made=tool_calls_made,
                    validation_errors=validation_errors,
                    traces=tuple(traces),
                    messages=[],
                    detail=model_input.detail,
                    server_state=server_state,
                )

            turn = self.chat_client.complete(model_input.messages, READ_ONLY_TOOLS)
            if not turn.tool_calls:
                server_state = _snapshot_state()
                ok_final, block_reason = _verify_agent_final_answer(turn.content, server_state)
                if not ok_final:
                    traces.append(
                        AgentTraceEntry(
                            step=step,
                            tool_name="final_answer_guard",
                            arg_keys=(),
                            status="answer_blocked",
                            latency_ms=0.0,
                        )
                    )
                    return AgentRunResult(
                        status="answer_blocked",
                        answer=(
                            "检测到回复包含未经服务端核验的退款或审批承诺，已拦截输出；"
                            "退款资格、金额与审批结果均以服务端状态机为准。"
                            + _format_server_status_footer(server_state)
                        ),
                        tool_calls_made=tool_calls_made,
                        validation_errors=validation_errors,
                        traces=tuple(traces),
                        messages=model_input.messages,
                        detail=block_reason,
                        server_state=server_state,
                    )
                policy_block = _format_server_policy_block(
                    observed_policy_version,
                    observed_cited_clauses,
                    observed_policy_answer,
                )
                if observed_summary_non_ok_status in ("forbidden", "not_found"):
                    summary_err_body = (
                        "当前账号无权访问该订单行信息（status=forbidden），已拒绝输出订单诊断与售后政策结论。"
                        if observed_summary_non_ok_status == "forbidden"
                        else "未找到指定的订单行或售后申请记录（status=not_found），无法输出订单诊断或售后政策结论。"
                    )
                    final_answer = summary_err_body + _format_server_status_footer(server_state)
                    final_messages = model_input.messages + [
                        {"role": "assistant", "content": summary_err_body}
                    ]
                    final_detail = f"order_summary_non_ok:{observed_summary_non_ok_status}"
                elif observed_policy_lookup_status == "ok":
                    policy_binding_consistent = (
                        observed_order_line_id == observed_policy_bound_order_line_id
                    )
                    if policy_block and policy_binding_consistent:
                        order_prefix = (
                            f"已核实订单行 {observed_order_line_id} 凭证状态与适用政策版本（{observed_policy_version}）。"
                            if observed_order_line_id is not None
                            else f"已匹配官方适用政策版本（{observed_policy_version}）。"
                        )
                        authoritative_body = (
                            f"{order_prefix}以下为服务端校验通过的权威政策解释与条款引用："
                            + policy_block
                        )
                        final_answer = authoritative_body + _format_server_status_footer(server_state)
                        ok_auth_out, auth_issues = _verify_authoritative_policy_output(
                            final_answer,
                            policy_version=observed_policy_version,
                            cited_clauses=observed_cited_clauses,
                            policy_answer=observed_policy_answer,
                        )
                        if not ok_auth_out:
                            safe_refusal = (
                                "服务端权威政策输出一致性复核未通过（status=authoritative_output_check_failed），"
                                "已暂停政策结论展示并转人工核查。"
                            )
                            traces.append(
                                AgentTraceEntry(
                                    step=step,
                                    tool_name="authoritative_policy_guard",
                                    arg_keys=(),
                                    status="answer_blocked",
                                    latency_ms=0.0,
                                )
                            )
                            return AgentRunResult(
                                status="answer_blocked",
                                answer=safe_refusal + _format_server_status_footer(server_state),
                                tool_calls_made=tool_calls_made,
                                validation_errors=validation_errors,
                                traces=tuple(traces),
                                messages=model_input.messages + [{"role": "assistant", "content": safe_refusal}],
                                detail="authoritative_policy_check_failed: " + "; ".join(auth_issues),
                                server_state=server_state,
                            )
                        final_messages = model_input.messages + [
                            {"role": "assistant", "content": authoritative_body}
                        ]
                        final_detail = "ok_authoritative_policy"
                    else:
                        mismatch_reason = (
                            "order_line_mismatch" if not policy_binding_consistent else "invalid_policy_payload"
                        )
                        non_ok_body = _format_server_policy_non_ok_body(
                            mismatch_reason,
                            observed_policy_non_ok_payload,
                            observed_order_line_id,
                        )
                        final_answer = non_ok_body + _format_server_status_footer(server_state)
                        final_messages = model_input.messages + [
                            {"role": "assistant", "content": non_ok_body}
                        ]
                        final_detail = f"policy_lookup_non_ok:{mismatch_reason}"
                elif observed_policy_lookup_status is not None:
                    non_ok_body = _format_server_policy_non_ok_body(
                        observed_policy_lookup_status,
                        observed_policy_non_ok_payload,
                        observed_order_line_id,
                    )
                    final_answer = non_ok_body + _format_server_status_footer(server_state)
                    final_messages = model_input.messages + [
                        {"role": "assistant", "content": non_ok_body}
                    ]
                    final_detail = f"policy_lookup_non_ok:{observed_policy_lookup_status}"
                elif observed_order_line_id is not None and observed_evidence_verified is False:
                    unv_body = (
                        f"已核实订单行 {observed_order_line_id} 当前尚未通过生鲜损毁凭证核验（evidence_verified=false），"
                        "暂不匹配或承诺退款政策，请先补充或重传清晰有效的生鲜损毁凭证。"
                    )
                    final_answer = unv_body + _format_server_status_footer(server_state)
                    final_messages = model_input.messages + [
                        {"role": "assistant", "content": unv_body}
                    ]
                    final_detail = "order_evidence_unverified"
                else:
                    final_answer = turn.content + _format_server_status_footer(server_state)
                    final_messages = model_input.messages + [
                        {"role": "assistant", "content": turn.content}
                    ]
                    final_detail = "ok"
                return AgentRunResult(
                    status="ok",
                    answer=final_answer,
                    tool_calls_made=tool_calls_made,
                    validation_errors=validation_errors,
                    traces=tuple(traces),
                    messages=final_messages,
                    detail=final_detail,
                    server_state=server_state,
                )

            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": turn.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": tc.arguments_json},
                    }
                    for tc in turn.tool_calls
                ],
            }
            turn_messages.append(assistant_msg)

            for tc in turn.tool_calls:
                if tool_calls_made >= self.max_tool_calls:
                    server_state = _snapshot_state()
                    return AgentRunResult(
                        status="stopped_max_calls",
                        answer="工具调用次数达到上限，已暂停并转人工处理。" + _format_server_status_footer(server_state),
                        tool_calls_made=tool_calls_made,
                        validation_errors=validation_errors,
                        traces=tuple(traces),
                        messages=model_input.messages,
                        detail=f"Exceeded max_tool_calls={self.max_tool_calls}",
                        server_state=server_state,
                    )

                tool_calls_made += 1
                t0 = time.perf_counter()
                valid, parsed_args, err_reason = self._before_tool_call(tc.name, tc.arguments_json)
                if not valid:
                    validation_errors += 1
                    if tc.name == "lookup_applicable_policy":
                        observed_policy_lookup_status = "validation_error"
                        observed_policy_non_ok_payload = {
                            "error": "validation_error",
                            "detail": err_reason,
                        }
                        observed_policy_version = None
                        observed_cited_clauses = ()
                        observed_policy_answer = None
                        observed_policy_bound_order_line_id = None
                    trace_status = (
                        "disallowed_tool"
                        if err_reason.startswith("unknown_or_disallowed_tool")
                        else "validation_error"
                    )
                    traces.append(
                        AgentTraceEntry(
                            step=step,
                            tool_name=tc.name,
                            arg_keys=(),
                            status=trace_status,
                            latency_ms=(time.perf_counter() - t0) * 1000.0,
                        )
                    )
                    if validation_errors >= self.max_validation_errors:
                        server_state = _snapshot_state()
                        return AgentRunResult(
                            status="stopped_validation_limit",
                            answer="工具参数校验连续失败达到上限，已暂停并转人工处理。" + _format_server_status_footer(server_state),
                            tool_calls_made=tool_calls_made,
                            validation_errors=validation_errors,
                            traces=tuple(traces),
                            messages=model_input.messages,
                            detail=err_reason,
                            server_state=server_state,
                        )
                    tool_text = self._after_tool_call(
                        {
                            "error": "validation_error",
                            "detail": err_reason,
                            "hint": "Fix the argument and retry.",
                        }
                    )
                else:
                    precond_err: tuple[str, dict[str, Any]] | None = None
                    if tc.name == "get_authorized_order_summary":
                        req_olid = parsed_args["order_line_id"]
                        if observed_summary_non_ok_status in ("forbidden", "not_found"):
                            precond_err = (
                                observed_summary_non_ok_status,
                                {
                                    "error": observed_summary_non_ok_status,
                                    "status": observed_summary_non_ok_status,
                                    "detail": (
                                        f"Order summary check already failed with '{observed_summary_non_ok_status}' "
                                        "in this turn; start a new turn after confirming an authorized order_line_id."
                                    ),
                                },
                            )
                        elif observed_order_line_id is not None and req_olid != observed_order_line_id:
                            precond_err = (
                                "order_line_mismatch",
                                {
                                    "error": "order_line_mismatch",
                                    "status": "order_line_mismatch",
                                    "detail": (
                                        f"Current turn is already bound to verified order_line_id "
                                        f"'{observed_order_line_id}'; cannot switch to '{req_olid}' in the same turn."
                                    ),
                                },
                            )
                        elif (
                            observed_policy_lookup_status is not None
                            and observed_policy_bound_order_line_id != req_olid
                        ):
                            precond_err = (
                                "order_intent_mismatch",
                                {
                                    "error": "order_intent_mismatch",
                                    "status": "order_intent_mismatch",
                                    "detail": (
                                        "Cannot load order summary after an unbound or different-order "
                                        "policy lookup in the same turn; verify order summary first."
                                    ),
                                },
                            )
                    elif tc.name == "lookup_applicable_policy":
                        precond_err = self._check_policy_tool_preconditions(
                            parsed_args,
                            observed_order_line_id=observed_order_line_id,
                            observed_evidence_verified=observed_evidence_verified,
                            observed_summary_non_ok_status=observed_summary_non_ok_status,
                        )

                    if precond_err is not None:
                        exec_status, result_dict = precond_err
                    else:
                        trusted_orig_query: str | None = None
                        switched_without_q = False
                        if tc.name == "lookup_applicable_policy":
                            trusted_orig_query, switched_without_q = _resolve_trusted_original_query(
                                prior_history,
                                user_message,
                                target_order_line_id=parsed_args.get("order_line_id") or observed_order_line_id,
                            )
                        exec_status, result_dict = self._execute_read_only_tool(
                            principal,
                            tc.name,
                            parsed_args,
                            original_user_query=trusted_orig_query,
                            switched_order_without_question=switched_without_q,
                        )

                    if tc.name == "get_authorized_order_summary":
                        if exec_status == "ok":
                            observed_order_line_id = str(result_dict["order_line_id"])
                            observed_evidence_verified = bool(result_dict["evidence_verified"])
                            observed_summary_non_ok_status = None
                            requested_application_id = (
                                str(parsed_args["application_id"])
                                if "application_id" in parsed_args
                                else None
                            )
                        elif exec_status in ("order_line_mismatch", "order_intent_mismatch"):
                            observed_policy_lookup_status = exec_status
                            observed_policy_non_ok_payload = result_dict
                            observed_policy_version = None
                            observed_cited_clauses = ()
                            observed_policy_answer = None
                            observed_policy_bound_order_line_id = None
                        else:
                            observed_summary_non_ok_status = exec_status
                    elif tc.name == "lookup_applicable_policy":
                        if exec_status == "ok":
                            observed_policy_lookup_status = "ok"
                            observed_policy_non_ok_payload = None
                            pv = result_dict.get("policy_version")
                            observed_policy_version = str(pv) if pv is not None else None
                            observed_cited_clauses = tuple(
                                (str(pair[0]), str(pair[1]))
                                for pair in result_dict.get("cited_clauses", [])
                            )
                            observed_policy_answer = str(result_dict.get("answer") or "").strip() or None
                            observed_policy_bound_order_line_id = (
                                str(parsed_args["order_line_id"])
                                if parsed_args["intent"] == "order_inquiry"
                                else None
                            )
                        else:
                            observed_policy_lookup_status = exec_status
                            observed_policy_non_ok_payload = result_dict
                            observed_policy_version = None
                            observed_cited_clauses = ()
                            observed_policy_answer = None
                            observed_policy_bound_order_line_id = None
                    traces.append(
                        AgentTraceEntry(
                            step=step,
                            tool_name=tc.name,
                            arg_keys=tuple(sorted(parsed_args.keys())),
                            status=exec_status,
                            latency_ms=(time.perf_counter() - t0) * 1000.0,
                        )
                    )
                    tool_text = self._after_tool_call(result_dict)

                turn_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": tool_text,
                    }
                )

        server_state = _snapshot_state()
        return AgentRunResult(
            status="stopped_max_steps",
            answer="多轮推理步数达到上限，已暂停并转人工处理。" + _format_server_status_footer(server_state),
            tool_calls_made=tool_calls_made,
            validation_errors=validation_errors,
            traces=tuple(traces),
            messages=turn_messages,
            detail=f"Exceeded max_steps={self.max_steps}",
            server_state=server_state,
        )

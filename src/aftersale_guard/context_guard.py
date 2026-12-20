"""Deterministic context governance: PII redaction, compact tool folding, and atomic multi-tool pruning."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from typing import Any, Literal

_CN_MOBILE_RE = re.compile(r"(?<!\d)(1[3-9]\d{9})(?!\d)")
_PROTECTED_TOOL_KEYS = (
    "error",
    "detail",
    "status",
    "policy_version",
    "cited_clauses",
    "order_id",
    "order_line_id",
    "order_status",
    "category",
    "paid_amount_cents",
    "refundable_balance_cents",
    "ordered_at",
    "signed_at",
    "evidence_verified",
    "evidence_type",
    "damage_ratio_bp",
    "amount_cents",
    "clause_id",
)


@dataclass(frozen=True)
class ModelInputResult:
    """Result of constructing a budget-bounded, protocol-valid message list for the Chat LLM."""

    status: Literal["ok", "pause_budget_exceeded"]
    messages: list[dict[str, Any]]
    dropped_groups: int
    folded_tool_messages: int
    total_chars: int
    detail: str


def redact_sensitive_text(text: str) -> str:
    """Redact sensitive phone numbers and trim overly verbose remark spans."""
    return _CN_MOBILE_RE.sub("[REDACTED_PHONE]", text)


def _message_chars(messages: list[dict[str, Any]]) -> int:
    return sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)


def _fold_tool_content(content: str, *, max_len: int = 240) -> tuple[str, bool]:
    """Compress verbose historical tool payloads into compact whitelist JSON/text."""
    cleaned = redact_sensitive_text(content)
    if len(cleaned) <= max_len:
        return cleaned, cleaned != content

    try:
        parsed = json.loads(cleaned)
    except (json.JSONDecodeError, TypeError):
        return cleaned[: max_len - 12] + "...[FOLDED]", True

    if isinstance(parsed, dict):
        compact = {k: parsed[k] for k in _PROTECTED_TOOL_KEYS if k in parsed}
        if not compact:
            compact = {"folded_summary": cleaned[:120] + "..."}
        compact["folded"] = True
        return redact_sensitive_text(json.dumps(compact, ensure_ascii=False)), True

    return cleaned[: max_len - 12] + "...[FOLDED]", True


def _group_history_messages(history_messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group history into atomic removable units so multi-tool assistant+tool blocks stay together."""
    groups: list[list[dict[str, Any]]] = []
    i = 0
    n = len(history_messages)
    while i < n:
        msg = copy.deepcopy(history_messages[i])
        role = msg.get("role")
        tool_calls = msg.get("tool_calls") or []
        if role == "assistant" and tool_calls:
            expected_ids = {tc.get("id") for tc in tool_calls if isinstance(tc, dict) and tc.get("id")}
            group = [msg]
            j = i + 1
            while j < n and history_messages[j].get("role") == "tool":
                t_msg = copy.deepcopy(history_messages[j])
                if not expected_ids or t_msg.get("tool_call_id") in expected_ids:
                    group.append(t_msg)
                    j += 1
                else:
                    break
            groups.append(group)
            i = j
        else:
            groups.append([msg])
            i += 1
    return groups


def validate_openai_message_sequence(messages: list[dict[str, Any]]) -> tuple[bool, str]:
    """Verify strict OpenAI tool_calls <-> tool message pairing invariants."""
    pending_tool_ids: set[str] = set()
    for idx, msg in enumerate(messages):
        role = msg.get("role")
        if role == "tool":
            tc_id = msg.get("tool_call_id")
            if not tc_id or tc_id not in pending_tool_ids:
                return False, f"Orphan or unexpected tool message at index {idx} (tool_call_id={tc_id})"
            pending_tool_ids.remove(tc_id)
            continue

        if pending_tool_ids:
            return False, f"Missing tool responses for {sorted(pending_tool_ids)} before index {idx}"

        if role == "assistant" and msg.get("tool_calls"):
            tool_calls = msg["tool_calls"]
            ids = {tc.get("id") for tc in tool_calls if isinstance(tc, dict) and tc.get("id")}
            if len(ids) != len(tool_calls):
                return False, f"Assistant tool_calls missing valid unique ids at index {idx}"
            pending_tool_ids = set(ids)

    if pending_tool_ids:
        return False, f"Trailing unanswered tool_calls at end of messages: {sorted(pending_tool_ids)}"
    return True, "ok"


def build_model_input(
    *,
    system_prompt: str,
    required_facts: dict[str, Any],
    history_messages: list[dict[str, Any]],
    current_user_message: str,
    current_turn_messages: list[dict[str, Any]] | None = None,
    max_chars: int = 6000,
) -> ModelInputResult:
    """Assemble a redacted, budget-bounded model view without ever mutating or truncating required facts."""
    protected_prefix: list[dict[str, Any]] = [
        {"role": "system", "content": redact_sensitive_text(system_prompt)}
    ]
    if required_facts:
        facts_json = json.dumps(required_facts, ensure_ascii=False, sort_keys=True)
        protected_prefix.append(
            {"role": "system", "content": f"AUTHORITATIVE_FACTS: {facts_json}"}
        )

    protected_suffix: list[dict[str, Any]] = [
        {"role": "user", "content": redact_sensitive_text(current_user_message)}
    ]
    if current_turn_messages:
        for tm in copy.deepcopy(current_turn_messages):
            if isinstance(tm.get("content"), str):
                tm["content"] = redact_sensitive_text(tm["content"])
            protected_suffix.append(tm)

    groups = _group_history_messages(history_messages)
    folded_count = 0
    for group in groups:
        for m in group:
            if m.get("role") == "tool" and isinstance(m.get("content"), str):
                folded_text, changed = _fold_tool_content(m["content"])
                if changed:
                    m["content"] = folded_text
                    folded_count += 1
            elif isinstance(m.get("content"), str):
                m["content"] = redact_sensitive_text(m["content"])

    dropped_groups = 0
    while True:
        flat_history = [m for g in groups for m in g]
        assembled = protected_prefix + flat_history + protected_suffix
        total_chars = _message_chars(assembled)
        if total_chars <= max_chars:
            valid, reason = validate_openai_message_sequence(assembled)
            if not valid:
                raise ValueError(f"Invalid assembled OpenAI message sequence: {reason}")
            return ModelInputResult(
                status="ok",
                messages=assembled,
                dropped_groups=dropped_groups,
                folded_tool_messages=folded_count,
                total_chars=total_chars,
                detail="ok",
            )
        if not groups:
            return ModelInputResult(
                status="pause_budget_exceeded",
                messages=[],
                dropped_groups=dropped_groups,
                folded_tool_messages=folded_count,
                total_chars=total_chars,
                detail="Required context exceeds budget; refusing to truncate authoritative facts",
            )
        groups.pop(0)
        dropped_groups += 1

"""Markdown corpus loader, SHA-256 integrity hashing, and window validation."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from aftersale_guard.models import SHANGHAI_TZ


class CorpusValidationError(ValueError):
    """Raised when corpus metadata is inconsistent or version windows overlap."""


@dataclass(frozen=True)
class PolicyDocument:
    clause_id: str
    title: str
    category: str
    policy_version: str
    source_type: str
    effective_from: datetime
    effective_to: datetime | None
    rule_revision: str
    related_clause_ids: tuple[str, ...]
    body: str
    content_sha256: str
    source_path: str
    document_id: str
    chunk_id: str = ""

    @property
    def parent_id(self):
        return self.clause_id

    parent_clause_id = parent_id

    @property
    def canonical_clause_id(self):
        return self.clause_id if self.source_type == "policy_rule" else None

    @property
    def heading_path(self):
        return self.title

    @property
    def index_id(self):
        return self.chunk_id or self.clause_id


def compute_body_sha256(body: str) -> str:
    """Compute canonical SHA-256 hex digest of stripped Markdown body text."""
    return hashlib.sha256(
        body.replace("\r\n", "\n").replace("\r", "\n").strip().encode("utf-8")
    ).hexdigest()


def _parse_optional_dt(raw: str) -> datetime | None:
    if not isinstance(raw, str):
        raise CorpusValidationError("Expected a timestamp or null")
    cleaned = raw.strip()
    if cleaned.lower() in ("null", "none", ""):
        return None
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError as exc:
        raise CorpusValidationError("Invalid corpus timestamp") from exc
    if dt.tzinfo is None:
        raise CorpusValidationError(f"Naive datetime not allowed in corpus: {raw!r}")
    return dt.astimezone(SHANGHAI_TZ)


def _parse_frontmatter(raw_text: str, source_path: str) -> tuple[dict[str, object], str]:
    if not raw_text.startswith("---"):
        raise CorpusValidationError(f"Missing YAML frontmatter in {source_path}")
    parts = raw_text.split("---", 2)
    if len(parts) < 3:
        raise CorpusValidationError(f"Malformed YAML frontmatter in {source_path}")
    header_lines = parts[1].strip().splitlines()
    body = parts[2].strip()

    meta: dict[str, object] = {}
    current_list_key: str | None = None
    for line in header_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("- ") and current_list_key is not None:
            meta[current_list_key].append(stripped[2:].strip())  # type: ignore[union-attr]
            continue
        current_list_key = None
        if ":" not in stripped:
            raise CorpusValidationError(f"Invalid frontmatter line {line!r} in {source_path}")
        key, value = stripped.split(":", 1)
        key = key.strip()
        value = value.strip()
        if key in meta:
            raise CorpusValidationError(f"Duplicate key {key}")
        if value == "[]":
            meta[key] = []
        elif value == "":
            meta[key] = []
            current_list_key = key
        else:
            meta[key] = value
    return meta, body


def validate_corpus_windows(docs: list[PolicyDocument]) -> None:
    """Validate intra-version window consistency and reject cross-version overlaps."""
    seen_ids: set[str] = set()
    version_windows: dict[tuple[str, str], tuple[datetime, datetime | None]] = {}

    for doc in docs:
        if doc.clause_id in seen_ids:
            raise CorpusValidationError(f"Duplicate clause_id: {doc.clause_id}")
        seen_ids.add(doc.clause_id)
        if doc.effective_from.tzinfo is None or (
            doc.effective_to is not None and doc.effective_to.tzinfo is None
        ):
            raise CorpusValidationError("Naive datetime in corpus window")
        if doc.effective_to is not None and doc.effective_from >= doc.effective_to:
            raise CorpusValidationError(f"Invalid window on {doc.clause_id}")

        key = (doc.category, doc.policy_version)
        window = (doc.effective_from, doc.effective_to)
        if key in version_windows and version_windows[key] != window:
            raise CorpusValidationError(
                f"Inconsistent effective window within {key}: {version_windows[key]} vs {window}"
            )
        version_windows[key] = window

    by_category: dict[str, list[tuple[str, datetime, datetime | None]]] = {}
    for (category, version), (start, end) in version_windows.items():
        by_category.setdefault(category, []).append((version, start, end))

    for category, items in by_category.items():
        items.sort(key=lambda x: x[1])
        for i in range(len(items)):
            ver_a, start_a, end_a = items[i]
            for j in range(i + 1, len(items)):
                ver_b, start_b, end_b = items[j]
                overlaps_ab = end_a is None or start_b < end_a
                overlaps_ba = end_b is None or start_a < end_b
                if overlaps_ab and overlaps_ba:
                    raise CorpusValidationError(
                        f"Overlapping windows in category '{category}': {ver_a} vs {ver_b}"
                    )


def validate_corpus_against_policy_specs(docs: list[PolicyDocument]) -> None:
    """Ensure corpus effective windows match canonical POLICY_SPECS in policy.py."""
    from aftersale_guard.policy import POLICY_SPECS

    spec_windows = {
        (spec.category, spec.policy_version): (spec.effective_from, spec.effective_to)
        for spec in POLICY_SPECS
    }
    for doc in docs:
        key = (doc.category, doc.policy_version)
        if key in spec_windows:
            expected_window = spec_windows[key]
            actual_window = (doc.effective_from, doc.effective_to)
            if actual_window != expected_window:
                raise CorpusValidationError(
                    f"Corpus window mismatch vs policy.py for {doc.clause_id}: "
                    f"got {actual_window}, expected {expected_window}"
                )


SUPPORT_SHA256 = {
    "fresh_v1_chapter_1": "56b57dcbfc15a70e040341f7524ac41150e8152aa0ee594053957ab68af1b877",
    "fresh_v1_chapter_4": "b49bf2db5df136bb9f6179e7c2832bcc5f8ed081a7eb51113ca72d50cdcc546b",
    "fresh_v1_chapter_7": "ddb4fbc5f3eba2b021b76b24f7ff843f9a1c3d6cd7e3a94dc423deb085bc0f69",
    "fresh_v2_chapter_1": "2d8f4343c3cb5054a61da2fdcd98a5250201a5b3c761324ff75b27db557f404b",
    "fresh_v2_chapter_4": "308a607b59a2c377710574aba0b2e7d01afbbb9bd17ab88851ebf6f2c3ac9c6d",
    "fresh_v2_chapter_7": "0fe9e3ab104f65047972d5b7f531a191e967ca08219c2cc27db72cb3d5f55bba",
}

RULE_SECTIONS = {
    2: "timelimit_and_auto",
    3: "frozen_thaw",
    5: "exception_buyer_storage",
    6: "compound_split",
}
MARKER = re.compile(r"^<!-- (canonical_clause_id|related_clause_id): (\w+) -->$", re.M)


def valid_support(doc: PolicyDocument) -> bool:
    return (
        doc.source_type == "policy_support"
        and not doc.related_clause_ids
        and not doc.chunk_id
        and doc.category == "fresh_food"
        and doc.clause_id.startswith(doc.policy_version + "_chapter_")
        and doc.content_sha256 == compute_body_sha256(doc.body)
        and SUPPORT_SHA256.get(doc.clause_id) == compute_body_sha256(doc.title + "\n" + doc.body)
    )


def valid_rule(doc, canon) -> bool:
    return (
        canon is not None
        and not doc.chunk_id
        and (doc.clause_id, doc.category, doc.policy_version, doc.source_type, doc.rule_revision)
        == (
            canon.clause_id,
            canon.category,
            canon.policy_version,
            canon.source_type,
            canon.rule_revision,
        )
        and compute_body_sha256(doc.body) == doc.content_sha256 == canon.expected_sha256
    )


def parse_markdown(path: Path) -> list[PolicyDocument]:
    """Supported format: simple frontmatter, one H1 and (for manuals) seven ordered H2s."""
    from .policy import POLICY_SPECS

    meta, raw = _parse_frontmatter(path.read_text(encoding="utf-8-sig"), str(path))
    manual = "manual_id" in meta
    id_field = "manual_id" if manual else "clause_id"
    fields = [id_field, "title", "category", "policy_version", "effective_from", "rule_revision"]
    if not manual:
        fields.append("source_type")
    if (
        any(not isinstance(meta.get(k), str) or not meta[k] for k in fields)
        or meta[id_field] != path.stem
    ):
        raise CorpusValidationError(f"Invalid metadata in {path.name}")
    start = _parse_optional_dt(meta["effective_from"])
    end = _parse_optional_dt(meta.get("effective_to", "null"))
    if start is None or not raw.startswith("# ") or len(re.findall("^# ", raw, re.M)) != 1:
        raise CorpusValidationError(f"Invalid H1 or window in {path.name}")
    h1, _, rest = raw.partition("\n")
    version = meta["policy_version"]

    def parent(cid, title, role, body, links=()):
        return PolicyDocument(
            cid,
            title,
            meta["category"],
            version,
            role,
            start,
            end,
            meta["rule_revision"],
            links,
            body,
            compute_body_sha256(body),
            str(path),
            path.stem,
        )

    if not manual:
        role = meta["source_type"]
        if (
            not rest.strip()
            or meta.get("related_clause_ids")
            or role not in ("policy_rule", "case_study")
            or (meta["category"] == "fresh_food" and role != "case_study")
        ):
            raise CorpusValidationError(f"Invalid standalone source: {path.name}")
        return [parent(path.stem, h1[2:].strip(), role, rest.strip())]

    spec = next(
        (s for s in POLICY_SPECS if s.policy_version == version and s.category == meta["category"]),
        None,
    )
    sections = re.split(r"^## ", rest, flags=re.M)
    if (
        spec is None
        or path.stem != version + "_manual"
        or len(sections) != 8
        or h1[2:] != meta["title"]
        or MARKER.search(sections[0])
    ):
        raise CorpusValidationError(f"Invalid manual structure: {path.name}")
    docs = []
    for n, section in enumerate(sections[1:], 1):
        heading, _, text = section.partition("\n")
        if not heading.startswith("第" + "一二三四五六七"[n - 1] + "章 "):
            raise CorpusValidationError(f"Invalid chapter order: {heading}")
        title = f"{meta['title']} > {heading.strip()}"
        body = MARKER.sub("", text).strip()
        ids = [value for k, value in MARKER.findall(text) if k == "canonical_clause_id"]
        links = tuple(value for k, value in MARKER.findall(text) if k == "related_clause_id")
        if n in RULE_SECTIONS:
            cid = f"{version}_{RULE_SECTIONS[n]}"
            if (
                ids != [cid]
                or cid not in spec.clauses
                or links != spec.clauses[cid].required_related_clause_ids
            ):
                raise CorpusValidationError(f"Invalid rule ID or link: {cid}")
            docs.append(parent(cid, title, "policy_rule", body, links))
        else:
            doc = parent(f"{version}_chapter_{n}", title, "policy_support", body, links)
            if not ids and valid_support(doc):
                docs.append(doc)
    return docs


def load_corpus(
    corpus_dir: str | Path, *, validate_against_policy_specs: bool = True
) -> list[PolicyDocument]:
    directory = Path(corpus_dir)
    manuals = directory.parent / "corpus_manuals"
    if not directory.is_dir() or not manuals.is_dir():
        raise CorpusValidationError("Expected sibling corpus/ and corpus_manuals/")
    paths = sorted(directory.glob("*.md")) + sorted(manuals.glob("*.md"))
    docs = [doc for path in paths for doc in parse_markdown(path)]
    validate_corpus_windows(docs)
    if validate_against_policy_specs:
        from .policy import POLICY_SPECS

        validate_corpus_against_policy_specs(docs)
        by_id = {d.clause_id: d for d in docs}
        for spec in POLICY_SPECS:
            for cid, rule in spec.clauses.items():
                for key in (cid, *rule.required_related_clause_ids):
                    doc = by_id.get(key)
                    if doc is None or (doc.category, doc.policy_version, doc.source_type) != (
                        spec.category,
                        spec.policy_version,
                        "policy_rule",
                    ):
                        raise CorpusValidationError(f"Missing or invalid rule {key}")
    return docs

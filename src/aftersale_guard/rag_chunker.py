"""Single parent-preserving paragraph/window splitter."""

from dataclasses import dataclass, replace
from pathlib import Path
import re

from .rag_corpus import PolicyDocument, compute_body_sha256, parse_markdown
from .rag_retrievers import BM25Retriever as ChunkBM25Retriever  # noqa: F401

WINDOW = 180
OVERLAP = 60


def paragraphs(body: str, window: int = WINDOW, overlap: int = OVERLAP):
    if not 0 <= overlap < window:
        raise ValueError("Require 0 <= overlap < window")
    for block in re.split(r"\n[ \t]*\n", body):
        block = block.strip()
        for start in range(0, len(block), window - overlap):
            piece = block[start : start + window].strip()
            if piece:
                yield piece
            if start + window >= len(block):
                break


def build_chunks(parents: list[PolicyDocument], window=WINDOW, overlap=OVERLAP) -> list[PolicyDocument]:
    chunks = []
    seen = set()
    for parent in parents:
        if parent.chunk_id or parent.clause_id in seen or not parent.body.strip():
            raise ValueError(f"Invalid parent: {parent.clause_id}")
        seen.add(parent.clause_id)
        for n, piece in enumerate(paragraphs(parent.body, window, overlap), 1):
            chunks.append(
                replace(
                    parent,
                    chunk_id=f"{parent.clause_id}#{n:03d}",
                    body=piece,
                    content_sha256=compute_body_sha256(piece),
                )
            )
    return chunks


# Compatibility names exported by the package. No independent experiment backend.
ManualSection = ManualChunk = PolicyDocument


@dataclass(frozen=True)
class LongManual:
    sections: tuple[ManualSection, ...]

    @property
    def category(self):
        return self.sections[0].category

    @property
    def title(self):
        return self.sections[0].title.split(" > ")[0]

    @property
    def full_text(self):
        return "\n\n".join(s.body for s in self.sections)

    @property
    def policy_version(self):
        return self.sections[0].policy_version


def load_long_manual(path: Path) -> LongManual:
    return LongManual(tuple(parse_markdown(path)))


def chunk_structured_with_parent(manual: LongManual, *, max_subchunk_chars=WINDOW):
    return build_chunks(list(manual.sections), max_subchunk_chars)


def _retired(*args, **kwargs):
    raise RuntimeError(
        "Historical experiment archived at v1.0-baseline. Use build_chunks or scripts/run_rag_eval.py."
    )


chunk_fixed_char = chunk_sliding_window = map_and_expand_chunks = _retired
evaluate_contrast_d = render_contrast_d_markdown = _retired

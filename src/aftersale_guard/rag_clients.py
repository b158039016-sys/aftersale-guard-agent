"""DashScope live Embedding/Rerank clients and strict offline snapshot adapters."""

from __future__ import annotations

import hashlib
from contextvars import ContextVar
import json
import os
import time
from pathlib import Path
from typing import Protocol

import httpx
import numpy as np

from aftersale_guard.rag_corpus import PolicyDocument
from aftersale_guard.rag_retrievers import ScoredDoc

MODEL_DEADLINE = ContextVar("model_deadline", default=None)
DASHSCOPE_EMBED_URL = (
    "https://dashscope.aliyuncs.com/api/v1/services/embeddings/text-embedding/text-embedding"
)
DASHSCOPE_RERANK_URL = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
DEFAULT_EMBED_MODEL = "text-embedding-v3"
DEFAULT_EMBED_DIM = 1024
DEFAULT_RERANK_MODEL = "gte-rerank-v2"


class SnapshotMissError(KeyError):
    """Raised when an offline snapshot lacks an exact bound entry or fails metadata validation."""


class Embedder(Protocol):
    def embed_documents(self, docs: list[PolicyDocument]) -> np.ndarray: ...
    def embed_query(self, query: str) -> np.ndarray: ...


class Reranker(Protocol):
    def rerank(
        self,
        query: str,
        candidates: list[PolicyDocument],
        *,
        top_n: int = 3,
    ) -> list[ScoredDoc]: ...


def load_dashscope_api_key(env_file: str | Path | None = None) -> str:
    """Load DASHSCOPE_API_KEY from environment or local .env without printing it."""
    env_val = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if env_val:
        return env_val
    path = Path(env_file) if env_file is not None else Path(".env")
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith("DASHSCOPE_API_KEY="):
                return stripped.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("DASHSCOPE_API_KEY not found in environment or .env")


def render_doc_input_text(doc: PolicyDocument) -> str:
    """Canonical full text sent to Embedding and Rerank APIs (title + newline + body)."""
    return f"{doc.title}\n{doc.body}"


def sent_text_sha256(doc: PolicyDocument) -> str:
    """SHA-256 of the exact text sent to remote models (binds BOTH title and body)."""
    return hashlib.sha256(render_doc_input_text(doc).encode("utf-8")).hexdigest()


def doc_embed_key(doc: PolicyDocument) -> str:
    return f"{doc.index_id}:{sent_text_sha256(doc)}"


def rerank_cache_key(query: str, candidates: list[PolicyDocument]) -> str:
    sig = ",".join(f"{d.index_id}:{sent_text_sha256(d)}" for d in candidates)
    return digest(query + "||" + sig)


def _post_with_retry(
    client: httpx.Client,
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, object],
    max_attempts: int = 3,
    retry_rate_limit: bool = False,
    deadline: float | None = None,
) -> tuple[httpx.Response, float]:
    """POST JSON with bounded retries on transient TLS/network blips."""
    last_exc: Exception | None = None
    t0 = time.perf_counter()
    for attempt in range(max_attempts):
        try:
            kwargs = {}
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("RAG deadline")
                kwargs["timeout"] = min(client.timeout.read, remaining)
            resp = client.post(url, headers=headers, json=payload, **kwargs)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if (
                resp.status_code >= 500 or (retry_rate_limit and resp.status_code == 429)
            ) and attempt + 1 < max_attempts:
                time.sleep(0.4 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp, elapsed_ms
        except httpx.TransportError as exc:
            last_exc = exc
            if attempt + 1 < max_attempts:
                time.sleep(0.4 * (attempt + 1))
                continue
            raise
    assert last_exc is not None
    raise last_exc


class DashScopeEmbedder:
    """Alibaba Cloud DashScope native text-embedding-v3 client (explicit dim + text_type)."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = DEFAULT_EMBED_MODEL,
        dimension: int = DEFAULT_EMBED_DIM,
        timeout: float = 4.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.dimension = dimension
        self.timeout = timeout
        self.last_latency_ms: float = 0.0
        self._client = httpx.Client(timeout=timeout)

    def close(self):
        self._client.close()

    def _call(self, texts: list[str], *, text_type: str) -> np.ndarray:
        resp, elapsed_ms = _post_with_retry(
            self._client,
            DASHSCOPE_EMBED_URL,
            max_attempts=2,
            retry_rate_limit=True,
            deadline=MODEL_DEADLINE.get(),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            payload={
                "model": self.model,
                "input": {"texts": texts},
                "parameters": {"dimension": self.dimension, "text_type": text_type},
            },
        )
        self.last_latency_ms = elapsed_ms
        items = sorted(resp.json()["output"]["embeddings"], key=lambda x: x["text_index"])
        if any(type(x["text_index"]) is not int or x["text_index"] != i for i, x in enumerate(items)):
            raise ValueError("Invalid embedding index")
        arr = np.asarray([item["embedding"] for item in items], dtype=np.float32)
        if arr.shape != (len(texts), self.dimension):
            raise ValueError(f"Unexpected embedding shape {arr.shape}")
        return checked(arr, arr.shape)

    def embed_documents(self, docs: list[PolicyDocument], *, batch_size: int = 10) -> np.ndarray:
        """Batch-embed documents (DashScope text-embedding-v3 caps batch size at 10)."""
        texts = [render_doc_input_text(d) for d in docs]
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        chunks = [
            self._call(texts[i : i + batch_size], text_type="document")
            for i in range(0, len(texts), batch_size)
        ]
        return np.vstack(chunks)

    def embed_query(self, query: str) -> np.ndarray:
        return self._call([query], text_type="query")[0]


class DashScopeReranker:
    """Alibaba Cloud DashScope gte-rerank-v2 client."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = DEFAULT_RERANK_MODEL,
        timeout: float = 4.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.last_latency_ms: float = 0.0
        self._client = httpx.Client(timeout=timeout)

    def close(self):
        self._client.close()

    def rerank(
        self,
        query: str,
        candidates: list[PolicyDocument],
        *,
        top_n: int = 3,
    ) -> list[ScoredDoc]:
        if not candidates:
            return []
        resp, elapsed_ms = _post_with_retry(
            self._client,
            DASHSCOPE_RERANK_URL,
            max_attempts=2,
            retry_rate_limit=True,
            deadline=MODEL_DEADLINE.get(),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            payload={
                "model": self.model,
                "input": {
                    "query": query,
                    "documents": [render_doc_input_text(d) for d in candidates],
                },
                "parameters": {"return_documents": False, "top_n": min(top_n, len(candidates))},
            },
        )
        self.last_latency_ms = elapsed_ms
        results = resp.json()["output"]["results"]
        return map_results(results, candidates, top_n)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def checked(data, shape):
    matrix = np.asarray(data, dtype=np.float32)
    if (
        matrix.shape != shape
        or not np.isfinite(matrix).all()
        or np.any(np.linalg.norm(matrix, axis=-1) == 0)
        or not np.isfinite(np.linalg.norm(matrix, axis=-1)).all()
    ):
        raise ValueError("Invalid vector shape or values")
    return matrix


def map_results(items, candidates, top_n):
    seen = set()
    scored = []
    for item in items:
        idx = item["index"]
        score = float(item["relevance_score"])
        if (
            type(idx) is not int
            or not 0 <= idx < len(candidates)
            or idx in seen
            or not np.isfinite(score)
        ):
            raise ValueError("Invalid rerank result")
        seen.add(idx)
        scored.append(ScoredDoc(candidates[idx], score, "rerank"))
    if len(seen) != min(len(candidates), top_n):
        raise ValueError("Incomplete rerank result")
    return sorted(scored, key=lambda x: (-x.score, x.doc.index_id))


META = dict(
    index_version="manual-paragraph-180-60-v1",
    embedding_model=DEFAULT_EMBED_MODEL,
    embedding_dimension=DEFAULT_EMBED_DIM,
    doc_text_type="document",
    query_text_type="query",
    rerank_model=DEFAULT_RERANK_MODEL,
)


def results_digest(key, results):
    return digest(key + json.dumps(results, sort_keys=True, separators=(",", ":")))


def vector_entry(key, values):
    return {"values": values.tolist(), "sha256": digest(key + values.astype("<f4").tobytes().hex())}


def read_vector(table, key, dim):
    try:
        entry = table[key]
        values = checked(entry["values"], (dim,))
        if vector_entry(key, values)["sha256"] != entry["sha256"]:
            raise ValueError("row changed")
        return values
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        raise SnapshotMissError("Missing or invalid vector row") from exc


class SnapshotEmbedder:
    def __init__(
        self, path, *, expected_model=DEFAULT_EMBED_MODEL, expected_dimension=DEFAULT_EMBED_DIM
    ):
        try:
            self.data = json.loads(Path(path).read_text(encoding="utf-8"))
            self.meta = self.data["metadata"]
            if self.meta != dict(
                META, embedding_model=expected_model, embedding_dimension=expected_dimension
            ):
                raise SnapshotMissError("Snapshot metadata mismatch")
            self.dimension = expected_dimension
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise SnapshotMissError("Missing or invalid snapshot metadata") from exc

    def embed_documents(self, docs):
        keys = [doc_embed_key(d) for d in docs]
        if keys != self.data.get("row_order"):
            raise SnapshotMissError("Index order or input hash changed")
        return np.stack(
            [read_vector(self.data.get("doc_embeddings", {}), k, self.dimension) for k in keys]
        )

    def embed_query(self, query):
        return read_vector(self.data.get("query_embeddings", {}), digest(query), self.dimension)


class SnapshotReranker:
    def __init__(self, path, *, expected_model=DEFAULT_RERANK_MODEL):
        self.data = path.data if isinstance(path, SnapshotEmbedder) else SnapshotEmbedder(path).data
        if self.data["metadata"]["rerank_model"] != expected_model:
            raise SnapshotMissError("Reranker model mismatch")

    def rerank(self, query, candidates, *, top_n=3):
        try:
            key = rerank_cache_key(query, candidates)
            entry = self.data["rerank_cache"][key]
            if entry["order"] != [doc_embed_key(d) for d in candidates]:
                raise ValueError("Candidate order mismatch")
            if entry["sha256"] != results_digest(key, entry["results"]):
                raise ValueError("Rerank results changed")
            return map_results(entry["results"], candidates, len(candidates))[:top_n]
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            raise SnapshotMissError("Missing or invalid rerank result") from exc

"""Concrete adapters for BGE-M3 embeddings, ChromaDB, BGE reranker, Gemini, and Groq."""

import math
import os
from typing import Any

import chromadb
import httpx
from google import genai
from sentence_transformers import CrossEncoder, SentenceTransformer

from viquad_rag.interfaces import QuotaExhaustedError


class BgeM3Embedder:
    """Local dense embedder backed by BAAI/bge-m3."""

    def __init__(self, model_name: str = "BAAI/bge-m3") -> None:
        self._model = SentenceTransformer(model_name)

    def embed_query(self, text: str) -> list[float]:
        vec = self._model.encode(text, normalize_embeddings=True)
        return vec.tolist()

    def embed_passages(
        self, texts: list[str], batch_size: int = 32
    ) -> list[list[float]]:
        vecs = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        return vecs.tolist()


class ChromaPassageStore:
    """Persistent ChromaDB store for deduplicated Passages."""

    def __init__(
        self,
        persist_dir: str = ".chroma",
        collection_name: str = "viquad_passages",
    ) -> None:
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def count(self) -> int:
        return self._collection.count()

    def upsert_passages(
        self,
        passages: list[dict],
        embeddings: list[list[float]],
        batch_size: int = 256,
    ) -> None:
        total = len(passages)
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch = passages[start:end]
            self._collection.upsert(
                ids=[p["passage_id"] for p in batch],
                embeddings=embeddings[start:end],
                documents=[p["context"] for p in batch],
                metadatas=[{"title": p["title"]} for p in batch],
            )

    def query(self, embedding: list[float], top_k: int = 5) -> list[dict]:
        res: Any = self._collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]
        out: list[dict] = []
        for pid, doc, meta, dist in zip(ids, docs, metas, dists):
            out.append(
                {
                    "passage_id": pid,
                    "title": (meta or {}).get("title", ""),
                    "context": doc,
                    "score": float(1.0 - dist),
                }
            )
        return out


def _is_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        token in msg
        for token in ("429", "resource_exhausted", "quota", "rate limit", "ratelimit")
    )


class BgeReranker:
    """Local multilingual cross-encoder reranker."""

    def __init__(
        self,
        model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        max_candidates: int = 20,
    ) -> None:
        self._model = CrossEncoder(model_name)
        self._max_candidates = max_candidates

    def rerank(self, query: str, passages: list[dict], top_k: int = 5) -> list[dict]:
        """Rerank up to max_candidates Passages and return top_k with sigmoid scores."""
        if not passages:
            return []
        candidates = passages[: self._max_candidates]
        pairs = [(query, f"{p.get('title', '')}\n{p['context']}") for p in candidates]
        raw_scores = self._model.predict(pairs)

        scored: list[dict] = []
        for p, raw in zip(candidates, raw_scores):
            prob = 1.0 / (1.0 + math.exp(-float(raw)))
            item = dict(p)
            item["score"] = float(prob)
            scored.append(item)

        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]


class GeminiLLMClient:
    """Gemini API client with automatic fallback between two Flash Lite models."""

    def __init__(
        self,
        model: str = "gemini-3.5-flash-lite",
        fallback_model: str | None = "gemini-3.1-flash-lite",
        api_key: str | None = None,
    ) -> None:
        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY environment variable is required")
        self._client = genai.Client(api_key=key)
        self._model = model
        self._fallback_model = fallback_model

    def generate(self, prompt: str) -> str:
        models = [self._model]
        if self._fallback_model and self._fallback_model != self._model:
            models.append(self._fallback_model)

        last_quota_exc: Exception | None = None
        for model_name in models:
            try:
                response = self._client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                return (response.text or "").strip()
            except Exception as exc:
                if _is_quota_error(exc):
                    last_quota_exc = exc
                    continue
                raise

        raise QuotaExhaustedError(
            "All configured Gemini models exceeded their quota."
        ) from last_quota_exc


class GroqLLMClient:
    """Groq OpenAI-compatible chat completions client with model fallback."""

    _ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(
        self,
        model: str = "openai/gpt-oss-120b",
        fallback_model: str | None = "openai/gpt-oss-20b",
        api_key: str | None = None,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        key = api_key or os.environ.get("GROQ_API_KEY")
        if not key:
            raise ValueError("GROQ_API_KEY environment variable is required")
        self._api_key = key
        self._model = model
        self._fallback_model = fallback_model
        self._timeout = timeout
        self._transport = transport

    def generate(self, prompt: str) -> str:
        models = [self._model]
        if self._fallback_model and self._fallback_model != self._model:
            models.append(self._fallback_model)

        last_quota_exc: Exception | None = None
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
            for model_name in models:
                try:
                    resp = client.post(
                        self._ENDPOINT,
                        headers=headers,
                        json={
                            "model": model_name,
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0.0,
                        },
                    )
                    if resp.status_code == 429:
                        resp.raise_for_status()
                    resp.raise_for_status()
                    data = resp.json()
                    return (
                        data["choices"][0]["message"]["content"] or ""
                    ).strip()
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code == 429 or _is_quota_error(exc):
                        last_quota_exc = exc
                        continue
                    raise

        raise QuotaExhaustedError(
            "All configured Groq models exceeded their quota."
        ) from last_quota_exc

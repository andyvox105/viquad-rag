"""Concrete adapters for BGE-M3 embeddings, ChromaDB, and Gemini."""

import os
from typing import Any

import chromadb
from google import genai
from sentence_transformers import SentenceTransformer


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


class GeminiLLMClient:
    """Gemini API client using google-genai (reads GEMINI_API_KEY)."""

    def __init__(
        self,
        model: str = "gemini-3.5-flash-lite",
        api_key: str | None = None,
    ) -> None:
        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY environment variable is required")
        self._client = genai.Client(api_key=key)
        self._model = model

    def generate(self, prompt: str) -> str:
        response = self._client.models.generate_content(
            model=self._model,
            contents=prompt,
        )
        return (response.text or "").strip()

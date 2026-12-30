"""Startup helpers to hydrate ChromaDB and BM25 index from passages.jsonl."""

import json
from pathlib import Path

from viquad_rag.adapters import ChromaPassageStore
from viquad_rag.interfaces import Embedder
from viquad_rag.retrieval import BM25PassageIndex


def load_passages(passages_path: str | Path = "data/passages.jsonl") -> list[dict]:
    """Load deduplicated Passages from JSONL."""
    path = Path(passages_path)
    if not path.exists():
        raise FileNotFoundError(f"Passages file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def ensure_chroma_ready(
    embedder: Embedder,
    passages_path: str | Path = "data/passages.jsonl",
    persist_dir: str = ".chroma",
    collection_name: str = "viquad_passages",
    batch_size: int = 32,
) -> tuple[ChromaPassageStore, list[dict]]:
    """Return a populated ChromaPassageStore, indexing Passages on first startup if empty."""
    passages = load_passages(passages_path)
    store = ChromaPassageStore(persist_dir=persist_dir, collection_name=collection_name)
    if store.count == 0 and passages:
        texts = [f"{p.get('title', '')}\n{p['context']}" for p in passages]
        embeddings = embedder.embed_passages(texts, batch_size=batch_size)
        store.upsert_passages(passages, embeddings)
    return store, passages


def load_bm25_index(passages: list[dict]) -> BM25PassageIndex:
    """Build an in-memory BM25 index from loaded Passages."""
    return BM25PassageIndex(passages)

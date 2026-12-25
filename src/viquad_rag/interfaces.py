"""Protocols and domain errors for injectable RAG dependencies."""

from typing import Protocol


class QuotaExhaustedError(RuntimeError):
    """Raised when both primary and fallback LLM models exceed quota."""


class Embedder(Protocol):
    """Encodes text into a dense float vector."""

    def embed_query(self, text: str) -> list[float]: ...

    def embed_passages(self, texts: list[str], batch_size: int = 32) -> list[list[float]]: ...


class PassageStore(Protocol):
    """Stores and retrieves deduplicated Passages by dense embedding."""

    def query(self, embedding: list[float], top_k: int = 5) -> list[dict]: ...


class SparseRetriever(Protocol):
    """Retrieves deduplicated Passages using lexical/BM25 matching."""

    def query(self, text: str, top_k: int = 5) -> list[dict]: ...


class Reranker(Protocol):
    """Reranks candidate Passages for a query."""

    def rerank(self, query: str, passages: list[dict], top_k: int = 5) -> list[dict]: ...


class LLMClient(Protocol):
    """Generates text given a prompt."""

    def generate(self, prompt: str) -> str: ...

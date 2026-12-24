"""Protocols for injectable RAG dependencies (kept outside Burr State)."""

from typing import Protocol


class Embedder(Protocol):
    """Encodes text into a dense float vector."""

    def embed_query(self, text: str) -> list[float]: ...

    def embed_passages(self, texts: list[str], batch_size: int = 32) -> list[list[float]]: ...


class PassageStore(Protocol):
    """Stores and retrieves deduplicated Passages."""

    def query(self, embedding: list[float], top_k: int = 5) -> list[dict]: ...


class LLMClient(Protocol):
    """Generates an answer given a question and retrieved Passages."""

    def generate(self, prompt: str) -> str: ...

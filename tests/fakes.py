"""Offline fake implementations for unit and integration tests."""

from viquad_rag.interfaces import QuotaExhaustedError


class FakeEmbedder:
    """Deterministic embedder returning fixed-dimension vectors."""

    def __init__(self, vector: list[float] | None = None) -> None:
        self._vector = vector or [0.1, 0.2, 0.3]

    def embed_query(self, text: str) -> list[float]:
        return list(self._vector)

    def embed_passages(
        self, texts: list[str], batch_size: int = 32
    ) -> list[list[float]]:
        return [list(self._vector) for _ in texts]


class FakePassageStore:
    """In-memory PassageStore returning configured Passages."""

    def __init__(self, passages: list[dict] | None = None) -> None:
        self._passages = passages or []

    def query(self, embedding: list[float], top_k: int = 5) -> list[dict]:
        return [dict(p) for p in self._passages[:top_k]]


class FakeSparseRetriever:
    """In-memory SparseRetriever returning configured Passages."""

    def __init__(self, passages: list[dict] | None = None) -> None:
        self._passages = passages or []
        self.queries: list[str] = []

    def query(self, text: str, top_k: int = 5) -> list[dict]:
        self.queries.append(text)
        return [dict(p) for p in self._passages[:top_k]]


class FakeReranker:
    """Deterministic Reranker that assigns configured scores and records input size."""

    def __init__(self, scores: list[float] | None = None) -> None:
        self._scores = scores
        self.last_candidate_count: int = 0

    def rerank(self, query: str, passages: list[dict], top_k: int = 5) -> list[dict]:
        self.last_candidate_count = len(passages)
        out: list[dict] = []
        for idx, p in enumerate(passages):
            item = dict(p)
            if self._scores is not None and idx < len(self._scores):
                item["score"] = float(self._scores[idx])
            out.append(item)
        out.sort(key=lambda x: x["score"], reverse=True)
        return out[:top_k]


class FakeLLMClient:
    """Deterministic LLMClient supporting scripted replies or quota exhaustion."""

    def __init__(
        self,
        reply: str | list[str] = "Câu trả lời giả [id=p1].",
        raise_quota: bool = False,
    ) -> None:
        self._replies = [reply] if isinstance(reply, str) else list(reply)
        self._raise_quota = raise_quota
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if self._raise_quota:
            raise QuotaExhaustedError("Fake quota exceeded")
        idx = min(len(self.prompts) - 1, len(self._replies) - 1)
        return self._replies[idx]

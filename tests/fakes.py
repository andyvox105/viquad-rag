"""Offline fake implementations for unit and integration tests."""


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
        return self._passages[:top_k]


class FakeLLMClient:
    """Deterministic LLMClient recording prompts and returning a fixed reply."""

    def __init__(self, reply: str = "Câu trả lời giả [id=p1].") -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.reply

"""Tests for local language detection, BM25, RRF, and Gemini fallback."""

from types import SimpleNamespace

import pytest

from viquad_rag.adapters import GeminiLLMClient
from viquad_rag.interfaces import QuotaExhaustedError
from viquad_rag.retrieval import (
    BM25PassageIndex,
    detect_language_local,
    reciprocal_rank_fusion,
)


def test_detect_language_local():
    assert detect_language_local("Thủ đô của Việt Nam là gì?") == "vi"
    # Very short (< 4 words) defaults to Vietnamese.
    assert detect_language_local("Paris France?") == "vi"
    assert detect_language_local("What is the capital of Vietnam?") == "en"


def test_bm25_and_rrf():
    passages = [
        {"passage_id": "p1", "title": "Hà Nội", "context": "Hà Nội là thủ đô của Việt Nam."},
        {"passage_id": "p2", "title": "Sài Gòn", "context": "Thành phố Hồ Chí Minh là trung tâm kinh tế."},
        {"passage_id": "p3", "title": "Huế", "context": "Huế nằm bên sông Hương."},
    ]
    bm25 = BM25PassageIndex(passages)
    sparse = bm25.query("thủ đô Việt Nam", top_k=2)
    assert sparse[0]["passage_id"] == "p1"

    dense = [
        {"passage_id": "p2", "title": "Sài Gòn", "context": passages[1]["context"], "score": 0.8},
        {"passage_id": "p1", "title": "Hà Nội", "context": passages[0]["context"], "score": 0.75},
    ]
    fused = reciprocal_rank_fusion([dense, sparse], top_k=2)
    assert len(fused) == 2
    assert {p["passage_id"] for p in fused} == {"p1", "p2"}


def test_gemini_fallback_on_quota_error():
    calls: list[str] = []

    class FakeModels:
        def generate_content(self, model: str, contents: str):
            calls.append(model)
            if model == "gemini-3.5-flash-lite":
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            return SimpleNamespace(text="Fallback OK")

    client = GeminiLLMClient.__new__(GeminiLLMClient)
    client._client = SimpleNamespace(models=FakeModels())
    client._model = "gemini-3.5-flash-lite"
    client._fallback_model = "gemini-3.1-flash-lite"

    assert client.generate("hello") == "Fallback OK"
    assert calls == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]


def test_gemini_raises_quota_exhausted_when_both_fail():
    class Always429Models:
        def generate_content(self, model: str, contents: str):
            raise RuntimeError("429 RESOURCE_EXHAUSTED")

    client = GeminiLLMClient.__new__(GeminiLLMClient)
    client._client = SimpleNamespace(models=Always429Models())
    client._model = "gemini-3.5-flash-lite"
    client._fallback_model = "gemini-3.1-flash-lite"

    with pytest.raises(QuotaExhaustedError):
        client.generate("hello")

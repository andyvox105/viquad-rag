"""Unit and integration tests for M4 LatencyMetricsHook and sub-step tracing."""

import json

from tests.fakes import (
    FakeEmbedder,
    FakeLLMClient,
    FakePassageStore,
    FakeReranker,
    FakeSparseRetriever,
)
from viquad_rag.app import build_app, extract_anonymous_metadata
from viquad_rag.hooks import LatencyMetricsHook


def _passages() -> list[dict]:
    return [
        {
            "passage_id": f"p{i}",
            "title": f"Tiêu đề {i}",
            "context": f"Nội dung đoạn văn {i}.",
            "score": 0.9 - i * 0.05,
        }
        for i in range(1, 4)
    ]


def test_latency_metrics_hook_records_actions_and_sequential_spans():
    hook = LatencyMetricsHook()
    passages = _passages()
    app = build_app(
        embedder=FakeEmbedder([0.2, 0.8]),
        store=FakePassageStore(passages),
        sparse_retriever=FakeSparseRetriever(passages),
        reranker=FakeReranker(scores=[0.9, 0.4, 0.2]),
        llm=FakeLLMClient(reply="Hà Nội [id=p1]."),
        use_reranker=True,
        parallel_retrieval=False,
        mode="public",
        hooks=[hook],
    )
    action_obj, _, state = app.run(
        halt_after=["generate_answer", "abstain_with_hint"],
        inputs={"question": "Thủ đô của Việt Nam là gì?"},
    )
    assert action_obj.name == "generate_answer"

    action_names = [entry["action"] for entry in hook.action_timings]
    assert action_names == [
        "detect_language",
        "embed_query",
        "retrieve_hybrid",
        "rerank",
        "generate_answer",
    ]
    assert all(entry["duration_ms"] >= 0.0 and not entry["failed"] for entry in hook.action_timings)

    span_names = [entry["span"] for entry in hook.span_timings]
    assert span_names == ["embed", "dense_search", "bm25_search", "rrf_fusion", "rerank"]

    summary = hook.summarize()
    assert summary["actions"]["retrieve_hybrid"]["count"] == 1
    assert summary["spans"]["dense_search"]["count"] == 1

    meta = extract_anonymous_metadata(action_names, state, latency_ms=12.3, metrics_hook=hook)
    serialized = json.dumps(meta, ensure_ascii=False)
    assert "Thủ đô của Việt Nam" not in serialized
    assert len(meta["action_timings"]) == 5
    assert len(meta["span_timings"]) == 5


def test_latency_metrics_hook_records_parallel_span_and_reset():
    hook = LatencyMetricsHook()
    passages = _passages()
    app = build_app(
        embedder=FakeEmbedder([0.2, 0.8]),
        store=FakePassageStore(passages),
        sparse_retriever=FakeSparseRetriever(passages),
        llm=FakeLLMClient(reply="Hà Nội [id=p1]."),
        use_reranker=False,
        parallel_retrieval=True,
        high_threshold=0.01,
        mode="local",
        hooks=[hook],
    )
    app.run(
        halt_after=["generate_answer", "abstain_with_hint"],
        inputs={"question": "Thủ đô của Việt Nam là gì?"},
    )

    span_names = [entry["span"] for entry in hook.span_timings]
    assert span_names == ["embed", "parallel_dense_bm25", "rrf_fusion"]

    hook.reset()
    assert hook.action_timings == []
    assert hook.span_timings == []

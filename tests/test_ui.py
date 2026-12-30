"""Unit tests for Gradio UI construction and formatting helpers."""

from tests.fakes import FakeEmbedder, FakeLLMClient, FakePassageStore
from viquad_rag.ui import _format_passages_md, _format_trace_rows, create_demo


def test_create_demo_builds_gradio_blocks_offline() -> None:
    demo = create_demo(
        embedder=FakeEmbedder(),
        store=FakePassageStore([]),
        llm=FakeLLMClient(["ok"]),
        use_reranker=False,
    )
    assert demo is not None


def test_format_passages_and_trace_rows() -> None:
    abst_md = _format_passages_md(
        {
            "abstained": True,
            "top_score": 0.25,
            "hint_passage": {
                "passage_id": "p1",
                "title": "Hà Nội",
                "context": "Nội dung mẫu.",
            },
        }
    )
    assert "Abstention" in abst_md
    assert "p1" in abst_md

    rows = _format_trace_rows(
        {
            "action_timings": [{"action": "detect_language", "latency_ms": 0.12}],
            "latency_ms": 12.34,
        }
    )
    assert rows == [["detect_language", 0.12], ["TOTAL (e2e)", 12.34]]

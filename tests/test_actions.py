"""Unit tests for M1 Burr Actions and conditional transition graph."""

import httpx
import pytest
from burr.core import State

from tests.fakes import (
    FakeEmbedder,
    FakeLLMClient,
    FakePassageStore,
    FakeReranker,
    FakeSparseRetriever,
)
from viquad_rag.actions import (
    OUT_OF_QUOTA_VI,
    abstain_with_hint,
    detect_language,
    embed_query,
    generate_answer,
    grade_with_llm,
    rerank,
    retrieve_hybrid,
    rewrite_query,
)
from viquad_rag.app import build_app


def _sample_passages(count: int = 3, score: float = 0.9) -> list[dict]:
    return [
        {
            "passage_id": f"p{i}",
            "title": f"Tiêu đề {i}",
            "context": f"Nội dung đoạn văn {i}.",
            "score": score - i * 0.05,
        }
        for i in range(1, count + 1)
    ]


def test_detect_language_action_vi_and_en():
    _, out_vi = detect_language(State({"question": "Thủ đô của Việt Nam là gì?"}))
    assert out_vi["language"] == "vi"

    _, out_en = detect_language(State({"question": "What is the capital of Vietnam?"}))
    assert out_en["language"] == "en"


def test_rewrite_query_action_increments_calls():
    llm = FakeLLMClient(reply="Thủ đô Việt Nam")
    in_state = State(
        {"question": "What is the capital of Vietnam?", "language": "en", "llm_calls": 0}
    )
    result, out_state = rewrite_query(in_state, llm=llm)
    assert result["retrieval_query"] == "Thủ đô Việt Nam"
    assert out_state["llm_calls"] == 1
    assert out_state["quota_exhausted"] is False


def test_embed_query_uses_retrieval_query():
    embedder = FakeEmbedder(vector=[0.5, -0.5, 0.25])
    in_state = State({"question": "English question", "retrieval_query": "Câu hỏi tiếng Việt"})
    result, out_state = embed_query(in_state, embedder=embedder)
    assert result["query_embedding"] == [0.5, -0.5, 0.25]
    assert out_state["retrieval_query"] == "Câu hỏi tiếng Việt"


def test_retrieve_hybrid_and_rerank_cap_at_20():
    many_passages = _sample_passages(count=25, score=0.9)
    store = FakePassageStore(many_passages)
    sparse = FakeSparseRetriever(many_passages)
    reranker = FakeReranker(scores=[0.95, 0.85, 0.75, 0.65, 0.55])

    _, ret_state = retrieve_hybrid(
        State({"question": "q", "retrieval_query": "q", "query_embedding": [0.1]}),
        store=store,
        sparse_retriever=sparse,
        candidate_k=20,
        top_k=5,
        use_reranker=True,
    )
    assert len(ret_state["retrieved_passages"]) == 20

    _, rerank_state = rerank(ret_state, reranker=reranker, top_k=5, max_candidates=20)
    assert reranker.last_candidate_count == 20
    assert len(rerank_state["retrieved_passages"]) == 5
    assert rerank_state["top_score"] == 0.95


def test_grade_with_llm_and_abstain_with_hint():
    llm = FakeLLMClient(reply="IRRELEVANT")
    in_state = State(
        {"question": "Câu hỏi?", "retrieved_passages": _sample_passages(2, 0.5), "llm_calls": 0}
    )
    _, graded = grade_with_llm(in_state, llm=llm)
    assert graded["grade_passed"] is False
    assert graded["llm_calls"] == 1

    _, abstained = abstain_with_hint(
        State({"language": "vi", "retrieved_passages": _sample_passages(2, 0.5), "quota_exhausted": False})
    )
    assert abstained["abstained"] is True
    assert abstained["hint_passage"]["passage_id"] == "p1"
    assert "p1" in abstained["answer"]


def test_graph_vi_high_score_skips_rewrite_and_answers():
    app = build_app(
        embedder=FakeEmbedder([0.2, 0.8]),
        store=FakePassageStore(_sample_passages(3, score=0.9)),
        llm=FakeLLMClient("Hà Nội là thủ đô [id=p1]."),
        sparse_retriever=FakeSparseRetriever(_sample_passages(3, score=0.9)),
        reranker=FakeReranker(scores=[0.92, 0.5, 0.2]),
        use_reranker=True,
        high_threshold=0.65,
        low_threshold=0.35,
    )
    action_obj, _, state = app.run(
        halt_after=["generate_answer", "abstain_with_hint"],
        inputs={"question": "Thủ đô của Việt Nam là gì?"},
    )
    assert action_obj.name == "generate_answer"
    assert state["language"] == "vi"
    assert state["abstained"] is False
    assert state["llm_calls"] == 1


def test_generate_answer_honors_abstain_prefix():
    app = build_app(
        embedder=FakeEmbedder([0.2, 0.8]),
        store=FakePassageStore(_sample_passages(3, score=0.9)),
        llm=FakeLLMClient("[ABSTAIN] Đoạn văn không đề cập đến năm 1999."),
        sparse_retriever=FakeSparseRetriever(_sample_passages(3, score=0.9)),
        reranker=FakeReranker(scores=[0.92, 0.5, 0.2]),
        use_reranker=True,
        high_threshold=0.65,
        low_threshold=0.35,
    )
    action_obj, _, state = app.run(
        halt_after=["generate_answer", "abstain_with_hint"],
        inputs={"question": "Sự kiện này diễn ra năm 1999 phải không?"},
    )
    assert action_obj.name == "generate_answer"
    assert state["abstained"] is True
    assert not state["answer"].startswith("[ABSTAIN]")
    assert state["cited_passage_ids"] == ["p1"]


def test_graph_low_score_abstains_with_zero_llm_calls():
    llm = FakeLLMClient("Should not be called")
    app = build_app(
        embedder=FakeEmbedder([0.2, 0.8]),
        store=FakePassageStore(_sample_passages(3, score=0.1)),
        llm=llm,
        reranker=FakeReranker(scores=[0.15, 0.1, 0.05]),
        use_reranker=True,
        high_threshold=0.65,
        low_threshold=0.35,
    )
    action_obj, _, state = app.run(
        halt_after=["generate_answer", "abstain_with_hint"],
        inputs={"question": "Câu hỏi không có trong kho tri thức?"},
    )
    assert action_obj.name == "abstain_with_hint"
    assert state["abstained"] is True
    assert state["llm_calls"] == 0
    assert len(llm.prompts) == 0


def test_graph_middle_band_grades_and_abstains_within_budget():
    llm = FakeLLMClient(reply="IRRELEVANT")
    app = build_app(
        embedder=FakeEmbedder([0.2, 0.8]),
        store=FakePassageStore(_sample_passages(3, score=0.5)),
        llm=llm,
        reranker=FakeReranker(scores=[0.5, 0.4, 0.3]),
        use_reranker=True,
        high_threshold=0.65,
        low_threshold=0.35,
    )
    action_obj, _, state = app.run(
        halt_after=["generate_answer", "abstain_with_hint"],
        inputs={"question": "Câu hỏi nằm ở vùng điểm giữa?"},
    )
    assert action_obj.name == "abstain_with_hint"
    assert state["abstained"] is True
    assert state["llm_calls"] == 1


def test_graph_english_rewrites_and_respects_budget():
    llm = FakeLLMClient(reply=["Sông Hồng chảy qua đâu?", "The Red River flows through Hanoi [id=p1]."])
    app = build_app(
        embedder=FakeEmbedder([0.2, 0.8]),
        store=FakePassageStore(_sample_passages(3, score=0.9)),
        llm=llm,
        reranker=FakeReranker(scores=[0.88, 0.4, 0.2]),
        use_reranker=True,
        high_threshold=0.65,
        low_threshold=0.35,
        max_llm_calls=2,
    )
    action_obj, _, state = app.run(
        halt_after=["generate_answer", "abstain_with_hint"],
        inputs={"question": "Where does the Red River flow?"},
    )
    assert action_obj.name == "generate_answer"
    assert state["language"] == "en"
    assert state["retrieval_query"] == "Sông Hồng chảy qua đâu?"
    assert state["llm_calls"] == 2
    assert state["abstained"] is False


def test_graph_quota_exhausted_returns_friendly_message():
    llm = FakeLLMClient(raise_quota=True)
    app = build_app(
        embedder=FakeEmbedder([0.2, 0.8]),
        store=FakePassageStore(_sample_passages(3, score=0.9)),
        llm=llm,
        reranker=FakeReranker(scores=[0.9, 0.4, 0.2]),
        use_reranker=True,
        high_threshold=0.65,
        low_threshold=0.35,
    )
    action_obj, _, state = app.run(
        halt_after=["generate_answer", "abstain_with_hint"],
        inputs={"question": "Thủ đô của Việt Nam là gì?"},
    )
    assert action_obj.name == "generate_answer"
    assert state["quota_exhausted"] is True
    assert state["abstained"] is True
    assert state["answer"] == OUT_OF_QUOTA_VI


def test_build_app_writes_local_trace_when_tracking_enabled(tmp_path):
    app = build_app(
        embedder=FakeEmbedder([0.2, 0.8]),
        store=FakePassageStore(_sample_passages(3, score=0.9)),
        llm=FakeLLMClient(reply="Hà Nội [p1]."),
        reranker=FakeReranker(scores=[0.9, 0.4, 0.2]),
        use_reranker=True,
        mode="local",
        enable_tracking=True,
        tracking_project="viquad-rag-test",
        tracking_dir=str(tmp_path),
        app_id="trace-enabled-1",
    )
    action_obj, _, _ = app.run(
        halt_after=["generate_answer", "abstain_with_hint"],
        inputs={"question": "Thủ đô của Việt Nam là gì?"},
    )
    assert action_obj.name == "generate_answer"
    assert (tmp_path / "viquad-rag-test" / "trace-enabled-1").exists()


def test_build_app_writes_nothing_when_tracking_disabled(tmp_path):
    app = build_app(
        embedder=FakeEmbedder([0.2, 0.8]),
        store=FakePassageStore(_sample_passages(3, score=0.9)),
        llm=FakeLLMClient(reply="Hà Nội [p1]."),
        reranker=FakeReranker(scores=[0.9, 0.4, 0.2]),
        use_reranker=True,
        enable_tracking=False,
        tracking_project="viquad-rag-test",
        tracking_dir=str(tmp_path),
        app_id="trace-disabled-1",
    )
    action_obj, _, _ = app.run(
        halt_after=["generate_answer", "abstain_with_hint"],
        inputs={"question": "Thủ đô của Việt Nam là gì?"},
    )
    assert action_obj.name == "generate_answer"
    assert list(tmp_path.iterdir()) == []


def test_retrieve_hybrid_parallel_matches_sequential():
    dense_passages = [
        {"passage_id": "p1", "title": "T1", "context": "C1", "score": 0.9},
        {"passage_id": "p2", "title": "T2", "context": "C2", "score": 0.7},
    ]
    sparse_passages = [
        {"passage_id": "p2", "title": "T2", "context": "C2", "score": 4.2},
        {"passage_id": "p3", "title": "T3", "context": "C3", "score": 3.1},
    ]
    state = State({"question": "C2 là gì?", "retrieval_query": "C2 là gì?", "query_embedding": [0.1, 0.9]})
    store = FakePassageStore(dense_passages)
    sparse = FakeSparseRetriever(sparse_passages)

    _, seq_state = retrieve_hybrid(
        state,
        store=store,
        sparse_retriever=sparse,
        candidate_k=5,
        top_k=3,
        use_reranker=False,
        parallel_retrieval=False,
    )
    _, par_state = retrieve_hybrid(
        state,
        store=store,
        sparse_retriever=sparse,
        candidate_k=5,
        top_k=3,
        use_reranker=False,
        parallel_retrieval=True,
    )
    assert seq_state["retrieved_passages"] == par_state["retrieved_passages"]
    assert seq_state["top_score"] == par_state["top_score"]


def test_groq_llm_client_success_and_fallback():
    from viquad_rag.adapters import GroqLLMClient
    from viquad_rag.interfaces import QuotaExhaustedError

    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        body = json.loads(request.content.decode("utf-8"))
        calls.append(body["model"])
        if body["model"] == "openai/gpt-oss-120b":
            return httpx.Response(429, json={"error": "rate_limit"})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "YES"}}]},
        )

    client = GroqLLMClient(
        api_key="test-key",
        transport=httpx.MockTransport(handler),
    )
    assert client.generate("grade this") == "YES"
    assert calls == ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]

    def always_429(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": "rate_limit"})

    exhausted_client = GroqLLMClient(
        api_key="test-key",
        transport=httpx.MockTransport(always_429),
    )
    with pytest.raises(QuotaExhaustedError):
        exhausted_client.generate("grade this")


def test_build_app_public_mode_rejects_tracking_and_persistence(tmp_path):
    from viquad_rag.app import build_app

    base_kwargs = dict(
        embedder=FakeEmbedder([0.2, 0.8]),
        store=FakePassageStore(_sample_passages(2, score=0.9)),
        llm=FakeLLMClient(reply="Hà Nội [p1]."),
    )

    with pytest.raises(ValueError, match="Public mode"):
        build_app(**base_kwargs, mode="public", enable_tracking=True)

    with pytest.raises(ValueError, match="Public mode"):
        build_app(
            **base_kwargs,
            mode="public",
            enable_persistence=True,
            persister_db_path=str(tmp_path / "state.db"),
        )

    with pytest.raises(ValueError, match="Public mode"):
        build_app(
            **base_kwargs,
            mode="public",
            resume=True,
            app_id="s1",
        )


def test_public_mode_persists_nothing_and_extracts_anonymous_metadata(tmp_path):
    from viquad_rag.app import build_app, extract_anonymous_metadata

    secret_question = "Thủ đô của Việt Nam là gì?"
    app = build_app(
        embedder=FakeEmbedder([0.2, 0.8]),
        store=FakePassageStore(_sample_passages(3, score=0.9)),
        llm=FakeLLMClient(reply="Hà Nội [p1]."),
        reranker=FakeReranker(scores=[0.9, 0.4, 0.2]),
        use_reranker=True,
        mode="public",
        tracking_dir=str(tmp_path / "tracking"),
        persister_db_path=str(tmp_path / "state.db"),
        app_id="public-session-1",
    )
    actions_taken: list[str] = []
    for action_obj, _, state in app.iterate(
        halt_after=["generate_answer", "abstain_with_hint"],
        inputs={"question": secret_question},
    ):
        actions_taken.append(action_obj.name)

    assert list(tmp_path.iterdir()) == []
    meta = extract_anonymous_metadata(actions_taken, state, latency_ms=123.456)
    assert meta == {
        "actions_taken": [
            "detect_language",
            "embed_query",
            "retrieve_hybrid",
            "rerank",
            "generate_answer",
        ],
        "abstained": False,
        "language": "vi",
        "llm_calls": 1,
        "quota_exhausted": False,
        "latency_ms": 123.46,
    }
    serialized = str(meta)
    assert secret_question not in serialized
    assert "Hà Nội" not in serialized


def test_local_persistence_crash_and_resume(tmp_path):
    from viquad_rag.app import build_app

    class CountingEmbedder(FakeEmbedder):
        def __init__(self, vec):
            super().__init__(vec)
            self.calls = 0

        def embed_query(self, text: str) -> list[float]:
            self.calls += 1
            return super().embed_query(text)

    class CountingStore(FakePassageStore):
        def __init__(self, passages):
            super().__init__(passages)
            self.calls = 0

        def query(self, embedding: list[float], top_k: int = 5):
            self.calls += 1
            return super().query(embedding, top_k=top_k)

    class CrashingLLM:
        def generate(self, prompt: str) -> str:
            raise RuntimeError("Simulated mid-run crash")

    db_path = tmp_path / "burr" / "state.db"
    embedder = CountingEmbedder([0.2, 0.8])
    store = CountingStore(_sample_passages(3, score=0.9))
    reranker = FakeReranker(scores=[0.9, 0.4, 0.2])

    app1 = build_app(
        embedder=embedder,
        store=store,
        llm=CrashingLLM(),
        reranker=reranker,
        use_reranker=True,
        mode="local",
        enable_persistence=True,
        persister_db_path=str(db_path),
        app_id="session-crash-1",
    )
    with pytest.raises(RuntimeError, match="Simulated mid-run crash"):
        app1.run(
            halt_after=["generate_answer", "abstain_with_hint"],
            inputs={"question": "Thủ đô của Việt Nam là gì?"},
        )

    assert db_path.exists()
    assert embedder.calls == 1
    assert store.calls == 1

    app2 = build_app(
        embedder=embedder,
        store=store,
        llm=FakeLLMClient(reply="Hà Nội [p1]."),
        reranker=reranker,
        use_reranker=True,
        mode="local",
        enable_persistence=True,
        persister_db_path=str(db_path),
        resume=True,
        app_id="session-crash-1",
    )
    action_obj, _, resumed_state = app2.run(
        halt_after=["generate_answer", "abstain_with_hint"],
    )

    assert action_obj.name == "generate_answer"
    assert resumed_state["answer"] == "Hà Nội [p1]."
    assert resumed_state["cited_passage_ids"] == ["p1", "p2", "p3"]
    assert embedder.calls == 1
    assert store.calls == 1

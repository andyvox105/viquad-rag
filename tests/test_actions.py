"""Unit tests for individual Burr Actions and linear graph integration."""

from burr.core import State

from tests.fakes import FakeEmbedder, FakeLLMClient, FakePassageStore
from viquad_rag.actions import embed_query, generate_answer, retrieve
from viquad_rag.app import build_app


def test_embed_query_action():
    embedder = FakeEmbedder(vector=[0.5, -0.5, 0.25])
    in_state = State({"question": "Thủ đô của Việt Nam là gì?"})

    result, out_state = embed_query(in_state, embedder=embedder)

    assert result["query_embedding"] == [0.5, -0.5, 0.25]
    assert out_state["query_embedding"] == [0.5, -0.5, 0.25]


def test_retrieve_action_respects_top_k():
    passages = [
        {"passage_id": "p1", "title": "Hà Nội", "context": "Hà Nội là thủ đô.", "score": 0.9},
        {"passage_id": "p2", "title": "Huế", "context": "Huế từng là kinh đô.", "score": 0.7},
        {"passage_id": "p3", "title": "Đà Nẵng", "context": "Thành phố biển.", "score": 0.5},
    ]
    store = FakePassageStore(passages=passages)
    in_state = State({"query_embedding": [0.1, 0.2, 0.3]})

    result, out_state = retrieve(in_state, store=store, top_k=2)

    assert len(result["retrieved_passages"]) == 2
    assert [p["passage_id"] for p in out_state["retrieved_passages"]] == ["p1", "p2"]


def test_generate_answer_action_updates_citations_and_call_count():
    llm = FakeLLMClient(reply="Hà Nội là thủ đô [id=p1].")
    in_state = State(
        {
            "question": "Thủ đô của Việt Nam là gì?",
            "retrieved_passages": [
                {"passage_id": "p1", "title": "Hà Nội", "context": "Hà Nội là thủ đô.", "score": 0.9}
            ],
            "llm_calls": 0,
        }
    )

    result, out_state = generate_answer(in_state, llm=llm)

    assert result["answer"] == "Hà Nội là thủ đô [id=p1]."
    assert out_state["cited_passage_ids"] == ["p1"]
    assert out_state["llm_calls"] == 1
    assert len(llm.prompts) == 1
    assert "Hà Nội là thủ đô." in llm.prompts[0]


def test_linear_app_end_to_end_with_fakes():
    embedder = FakeEmbedder([0.2, 0.8])
    store = FakePassageStore(
        [
            {"passage_id": "p1", "title": "Sông Hồng", "context": "Sông Hồng chảy qua Hà Nội.", "score": 0.88}
        ]
    )
    llm = FakeLLMClient("Sông Hồng chảy qua Hà Nội [id=p1].")

    app = build_app(embedder=embedder, store=store, llm=llm, top_k=5)
    action_obj, result, state = app.run(
        halt_after=["generate_answer"],
        inputs={"question": "Sông Hồng chảy qua đâu?"},
    )
    assert action_obj.name == "generate_answer"
    assert state["question"] == "Sông Hồng chảy qua đâu?"
    assert state["llm_calls"] == 1
    assert state["cited_passage_ids"] == ["p1"]
    assert "Sông Hồng chảy qua đâu?" in llm.prompts[0]

"""Burr application builder for the M1 branching RAG pipeline."""

from burr.core import Application, ApplicationBuilder, default, expr, when
from burr.tracking import LocalTrackingClient

from viquad_rag.actions import (
    abstain_with_hint,
    detect_language,
    embed_query,
    generate_answer,
    grade_with_llm,
    rerank,
    retrieve_hybrid,
    rewrite_query,
)
from viquad_rag.interfaces import (
    Embedder,
    LLMClient,
    PassageStore,
    Reranker,
    SparseRetriever,
)


def build_app(
    embedder: Embedder,
    store: PassageStore,
    llm: LLMClient,
    sparse_retriever: SparseRetriever | None = None,
    reranker: Reranker | None = None,
    use_reranker: bool = True,
    candidate_k: int = 20,
    top_k: int = 5,
    high_threshold: float = 0.65,
    low_threshold: float = 0.35,
    max_llm_calls: int = 2,
    enable_tracking: bool = False,
    tracking_project: str = "viquad-rag",
    tracking_dir: str = "~/.burr",
    app_id: str | None = None,
    partition_key: str | None = None,
) -> Application:
    """Build the M1 branching Burr application with bound dependencies."""
    reranker_active = bool(use_reranker and reranker is not None)

    actions_map = {
        "detect_language": detect_language,
        "rewrite_query": rewrite_query.bind(llm=llm, max_llm_calls=max_llm_calls),
        "embed_query": embed_query.bind(embedder=embedder),
        "retrieve_hybrid": retrieve_hybrid.bind(
            store=store,
            sparse_retriever=sparse_retriever,
            candidate_k=candidate_k,
            top_k=top_k,
            use_reranker=reranker_active,
        ),
        "grade_with_llm": grade_with_llm.bind(llm=llm, max_llm_calls=max_llm_calls),
        "abstain_with_hint": abstain_with_hint,
        "generate_answer": generate_answer.bind(llm=llm, max_llm_calls=max_llm_calls),
    }

    transitions = [
        ("detect_language", "embed_query", when(language="vi")),
        ("detect_language", "rewrite_query", default),
        ("rewrite_query", "embed_query"),
        ("embed_query", "retrieve_hybrid"),
        ("grade_with_llm", "generate_answer", when(grade_passed=True)),
        ("grade_with_llm", "abstain_with_hint", default),
    ]

    score_source = "rerank" if reranker_active else "retrieve_hybrid"
    if reranker_active:
        actions_map["rerank"] = rerank.bind(
            reranker=reranker,
            top_k=top_k,
            max_candidates=candidate_k,
        )
        transitions.append(("retrieve_hybrid", "rerank", when(use_reranker=True)))

    transitions.extend(
        [
            (score_source, "generate_answer", expr(f"top_score >= {high_threshold}")),
            (
                score_source,
                "grade_with_llm",
                expr(
                    f"top_score >= {low_threshold} and llm_calls < {max_llm_calls - 1}"
                ),
            ),
            (score_source, "abstain_with_hint", default),
        ]
    )

    builder = (
        ApplicationBuilder()
        .with_actions(**actions_map)
        .with_transitions(*transitions)
        .with_state(
            question="",
            retrieval_query="",
            language="vi",
            query_embedding=[],
            retrieved_passages=[],
            top_score=0.0,
            use_reranker=reranker_active,
            grade_passed=False,
            abstained=False,
            hint_passage=None,
            answer="",
            cited_passage_ids=[],
            llm_calls=0,
            quota_exhausted=False,
        )
        .with_entrypoint("detect_language")
    )
    if app_id or partition_key:
        builder = builder.with_identifiers(app_id=app_id, partition_key=partition_key)
    if enable_tracking:
        tracker = LocalTrackingClient(project=tracking_project, storage_dir=tracking_dir)
        builder = builder.with_tracker(tracker)
    return builder.build()

"""Burr application builder for the branching RAG pipeline."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from burr.core import Application, ApplicationBuilder, default, expr, when
from burr.core.persistence import SQLitePersister
from burr.lifecycle import LifecycleAdapter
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
    mode: Literal["public", "local"] = "public",
    enable_persistence: bool = False,
    persister_db_path: str = ".burr/state.db",
    resume: bool = False,
    parallel_retrieval: bool = False,
    hooks: Sequence[LifecycleAdapter] | None = None,
) -> Application:
    """Build the branching Burr application with bound dependencies."""
    if mode not in ("public", "local"):
        raise ValueError(f"Unsupported mode: {mode!r}. Expected 'public' or 'local'.")
    if mode == "public" and (enable_tracking or enable_persistence or resume):
        raise ValueError("Public mode forbids tracking and persistence (ADR 0001).")
    if resume and not enable_persistence:
        raise ValueError("resume=True requires enable_persistence=True.")
    if resume and not app_id:
        raise ValueError("resume=True requires a non-empty app_id.")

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
            parallel_retrieval=parallel_retrieval,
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

    default_state = {
        "question": "",
        "retrieval_query": "",
        "language": "vi",
        "query_embedding": [],
        "retrieved_passages": [],
        "top_score": 0.0,
        "use_reranker": reranker_active,
        "grade_passed": False,
        "abstained": False,
        "hint_passage": None,
        "answer": "",
        "cited_passage_ids": [],
        "llm_calls": 0,
        "quota_exhausted": False,
    }

    builder = (
        ApplicationBuilder()
        .with_actions(**actions_map)
        .with_transitions(*transitions)
    )
    if app_id or partition_key:
        builder = builder.with_identifiers(app_id=app_id, partition_key=partition_key)

    if enable_persistence:
        Path(persister_db_path).parent.mkdir(parents=True, exist_ok=True)
        persister = SQLitePersister(db_path=persister_db_path)
        persister.initialize()
        builder = builder.with_state_persister(persister)
        if resume:
            builder = builder.initialize_from(
                initializer=persister,
                resume_at_next_action=True,
                default_state=default_state,
                default_entrypoint="detect_language",
            )
        else:
            builder = builder.with_state(**default_state).with_entrypoint(
                "detect_language"
            )
    else:
        builder = builder.with_state(**default_state).with_entrypoint(
            "detect_language"
        )

    if enable_tracking:
        tracker = LocalTrackingClient(project=tracking_project, storage_dir=tracking_dir)
        builder = builder.with_tracker(tracker)
    if hooks:
        builder = builder.with_hooks(*hooks)
    return builder.build()


def extract_anonymous_metadata(
    actions_taken: list[str],
    state: Mapping[str, Any],
    latency_ms: float,
    metrics_hook: Any | None = None,
) -> dict[str, Any]:
    """Extract ADR 0001-compliant anonymous run metadata without question content."""
    metadata: dict[str, Any] = {
        "actions_taken": list(actions_taken),
        "abstained": bool(state.get("abstained", False)),
        "language": str(state.get("language", "")),
        "llm_calls": int(state.get("llm_calls", 0)),
        "quota_exhausted": bool(state.get("quota_exhausted", False)),
        "latency_ms": round(float(latency_ms), 2),
    }
    if metrics_hook is not None:
        metadata["action_timings"] = list(metrics_hook.action_timings)
        metadata["span_timings"] = list(metrics_hook.span_timings)
    return metadata

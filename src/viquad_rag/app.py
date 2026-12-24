"""Burr application builder for the M0 linear RAG pipeline."""

from burr.core import Application, ApplicationBuilder

from viquad_rag.actions import embed_query, generate_answer, retrieve
from viquad_rag.interfaces import Embedder, LLMClient, PassageStore


def build_app(
    embedder: Embedder,
    store: PassageStore,
    llm: LLMClient,
    top_k: int = 5,
) -> Application:
    """Build the M0 linear Burr application with bound dependencies."""
    return (
        ApplicationBuilder()
        .with_actions(
            embed_query=embed_query.bind(embedder=embedder),
            retrieve=retrieve.bind(store=store, top_k=top_k),
            generate_answer=generate_answer.bind(llm=llm),
        )
        .with_transitions(
            ("embed_query", "retrieve"),
            ("retrieve", "generate_answer"),
        )
        .with_state(
            question="",
            query_embedding=[],
            retrieved_passages=[],
            answer="",
            cited_passage_ids=[],
            llm_calls=0,
        )
        .with_entrypoint("embed_query")
        .build()
    )

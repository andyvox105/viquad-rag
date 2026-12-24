"""Burr Actions for the M0 linear RAG graph."""

from burr.core import State, action

from viquad_rag.interfaces import Embedder, LLMClient, PassageStore


def _build_rag_prompt(question: str, passages: list[dict]) -> str:
    context_blocks = []
    for idx, p in enumerate(passages, start=1):
        context_blocks.append(
            f"[{idx}] (id={p['passage_id']}, title={p['title']})\n{p['context']}"
        )
    joined_context = "\n\n".join(context_blocks)
    return (
        "Bạn là trợ lý hỏi đáp tiếng Việt. Chỉ trả lời dựa trên các đoạn văn (Passage) dưới đây.\n"
        "Nếu đoạn văn không chứa thông tin để trả lời, hãy nói rõ là không tìm thấy.\n"
        "Trích dẫn mã đoạn văn dạng [id=...] khi trả lời.\n\n"
        f"Các đoạn văn:\n{joined_context}\n\n"
        f"Câu hỏi: {question}\n"
        "Trả lời:"
    )


@action(reads=["question"], writes=["question", "query_embedding"])
def embed_query(
    state: State, embedder: Embedder, question: str | None = None
) -> tuple[dict, State]:
    """Embed the user question into a JSON-serializable float list."""
    active_question: str = question if question is not None else state["question"]
    embedding = [float(x) for x in embedder.embed_query(active_question)]
    result = {"question": active_question, "query_embedding": embedding}
    return result, state.update(**result)


@action(reads=["query_embedding"], writes=["retrieved_passages"])
def retrieve(
    state: State, store: PassageStore, top_k: int = 5
) -> tuple[dict, State]:
    """Retrieve top-k Passages from the PassageStore."""
    query_embedding: list[float] = state["query_embedding"]
    passages = store.query(query_embedding, top_k=top_k)
    result = {"retrieved_passages": passages}
    return result, state.update(**result)


@action(
    reads=["question", "retrieved_passages"],
    writes=["answer", "cited_passage_ids", "llm_calls"],
)
def generate_answer(state: State, llm: LLMClient) -> tuple[dict, State]:
    """Generate an answer from retrieved Passages using the bound LLMClient."""
    question: str = state["question"]
    passages: list[dict] = state["retrieved_passages"]
    prompt = _build_rag_prompt(question, passages)
    answer = llm.generate(prompt)
    cited_ids = [p["passage_id"] for p in passages]
    llm_calls = int(state.get("llm_calls", 0)) + 1
    result = {
        "answer": answer,
        "cited_passage_ids": cited_ids,
        "llm_calls": llm_calls,
    }
    return result, state.update(**result)

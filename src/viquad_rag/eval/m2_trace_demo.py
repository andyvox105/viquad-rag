"""Generate representative M2 traces in Burr LocalTrackingClient for all graph branches."""

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from viquad_rag.adapters import (
    BgeM3Embedder,
    BgeReranker,
    ChromaPassageStore,
    GeminiLLMClient,
    GroqLLMClient,
)
from viquad_rag.app import build_app
from viquad_rag.eval.recall import load_jsonl
from viquad_rag.interfaces import LLMClient
from viquad_rag.retrieval import BM25PassageIndex


class LocalDemoLLMClient:
    """Offline fallback LLM used when GEMINI_API_KEY is absent or --mock-llm is set."""

    def generate(self, prompt: str) -> str:
        lower = prompt.lower()
        if "yes" in lower and "no" in lower:
            return "YES"
        if "rewrite" in lower or "translate" in lower or "truy vấn tìm kiếm" in lower:
            if "paris" in lower and "revolution" in lower:
                return "Paris đạt được gì sau Cách mạng Pháp?"
            if "capital" in lower and "vietnam" in lower:
                return "Thủ đô của Việt Nam là gì?"
            return "Văn hóa và lịch sử Việt Nam"
        return "Theo đoạn văn được truy xuất, thông tin chính đã được xác nhận trong ngữ cảnh tiếng Việt."


def _pick_llm(mock_llm: bool) -> LLMClient:
    if not mock_llm:
        if os.getenv("GROQ_API_KEY"):
            return GroqLLMClient()
        if os.getenv("GEMINI_API_KEY"):
            return GeminiLLMClient()
    return LocalDemoLLMClient()


def _run_scenario(
    *,
    app_id: str,
    question: str,
    embedder: BgeM3Embedder,
    store: ChromaPassageStore,
    bm25: BM25PassageIndex,
    reranker: BgeReranker,
    llm: LLMClient,
    storage_dir: str,
    project: str,
) -> dict:
    app = build_app(
        embedder=embedder,
        store=store,
        llm=llm,
        sparse_retriever=bm25,
        reranker=reranker,
        use_reranker=True,
        mode="local",
        enable_tracking=True,
        tracking_project=project,
        tracking_dir=storage_dir,
        app_id=app_id,
        partition_key="m2-demo",
    )
    action_obj, _, state = app.run(
        halt_after=["generate_answer", "abstain_with_hint"],
        inputs={"question": question},
    )
    return {
        "app_id": app_id,
        "question": question,
        "final_action": action_obj.name,
        "language": state["language"],
        "retrieval_query": state["retrieval_query"],
        "top_score": round(float(state["top_score"]), 4),
        "abstained": bool(state["abstained"]),
        "llm_calls": int(state["llm_calls"]),
    }


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Generate M2 traces for Burr UI inspection.")
    parser.add_argument("--project", default="viquad-rag")
    parser.add_argument("--storage-dir", default="~/.burr")
    parser.add_argument("--passages", type=Path, default=Path("data/passages.jsonl"))
    parser.add_argument("--chroma-dir", type=Path, default=Path(".chroma"))
    parser.add_argument("--mock-llm", action="store_true")
    args = parser.parse_args()

    embedder = BgeM3Embedder()
    store = ChromaPassageStore(persist_dir=str(args.chroma_dir))
    bm25 = BM25PassageIndex.from_jsonl(args.passages)
    reranker = BgeReranker()
    llm = _pick_llm(args.mock_llm)

    val_cases = load_jsonl(Path("data/cases_validation.jsonl"))
    en_cases = load_jsonl(Path("data/cases_en_eval.jsonl"))

    answer_q = next(c["question"] for c in val_cases if not c.get("is_impossible"))
    unanswerable_q = "Giá cổ phiếu NVIDIA hôm nay trên sàn HOSE là bao nhiêu?"
    # Measured top_score=0.5693 in validation, landing in the [0.35, 0.65) grade_with_llm band.
    grade_q = "Ngoài Paris, còn có thành phố nào được đánh giá là thành phố toàn cầu?"
    rewrite_q = next(c["question"] for c in en_cases if not c.get("is_impossible"))

    scenarios = [
        ("m2-demo-answer", answer_q),
        ("m2-demo-grade", grade_q),
        ("m2-demo-abstention", unanswerable_q),
        ("m2-demo-rewrite", rewrite_q),
    ]

    results = [
        _run_scenario(
            app_id=app_id,
            question=q,
            embedder=embedder,
            store=store,
            bm25=bm25,
            reranker=reranker,
            llm=llm,
            storage_dir=args.storage_dir,
            project=args.project,
        )
        for app_id, q in scenarios
    ]
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

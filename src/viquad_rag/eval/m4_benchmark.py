"""M4 latency benchmark: action timings, sub-step spans, and sequential vs parallel retrieval."""

import argparse
import json
import time
from pathlib import Path
from typing import Any

from viquad_rag.adapters import BgeM3Embedder, BgeReranker, ChromaPassageStore
from viquad_rag.app import build_app
from viquad_rag.hooks import LatencyMetricsHook
from viquad_rag.retrieval import BM25PassageIndex


class _NoOpLLM:
    """Offline stub LLM so retrieval/rerank latency can be measured without API calls."""

    def generate(self, prompt: str) -> str:
        return "Stub answer [id=none]."


def load_validation_questions(path: Path, limit: int) -> list[str]:
    questions: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            questions.append(row["question"])
            if len(questions) >= limit:
                break
    return questions


def benchmark_mode(
    questions: list[str],
    embedder: BgeM3Embedder,
    store: ChromaPassageStore,
    bm25: BM25PassageIndex,
    reranker: BgeReranker | None,
    parallel_retrieval: bool,
) -> dict[str, Any]:
    hook = LatencyMetricsHook()
    total_wall_ms: list[float] = []
    for q in questions:
        app = build_app(
            embedder=embedder,
            store=store,
            sparse_retriever=bm25,
            reranker=reranker,
            llm=_NoOpLLM(),
            use_reranker=reranker is not None,
            parallel_retrieval=parallel_retrieval,
            high_threshold=2.0,
            low_threshold=2.0,
            mode="public",
            hooks=[hook],
        )
        t0 = time.perf_counter()
        app.run(
            halt_after=["generate_answer", "abstain_with_hint"],
            inputs={"question": q},
        )
        total_wall_ms.append((time.perf_counter() - t0) * 1000.0)

    summary = hook.summarize()
    ordered = sorted(total_wall_ms)
    p95_idx = min(len(ordered) - 1, int(0.95 * (len(ordered) - 1))) if ordered else 0
    return {
        "parallel_retrieval": parallel_retrieval,
        "num_questions": len(questions),
        "e2e_mean_ms": round(sum(total_wall_ms) / len(total_wall_ms), 3) if total_wall_ms else 0.0,
        "e2e_p95_ms": round(ordered[p95_idx], 3) if ordered else 0.0,
        "actions": summary["actions"],
        "spans": summary["spans"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark M4 hooks, spans, and parallel retrieval.")
    parser.add_argument("--cases", type=Path, default=Path("data/cases_validation.jsonl"))
    parser.add_argument("--passages", type=Path, default=Path("data/passages.jsonl"))
    parser.add_argument("--chroma-dir", type=str, default=".chroma")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--no-reranker", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("data/m4_latency_benchmark.json"))
    args = parser.parse_args()

    questions = load_validation_questions(args.cases, limit=args.limit)
    embedder = BgeM3Embedder()
    store = ChromaPassageStore(persist_dir=args.chroma_dir)
    bm25 = BM25PassageIndex.from_jsonl(args.passages)
    reranker = None if args.no_reranker else BgeReranker()

    # Warm up models on the first question so cold-load doesn't skew p95.
    if questions:
        _ = embedder.embed_query(questions[0])
        _ = bm25.query(questions[0], top_k=20)
        if reranker is not None:
            _ = reranker.rerank(questions[0], store.query(embedder.embed_query(questions[0]), top_k=5), top_k=5)

    seq_result = benchmark_mode(
        questions, embedder, store, bm25, reranker, parallel_retrieval=False
    )
    par_result = benchmark_mode(
        questions, embedder, store, bm25, reranker, parallel_retrieval=True
    )

    report = {
        "limit": len(questions),
        "reranker_enabled": reranker is not None,
        "sequential": seq_result,
        "parallel": par_result,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

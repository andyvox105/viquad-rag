"""M1 evaluation: compare dense, hybrid, and hybrid+rerank on validation and calibrate Abstention."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from viquad_rag.adapters import BgeM3Embedder, BgeReranker, ChromaPassageStore
from viquad_rag.retrieval import BM25PassageIndex, reciprocal_rank_fusion


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(values, q))


def run_retrieval_mode(
    cases: list[dict],
    embedder: BgeM3Embedder,
    store: ChromaPassageStore,
    bm25: BM25PassageIndex | None,
    reranker: BgeReranker | None,
    mode: str,
    k: int = 5,
    candidate_k: int = 20,
) -> dict:
    """Evaluate Recall@k, latency, and score separation for a retrieval mode."""
    ans_hits = 0
    ans_total = 0
    ans_scores: list[float] = []
    unans_scores: list[float] = []
    latencies_ms: list[float] = []

    for case in cases:
        t0 = time.perf_counter()
        q_emb = embedder.embed_query(case["question"])
        dense = store.query(q_emb, top_k=candidate_k)

        if mode == "dense":
            results = dense[:k]
        elif mode == "hybrid":
            assert bm25 is not None
            sparse = bm25.query(case["question"], top_k=candidate_k)
            results = reciprocal_rank_fusion([dense, sparse], top_k=candidate_k)[:k]
        elif mode == "hybrid+rerank":
            assert bm25 is not None and reranker is not None
            sparse = bm25.query(case["question"], top_k=candidate_k)
            fused = reciprocal_rank_fusion([dense, sparse], top_k=candidate_k)
            results = reranker.rerank(case["question"], fused, top_k=k)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)
        top_score = float(results[0]["score"]) if results else 0.0

        if case["is_impossible"]:
            unans_scores.append(top_score)
        else:
            ans_total += 1
            ans_scores.append(top_score)
            if case["gold_passage_id"] in [r["passage_id"] for r in results]:
                ans_hits += 1

    # Calibrate a simple abstention threshold from validation score percentiles.
    best_thresh = 0.0
    best_score = -1.0
    all_scores = sorted(set(ans_scores + unans_scores))
    if all_scores:
        candidates = np.linspace(all_scores[0], all_scores[-1], num=50)
        for thresh in candidates:
            correct_abstain = (
                sum(1 for s in unans_scores if s < thresh) / len(unans_scores)
                if unans_scores
                else 0.0
            )
            false_abstain = (
                sum(1 for s in ans_scores if s < thresh) / len(ans_scores)
                if ans_scores
                else 0.0
            )
            objective = correct_abstain - false_abstain
            if objective > best_score:
                best_score = objective
                best_thresh = float(thresh)

    correct_abstain_rate = (
        sum(1 for s in unans_scores if s < best_thresh) / len(unans_scores)
        if unans_scores
        else 0.0
    )
    false_abstain_rate = (
        sum(1 for s in ans_scores if s < best_thresh) / len(ans_scores)
        if ans_scores
        else 0.0
    )

    return {
        "mode": mode,
        "k": k,
        "answerable_cases": ans_total,
        "unanswerable_cases": len(unans_scores),
        "hits": ans_hits,
        "recall_at_k": round(ans_hits / ans_total, 4) if ans_total else 0.0,
        "latency_mean_ms": round(float(np.mean(latencies_ms)), 2) if latencies_ms else 0.0,
        "latency_p95_ms": round(_percentile(latencies_ms, 95), 2),
        "calibrated_threshold": round(best_thresh, 4),
        "correct_abstention_rate": round(correct_abstain_rate, 4),
        "false_abstention_rate": round(false_abstain_rate, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M1 validation comparison.")
    parser.add_argument("--cases", type=Path, default=Path("data/cases_validation.jsonl"))
    parser.add_argument("--passages", type=Path, default=Path("data/passages.jsonl"))
    parser.add_argument("--chroma-dir", type=Path, default=Path(".chroma"))
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--skip-rerank", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("data/m1_eval_validation.json"))
    args = parser.parse_args()

    cases = load_jsonl(args.cases)
    if args.limit:
        cases = cases[: args.limit]

    embedder = BgeM3Embedder()
    store = ChromaPassageStore(persist_dir=str(args.chroma_dir))
    bm25 = BM25PassageIndex.from_jsonl(args.passages)
    reranker = None if args.skip_rerank else BgeReranker()

    modes = ["dense", "hybrid"] if args.skip_rerank else ["dense", "hybrid", "hybrid+rerank"]
    reports = [
        run_retrieval_mode(
            cases=cases,
            embedder=embedder,
            store=store,
            bm25=bm25,
            reranker=reranker,
            mode=m,
        )
        for m in modes
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()

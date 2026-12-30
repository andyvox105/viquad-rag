"""M5 end-to-end evaluation: Recall@5, Vietnamese EM/F1, Abstention, and latency."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import time
import unicodedata

import numpy as np
from dotenv import load_dotenv

from viquad_rag.adapters import (
    BgeM3Embedder,
    BgeReranker,
    ChromaPassageStore,
    create_llm_client,
)
from viquad_rag.app import build_app
from viquad_rag.bootstrap import ensure_chroma_ready, load_bm25_index
from viquad_rag.eval.recall import load_jsonl

_CITATION_RE = re.compile(r"\[(?:id\s*=\s*)?[a-zA-Z0-9_:-]+\]")


def strip_citations(text: str) -> str:
    """Remove [id=...] or [passage_id] citation markers from generated answers."""
    return " ".join(_CITATION_RE.sub(" ", text or "").split())


def normalize_vi_answer(text: str) -> str:
    """SQuAD-style normalization for Vietnamese (keeps diacritics, strips punctuation)."""
    cleaned = strip_citations(text).lower()
    cleaned = unicodedata.normalize("NFC", cleaned)
    chars = [
        " " if unicodedata.category(ch).startswith("P") else ch
        for ch in cleaned
    ]
    return " ".join("".join(chars).split())


def compute_exact_match(prediction: str, ground_truths: list[str]) -> float:
    """Return 1.0 if normalized prediction matches any ground truth, else 0.0."""
    if not ground_truths:
        return 0.0
    pred_norm = normalize_vi_answer(prediction)
    return 1.0 if any(pred_norm == normalize_vi_answer(gt) for gt in ground_truths) else 0.0


def compute_token_f1(prediction: str, ground_truths: list[str]) -> float:
    """Return max token-level F1 between normalized prediction and ground truths."""
    if not ground_truths:
        return 0.0
    pred_tokens = normalize_vi_answer(prediction).split()
    best_f1 = 0.0
    for gt in ground_truths:
        gt_tokens = normalize_vi_answer(gt).split()
        if not pred_tokens and not gt_tokens:
            best_f1 = max(best_f1, 1.0)
            continue
        if not pred_tokens or not gt_tokens:
            continue
        common = Counter(pred_tokens) & Counter(gt_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        precision = num_same / len(pred_tokens)
        recall = num_same / len(gt_tokens)
        f1 = (2 * precision * recall) / (precision + recall)
        best_f1 = max(best_f1, f1)
    return best_f1


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(values, q))


def evaluate_end_to_end(
    cases: list[dict],
    embedder: BgeM3Embedder,
    store: ChromaPassageStore,
    bm25,
    reranker: BgeReranker | None,
    llm,
    use_reranker: bool = True,
    high_threshold: float = 0.65,
    low_threshold: float = 0.35,
    max_samples: int = 15,
    request_delay: float = 0.0,
) -> tuple[dict, list[dict]]:
    """Run the full Burr graph on Eval Cases and return (summary_metrics, sample_records)."""
    ans_total = 0
    ans_hits = 0
    em_scores: list[float] = []
    f1_scores: list[float] = []
    false_abstains = 0
    unans_total = 0
    correct_abstains = 0
    latencies_ms: list[float] = []
    samples: list[dict] = []

    for idx, case in enumerate(cases):
        app = build_app(
            embedder=embedder,
            store=store,
            llm=llm,
            sparse_retriever=bm25,
            reranker=reranker,
            use_reranker=use_reranker,
            high_threshold=high_threshold,
            low_threshold=low_threshold,
            mode="public",
        )
        t0 = time.perf_counter()
        *_, state = app.run(
            halt_after=["generate_answer", "abstain_with_hint"],
            inputs={"question": case["question"]},
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)
        if state.get("quota_exhausted") and request_delay > 0:
            time.sleep(max(request_delay, 10.0))
            *_, state = app.run(
                halt_after=["generate_answer", "abstain_with_hint"],
                inputs={"question": case["question"]},
            )
        elif request_delay > 0 and int(state.get("llm_calls", 0)) > 0:
            time.sleep(request_delay)
        if (idx + 1) % 10 == 0 or idx + 1 == len(cases):
            print(f"[m5_eval] {idx + 1}/{len(cases)} ({elapsed_ms:.0f} ms)", flush=True)

        retrieved_ids = [p["passage_id"] for p in state.get("retrieved_passages", [])]
        abstained = bool(state.get("abstained", False))
        answer = str(state.get("answer", ""))
        raw_answers = case.get("answers")
        if isinstance(raw_answers, dict):
            gold_answers = [str(a) for a in (raw_answers.get("text") or [])]
        else:
            gold_answers = [str(a) for a in (raw_answers or [])]
        is_impossible = bool(case.get("is_impossible", False))

        if is_impossible:
            unans_total += 1
            if abstained:
                correct_abstains += 1
            em = 1.0 if abstained else 0.0
            f1 = 1.0 if abstained else 0.0
        else:
            ans_total += 1
            if case.get("gold_passage_id") in retrieved_ids[:5]:
                ans_hits += 1
            if abstained:
                false_abstains += 1
                em = 0.0
                f1 = 0.0
            else:
                em = compute_exact_match(answer, gold_answers)
                f1 = compute_token_f1(answer, gold_answers)
            em_scores.append(em)
            f1_scores.append(f1)

        if len(samples) < max_samples:
            samples.append(
                {
                    "id": case.get("id", f"case-{idx}"),
                    "question": case["question"],
                    "is_impossible": is_impossible,
                    "gold_answers": gold_answers,
                    "predicted_answer": answer,
                    "abstained": abstained,
                    "cited_passage_ids": list(state.get("cited_passage_ids", [])),
                    "top_score": round(float(state.get("top_score", 0.0)), 4),
                    "em": round(em, 4),
                    "f1": round(f1, 4),
                    "latency_ms": round(elapsed_ms, 2),
                }
            )

    summary = {
        "total_cases": len(cases),
        "answerable_cases": ans_total,
        "unanswerable_cases": unans_total,
        "use_reranker": bool(use_reranker and reranker is not None),
        "recall_at_5": round(ans_hits / ans_total, 4) if ans_total else 0.0,
        "exact_match": round(sum(em_scores) / len(em_scores), 4) if em_scores else 0.0,
        "token_f1": round(sum(f1_scores) / len(f1_scores), 4) if f1_scores else 0.0,
        "correct_abstention_rate": (
            round(correct_abstains / unans_total, 4) if unans_total else 0.0
        ),
        "false_abstention_rate": (
            round(false_abstains / ans_total, 4) if ans_total else 0.0
        ),
        "latency_mean_ms": round(float(np.mean(latencies_ms)), 2) if latencies_ms else 0.0,
        "latency_p95_ms": round(_percentile(latencies_ms, 95), 2),
    }
    return summary, samples


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run M5 end-to-end RAG evaluation.")
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--limit", type=int, default=0, help="0 = full split")
    parser.add_argument("--use-reranker", action="store_true", default=True)
    parser.add_argument("--no-reranker", action="store_true", default=False)
    parser.add_argument("--output", default="data/m5_test_eval.json")
    parser.add_argument("--samples-output", default="data/m5_eval_samples.json")
    parser.add_argument(
        "--delay",
        type=float,
        default=2.0,
        help="Seconds to sleep after LLM-calling cases to avoid API RPM/TPM bursts",
    )
    args = parser.parse_args()

    cases_path = Path(f"data/cases_{args.split}.jsonl")
    cases = load_jsonl(cases_path)
    if args.limit > 0:
        pos = [c for c in cases if not c.get("is_impossible")]
        neg = [c for c in cases if c.get("is_impossible")]
        if neg:
            n_neg = min(len(neg), max(1, round(args.limit * len(neg) / len(cases))))
            n_pos = min(len(pos), args.limit - n_neg)
            cases = pos[:n_pos] + neg[:n_neg]
        else:
            cases = cases[: args.limit]

    embedder = BgeM3Embedder()
    store, passages = ensure_chroma_ready(embedder=embedder)
    bm25 = load_bm25_index(passages)
    use_reranker = args.use_reranker and not args.no_reranker
    reranker = BgeReranker() if use_reranker else None
    llm = create_llm_client()

    summary, samples = evaluate_end_to_end(
        cases=cases,
        embedder=embedder,
        store=store,
        bm25=bm25,
        reranker=reranker,
        llm=llm,
        use_reranker=use_reranker,
        request_delay=args.delay,
    )
    summary["split"] = args.split

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    samples_path = Path(args.samples_output)
    samples_path.write_text(
        json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

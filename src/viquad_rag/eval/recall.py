"""M0 Recall@k evaluation on the validation split (answerable Question Cases)."""

import argparse
import json
from pathlib import Path

from viquad_rag.adapters import BgeM3Embedder, ChromaPassageStore


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate_recall(
    cases: list[dict],
    embedder: BgeM3Embedder,
    store: ChromaPassageStore,
    k: int = 5,
    limit: int | None = None,
) -> dict:
    """Compute Recall@k over answerable Question Cases."""
    answerable = [c for c in cases if not c["is_impossible"]]
    if limit is not None:
        answerable = answerable[:limit]

    hits = 0
    for case in answerable:
        q_emb = embedder.embed_query(case["question"])
        results = store.query(q_emb, top_k=k)
        retrieved_ids = [r["passage_id"] for r in results]
        if case["gold_passage_id"] in retrieved_ids:
            hits += 1

    total = len(answerable)
    recall = hits / total if total else 0.0
    return {
        "k": k,
        "evaluated_cases": total,
        "hits": hits,
        "recall_at_k": round(recall, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Recall@k on validation split.")
    parser.add_argument("--cases", type=Path, default=Path("data/cases_validation.jsonl"))
    parser.add_argument("--chroma-dir", type=Path, default=Path(".chroma"))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, default=Path("data/m0_recall_baseline.json"))
    args = parser.parse_args()

    cases = load_jsonl(args.cases)
    embedder = BgeM3Embedder()
    store = ChromaPassageStore(persist_dir=str(args.chroma_dir))
    report = evaluate_recall(cases, embedder, store, k=args.k, limit=args.limit)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

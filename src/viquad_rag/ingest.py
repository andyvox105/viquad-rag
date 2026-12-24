"""Dataset ingestion, NFC normalization, deduplication, and ChromaDB indexing."""

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path
from typing import Iterable, Mapping

from datasets import load_dataset


def normalize_nfc(text: str) -> str:
    """Normalize Vietnamese Unicode text to NFC."""
    return unicodedata.normalize("NFC", text).strip()


def compute_passage_id(title: str, context: str) -> str:
    """Deterministic ID for a deduplicated Passage from (title, context)."""
    payload = f"{title}\n{context}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def deduplicate_splits(
    splits: Mapping[str, Iterable[dict]],
) -> tuple[list[dict], dict[str, list[dict]]]:
    """Deduplicate Passages across all splits and separate Question Cases.

    Returns:
        passages: unique Passage dicts with passage_id, title, context.
        question_cases_by_split: split -> list of Question Case dicts with gold_passage_id.
    """
    passages_by_id: dict[str, dict] = {}
    cases_by_split: dict[str, list[dict]] = {}

    for split_name, rows in splits.items():
        split_cases: list[dict] = []
        for idx, row in enumerate(rows):
            title = normalize_nfc(row.get("title") or "")
            context = normalize_nfc(row.get("context") or "")
            passage_id = compute_passage_id(title, context)

            if passage_id not in passages_by_id:
                passages_by_id[passage_id] = {
                    "passage_id": passage_id,
                    "title": title,
                    "context": context,
                }

            question = normalize_nfc(row.get("question") or "")
            case_id = str(row.get("id") or f"{split_name}_{idx}")
            split_cases.append(
                {
                    "question_id": case_id,
                    "uit_id": row.get("uit_id"),
                    "split": split_name,
                    "question": question,
                    "answers": row.get("answers") or {"text": [], "answer_start": []},
                    "is_impossible": bool(row.get("is_impossible", False)),
                    "plausible_answers": row.get("plausible_answers")
                    or {"text": [], "answer_start": []},
                    "gold_passage_id": passage_id,
                }
            )
        cases_by_split[split_name] = split_cases

    return list(passages_by_id.values()), cases_by_split


def write_jsonl(path: Path, records: Iterable[dict]) -> int:
    """Write records to a JSONL file and return the count written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count


def run_ingest(
    dataset_name: str = "taidng/UIT-ViQuAD2.0",
    data_dir: Path = Path("data"),
    chroma_dir: Path = Path(".chroma"),
    index_chroma: bool = True,
) -> dict[str, int]:
    """Download dataset, deduplicate Passages, save Question Cases, and optionally index."""
    ds = load_dataset(dataset_name)
    passages, cases_by_split = deduplicate_splits(ds)

    stats: dict[str, int] = {
        "total_raw_rows": sum(len(v) for v in cases_by_split.values()),
        "unique_passages": len(passages),
    }

    write_jsonl(data_dir / "passages.jsonl", passages)
    for split_name, cases in cases_by_split.items():
        count = write_jsonl(data_dir / f"cases_{split_name}.jsonl", cases)
        stats[f"cases_{split_name}"] = count

    if index_chroma:
        from viquad_rag.adapters import BgeM3Embedder, ChromaPassageStore

        embedder = BgeM3Embedder()
        store = ChromaPassageStore(persist_dir=str(chroma_dir))
        texts = [f"{p['title']}\n{p['context']}" for p in passages]
        embeddings = embedder.embed_passages(texts, batch_size=32)
        store.upsert_passages(passages, embeddings)
        stats["chroma_count"] = store.count

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest UIT-ViQuAD2.0 into Passages & Question Cases.")
    parser.add_argument("--dataset", default="taidng/UIT-ViQuAD2.0")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--chroma-dir", type=Path, default=Path(".chroma"))
    parser.add_argument("--skip-chroma", action="store_true")
    args = parser.parse_args()

    stats = run_ingest(
        dataset_name=args.dataset,
        data_dir=args.data_dir,
        chroma_dir=args.chroma_dir,
        index_chroma=not args.skip_chroma,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

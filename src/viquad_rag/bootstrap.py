"""Startup helpers to hydrate ChromaDB and BM25 index from passages.jsonl."""

import json
import os
from pathlib import Path
import shutil
import tarfile

from viquad_rag.adapters import ChromaPassageStore
from viquad_rag.interfaces import Embedder
from viquad_rag.retrieval import BM25PassageIndex


_EVAL_ARTIFACT_FILES = (
    "m1_eval_validation.json",
    "m5_val_eval.json",
    "m5_test_eval.json",
    "m5_eval_samples.json",
)


def _hydrate_from_hf_hub(
    passages_path: Path,
    persist_dir: str,
    repo_id: str,
) -> bool:
    """Download pre-built Passages (and optional Chroma/eval artifacts) from a HF Dataset repo."""
    from huggingface_hub import hf_hub_download

    token = os.environ.get("HF_TOKEN") or None
    passages_filename = os.environ.get("HF_PASSAGES_FILENAME", "passages.jsonl")
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=passages_filename,
        repo_type="dataset",
        token=token,
    )
    passages_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(downloaded, passages_path)

    for eval_name in _EVAL_ARTIFACT_FILES:
        dest = passages_path.parent / eval_name
        if not dest.exists():
            try:
                cached = hf_hub_download(
                    repo_id=repo_id,
                    filename=eval_name,
                    repo_type="dataset",
                    token=token,
                )
                shutil.copy2(cached, dest)
            except Exception:
                pass

    chroma_filename = os.environ.get("HF_CHROMA_FILENAME", "").strip()
    chroma_path = Path(persist_dir)
    if chroma_filename and (not chroma_path.exists() or not any(chroma_path.iterdir())):
        archive_path = hf_hub_download(
            repo_id=repo_id,
            filename=chroma_filename,
            repo_type="dataset",
            token=token,
        )
        chroma_path.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(path=chroma_path, filter="data")

    onnx_filename = os.environ.get("HF_ONNX_FILENAME", "").strip()
    onnx_path = Path(os.environ.get("ONNX_CACHE_DIR", ".onnx_cache"))
    if onnx_filename and (not onnx_path.exists() or not any(onnx_path.iterdir())):
        archive_path = hf_hub_download(
            repo_id=repo_id,
            filename=onnx_filename,
            repo_type="dataset",
            token=token,
        )
        onnx_path.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(path=onnx_path, filter="data")
    return True


def ensure_passages_ready(
    passages_path: str | Path = "data/passages.jsonl",
    persist_dir: str = ".chroma",
) -> Path:
    """Ensure passages.jsonl exists locally via HF Dataset cache or UIT-ViQuAD2.0 ingest."""
    path = Path(passages_path)
    if path.exists():
        return path

    repo_id = os.environ.get("HF_PASSAGES_REPO", "").strip()
    if repo_id:
        _hydrate_from_hf_hub(path, persist_dir=persist_dir, repo_id=repo_id)
        return path

    from viquad_rag.ingest import run_ingest

    run_ingest(data_dir=path.parent, chroma_dir=Path(persist_dir), index_chroma=False)
    return path


def load_passages(passages_path: str | Path = "data/passages.jsonl") -> list[dict]:
    """Load deduplicated Passages from JSONL."""
    path = Path(passages_path)
    if not path.exists():
        raise FileNotFoundError(f"Passages file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def ensure_chroma_ready(
    embedder: Embedder,
    passages_path: str | Path = "data/passages.jsonl",
    persist_dir: str = ".chroma",
    collection_name: str = "viquad_passages",
    batch_size: int = 32,
) -> tuple[ChromaPassageStore, list[dict]]:
    """Return a populated ChromaPassageStore, hydrating Passages and indexing if empty."""
    resolved_path = ensure_passages_ready(passages_path=passages_path, persist_dir=persist_dir)
    passages = load_passages(resolved_path)
    store = ChromaPassageStore(persist_dir=persist_dir, collection_name=collection_name)
    if store.count == 0 and passages:
        texts = [f"{p.get('title', '')}\n{p['context']}" for p in passages]
        embeddings = embedder.embed_passages(texts, batch_size=batch_size)
        store.upsert_passages(passages, embeddings)
    return store, passages


def load_bm25_index(passages: list[dict]) -> BM25PassageIndex:
    """Build an in-memory BM25 index from loaded Passages."""
    return BM25PassageIndex(passages)

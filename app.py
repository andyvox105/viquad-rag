"""Root entrypoint for Hugging Face Spaces (Gradio SDK) and local demo launch."""

import os
from pathlib import Path
import sys

_SRC_DIR = str(Path(__file__).resolve().parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from dotenv import load_dotenv

from viquad_rag.adapters import BgeM3Embedder, BgeReranker, create_llm_client
from viquad_rag.bootstrap import ensure_chroma_ready, ensure_passages_ready, load_bm25_index
from viquad_rag.ui import CUSTOM_CSS, create_demo


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def main() -> None:
    load_dotenv()
    os.environ.setdefault("RERANKER_BACKEND", "onnx-int8")
    use_reranker = _env_bool("USE_RERANKER", True)
    high_threshold = float(os.environ.get("HIGH_THRESHOLD", "0.65"))
    low_threshold = float(os.environ.get("LOW_THRESHOLD", "0.35"))

    ensure_passages_ready()
    embedder = BgeM3Embedder()
    store, passages = ensure_chroma_ready(embedder=embedder)
    bm25 = load_bm25_index(passages)
    reranker = BgeReranker() if use_reranker else None
    llm = create_llm_client()

    demo = create_demo(
        embedder=embedder,
        store=store,
        llm=llm,
        sparse_retriever=bm25,
        reranker=reranker,
        use_reranker=use_reranker,
        high_threshold=high_threshold,
        low_threshold=low_threshold,
    )
    demo.launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        css=CUSTOM_CSS,
    )


if __name__ == "__main__":
    main()

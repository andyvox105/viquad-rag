"""Concrete adapters for BGE-M3 embeddings, ChromaDB, BGE reranker, Gemini, and Groq."""

import math
import os
from pathlib import Path
from typing import Any, Literal

import chromadb
import httpx
import numpy as np
from google import genai
from sentence_transformers import CrossEncoder, SentenceTransformer

from viquad_rag.interfaces import LLMClient, QuotaExhaustedError

BackendType = Literal["torch", "onnx", "onnx-int8"]


def _export_and_load_onnx_session(
    model_name: str,
    model_cls: Any,
    backend: BackendType,
    onnx_cache_dir: str | Path,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]],
) -> tuple[Any, Any]:
    """Export a HuggingFace model to ONNX (optionally INT8 quantized) and return (tokenizer, InferenceSession)."""
    import onnxruntime as ort
    import torch
    from transformers import AutoTokenizer

    slug = model_name.replace("/", "__")
    cache_dir = Path(onnx_cache_dir) / slug
    cache_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = cache_dir / "model.onnx"
    int8_path = cache_dir / "model_int8.onnx"
    target_path = int8_path if backend == "onnx-int8" else fp32_path

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if not target_path.exists():
        if not fp32_path.exists():
            pt_model = model_cls.from_pretrained(model_name)
            pt_model.eval()

            class _OnnxWrapper(torch.nn.Module):
                def __init__(self, inner: torch.nn.Module, names: list[str]) -> None:
                    super().__init__()
                    self.inner = inner
                    self.names = names

                def forward(self, *args: torch.Tensor) -> torch.Tensor:
                    kw = dict(zip(self.names, args))
                    out = self.inner(**kw)
                    return out[0] if isinstance(out, tuple) else out.last_hidden_state if hasattr(out, "last_hidden_state") else out.logits

            wrapped = _OnnxWrapper(pt_model, input_names)
            wrapped.eval()
            dummy = tokenizer(
                "vi dụ kiểm tra",
                padding="max_length",
                max_length=16,
                truncation=True,
                return_tensors="pt",
            )
            inputs = tuple(dummy[name] for name in input_names)
            with torch.no_grad():
                torch.onnx.export(
                    wrapped,
                    inputs,
                    str(fp32_path),
                    input_names=input_names,
                    output_names=output_names,
                    dynamic_axes=dynamic_axes,
                    opset_version=17,
                    dynamo=False,
                )
        if backend == "onnx-int8":
            from onnxruntime.quantization import QuantType, quantize_dynamic

            quantize_dynamic(
                model_input=str(fp32_path),
                model_output=str(int8_path),
                weight_type=QuantType.QInt8,
                op_types_to_quantize=["MatMul"],
                per_channel=True,
            )

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(target_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    return tokenizer, session


class BgeM3Embedder:
    """Local dense embedder backed by BAAI/bge-m3 (PyTorch or ONNX/ONNX-int8)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        backend: BackendType | None = None,
        onnx_cache_dir: str | Path = ".onnx_cache",
    ) -> None:
        self.backend: str = backend or os.environ.get("EMBEDDER_BACKEND", "torch")
        self._model_name = model_name
        self._model: SentenceTransformer | None = None
        self._tokenizer: Any = None
        self._session: Any = None

        if self.backend == "torch":
            self._model = SentenceTransformer(model_name)
        elif self.backend in ("onnx", "onnx-int8"):
            from transformers import AutoModel

            self._tokenizer, self._session = _export_and_load_onnx_session(
                model_name=model_name,
                model_cls=AutoModel,
                backend=self.backend,  # type: ignore[arg-type]
                onnx_cache_dir=onnx_cache_dir,
                input_names=["input_ids", "attention_mask"],
                output_names=["last_hidden_state"],
                dynamic_axes={
                    "input_ids": {0: "batch", 1: "seq"},
                    "attention_mask": {0: "batch", 1: "seq"},
                    "last_hidden_state": {0: "batch", 1: "seq"},
                },
            )
        else:
            raise ValueError(f"Unsupported embedder backend: {self.backend!r}")

    def _encode_onnx(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        assert self._tokenizer is not None and self._session is not None
        all_vecs: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="np",
            )
            outputs = self._session.run(
                ["last_hidden_state"],
                {
                    "input_ids": encoded["input_ids"].astype(np.int64),
                    "attention_mask": encoded["attention_mask"].astype(np.int64),
                },
            )
            cls_vecs = outputs[0][:, 0, :]
            norms = np.linalg.norm(cls_vecs, axis=1, keepdims=True)
            norms = np.clip(norms, a_min=1e-12, a_max=None)
            normalized = cls_vecs / norms
            all_vecs.extend(normalized.tolist())
        return all_vecs

    def embed_query(self, text: str) -> list[float]:
        if self._model is not None:
            vec = self._model.encode(text, normalize_embeddings=True)
            return vec.tolist()
        return self._encode_onnx([text], batch_size=1)[0]

    def embed_passages(
        self, texts: list[str], batch_size: int = 32
    ) -> list[list[float]]:
        if self._model is not None:
            vecs = self._model.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=True,
            )
            return vecs.tolist()
        return self._encode_onnx(texts, batch_size=batch_size)


class ChromaPassageStore:
    """Persistent ChromaDB store for deduplicated Passages."""

    def __init__(
        self,
        persist_dir: str = ".chroma",
        collection_name: str = "viquad_passages",
    ) -> None:
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def count(self) -> int:
        return self._collection.count()

    def upsert_passages(
        self,
        passages: list[dict],
        embeddings: list[list[float]],
        batch_size: int = 256,
    ) -> None:
        total = len(passages)
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch = passages[start:end]
            self._collection.upsert(
                ids=[p["passage_id"] for p in batch],
                embeddings=embeddings[start:end],
                documents=[p["context"] for p in batch],
                metadatas=[{"title": p["title"]} for p in batch],
            )

    def query(self, embedding: list[float], top_k: int = 5) -> list[dict]:
        res: Any = self._collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]
        out: list[dict] = []
        for pid, doc, meta, dist in zip(ids, docs, metas, dists):
            out.append(
                {
                    "passage_id": pid,
                    "title": (meta or {}).get("title", ""),
                    "context": doc,
                    "score": float(1.0 - dist),
                }
            )
        return out


def _is_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        token in msg
        for token in ("429", "resource_exhausted", "quota", "rate limit", "ratelimit")
    )


class BgeReranker:
    """Local multilingual cross-encoder reranker (PyTorch or ONNX/ONNX-int8)."""

    def __init__(
        self,
        model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        max_candidates: int = 20,
        backend: BackendType | None = None,
        onnx_cache_dir: str | Path = ".onnx_cache",
    ) -> None:
        self.backend: str = backend or os.environ.get("RERANKER_BACKEND", "torch")
        self._max_candidates = max_candidates
        self._model: CrossEncoder | None = None
        self._tokenizer: Any = None
        self._session: Any = None

        if self.backend == "torch":
            self._model = CrossEncoder(model_name)
        elif self.backend in ("onnx", "onnx-int8"):
            from transformers import AutoModelForSequenceClassification

            self._tokenizer, self._session = _export_and_load_onnx_session(
                model_name=model_name,
                model_cls=AutoModelForSequenceClassification,
                backend=self.backend,  # type: ignore[arg-type]
                onnx_cache_dir=onnx_cache_dir,
                input_names=["input_ids", "attention_mask"],
                output_names=["logits"],
                dynamic_axes={
                    "input_ids": {0: "batch", 1: "seq"},
                    "attention_mask": {0: "batch", 1: "seq"},
                    "logits": {0: "batch"},
                },
            )
        else:
            raise ValueError(f"Unsupported reranker backend: {self.backend!r}")

    def _predict_onnx(self, pairs: list[tuple[str, str]]) -> list[float]:
        assert self._tokenizer is not None and self._session is not None
        queries = [q for q, _ in pairs]
        docs = [d for _, d in pairs]
        encoded = self._tokenizer(
            queries,
            docs,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="np",
        )
        outputs = self._session.run(
            ["logits"],
            {
                "input_ids": encoded["input_ids"].astype(np.int64),
                "attention_mask": encoded["attention_mask"].astype(np.int64),
            },
        )
        logits = outputs[0]
        if logits.ndim == 2:
            return [float(x) for x in logits[:, 0]]
        return [float(x) for x in logits]

    def rerank(self, query: str, passages: list[dict], top_k: int = 5) -> list[dict]:
        """Rerank up to max_candidates Passages and return top_k with sigmoid scores."""
        if not passages:
            return []
        candidates = passages[: self._max_candidates]
        pairs = [(query, f"{p.get('title', '')}\n{p['context']}") for p in candidates]
        if self._model is not None:
            raw_scores = self._model.predict(pairs)
        else:
            raw_scores = self._predict_onnx(pairs)

        scored: list[dict] = []
        for p, raw in zip(candidates, raw_scores):
            prob = 1.0 / (1.0 + math.exp(-float(raw)))
            item = dict(p)
            item["score"] = float(prob)
            scored.append(item)

        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]


class GeminiLLMClient:
    """Gemini API client with automatic fallback between two Flash Lite models."""

    def __init__(
        self,
        model: str = "gemini-3.5-flash-lite",
        fallback_model: str | None = "gemini-3.1-flash-lite",
        api_key: str | None = None,
    ) -> None:
        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY environment variable is required")
        self._client = genai.Client(api_key=key)
        self._model = model
        self._fallback_model = fallback_model

    def generate(self, prompt: str) -> str:
        models = [self._model]
        if self._fallback_model and self._fallback_model != self._model:
            models.append(self._fallback_model)

        last_quota_exc: Exception | None = None
        for model_name in models:
            try:
                response = self._client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                return (response.text or "").strip()
            except Exception as exc:
                if _is_quota_error(exc):
                    last_quota_exc = exc
                    continue
                raise

        raise QuotaExhaustedError(
            "All configured Gemini models exceeded their quota."
        ) from last_quota_exc


class GroqLLMClient:
    """Groq OpenAI-compatible chat completions client with model fallback."""

    _ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(
        self,
        model: str = "openai/gpt-oss-120b",
        fallback_model: str | None = "openai/gpt-oss-20b",
        api_key: str | None = None,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        key = api_key or os.environ.get("GROQ_API_KEY")
        if not key:
            raise ValueError("GROQ_API_KEY environment variable is required")
        self._api_key = key
        self._model = model
        self._fallback_model = fallback_model
        self._timeout = timeout
        self._transport = transport

    def generate(self, prompt: str) -> str:
        models = [self._model]
        if self._fallback_model and self._fallback_model != self._model:
            models.append(self._fallback_model)

        last_quota_exc: Exception | None = None
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
            for model_name in models:
                try:
                    resp = client.post(
                        self._ENDPOINT,
                        headers=headers,
                        json={
                            "model": model_name,
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0.0,
                        },
                    )
                    if resp.status_code == 429:
                        resp.raise_for_status()
                    resp.raise_for_status()
                    data = resp.json()
                    return (
                        data["choices"][0]["message"]["content"] or ""
                    ).strip()
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code == 429 or _is_quota_error(exc):
                        last_quota_exc = exc
                        continue
                    raise

        raise QuotaExhaustedError(
            "All configured Groq models exceeded their quota."
        ) from last_quota_exc


def create_llm_client(provider: str | None = None) -> LLMClient:
    """Create the configured LLMClient (defaults to GeminiLLMClient)."""
    selected = (provider or os.environ.get("LLM_PROVIDER", "gemini")).strip().lower()
    if selected == "gemini":
        return GeminiLLMClient()
    if selected == "groq":
        return GroqLLMClient()
    raise ValueError(f"Unsupported LLM_PROVIDER: {selected!r}. Expected 'gemini' or 'groq'.")

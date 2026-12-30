---
title: Vietnamese RAG on Apache Burr
emoji: 🔍
colorFrom: blue
colorTo: green
sdk: gradio
python_version: "3.12"
app_file: app.py
pinned: false
---

# Vietnamese RAG on Apache Burr

> **Live Demo:** [https://huggingface.co/spaces/Nguyet23/viquad-rag](https://huggingface.co/spaces/Nguyet23/viquad-rag) (Hugging Face Spaces)

A transparent, bilingual-capable **Vietnamese Retrieval-Augmented Generation (RAG)** system built on **Apache Burr** and **UIT-ViQuAD2.0**. Unlike typical RAG demos that hallucinate when evidence is missing, this pipeline explicitly models **Abstention** (refusal with closest **Passage** hints), exposes every **Burr Action** decision step, and runs quantized **ONNX INT8** reranking on CPU.

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![Apache Burr](https://img.shields.io/badge/Apache%20Burr-0.42.0-orange)
![Gradio](https://img.shields.io/badge/Gradio-6.34-F97316?logo=gradio&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-1.5.9-blue)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-INT8-005CED?logo=onnx&logoColor=white)

---

## Key Highlights

- **Explicit Branching & Abstention**: Routes queries across `generate_answer`, `grade_with_llm` (middle-band confidence), and `abstain_with_hint` using Apache Burr state transitions (`when` / `expr` / `default`).
- **Bilingual Query Support**: Local language detection (`detect_language`) avoids unnecessary LLM calls for Vietnamese queries, while non-Vietnamese queries route through `rewrite_query` and receive answers in the question's language with Vietnamese **Passage** citations.
- **CPU-Optimized Reranking (~5x Faster)**: Dynamic per-channel **ONNX INT8** quantization cuts `BgeReranker` latency from `337.7 ms` to `66.8 ms` on CPU (`< 0.01` score delta), keeping end-to-end p95 well under `8s`.
- **Privacy-First Public Mode ([ADR 0001](./docs/adr/0001-public-demo-stores-no-question-content.md))**: Public deployment disables Burr persistence and content tracking, logging only anonymous latency and action-path metadata (`extract_anonymous_metadata`).
- **Bilingual `VI / EN` Gradio UI**: 2-tab workspace (`Ask & Answer` + `Evaluation`) with side-by-side **Passage** evidence, **Burr Trace**, pre-computed benchmark comparison, and live re-run support.

---

## Architecture

```mermaid
flowchart TD
    Q["User Question"] --> DL["detect_language (local)"]
    DL -- "language == 'vi'" --> EMB["embed_query (BAAI/bge-m3)"]
    DL -- "language != 'vi'" --> RW["rewrite_query (LLM)"] --> EMB
    EMB --> RET["retrieve_hybrid (ChromaDB + BM25 + RRF)"]
    RET -- "use_reranker=True" --> RR["rerank (mMiniLMv2 ONNX INT8: top-20 → top-5)"]
    RET -- "use_reranker=False" --> BRANCH
    RR --> BRANCH{"top_score"}
    BRANCH -- ">= high_threshold" --> GEN["generate_answer (LLM + [id=...] citations)"]
    BRANCH -- "low <= score < high & budget" --> GRADE["grade_with_llm (LLM)"]
    GRADE -- "RELEVANT" --> GEN
    GRADE -- "IRRELEVANT" --> ABS["abstain_with_hint (closest Passage)"]
    BRANCH -- "< low_threshold" --> ABS
```

### Burr UI Execution Traces (Local Observability)

| Answer with Citations | Abstention with Closest Passage | Non-Vietnamese Query Rewrite |
| :---: | :---: | :---: |
| ![Answer trace](./docs/images/trace-answer.png) | ![Abstention trace](./docs/images/trace-abstention.png) | ![Rewrite trace](./docs/images/trace-rewrite.png) |

---

## Two Interfaces: Gradio UI vs. Burr UI

The project separates its **user-facing demo** from **developer observability** to enforce privacy ([ADR 0001](./docs/adr/0001-public-demo-stores-no-question-content.md)):

| Interface | Audience | Mode & Persistence | Purpose |
| :--- | :--- | :--- | :--- |
| **Gradio UI** ([ui.py](./src/viquad_rag/ui.py), [app.py](./app.py)) | **End Users (Public)** | `mode="public"` — no question history or `State` saved to disk | Bilingual `VI / EN` Q&A with **Passage** citations, evaluation tab, and an ephemeral anonymous `Burr Trace` latency table for the active request only |
| **Burr UI** (`burr` CLI) | **Developers (Local)** | `mode="local"` with `enable_tracking=True` (e.g. [m2_trace_demo.py](./src/viquad_rag/eval/m2_trace_demo.py)) | Interactive graph visualization, executed branch highlighting, step-by-step `State` inspection, and run history stored in `~/.burr` |

---

## Evaluation & Benchmarks

### 1. Retrieval Comparison on `validation` (500 Stratified Cases)

| Configuration | Recall@5 | Correct Abstention | False Abstention | Latency p95 (ms) |
| :--- | :---: | :---: | :---: | :---: |
| Dense (`BAAI/bge-m3`) | 0.8567 | 0.6727 | 0.4925 | 33.77 |
| Hybrid (Dense + BM25 + RRF) | 0.8537 | 0.3939 | 0.2776 | 41.99 |
| **Hybrid + Rerank** (`mMiniLMv2`) | **0.9224** | 0.4242 | **0.2627** | 815.64 |

### 2. CPU Latency & ONNX INT8 Optimization

- **Step-level Breakdown (50 `validation` cases, PyTorch)**: `embed` 86.7 ms | `dense_search` 3.7 ms | `bm25_search` 9.7 ms | `rrf_fusion` 0.03 ms | `rerank` 812.5 ms (~89% of retrieval latency). `parallel_retrieval` defaults to `False` since e2e gain was negligible (~0.2%).
- **Reranker Quantization (20 candidates, CPU)**: PyTorch `337.7 ms` (score `0.9200`) → **ONNX INT8 `66.8 ms`** (score `0.9118`), achieving a **~5.0x speedup**.

### 3. End-to-End Evaluation (`hybrid+rerank`, `RERANKER_BACKEND=onnx-int8`)

> *Note:* In UIT-ViQuAD2.0, the public `test` split is a blind evaluation split (ground-truth `answers` and `is_impossible` are hidden), so **EM / Token F1** and **Correct Abstention** are measured on a stratified `validation` sample, while `test` measures **Recall@5**, **False Abstention**, and end-to-end latency. Because the system generates full natural-language answers with `[id=...]` citations, Token F1 and Recall@5 are the primary quality indicators.

| Split / Sample | Recall@5 | EM | Token F1 | Correct Abstention | False Abstention | Latency mean / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `validation` (n=30, 21 ans / 9 unans) | 0.8095 | 0.0000 | 0.2003 | 0.4444 | 0.1905 | 3798.16 / 8156.54 |
| `test` (n=50, blind split) | **0.9400** | - | - | - | 0.5600 | 2752.69 / **4995.84** |

---

## Security & Privacy

- **Zero Content Storage in Public Mode**: Enforced by `mode="public"` in [app.py](./src/viquad_rag/app.py) and [ADR 0001](./docs/adr/0001-public-demo-stores-no-question-content.md); disables Burr persistence/tracking and never logs user questions or answers.
- **Gemini Free-Tier Notice**: The UI displays a clear notice that queries are sent to Google Gemini (free tier).
- **Input & Abuse Guards ([security.py](./src/viquad_rag/security.py))**:
  - Question length capped at 500 characters (`MAX_QUESTION_LEN`).
  - Per-IP rate limiting (`10 req/min`, `30 req/day`) and global daily cap (`400 req/day`).
  - Two-layer prompt-injection defense: input pattern filtering + `<user_question>` / `<passage>` XML delimiter isolation in [actions.py](./src/viquad_rag/actions.py).
- **Dependency Audit**: Audited with `pip-audit` (`pillow` upgraded to `13.0.0`; 14 remaining upstream advisories without available fixes in `chromadb 1.5.9`, `orjson 3.13.0`, and `pillow 13.0.0`).

---

## Quickstart (Local)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file (never commit):

```env
GEMINI_API_KEY=your_key_here
# Optional fallback provider:
# LLM_PROVIDER=groq
# GROQ_API_KEY=your_groq_key
# Optional CPU optimization:
RERANKER_BACKEND=onnx-int8
USE_RERANKER=true
```

Ingest the dataset (if `.chroma/` and `data/passages.jsonl` are not yet generated) and launch the **Gradio UI** (public/user mode):

```bash
PYTHONPATH=src python -m viquad_rag.ingest
python app.py
```

To inspect full **Burr Action** graphs and step-by-step `State` locally in the **Burr UI** (developer mode):

```bash
PYTHONPATH=src python -m viquad_rag.eval.m2_trace_demo
burr
```

Run the offline unit test suite:

```bash
pytest -v
```

---

## Dataset & Purpose

- **Dataset**: [taidng/UIT-ViQuAD2.0](https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0/viewer/default/train?p=1&row=192) on Hugging Face — Vietnamese Wikipedia reading comprehension dataset containing answerable and unanswerable questions (deduplicated into **5,317 Passages** during ingest).
- **Modifications**: `data/cases_en_eval.jsonl` is a translated subset derived from UIT-ViQuAD2.0 for cross-lingual (`rewrite_query`) evaluation and is explicitly marked as translated data.
- **License & Code–Data Separation**:
  - The UIT-ViQuAD2.0 dataset is used under **CC BY-NC-SA 4.0** (non-commercial, attribution required, ShareAlike for derivative datasets; the HF dataset card did not explicitly list a license tag at check time, so CC BY-NC-SA 4.0 from the original dataset release is followed).
  - **Code and data are kept strictly separated**: `data/` and `.chroma/` are excluded from version control (`.gitignore`), and this repository contains only application code, evaluation scripts, and pre-computed aggregate metrics.
- **Purpose**: This is a **personal, non-commercial portfolio and learning project** created to explore **Apache Burr** (state machines, branching transitions, observability, persistence, hooks/tracing) and production-minded RAG engineering.

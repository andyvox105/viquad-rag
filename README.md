---
title: Vietnamese RAG on Apache Burr
emoji: 🔍
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
---

# Vietnamese RAG on Apache Burr (UIT-ViQuAD2.0)

Hệ thống hỏi đáp tiếng Việt (RAG) xây dựng trên **Apache Burr**, sử dụng bộ dữ liệu **UIT-ViQuAD2.0** (Wikipedia tiếng Việt). Dự án tập trung vào tính minh bạch của luồng quyết định (**Burr Action**), khả năng từ chối trả lời (**Abstention**) kèm gợi ý **Passage** gần nhất khi không có đáp án, và tối ưu suy luận CPU miễn phí.

> Thuật ngữ chuẩn của dự án được định nghĩa tại [GLOSSARY.md](./GLOSSARY.md).

---

## Kiến trúc đồ thị Burr

```mermaid
flowchart TD
    Q["Câu hỏi người dùng"] --> DL["detect_language (local)"]
    DL -- "language == 'vi'" --> EMB["embed_query (BAAI/bge-m3)"]
    DL -- "language != 'vi'" --> RW["rewrite_query (LLM)"] --> EMB
    EMB --> RET["retrieve_hybrid (ChromaDB + BM25 + RRF)"]
    RET -- "use_reranker=True" --> RR["rerank (mMiniLMv2 top-20 -> top-5)"]
    RET -- "use_reranker=False" --> BRANCH
    RR --> BRANCH{"top_score"}
    BRANCH -- ">= high_threshold" --> GEN["generate_answer (LLM + trích dẫn)"]
    BRANCH -- "low <= score < high & budget" --> GRADE["grade_with_llm (LLM)"]
    GRADE -- "RELEVANT" --> GEN
    GRADE -- "IRRELEVANT" --> ABS["abstain_with_hint (Passage gần nhất)"]
    BRANCH -- "< low_threshold" --> ABS
```

### Quan sát luồng thực thi trên Burr UI (M2)

| Trả lời có trích dẫn | Abstention kèm gợi ý | Rewrite câu hỏi tiếng Anh |
| :---: | :---: | :---: |
| ![Answer trace](./docs/images/trace-answer.png) | ![Abstention trace](./docs/images/trace-abstention.png) | ![Rewrite trace](./docs/images/trace-rewrite.png) |

---

## Số liệu đánh giá thực tế

### 1. So sánh phương pháp truy xuất trên `validation` (M1, 500 câu phân tầng)

| Cấu hình | Recall@5 | Correct Abstention | False Abstention | Latency p95 (ms) |
| :--- | :---: | :---: | :---: | :---: |
| Dense (`bge-m3`) | 0.8567 | 0.6727 | 0.4925 | 33.77 |
| Hybrid (Dense + BM25 + RRF) | 0.8537 | 0.3939 | 0.2776 | 41.99 |
| **Hybrid + Rerank** (`mMiniLMv2`) | **0.9224** | 0.4242 | **0.2627** | 815.64 |

### 2. Benchmark độ trễ CPU & ONNX int8 (M4 & M5)

- **Benchmark M4 (50 câu `validation`, PyTorch)**: `embed` 86.7 ms | `dense_search` 3.7 ms | `bm25_search` 9.7 ms | `rrf_fusion` 0.03 ms | `rerank` 812.5 ms (~89% tổng thời gian). Giữ `parallel_retrieval=False` mặc định vì lợi ích e2e không đáng kể (~0.2%).
- **Benchmark Reranker (`onnx-int8` vs `torch`, 20 candidates)**: giảm từ **337.7 ms** (score `0.9200`) xuống **66.8 ms** (score `0.9118`) — nhanh hơn **~5.0x** trên CPU.

### 3. Đánh giá End-to-End M5 (`hybrid+rerank`, `RERANKER_BACKEND=onnx-int8`)

> *Lưu ý*: Trong UIT-ViQuAD2.0, tập `test` công khai là blind split (ẩn `answers` và `is_impossible`), nên **EM/Token F1** và **Correct Abstention** được đo trên mẫu phân tầng của `validation`, còn `test` đo **Recall@5**, **False Abstention** và độ trễ e2e. Do hệ thống sinh câu trả lời tự nhiên kèm trích dẫn `[id=...]`, EM mang tính tham khảo bên cạnh Token F1 và Recall@5.

| Split / Mẫu | Recall@5 | EM | Token F1 | Correct Abstention | False Abstention | Latency mean / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `validation` (n=30, 21 ans / 9 unans) | 0.8095 | 0.0000 | 0.1663 | 0.3333 | 0.1429 | 2709.34 / 4779.98 |
| `test` (n=50, blind split) | **0.9400** | - | - | - | 0.5600 | 2752.69 / 4995.84 |

---

## Bảo mật & Quyền riêng tư

Theo [ADR 0001](./docs/adr/0001-public-demo-stores-no-question-content.md) và [PRD.md](./docs/PRD.md):
- **Không lưu nội dung câu hỏi ở bản public**: `mode="public"` cấm bật Burr persistence & tracking; chỉ ghi metadata ẩn danh (`extract_anonymous_metadata`).
- **Thông báo Gemini free tier**: Giao diện hiển thị cảnh báo câu hỏi được gửi tới Google Gemini free tier.
- **Chống lạm dụng & Prompt Injection**:
  - Giới hạn độ dài tối đa 500 ký tự (`MAX_QUESTION_LEN`).
  - Rate limit theo IP: 10 req/phút (`IP_RPM_LIMIT`), 30 req/ngày (`IP_DAILY_LIMIT`), trần toàn hệ thống 400 req/ngày (`GLOBAL_DAILY_LIMIT`).
  - Lọc mẫu injection đầu vào + bọc `<user_question>` / `<passage>` trong prompt.
- **Kiểm soát dependency**: Đã chạy `pip-audit` trên môi trường cài đặt (`pillow` nâng lên `13.0.0`; còn 14 cảnh báo chưa có bản vá upstream trên `chromadb 1.5.9`, `orjson 3.13.0`, `pillow 13.0.0`).

---

## Cài đặt & Chạy Local

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Tạo file `.env` (không commit):
```env
GEMINI_API_KEY=your_key_here
# Tùy chọn: LLM_PROVIDER=groq, GROQ_API_KEY=your_groq_key
# Tùy chọn tối ưu CPU: RERANKER_BACKEND=onnx-int8, USE_RERANKER=true
```

Chạy ingest (nếu chưa có `data/passages.jsonl` và `.chroma/`):
```bash
python -m viquad_rag.ingest
```

Chạy giao diện Gradio:
```bash
python app.py
```

Chạy kiểm thử offline:
```bash
pytest -v
```

---

## Cấu trúc mã nguồn & Giấy phép

- **Mã nguồn (`src/viquad_rag/`, `tests/`, `app.py`)**: Tách biệt hoàn toàn khỏi thư mục `data/` (không commit dữ liệu dataset vào git).
- **Dữ liệu (`UIT-ViQuAD2.0`)**: Nguồn Wikipedia tiếng Việt (`CC BY-SA`); dataset áp dụng giấy phép `CC BY-NC-SA 4.0` (phi thương mại, ghi nguồn, ShareAlike — *trạng thái: chưa xác minh trực tiếp trường license trên Hugging Face dataset card*). Tập eval phụ tiếng Anh (`data/cases_en_eval.jsonl`) là dữ liệu dịch kiểm tay dùng cho mục đích đánh giá học thuật.

# PRD: Vietnamese RAG on Apache Burr (bản nháp v0.1)

Nguồn: phiên grill-with-docs ngày 2026-12-24. Thuật ngữ theo [GLOSSARY.md](../GLOSSARY.md). Mục `TBD` là điều chưa xác minh hoặc chưa quyết định.

## 1. Executive Summary

- **Problem Statement**: Hầu hết demo RAG không biết từ chối khi kho tri thức không có đáp án, và người học khó thấy bên trong luồng quyết định của một ứng dụng LLM.
- **Proposed Solution**: Hệ thống hỏi đáp tiếng Việt trên Apache Burr, dùng UIT-ViQuAD2.0. Nó trả lời có trích dẫn **Passage**, biết thực hiện **Abstention** kèm gợi ý, và có bảng đánh giá trực tiếp.
- **Success Criteria** (đã hiệu chỉnh phần Recall@5 sau baseline M0; các mục còn lại vẫn là tạm):
  1. Recall@5 ≥ 0.90 trên **Eval Case** có đáp án khi bật hybrid + reranker (baseline dense M0 đạt **0.8628** trên 2.653 câu `validation`).
  2. **Abstention** đúng ≥ 0.75 và false-abstain ≤ 0.15 trên `test` (ngưỡng chỉnh trên `validation`, đo `test` một lần).
  3. Độ trễ p95 < 8 giây trên bản deploy.
  4. Bản demo công khai chạy, chi phí phát sinh bằng 0.
  5. Mỗi milestone M0–M5 giới thiệu ít nhất một khái niệm Burr mới và có ghi chú học.

## 2. User Experience & Functionality

### Personas
- **Người tuyển dụng/kỹ sư xem portfolio**: dành vài phút, có thể không đọc được tiếng Việt.
- **Chính tác giả**: người học Burr, cần quan sát từng bước và so sánh cấu hình.

### User Stories và Acceptance Criteria
1. *Là người xem, tôi muốn hỏi bằng tiếng Việt và nhận câu trả lời kèm trích dẫn **Passage** để kiểm chứng.*
   - Trả lời hiển thị cùng **Passage** nguồn; mỗi câu trả lời có ít nhất một trích dẫn.
2. *Là người xem, tôi muốn hệ thống nói rõ khi không tìm thấy đáp án để không bị trả lời sai.*
   - Khi **Abstention**, UI nêu lý do và **Passage** gần nhất (dựa trên `plausible_answers`/điểm retrieval).
3. *Là người xem nói tiếng Anh, tôi muốn hỏi bằng tiếng Anh và nhận câu trả lời bằng tiếng Anh.*
   - Câu hỏi không phải tiếng Việt đi qua `rewrite_query`; trích dẫn giữ nguyên tiếng Việt.
4. *Là người xem, tôi muốn thấy các bước hệ thống đã đi qua.*
   - UI hiển thị chuỗi **Burr Action** và nhánh đã chọn cho mỗi câu hỏi.
5. *Là người xem, tôi muốn xem số liệu đánh giá.*
   - Bảng hiển thị EM/F1, Recall@5, Abstention đúng/sai trên các **Eval Case**.
6. *Là tác giả, tôi muốn bật/tắt reranker và so sánh số liệu.*
   - Cấu hình bật/tắt không cần sửa code; kết quả eval lưu lại theo cấu hình.
7. *Là tác giả, tôi muốn tiếp tục một phiên bị gián đoạn ở local.*
   - Persistence local khôi phục phiên từ bước dừng (M3).

### Non-Goals
- Xác thực người dùng, WAF, hội thoại nhiều lượt, huấn luyện/tinh chỉnh model, dùng thương mại, UI tuỳ biến ngoài Gradio, dùng thẻ thanh toán.

## 3. AI System Requirements

### Tool Requirements
- Burr (`burr[start]`), ChromaDB, `BAAI/bge-m3` và reranker (ONNX int8, chạy local), BM25, Gemini API (free tier), thư viện nhận diện ngôn ngữ local, Gradio.
- Ngân sách Gemini: tối đa 1 lượt cho đường chính, tối đa 2 lượt khi có `grade_with_llm` hoặc `rewrite_query`; hết quota ngày trả thông báo thân thiện.

### Evaluation Strategy
- Khử trùng lặp theo `hash(title, context)` sau chuẩn hoá NFC → khoảng 5.109 **Passage**; **Question Case** nằm riêng.
- Hiệu chỉnh ngưỡng **Abstention** trên `validation`; `test` đo đúng một lần.
- Tập eval phụ khoảng 50 câu dịch sang tiếng Anh, kiểm tay, ghi rõ là dữ liệu dịch.
- So sánh: dense, hybrid, hybrid + reranker (Recall@5, độ trễ).

## 4. Technical Specifications

- **Architecture Overview** (nháp): `embed_query` → `retrieve_hybrid` → `rerank` → rẽ nhánh theo điểm → `generate_answer` | `grade_with_llm` | `abstain_with_hint`; `rewrite_query` chèn đầu luồng khi không phải tiếng Việt. State chỉ chứa dữ liệu tuần tự hoá được. Chi tiết: bản thiết kế ở `viquad_burr_rag_design.md` (artifact của phiên làm việc).
- **Integration Points**: Gemini API, ChromaDB cục bộ (có thể chuyển sang Postgres), HF Spaces (TBD, chờ xác minh miễn phí).
- **Security & Privacy**:
  - Rate limit theo IP, trần lượt gọi ngày, giới hạn độ dài câu hỏi.
  - Chống prompt injection; không ghi nội dung câu hỏi vào log.
  - Secret chỉ nằm trong secret store của nền tảng deploy; pin dependency và chạy `pip-audit`.
  - Bản public không lưu nội dung câu hỏi (ADR 0001); có thông báo hiển thị rằng Gemini free tier có thể dùng dữ liệu đầu vào.
- **Giấy phép**: dữ liệu CC BY-NC-SA 4.0 (phi thương mại, ghi nguồn, ShareAlike cho dữ liệu dẫn xuất); code tách riêng.

## 5. Risks & Roadmap

### Phased Rollout
- **M0**: khử trùng lặp, ingest, dense retrieval, State và `@action` tuyến tính, đo Recall@5 baseline.
- **M1**: transitions (`when`/`expr`/`default`), Abstention, hybrid, reranker, `rewrite_query`.
- **M2**: tracking và Burr UI.
- **M3**: persistence local, tiếp tục từ chỗ dừng.
- **M4**: hooks, tracing, parallelism.
- **M5**: eval đầy đủ, Gradio, bảo mật, deploy, README.

### Technical Risks
- HF Spaces miễn phí chưa xác minh; nếu cần gói trả phí, quay về local + video.
- Hạn mức Gemini free tier nhỏ và có thể thay đổi; một số model có thể yêu cầu billing (TBD kiểm tra).
- Độ trễ CPU của reranker và `bge-m3` có thể vượt p95 < 8 giây; cần benchmark.
- Cold start của Space sau khi ngủ.
- Ngưỡng Success Criteria là ước lượng, chưa có baseline.

# Implementation Plan: Vietnamese RAG on Burr

Dựa trên [PRD.md](./PRD.md), [GLOSSARY.md](../GLOSSARY.md) và [ADR 0001](./adr/0001-public-demo-stores-no-question-content.md). Mỗi milestone có điều kiện hoàn thành đo được.

## M-1. Xác minh sự kiện (trước khi viết code)
- [x] HF Spaces Gradio "CPU basic" (2 vCPU, 16 GB, FREE): người dùng xác nhận từ trang tạo Space (2026-12-24). Còn nên tạo Space thử khi tới M5 để chắc không bị chặn.
- [x] AI Studio (người dùng gửi 2026-12-24, đọc theo dạng đã dùng / giới hạn): **Gemini 3.5 Flash Lite** và **Gemini 3.1 Flash Lite**: 15 RPM, 250K TPM, 500 RPD. **Gemini 2.5 Flash Lite**: 10 RPM, 20 RPD. Các model Flash/khác trong bảng: 5 RPM, 20 RPD. Quota tính theo project, hết ngày dùng reset theo giờ Pacific. Hệ quả: chỉ hai model Flash Lite đủ dùng cho demo; ngân sách ≤ 2 lượt/câu hỏi ⇒ tối đa ~250 câu/ngày cho cả bản public. Cần đo chất lượng tiếng Việt của hai model này ở M1 và dùng một làm dự phòng cho model kia.
- [ ] Giấy phép: abstract bài báo chỉ nói "freely available", đó **không phải giấy phép**. Cần đọc trường `license` trên dataset card. Trong lúc chờ, coi là CC BY-NC-SA 4.0 (chưa xác minh); nguồn Wikipedia tiếng Việt vốn là CC BY-SA nên ShareAlike áp dụng dù sao.
- [ ] Đọc `examples/adaptive-crag`, `examples/pytest` trong repo `burr` làm tham chiếu.

**Xong khi**: ba mục `TBD` trong PRD được cập nhật bằng giá trị thật.

## M0. Khung dự án + baseline (học: State, `@action`, đồ thị tuyến tính)
- [x] Khởi tạo repo `viquad-rag`: `pyproject.toml`, pin dependency (`requirements.txt`), `.gitignore` (không commit key, model, vector store), test offline.
- [x] `ingest.py`: tải dataset, chuẩn hoá NFC, khử trùng lặp theo `hash(title, context)` → **Passage** (đo thực tế: **5.317** Passage từ 39.569 dòng gốc), tách **Question Case** riêng với `gold_passage_id`.
- [x] Tính trước embedding `bge-m3`, nạp ChromaDB (`chroma_count = 5317`).
- [x] Đồ thị tuyến tính: `embed_query` → `retrieve` → `generate_answer`; State chỉ chứa dữ liệu tuần tự hoá được; dependency tiêm bằng `.bind(...)`.
- [x] `eval/`: Recall@5 trên `validation` đạt **0.8628** (2.289 / 2.653 câu có đáp án); test đơn vị cho từng **Burr Action** với `pytest` (6/6 pass).

**Xong khi**: số liệu Recall@5 baseline đã ghi lại → hiệu chỉnh lại các ngưỡng trong PRD mục 1. *(Đã xong 2026-12-24)*

## M1. Rẽ nhánh và Abstention (học: transitions `when`/`expr`/`default`)
- [x] BM25 + RRF (hybrid); reranker bật/tắt bằng cấu hình; chỉ rerank top-20.
- [x] Nhánh theo điểm: `generate_answer` | `grade_with_llm` (vùng giữa) | `abstain_with_hint`.
- [x] Hiệu chỉnh ngưỡng trên `validation`; đo `test` đúng một lần ở cuối M5.
- [x] `rewrite_query` khi ngôn ngữ ≠ tiếng Việt (nhận diện local, mặc định tiếng Việt nếu < ~4 từ); trả lời theo ngôn ngữ câu hỏi.
- [x] Bộ đếm lượt gọi Gemini ≤ 2 mỗi câu hỏi, xử lý hết quota bằng thông báo thân thiện.
- [x] Tập eval phụ ~50 câu tiếng Anh (dịch + kiểm tay, gắn nhãn dữ liệu dịch, CC BY-NC-SA).

**Xong khi**: bảng so sánh dense / hybrid / hybrid+rerank (Recall@5, độ trễ) và tỉ lệ Abstention đúng/sai trên `validation`. *(Đã xong 2026-12-25)*

## M2. Quan sát (học: tracking, Burr UI)
- [x] Gắn tracker cục bộ; xem chuỗi bước và nhánh trên Burr UI.
- [x] Chụp ảnh các trường hợp: trả lời, abstain, rewrite.

**Xong khi**: mỗi nhánh có ít nhất một trace dùng được trong README. *(Đã xong 2026-12-25)*

## M3. Persistence (học: persister, tiếp tục từ chỗ dừng)
- [x] Persister SQLite ở local; kịch bản ngắt giữa chừng rồi khôi phục (kiểm chứng bằng test chứ không chỉ chạy tay).
- [x] Đảm bảo chế độ public **tắt** persistence/tracking nội dung (ADR 0001); chỉ ghi metadata ẩn danh.
- [x] Ghi chú thiết kế để chuyển sang Postgres sau này (chưa triển khai) tại [postgres-migration.md](./postgres-migration.md).

**Xong khi**: test khôi phục phiên pass; cấu hình public được kiểm tra không ghi câu hỏi.

## M4. Hooks, tracing, parallelism
- [ ] Hook đo độ trễ từng **Burr Action**.
- [ ] Tracing các sub-step (embed, vector search, BM25, rerank).
- [ ] Thử chạy song song dense và BM25; giữ lại chỉ khi đo được lợi ích.

**Xong khi**: bảng độ trễ theo bước; quyết định có giữ parallelism hay không, kèm số liệu.

## M5. Sản phẩm, bảo mật, deploy
- [ ] Gradio: hỏi đáp có trích dẫn, hiển thị chuỗi bước, bảng số liệu eval, thông báo về dữ liệu gửi tới Gemini.
- [ ] Bảo mật (PRD mục 4): rate limit theo IP, trần ngày, giới hạn độ dài, chống prompt injection, không log nội dung, secret ngoài image, `pip-audit`.
- [ ] Benchmark ONNX int8 trên CPU của nền tảng deploy; xác nhận p95 < 8 giây hoặc điều chỉnh (ví dụ tắt reranker ở bản public).
- [ ] Deploy theo kết quả M-1; kiểm thử cold start.
- [ ] README: sơ đồ, số liệu thật, ghi nguồn và giấy phép dataset, phần code/data tách biệt.
- [ ] Đo `test` đúng một lần và công bố.

**Xong khi**: các tiêu chí 1–5 trong PRD mục 1 được đánh giá bằng số liệu thật, không phải ước lượng.

## Phụ thuộc
M-1 → M0 → M1 → (M2, M3 song song được) → M4 → M5. M1 phụ thuộc baseline của M0.

## Quy tắc Git & GitHub Issue / Label (bắt buộc)
- Khi hoàn thành mỗi milestone (đã pass kiểm thử): **bắt buộc** `git commit` theo Conventional Commits và `git push origin main` (chỉ push nhánh thường, không force-push).
- Khi hoàn thành và đóng một Issue: **bắt buộc** gỡ các nhãn trạng thái (`ready-for-agent`, `blocked`, `needs-info`).
- Khi Issue tiền đề đã đóng theo mục **Phụ thuộc**: **bắt buộc** gỡ `blocked` và gắn `ready-for-agent` cho các Issue kế tiếp đã đủ điều kiện triển khai.

## Rủi ro cần theo dõi
- Hạn mức Gemini hoặc chính sách HF Spaces thay đổi.
- Độ trễ CPU vượt mục tiêu → tắt reranker ở bản public.
- Ngưỡng PRD quá cao/thấp → điều chỉnh sau M0, ghi lý do.

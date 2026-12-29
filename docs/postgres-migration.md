# Hướng dẫn chuyển persistence sang PostgreSQL

Hệ thống hiện dùng `SQLitePersister` của Apache Burr (`0.42.0`) cho môi trường `local` và tắt persistence ở chế độ `public` theo [ADR 0001](./adr/0001-public-demo-stores-no-question-content.md). Khi cần triển khai đa tiến trình hoặc lưu checkpoint tập trung trên máy chủ riêng, chuyển từ SQLite sang `PostgreSQLPersister` bằng cách thay lớp persister trong [`build_app`](../src/viquad_rag/app.py) mà không cần sửa đồ thị hay các **Burr Action**.

## Khi nào cần chuyển

- Giữ `SQLitePersister` cho phát triển cục bộ một tiến trình và kiểm thử tự động.
- Chuyển sang PostgreSQL chỉ khi cần nhiều worker cùng chia sẻ trạng thái phiên hoặc cần sao lưu tập trung ở môi trường tự vận hành.
- Không bật persistence cho bản demo công khai miễn phí trên Hugging Face Spaces nếu chưa thay đổi chính sách lưu trữ dữ liệu trong [ADR 0001](./adr/0001-public-demo-stores-no-question-content.md).

## Phụ thuộc cần cài thêm

Apache Burr `0.42.0` cung cấp module `burr.integrations.persisters.postgresql` dựa trên `psycopg2`. Cần cài thêm extra `postgresql`:

```bash
pip install "burr[postgresql]"
```

(Nếu dùng async với `AsyncBaseStatePersister`, Burr có thêm module `burr.integrations.persisters.b_asyncpg`.)

## Thay đổi thiết kế dự kiến trong mã nguồn

1. Thêm tham số cấu hình backend (ví dụ `persister_backend: Literal["sqlite", "postgres"] = "sqlite"`) hoặc một factory `create_persister(...)` đặt ngoài `ApplicationBuilder`.
2. Khi `persister_backend == "postgres"` (chỉ hợp lệ khi `mode == "local"` hoặc môi trường tự host được phép lưu nội dung câu hỏi):
   - Đọc chuỗi kết nối hoặc tham số (`PGHOST`, `PGPORT`, `PGDATABASE`, `PGUSER`, `PGPASSWORD`) từ biến môi trường, không lưu trong mã nguồn hay image.
   - Khởi tạo `PostgreSQLPersister` từ `burr.integrations.persisters.postgresql` và gọi `.initialize()` để tạo bảng checkpoint nếu chưa tồn tại.
   - Truyền đối tượng persister vào `.with_state_persister(persister)` và `.initialize_from(initializer=persister, ...)` giống hệt `SQLitePersister`.
3. Giữ nguyên rào chắn `mode == "public"` trong `build_app(...)` để chặn hoàn toàn việc bật persistence khi chạy demo công khai.

## Kiểm chứng khi nâng cấp

- Chạy test crash-and-resume trên database PostgreSQL thử nghiệm để xác nhận checkpoint được đọc/ghi theo `(app_id, partition_key)`.
- Kiểm tra lại chính sách dữ liệu và cập nhật hoặc thay thế [ADR 0001](./adr/0001-public-demo-stores-no-question-content.md) nếu có ý định bật persistence ngoài môi trường local.

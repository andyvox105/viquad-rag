# Bản demo công khai không lưu nội dung câu hỏi

Burr persistence và tracking lưu toàn bộ State, trong đó có câu hỏi của người dùng. Với bản demo công khai, chúng ta tắt cả hai và chỉ ghi metadata ẩn danh (độ trễ, nhánh đã đi qua, có **Abstention** hay không), để tránh rủi ro quyền riêng tư và PII. Persistence đầy đủ và tính năng tiếp tục từ chỗ dừng chỉ bật ở môi trường local.

## Considered Options

- Lưu đầy đủ, để xem lại trên Burr UI: bị loại vì phải chịu trách nhiệm với dữ liệu người dùng công khai.
- Lưu đầy đủ kèm TTL và thông báo: bị loại vì thêm công việc vận hành mà demo portfolio không cần.

## Consequences

- Bản public không thể điều tra lại một phiên cụ thể; việc gỡ lỗi dựa vào metadata và tái hiện ở local.
- Khi dùng Gemini free tier, Google có thể dùng đầu vào để cải thiện sản phẩm (chưa xác minh trực tiếp tại tài liệu Google), nên ngay cả khi ta không lưu, câu hỏi vẫn rời khỏi hệ thống. Cần có thông báo hiển thị trong UI.

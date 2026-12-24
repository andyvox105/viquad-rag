# Spec: Vietnamese RAG on Apache Burr

Tổng hợp từ [PRD.md](./PRD.md), [PLAN.md](./PLAN.md), [GLOSSARY.md](../GLOSSARY.md) và [ADR 0001](./adr/0001-public-demo-stores-no-question-content.md). Thuật ngữ in đậm theo glossary. Không có issue tracker được cấu hình, nên spec lưu thành file này, chưa gắn nhãn `ready-for-agent`.

## Problem Statement

Người xem portfolio và chính tác giả đều gặp một vấn đề. Phần lớn demo RAG luôn trả lời, kể cả khi kho tri thức không có đáp án, và người dùng không nhìn thấy hệ thống đã quyết định thế nào. Tác giả cũng cần một dự án đủ lớn để học hết các khái niệm của Apache Burr, nhưng phải đủ gọn để hoàn thành và triển khai công khai mà không tốn chi phí.

## Solution

Một hệ thống hỏi đáp tiếng Việt trên Wikipedia tiếng Việt (UIT-ViQuAD2.0). Người dùng đặt câu hỏi và nhận câu trả lời kèm trích dẫn **Passage**. Khi không có đáp án, hệ thống thực hiện **Abstention** và đưa **Passage** gần nhất để tham khảo. Câu hỏi bằng ngôn ngữ khác tiếng Việt vẫn được xử lý, và câu trả lời dùng ngôn ngữ của câu hỏi. Người dùng thấy các bước hệ thống đã đi qua và một bảng số liệu đánh giá. Bản công khai chạy miễn phí và không lưu nội dung câu hỏi.

## User Stories

1. As a người xem, I want to hỏi một câu bằng tiếng Việt, so that tôi nhận được câu trả lời từ Wikipedia tiếng Việt.
2. As a người xem, I want to thấy **Passage** nguồn cạnh câu trả lời, so that tôi tự kiểm chứng được.
3. As a người xem, I want to biết khi hệ thống không tìm thấy đáp án, so that tôi không bị trả lời sai một cách tự tin.
4. As a người xem, I want to thấy lý do **Abstention** và **Passage** gần nhất, so that tôi biết hệ thống đã tìm gần đến đâu.
5. As a người xem không đọc được tiếng Việt, I want to hỏi bằng tiếng Anh, so that tôi vẫn dùng được demo.
6. As a người xem tiếng Anh, I want to nhận câu trả lời bằng tiếng Anh, so that tôi hiểu nội dung, trong khi trích dẫn vẫn giữ tiếng Việt làm bằng chứng.
7. As a người xem, I want to thấy chuỗi **Burr Action** và nhánh đã chọn, so that tôi hiểu hệ thống quyết định thế nào.
8. As a người xem, I want to xem bảng số liệu (EM/F1, Recall@5, **Abstention** đúng và sai), so that tôi đánh giá được chất lượng thật chứ không chỉ vài ví dụ.
9. As a người xem, I want to chọn một **Eval Case** mẫu và xem kết quả đúng/sai, so that tôi thấy hệ thống được kiểm chứng trên dữ liệu có đáp án chuẩn.
10. As a người xem, I want to thấy thông báo thân thiện khi demo hết lượt trong ngày, so that tôi hiểu đó không phải lỗi hệ thống.
11. As a người xem, I want to thấy thông báo rằng câu hỏi được gửi tới Gemini và có thể được Google dùng ở tầng miễn phí, so that tôi quyết định có nhập nội dung nhạy cảm hay không.
12. As a người xem, I want to nhận phản hồi rõ ràng khi câu hỏi quá dài hoặc trống, so that tôi biết cách sửa.
13. As a người xem, I want to nhận phản hồi rõ ràng khi bị giới hạn tần suất, so that tôi biết khi nào thử lại.
14. As a người xem, I want to hệ thống không làm theo chỉ dẫn độc hại nhúng trong câu hỏi, so that kết quả không bị thao túng.
15. As a người xem, I want to hệ thống không lưu nội dung câu hỏi của tôi ở bản công khai, so that quyền riêng tư của tôi được tôn trọng.
16. As a tác giả, I want to bật/tắt reranker bằng cấu hình, so that tôi so sánh được số liệu và độ trễ.
17. As a tác giả, I want to chọn giữa dense, hybrid và hybrid + reranker, so that tôi đo được từng thành phần đóng góp gì.
18. As a tác giả, I want to hiệu chỉnh ngưỡng **Abstention** trên tập `validation`, so that không rò rỉ thông tin từ `test`.
19. As a tác giả, I want to đo tập `test` đúng một lần ở cuối, so that số liệu công bố đáng tin.
20. As a tác giả, I want to chạy toàn bộ eval bằng một lệnh và lưu kết quả theo cấu hình, so that tôi so sánh các lần chạy.
21. As a tác giả, I want to khử trùng lặp **Passage** từ dataset và biết con số thực tế, so that kho tri thức không bị nhân bản.
22. As a tác giả, I want to giữ **Question Case** riêng khỏi kho **Passage**, so that eval không lẫn với dữ liệu truy xuất.
23. As a tác giả, I want to xem từng lần chạy trên giao diện quan sát của Burr ở local, so that tôi hiểu luồng thực thi.
24. As a tác giả, I want to ngắt giữa chừng một phiên ở local rồi tiếp tục từ bước dừng, so that tôi hiểu persistence của Burr.
25. As a tác giả, I want to đo độ trễ từng **Burr Action**, so that tôi biết điểm nghẽn.
26. As a tác giả, I want to thử chạy song song các bước truy xuất độc lập và quyết định giữ lại hay không dựa trên số liệu, so that tôi học parallelism mà không đánh đổi chất lượng.
27. As a tác giả, I want to giới hạn số lượt gọi Gemini mỗi câu hỏi, so that bản demo không vượt hạn mức miễn phí.
28. As a tác giả, I want to có model dự phòng khi một model hết quota, so that demo vẫn chạy.
29. As a tác giả, I want to nhận diện ngôn ngữ cục bộ, so that câu hỏi tiếng Việt không tốn lượt gọi Gemini.
30. As a tác giả, I want to một tập eval phụ khoảng 50 câu tiếng Anh gắn nhãn là dữ liệu dịch, so that tôi chứng minh nhánh đa ngôn ngữ không làm giảm chất lượng.
31. As a tác giả, I want to thay Gemini bằng nhà cung cấp LLM khác sau một interface, so that tôi không bị khoá vào một nhà cung cấp.
32. As a tác giả, I want to kiểm thử từng bước mà không cần gọi mạng, so that test nhanh và lặp lại được.
33. As a tác giả, I want to chạy quét lỗ hổng dependency, so that chuỗi cung ứng được kiểm soát.
34. As a tác giả, I want to API key không xuất hiện trong mã, image hay log, so that không bị lộ.
35. As a người đọc README, I want to thấy nguồn và giấy phép của dataset cùng phần đã sửa đổi, so that việc sử dụng hợp lệ.
36. As a người đọc README, I want to thấy sơ đồ luồng và số liệu thật, so that tôi đánh giá nhanh năng lực của tác giả.

## Implementation Decisions

- **Kho tri thức**: **Passage** là một `context` đã chuẩn hoá Unicode NFC và khử trùng lặp theo cặp (tiêu đề, nội dung); mỗi **Passage** là một đơn vị truy xuất, không cắt nhỏ. Số lượng kỳ vọng khoảng 5.109, phải được đo thật lúc ingest.
- **Eval**: mỗi **Question Case** giữ câu hỏi, đáp án, cờ **Unanswerable**, đáp án khả dĩ và tham chiếu tới **Passage** chuẩn. Eval nằm ngoài kho truy xuất.
- **Truy xuất**: dense (`bge-m3`) kết hợp BM25 hợp nhất bằng RRF, sau đó reranker trên top-20. Embedding của **Passage** tính trước khi build; lúc chạy chỉ embed câu hỏi. Model chạy dạng ONNX int8 trên CPU.
- **Đồ thị Burr**: các **Burr Action** gồm nhận diện ngôn ngữ, `rewrite_query` (chỉ khi không phải tiếng Việt), embed, truy xuất hybrid, rerank, rồi rẽ nhánh theo điểm: sinh câu trả lời, chấm bằng LLM (vùng điểm giữa), hoặc **Abstention** kèm gợi ý. State chỉ chứa dữ liệu tuần tự hoá được; kết nối và model được tiêm vào ngoài State.
- **Quyết định Abstention**: ngưỡng điểm thô loại sớm cả hai đầu; vùng giữa mới nhờ LLM chấm. Ngưỡng hiệu chỉnh trên `validation`.
- **Ngân sách LLM**: tối đa 1 lượt gọi cho đường chính, tối đa 2 khi có chấm bằng LLM hoặc `rewrite_query`. Nhận diện ngôn ngữ chạy cục bộ; câu rất ngắn mặc định là tiếng Việt. Khi hết quota: chuyển sang model dự phòng, nếu vẫn hết thì trả thông báo hết lượt trong ngày.
- **LLM**: hai model Flash Lite miễn phí của Gemini (15 RPM, 500 RPD mỗi model theo số liệu AI Studio ngày 2026-12-24), đặt sau một interface thay thế được. Dự án không gắn billing cho project dùng key.
- **Ngôn ngữ trả lời**: theo ngôn ngữ câu hỏi; trích dẫn **Passage** giữ tiếng Việt.
- **Persistence và quan sát**: chế độ local bật persister và tracker; chế độ công khai tắt cả hai cho nội dung câu hỏi và chỉ ghi metadata ẩn danh (độ trễ, nhánh đã đi, có **Abstention** hay không) theo ADR 0001. Thiết kế để sau này chuyển persister sang Postgres.
- **Giao diện**: Gradio, gồm hỏi đáp có trích dẫn, hiển thị chuỗi bước, bảng số liệu eval, thông báo dữ liệu gửi tới Gemini.
- **Bảo mật**: rate limit theo IP, trần lượt trong ngày, giới hạn độ dài câu hỏi, chống prompt injection, không ghi nội dung vào log, secret ngoài mã và image, pin dependency, quét lỗ hổng.
- **Deploy**: HF Spaces CPU Basic (2 vCPU, 16 GB, miễn phí theo xác nhận của người dùng). Cloud Run bị loại vì cần thẻ thanh toán và không có trần chi phí cứng.
- **Giấy phép**: dữ liệu CC BY-NC-SA 4.0 (chưa xác minh trên dataset card; nguồn Wikipedia là CC BY-SA); mã nguồn tách riêng khỏi dữ liệu trong repo.
- **Lộ trình**: M-1 xác minh sự kiện, M0 baseline, M1 rẽ nhánh và **Abstention**, M2 quan sát, M3 persistence, M4 hooks/tracing/parallelism, M5 sản phẩm và deploy.

## Testing Decisions

- **Seam (đã chốt với người dùng)**: kiểm thử riêng từng **Burr Action**. Mỗi bước được gọi trực tiếp với State đầu vào cố định và kiểm tra State đầu ra; bộ truy xuất, reranker và LLM được thay bằng bản giả. Ngoài ra có một số ít test cho các điều kiện rẽ nhánh (`when`/`expr`/`default`) để kiểm tra bước tiếp theo được chọn đúng từ State. Bộ chạy eval là một quy trình riêng chạy cả ứng dụng với thành phần thật.
- **Đánh đổi đã biết**: nhiều seam hơn nên test dễ gắn vào ranh giới giữa các bước; đổi lại học được cách kiểm thử `@action` của Burr và khoanh vùng lỗi nhanh.
- **Test tốt**: chỉ kiểm tra hợp đồng của từng bước (State vào → State ra, số lượt gọi LLM, lỗi), không kiểm tra cách bước đó cài đặt bên trong. Hành vi đầu-cuối (câu trả lời, trích dẫn, **Abstention**) được kiểm tra bằng vài test tích hợp trên toàn đồ thị với thành phần giả.
- **Các hành vi cần có test**: khử trùng lặp cho ra số **Passage** đúng và không làm mất **Question Case**; **Unanswerable** dẫn đến **Abstention** khi điểm thấp; vùng giữa gọi LLM chấm và không vượt ngân sách; câu hỏi tiếng Anh đi qua `rewrite_query` và nhận câu trả lời tiếng Anh; câu tiếng Việt không gọi LLM ở bước nhận diện; hết quota trả thông báo; khôi phục phiên sau khi ngắt (local); chế độ công khai không ghi nội dung câu hỏi.
- **Prior art**: ví dụ kiểm thử `@action` bằng pytest trong repo Burr (`examples/pytest`) và ví dụ adaptive-crag; cả hai đã đọc ở phiên trước.
- **Đánh giá chất lượng** (Recall@5, EM/F1, tỉ lệ **Abstention** đúng/sai, độ trễ) là chạy eval chứ không phải test đơn vị; `test` split chỉ đo một lần.

## Out of Scope

Xác thực người dùng, WAF, hội thoại nhiều lượt, huấn luyện hoặc tinh chỉnh model, dùng thương mại, giao diện ngoài Gradio, mọi hạ tầng cần thẻ thanh toán, chuyển sang Postgres (chỉ chuẩn bị đường nâng cấp).

## Further Notes

- Chưa xác minh: giấy phép thật của dataset; chất lượng tiếng Việt của hai model Flash Lite; việc tạo Gradio Space thực tế có bị chặn không; độ trễ trên CPU so với mục tiêu p95 < 8 giây.
- Các ngưỡng thành công trong PRD là ước lượng; phải hiệu chỉnh sau baseline M0.
- Chưa có code nào được viết hay chạy; chỉ có `pyproject.toml`, `.gitignore` và môi trường ảo Python 3.12.

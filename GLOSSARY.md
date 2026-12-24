# Vietnamese RAG on Burr

Hệ thống hỏi đáp tiếng Việt (RAG) xây trên Apache Burr, dùng UIT-ViQuAD2.0, vừa để học Burr vừa là sản phẩm demo cho portfolio.

## Language

**Passage**:
Một đoạn `context` tiếng Việt đã khử trùng lặp, là đơn vị của knowledge base.
_Avoid_: Document, chunk, article

**Question Case**:
Một dòng gốc của dataset gồm câu hỏi, đáp án và cờ `is_impossible`, là đơn vị của đánh giá.
_Avoid_: Sample, test case, row

**Unanswerable**:
Thuộc tính của một **Question Case** mà **Passage** liên quan không chứa đáp án.
_Avoid_: Impossible, no-answer

**Abstention**:
Hành vi hệ thống từ chối trả lời một câu hỏi; đúng khi **Question Case** là **Unanswerable**, sai khi không phải.
_Avoid_: Refusal, fallback

**Burr Action**:
Một bước `@action` trong đồ thị Burr của hệ thống.
_Avoid_: Action, step, node

**Eval Case**:
Một **Question Case** được dùng trong lần chạy đánh giá cùng kết quả mong đợi.
_Avoid_: Case, test

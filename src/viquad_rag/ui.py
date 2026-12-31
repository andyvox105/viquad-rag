"""Gradio 2-tab UI for Vietnamese RAG on Apache Burr (ADR 0001 compliant)."""

from collections.abc import Callable
import json
from pathlib import Path
import time
from typing import Any

import gradio as gr

try:
    import spaces  # type: ignore[import-not-found]
except ImportError:
    spaces = None

from viquad_rag.app import build_app, extract_anonymous_metadata
from viquad_rag.hooks import LatencyMetricsHook
from viquad_rag.interfaces import (
    Embedder,
    LLMClient,
    PassageStore,
    Reranker,
    SparseRetriever,
)
from viquad_rag.security import (
    InMemoryRateLimiter,
    InputValidationError,
    RateLimitError,
    extract_client_ip,
    validate_question,
)

CUSTOM_CSS = """
.viquad-app h1, .viquad-app h2, .viquad-app h3 {
    text-wrap: balance;
}
.viquad-app table, .viquad-app .tabular-nums {
    font-variant-numeric: tabular-nums;
}
.viquad-passage-box, .viquad-answer-box {
    min-width: 0;
    overflow-wrap: anywhere;
}
.viquad-privacy-footer {
    font-size: 0.85rem;
    opacity: 0.85;
}
.viquad-app button:focus-visible,
.viquad-app input:focus-visible,
.viquad-app textarea:focus-visible,
.viquad-app select:focus-visible {
    outline: 2px solid #2563eb;
    outline-offset: 2px;
}
@media (prefers-reduced-motion: reduce) {
    .viquad-app *, .viquad-app *::before, .viquad-app *::after {
        animation-duration: 0.01ms !important;
        transition-duration: 0.01ms !important;
    }
}
"""

I18N: dict[str, dict[str, str]] = {
    "vi": {
        "title": "# Vietnamese RAG on Apache Burr",
        "subtitle": "Hỏi đáp Wikipedia tiếng Việt (UIT-ViQuAD2.0) với trích dẫn **Passage**, **Abstention** và theo dõi **Burr Action**.",
        "tab_ask": "Hỏi & Đáp",
        "tab_eval": "Đánh giá (Eval)",
        "q_label": "Câu hỏi (tiếng Việt hoặc tiếng Anh)",
        "q_info": "Tối đa 500 ký tự • Nhấn Enter hoặc bấm Gửi",
        "q_placeholder": "Nhập câu hỏi về Wikipedia tiếng Việt…",
        "ask_btn": "Gửi câu hỏi",
        "examples_label": "Ví dụ mẫu (VN · EN · Unanswerable)",
        "empty_status": "*Sẵn sàng. Nhập câu hỏi hoặc chọn một ví dụ bên trái để bắt đầu.*",
        "empty_answer": "*Câu trả lời kèm trích dẫn `[id=…]` (hoặc thông báo **Abstention**) sẽ hiển thị tại đây.*",
        "empty_passages": "*Các **Passage** được truy xuất và điểm số sẽ hiển thị tại đây.*",
        "err_hint": "⚠️ Kiểm tra lại độ dài/nội dung câu hỏi hoặc chờ hết giới hạn tần suất rồi thử lại.",
        "privacy": "🔒 **Quyền riêng tư:** Demo không lưu nội dung câu hỏi (chỉ ghi độ trễ và nhánh `Burr Action` ẩn danh); câu hỏi được gửi tới Google Gemini free tier.",
        "eval_intro": (
            "### 1. Tổng hợp kết quả đánh giá\n"
            "`Recall@5`: tỉ lệ tìm thấy Passage chuẩn trong top 5 • "
            "`Token F1`: độ trùng khớp từ (sau khi bỏ tag `[id=…]`) • "
            "`Abstention`: từ chối đúng câu không có đáp án / từ chối nhầm. "
            "*(Tập `test` của UIT-ViQuAD2.0 là blind split nên chỉ đo được Recall@5 và độ trễ.)*"
        ),
        "eval_compare_hdr": "### 2. Đối chiếu Eval Case mẫu",
        "eval_compare_desc": "Chọn một **Eval Case** bên trái để xem đáp án chuẩn và kết quả đã chạy sẵn, hoặc bấm **Chạy lại trực tiếp** để đối chiếu ngay ở cột phải.",
        "sample_dd_label": "Chọn Eval Case mẫu",
        "run_live_btn": "Chạy lại trực tiếp (tính vào rate limit)",
        "live_empty": "*Bấm **Chạy lại trực tiếp** bên trái để đối chiếu kết quả live của hệ thống với đáp án chuẩn.*",
        "live_acc": "Passage truy xuất & Chuỗi bước Burr",
    },
    "en": {
        "title": "# Vietnamese RAG on Apache Burr",
        "subtitle": "Vietnamese Wikipedia QA (UIT-ViQuAD2.0) with **Passage** citations, **Abstention**, and **Burr Action** trace.",
        "tab_ask": "Ask & Answer",
        "tab_eval": "Evaluation",
        "q_label": "Question (Vietnamese or English)",
        "q_info": "Max 500 chars • Press Enter or click Submit",
        "q_placeholder": "Ask a question about Vietnamese Wikipedia…",
        "ask_btn": "Submit",
        "examples_label": "Sample Questions (VN · EN · Unanswerable)",
        "empty_status": "*Ready. Enter a question or pick a sample on the left to start.*",
        "empty_answer": "*The answer with `[id=…]` citations (or an **Abstention** notice) will appear here.*",
        "empty_passages": "*Retrieved **Passages** and scores will appear here.*",
        "err_hint": "⚠️ Check question length/content or wait for the rate-limit window to reset.",
        "privacy": "🔒 **Privacy:** Public demo stores no question content (anonymous latency & `Burr Action` trace only); queries are sent to Google Gemini free tier.",
        "eval_intro": (
            "### 1. Benchmark Summary\n"
            "`Recall@5`: gold Passage in top 5 • "
            "`Token F1`: token overlap after stripping `[id=…]` citations • "
            "`Abstention`: correct refusal on Unanswerable / false refusal on answerable. "
            "*(UIT-ViQuAD2.0 `test` is a blind split, so only Recall@5 and latency are measurable.)*"
        ),
        "eval_compare_hdr": "### 2. Eval Case Comparison",
        "eval_compare_desc": "Pick an **Eval Case** on the left to inspect the gold answer vs pre-computed output, or click **Run Live** to compare side-by-side on the right.",
        "sample_dd_label": "Select sample Eval Case",
        "run_live_btn": "Run Live (counts toward rate limit)",
        "live_empty": "*Click **Run Live** on the left to compare a live system run against the gold answer.*",
        "live_acc": "Retrieved Passages & Burr Trace",
    },
}

SAMPLE_QUESTIONS = [
    ["Quốc hiệu đầu tiên của Việt Nam là gì?"],
    ["What was the first official name of Vietnam?"],
    ["Ai là người phát minh ra bóng đèn lượng tử năm 2099 tại Đà Nẵng?"],
]


def _load_eval_table(
    val_m1_path: Path = Path("data/m1_eval_validation.json"),
    val_m5_path: Path = Path("data/m5_val_eval.json"),
    test_path: Path = Path("data/m5_test_eval.json"),
) -> list[list[Any]]:
    rows: list[list[Any]] = []
    if val_m1_path.exists():
        data = json.loads(val_m1_path.read_text(encoding="utf-8"))
        for item in data:
            rows.append(
                [
                    f"validation M1 ({item.get('mode', '')})",
                    item.get("recall_at_k", "-"),
                    "-",
                    "-",
                    item.get("correct_abstention_rate", "-"),
                    item.get("false_abstention_rate", "-"),
                    item.get("latency_p95_ms", "-"),
                ]
            )
    if val_m5_path.exists():
        v = json.loads(val_m5_path.read_text(encoding="utf-8"))
        rows.append(
            [
                f"validation M5 ({'hybrid+rerank' if v.get('use_reranker') else 'hybrid'}, n={v.get('total_cases')})",
                v.get("recall_at_5", "-"),
                v.get("exact_match", "-"),
                v.get("token_f1", "-"),
                v.get("correct_abstention_rate", "-"),
                v.get("false_abstention_rate", "-"),
                v.get("latency_p95_ms", "-"),
            ]
        )
    if test_path.exists():
        t = json.loads(test_path.read_text(encoding="utf-8"))
        rows.append(
            [
                f"test M5 ({'hybrid+rerank' if t.get('use_reranker') else 'hybrid'}, n={t.get('total_cases')})",
                t.get("recall_at_5", "-"),
                "- (blind)",
                "- (blind)",
                "- (blind)",
                t.get("false_abstention_rate", "-"),
                t.get("latency_p95_ms", "-"),
            ]
        )
    if not rows:
        rows.append(["No eval data", "-", "-", "-", "-", "-", "-"])
    return rows


def _load_eval_samples(
    samples_path: Path = Path("data/m5_eval_samples.json"),
) -> list[dict[str, Any]]:
    if samples_path.exists():
        return json.loads(samples_path.read_text(encoding="utf-8"))
    return [
        {
            "id": "sample-vi-1",
            "question": "Quốc hiệu đầu tiên của Việt Nam là gì?",
            "is_impossible": False,
            "gold_answers": ["Văn Lang"],
            "predicted_answer": "(Run m5_eval or Run Live to inspect output)",
            "abstained": False,
            "cited_passage_ids": [],
            "top_score": 0.0,
            "em": 0.0,
            "f1": 0.0,
            "latency_ms": 0.0,
        }
    ]


def _format_passages_md(state: dict[str, Any], ui_lang: str = "vi") -> str:
    passages = state.get("retrieved_passages") or []
    abstained = bool(state.get("abstained", False))
    hint = state.get("hint_passage")
    if abstained:
        if hint:
            heading = (
                "Abstention — Passage gần nhất:"
                if ui_lang == "vi"
                else "Abstention — Closest Passage:"
            )
            return (
                f"**{heading}** "
                f"<span translate=\"no\">`[{hint['passage_id']}]`</span> "
                f"**{hint.get('title', '')}** (score: `{state.get('top_score', 0.0):.4f}`)\n\n"
                f"{hint.get('context', '')}"
            )
        return (
            "Không có **Passage** phù hợp trong kho tri thức."
            if ui_lang == "vi"
            else "No matching **Passage** found in the knowledge base."
        )

    if not passages:
        return (
            "Không có **Passage** được truy xuất."
            if ui_lang == "vi"
            else "No **Passages** retrieved."
        )

    blocks = []
    for i, p in enumerate(passages[:5], start=1):
        blocks.append(
            f"**{i}. <span translate=\"no\">`[{p['passage_id']}]`</span> {p.get('title', '')}** "
            f"(score: `{p.get('score', 0.0):.4f}`)\n\n{p.get('context', '')}"
        )
    return "\n\n---\n\n".join(blocks)


def _format_trace_rows(metadata: dict[str, Any]) -> list[list[Any]]:
    rows: list[list[Any]] = []
    timings = metadata.get("action_timings") or []
    if timings:
        for item in timings:
            rows.append(
                [
                    item.get("action", ""),
                    round(float(item.get("latency_ms", 0.0)), 2),
                ]
            )
    else:
        for action_name in metadata.get("actions_taken", []):
            rows.append([action_name, "-"])
    rows.append(["TOTAL (e2e)", metadata.get("latency_ms", 0.0)])
    return rows


def create_demo(
    embedder: Embedder,
    store: PassageStore,
    llm: LLMClient,
    sparse_retriever: SparseRetriever | None = None,
    reranker: Reranker | None = None,
    use_reranker: bool = True,
    high_threshold: float = 0.65,
    low_threshold: float = 0.35,
    rate_limiter: InMemoryRateLimiter | None = None,
    run_fn: Callable[[str], tuple[dict[str, Any], dict[str, Any]]] | None = None,
) -> gr.Blocks:
    """Create the 2-tab Gradio Blocks application with EN/VI header toggle."""
    limiter = rate_limiter or InMemoryRateLimiter()
    samples = _load_eval_samples()
    sample_choices = [f"{s['id']}: {s['question'][:80]}" for s in samples]
    sample_by_label = dict(zip(sample_choices, samples))

    def _execute_rag(question: str) -> tuple[dict[str, Any], dict[str, Any]]:
        if run_fn is not None:
            return run_fn(question)
        hook = LatencyMetricsHook()
        app = build_app(
            embedder=embedder,
            store=store,
            llm=llm,
            sparse_retriever=sparse_retriever,
            reranker=reranker,
            use_reranker=use_reranker,
            high_threshold=high_threshold,
            low_threshold=low_threshold,
            mode="public",
            hooks=[hook],
        )
        t0 = time.perf_counter()
        actions_taken: list[str] = []
        final_state: dict[str, Any] = {}
        for action_obj, _, state in app.iterate(
            halt_after=["generate_answer", "abstain_with_hint"],
            inputs={"question": question},
        ):
            actions_taken.append(action_obj.name)
            final_state = dict(state.get_all())
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        metadata = extract_anonymous_metadata(
            actions_taken=actions_taken,
            state=final_state,
            latency_ms=elapsed_ms,
            metrics_hook=hook,
        )
        return final_state, metadata

    if spaces is not None:
        # Satisfy HF ZeroGPU startup check without allocating GPU quota per query.
        @spaces.GPU
        def _zerogpu_keepalive() -> None:
            return None

    def handle_ask(
        question: str, ui_lang: str, request: gr.Request
    ) -> tuple[str, str, list[list[Any]], str]:
        lang_key = "en" if ui_lang == "EN" else "vi"
        t = I18N[lang_key]
        try:
            cleaned = validate_question(question)
            client_ip = extract_client_ip(request)
            limiter.check_and_consume(client_ip)
        except (InputValidationError, RateLimitError) as exc:
            return (
                f"⚠️ **{exc}**",
                t["empty_passages"],
                [],
                t["err_hint"],
            )

        state, metadata = _execute_rag(cleaned)
        answer = str(state.get("answer", ""))
        passages_md = _format_passages_md(state, ui_lang=lang_key)
        trace_rows = _format_trace_rows(metadata)
        if lang_key == "vi":
            status = (
                f"Ngôn ngữ: `{metadata['language']}` • "
                f"Abstention: `{metadata['abstained']}` • "
                f"LLM calls: `{metadata['llm_calls']}` • "
                f"Độ trễ: `{metadata['latency_ms']} ms`"
            )
        else:
            status = (
                f"Language: `{metadata['language']}` • "
                f"Abstention: `{metadata['abstained']}` • "
                f"LLM calls: `{metadata['llm_calls']}` • "
                f"Latency: `{metadata['latency_ms']} ms`"
            )
        return answer, passages_md, trace_rows, status

    def handle_select_sample(label: str, ui_lang: str) -> str:
        item = sample_by_label.get(label)
        if not item:
            return "Eval Case not found." if ui_lang == "EN" else "Không tìm thấy Eval Case."
        gold = ", ".join(item.get("gold_answers") or []) or "(Unanswerable)"
        if ui_lang == "EN":
            return (
                f"**Question:** {item['question']}\n\n"
                f"**Type:** {'Unanswerable' if item.get('is_impossible') else 'Answerable'} • "
                f"**Gold Answer:** {gold}\n\n"
                f"**Pre-computed Prediction:** {item.get('predicted_answer', '')}\n\n"
                f"**Abstention:** `{item.get('abstained')}` • "
                f"**Top score:** `{item.get('top_score')}` • "
                f"**EM:** `{item.get('em')}` • **F1:** `{item.get('f1')}`"
            )
        return (
            f"**Câu hỏi:** {item['question']}\n\n"
            f"**Loại:** {'Unanswerable' if item.get('is_impossible') else 'Có đáp án'} • "
            f"**Đáp án chuẩn:** {gold}\n\n"
            f"**Dự đoán (pre-computed):** {item.get('predicted_answer', '')}\n\n"
            f"**Abstention:** `{item.get('abstained')}` • "
            f"**Top score:** `{item.get('top_score')}` • "
            f"**EM:** `{item.get('em')}` • **F1:** `{item.get('f1')}`"
        )

    def handle_run_sample_live(
        label: str, ui_lang: str, request: gr.Request
    ) -> tuple[str, str, list[list[Any]]]:
        item = sample_by_label.get(label)
        if not item:
            msg = "Eval Case not found." if ui_lang == "EN" else "Không tìm thấy Eval Case."
            return msg, I18N["en" if ui_lang == "EN" else "vi"]["empty_passages"], []
        ans, passages_md, trace_rows, status = handle_ask(
            item["question"], ui_lang, request
        )
        return f"**Live Output:**\n\n{ans}\n\n---\n{status}", passages_md, trace_rows

    def handle_switch_lang(ui_lang: str, current_sample: str):
        t = I18N["en" if ui_lang == "EN" else "vi"]
        return (
            t["subtitle"],
            gr.update(label=t["tab_ask"]),
            gr.update(label=t["tab_eval"]),
            gr.update(
                label=t["q_label"],
                info=t["q_info"],
                placeholder=t["q_placeholder"],
            ),
            gr.update(value=t["ask_btn"]),
            t["empty_status"],
            t["empty_answer"],
            t["empty_passages"],
            t["privacy"],
            t["eval_intro"],
            t["eval_compare_hdr"],
            t["eval_compare_desc"],
            gr.update(label=t["sample_dd_label"]),
            handle_select_sample(current_sample, ui_lang) if current_sample else "",
            gr.update(value=t["run_live_btn"]),
            t["live_empty"],
            gr.update(label=t["live_acc"]),
        )

    vi = I18N["vi"]
    with gr.Blocks(title="Vietnamese RAG on Apache Burr", elem_classes=["viquad-app"]) as demo:
        with gr.Row():
            with gr.Column(scale=5):
                gr.Markdown(vi["title"])
                subtitle_md = gr.Markdown(vi["subtitle"])
            with gr.Column(scale=1, min_width=140):
                lang_toggle = gr.Radio(
                    choices=["VI", "EN"],
                    value="VI",
                    label="Language / Ngôn ngữ",
                    interactive=True,
                )

        with gr.Tab(vi["tab_ask"]) as tab_ask:
            with gr.Row():
                with gr.Column(scale=2, min_width=280):
                    q_input = gr.Textbox(
                        label=vi["q_label"],
                        info=vi["q_info"],
                        placeholder=vi["q_placeholder"],
                        max_length=500,
                        lines=3,
                    )
                    ask_btn = gr.Button(vi["ask_btn"], variant="primary")
                    gr.Examples(
                        examples=SAMPLE_QUESTIONS,
                        inputs=q_input,
                        label=vi["examples_label"],
                    )
                    privacy_md = gr.Markdown(
                        vi["privacy"],
                        elem_classes=["viquad-privacy-footer"],
                    )

                with gr.Column(scale=3, min_width=340):
                    status_md = gr.Markdown(
                        value=vi["empty_status"],
                        elem_classes=["viquad-answer-box"],
                    )
                    answer_out = gr.Markdown(
                        value=vi["empty_answer"],
                        elem_classes=["viquad-answer-box"],
                    )
                    with gr.Row():
                        with gr.Column(scale=3):
                            passages_out = gr.Markdown(
                                value=vi["empty_passages"],
                                elem_classes=["viquad-passage-box"],
                            )
                        with gr.Column(scale=2):
                            trace_out = gr.Dataframe(
                                headers=["Burr Action", "Latency (ms)"],
                                label="Burr Trace",
                                interactive=False,
                                elem_classes=["tabular-nums"],
                            )

            for trigger in (q_input.submit, ask_btn.click):
                trigger(
                    fn=handle_ask,
                    inputs=[q_input, lang_toggle],
                    outputs=[answer_out, passages_out, trace_out, status_md],
                    show_progress="full",
                )

        with gr.Tab(vi["tab_eval"]) as tab_eval:
            eval_intro_md = gr.Markdown(vi["eval_intro"])
            gr.Dataframe(
                value=_load_eval_table(),
                headers=[
                    "Config / Split",
                    "Recall@5",
                    "EM",
                    "Token F1",
                    "Correct Abstention",
                    "False Abstention",
                    "Latency p95 (ms)",
                ],
                interactive=False,
                elem_classes=["tabular-nums"],
            )
            eval_compare_hdr_md = gr.Markdown(vi["eval_compare_hdr"])
            eval_compare_desc_md = gr.Markdown(vi["eval_compare_desc"])

            with gr.Row():
                with gr.Column(scale=1, min_width=300):
                    sample_dd = gr.Dropdown(
                        choices=sample_choices,
                        value=sample_choices[0] if sample_choices else None,
                        label=vi["sample_dd_label"],
                    )
                    sample_detail_md = gr.Markdown(
                        value=(
                            handle_select_sample(sample_choices[0], "VI")
                            if sample_choices
                            else ""
                        ),
                        elem_classes=["viquad-answer-box"],
                    )
                    run_live_btn = gr.Button(
                        vi["run_live_btn"],
                        variant="secondary",
                    )
                with gr.Column(scale=1, min_width=300):
                    live_ans_md = gr.Markdown(
                        value=vi["live_empty"],
                        elem_classes=["viquad-answer-box"],
                    )
                    with gr.Accordion(vi["live_acc"], open=False) as live_acc:
                        with gr.Row():
                            with gr.Column(scale=3):
                                live_passages_md = gr.Markdown(
                                    value=vi["empty_passages"],
                                    elem_classes=["viquad-passage-box"],
                                )
                            with gr.Column(scale=2):
                                live_trace_df = gr.Dataframe(
                                    headers=["Burr Action", "Latency (ms)"],
                                    label="Burr Trace",
                                    interactive=False,
                                    elem_classes=["tabular-nums"],
                                )

            sample_dd.change(
                fn=handle_select_sample,
                inputs=[sample_dd, lang_toggle],
                outputs=[sample_detail_md],
            )
            run_live_btn.click(
                fn=handle_run_sample_live,
                inputs=[sample_dd, lang_toggle],
                outputs=[live_ans_md, live_passages_md, live_trace_df],
                show_progress="full",
            )

        lang_toggle.change(
            fn=handle_switch_lang,
            inputs=[lang_toggle, sample_dd],
            outputs=[
                subtitle_md,
                tab_ask,
                tab_eval,
                q_input,
                ask_btn,
                status_md,
                answer_out,
                passages_out,
                privacy_md,
                eval_intro_md,
                eval_compare_hdr_md,
                eval_compare_desc_md,
                sample_dd,
                sample_detail_md,
                run_live_btn,
                live_ans_md,
                live_acc,
            ],
        )

    return demo

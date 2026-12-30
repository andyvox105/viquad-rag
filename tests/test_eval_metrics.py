"""Unit tests for M5 Vietnamese EM/F1 evaluation metrics."""

from viquad_rag.eval.m5_eval import (
    compute_exact_match,
    compute_token_f1,
    normalize_vi_answer,
    strip_citations,
)


def test_strip_citations_and_normalize_vi_preserves_diacritics() -> None:
    raw = "Văn Lang [id=p123] là quốc hiệu đầu tiên!"
    assert strip_citations(raw) == "Văn Lang là quốc hiệu đầu tiên!"
    assert normalize_vi_answer(raw) == "văn lang là quốc hiệu đầu tiên"


def test_compute_exact_match_and_f1() -> None:
    assert compute_exact_match("Văn Lang [id=p01].", ["Văn Lang"]) == 1.0
    assert compute_exact_match("Nước Văn Lang [id=p01]", ["Văn Lang"]) == 0.0
    f1 = compute_token_f1("Nước Văn Lang [id=p01]", ["Văn Lang"])
    assert 0.75 <= f1 <= 0.85

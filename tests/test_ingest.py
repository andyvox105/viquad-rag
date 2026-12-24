"""Unit tests for NFC normalization and Passage deduplication."""

from viquad_rag.ingest import compute_passage_id, deduplicate_splits, normalize_nfc


def test_nfc_normalization_merges_nfd_and_nfc_passages():
    # "Việt" in NFD vs NFC
    nfd_title = "Vie\u0323\u0302t Nam"
    nfc_title = normalize_nfc("Việt Nam")
    context = "Hà Nội là thủ đô."

    splits = {
        "train": [
            {
                "id": "q1",
                "title": nfd_title,
                "context": context,
                "question": "Thủ đô là gì?",
                "answers": {"text": ["Hà Nội"], "answer_start": [0]},
                "is_impossible": False,
            },
            {
                "id": "q2",
                "title": nfc_title,
                "context": context,
                "question": "Không thể trả lời?",
                "answers": {"text": [], "answer_start": []},
                "is_impossible": True,
                "plausible_answers": {"text": ["Hà Nội"], "answer_start": [0]},
            },
        ]
    }

    passages, cases_by_split = deduplicate_splits(splits)

    assert len(passages) == 1
    assert len(cases_by_split["train"]) == 2
    assert cases_by_split["train"][0]["gold_passage_id"] == passages[0]["passage_id"]
    assert cases_by_split["train"][1]["gold_passage_id"] == passages[0]["passage_id"]
    assert cases_by_split["train"][1]["is_impossible"] is True


def test_compute_passage_id_is_deterministic():
    assert compute_passage_id("A", "B") == compute_passage_id("A", "B")
    assert compute_passage_id("A", "B") != compute_passage_id("A", "C")

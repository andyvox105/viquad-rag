"""Local language detection, BM25 sparse retrieval, and Reciprocal Rank Fusion."""

import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)

# Characters unique to Vietnamese orthography (beyond basic ASCII).
_VI_DIACRITICS = frozenset(
    "ăâđêôơư"
    "àảãáạằẳẵắặầẩẫấậ"
    "èẻẽéẹềểễếệ"
    "ìỉĩíị"
    "òỏõóọồổỗốộờởỡớợ"
    "ùủũúụừửữứự"
    "ỳỷỹýỵ"
)

_VI_UNACCENTED_MARKERS = frozenset(
    {"khong", "nhung", "duoc", "nguoi", "viet", "gi", "nao", "bao", "nhieu", "dau"}
)


def detect_language_local(text: str) -> str:
    """Detect whether a question is Vietnamese ('vi') or non-Vietnamese ('en'/'other').

    Very short questions (< 4 words) default to 'vi' to avoid unnecessary LLM rewrites.
    """
    normalized = unicodedata.normalize("NFC", text).strip()
    words = _TOKEN_RE.findall(normalized.lower())
    if len(words) < 4:
        return "vi"

    if any(ch in _VI_DIACRITICS for ch in normalized.lower()):
        return "vi"

    if any(w in _VI_UNACCENTED_MARKERS for w in words):
        return "vi"

    if all(ord(ch) < 128 for ch in normalized):
        return "en"
    return "other"


def tokenize_vi(text: str) -> list[str]:
    """Normalize NFC, lowercase, and extract word tokens."""
    normalized = unicodedata.normalize("NFC", text).lower()
    return _TOKEN_RE.findall(normalized)


class BM25PassageIndex:
    """In-memory BM25Okapi index over deduplicated Passages."""

    def __init__(
        self,
        passages: list[dict],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self._passages = passages
        self._k1 = k1
        self._b = b
        self._n = len(passages)

        self._doc_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        df: Counter[str] = Counter()

        for p in passages:
            tokens = tokenize_vi(f"{p.get('title', '')} {p.get('context', '')}")
            tf = Counter(tokens)
            self._doc_freqs.append(tf)
            self._doc_lens.append(len(tokens))
            for term in tf:
                df[term] += 1

        self._avgdl = (sum(self._doc_lens) / self._n) if self._n else 0.0
        self._idf: dict[str, float] = {
            term: math.log((self._n - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    @classmethod
    def from_jsonl(cls, path: Path | str, k1: float = 1.5, b: float = 0.75) -> "BM25PassageIndex":
        """Build a BM25PassageIndex from a passages.jsonl file."""
        passages: list[dict] = []
        with Path(path).open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    passages.append(json.loads(line))
        return cls(passages=passages, k1=k1, b=b)

    def query(self, text: str, top_k: int = 5) -> list[dict]:
        """Return top_k Passages ranked by BM25 score."""
        if not self._n or top_k <= 0:
            return []

        q_tokens = tokenize_vi(text)
        if not q_tokens:
            return []

        scores: list[tuple[int, float]] = []
        avgdl = self._avgdl or 1.0
        for idx, (tf, dl) in enumerate(zip(self._doc_freqs, self._doc_lens)):
            score = 0.0
            norm = 1.0 - self._b + self._b * (dl / avgdl)
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                score += idf * (freq * (self._k1 + 1.0)) / (freq + self._k1 * norm)
            if score > 0.0:
                scores.append((idx, score))

        scores.sort(key=lambda item: item[1], reverse=True)
        out: list[dict] = []
        for idx, score in scores[:top_k]:
            p = self._passages[idx]
            out.append(
                {
                    "passage_id": p["passage_id"],
                    "title": p.get("title", ""),
                    "context": p["context"],
                    "score": float(score),
                }
            )
        return out


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict]],
    rrf_k: int = 60,
    top_k: int = 20,
) -> list[dict]:
    """Fuse multiple ranked Passage lists using Reciprocal Rank Fusion (RRF)."""
    fused_scores: dict[str, float] = {}
    best_passage: dict[str, dict] = {}

    for ranked in ranked_lists:
        for rank, passage in enumerate(ranked, start=1):
            pid = passage["passage_id"]
            fused_scores[pid] = fused_scores.get(pid, 0.0) + 1.0 / (rrf_k + rank)
            if pid not in best_passage:
                best_passage[pid] = dict(passage)

    ordered_ids = sorted(fused_scores, key=lambda pid: fused_scores[pid], reverse=True)
    out: list[dict] = []
    for pid in ordered_ids[:top_k]:
        item = dict(best_passage[pid])
        item["score"] = float(fused_scores[pid])
        out.append(item)
    return out

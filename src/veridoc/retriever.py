"""Citation-grounded claim decomposition, hybrid BM25 + TF-IDF retrieval, and entailment auditing."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from veridoc.models import (
    CorpusPassage,
    EvidenceMatch,
)

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "in",
    "into",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "to",
    "was",
    "were",
    "will",
    "with",
    "during",
    "across",
    "under",
    "within",
    "all",
}

NEGATION_WORDS = {
    "not",
    "never",
    "neither",
    "nor",
    "without",
    "cannot",
    "cant",
    "wont",
    "didnt",
    "doesnt",
    "isnt",
    "arent",
    "wasnt",
    "werent",
    "unable",
    "lack",
    "lacks",
    "lacking",
}

ZERO_COUNT_WORDS = {"zero", "none", "no"}

ANTONYM_PAIRS: list[tuple[set[str], set[str]]] = [
    (
        {
            "passed",
            "pass",
            "completed",
            "complete",
            "approved",
            "approve",
            "verified",
            "compliant",
            "succeeded",
        },
        {
            "failed",
            "fail",
            "rejected",
            "reject",
            "denied",
            "deny",
            "violated",
            "noncompliant",
            "incomplete",
            "canceled",
            "cancelled",
        },
    ),
    (
        {
            "exceeded",
            "exceeding",
            "exceed",
            "above",
            "rose",
            "increased",
            "increase",
            "grew",
            "surpassed",
            "reached",
        },
        {
            "missed",
            "missing",
            "miss",
            "below",
            "dropped",
            "drop",
            "fell",
            "decreased",
            "decrease",
            "declined",
            "under",
        },
    ),
    (
        {"encrypted", "encrypt", "secured", "protected"},
        {"unencrypted", "plaintext", "exposed", "insecure"},
    ),
    (
        {"required", "require", "mandatory", "must"},
        {"optional", "waived", "exempt", "unnecessary"},
    ),
    (
        {"retained", "retain", "preserved", "stored"},
        {"deleted", "delete", "purged", "discarded", "destroyed"},
    ),
]

ABBREVIATIONS = {
    "inc",
    "corp",
    "ltd",
    "dr",
    "mr",
    "ms",
    "mrs",
    "no",
    "vs",
    "u.s",
    "e.g",
    "i.e",
    "st",
}

HEADER_PREFIXES = (
    "document id",
    "document 1d",
    "memo id",
    "reference id",
    "date:",
    "to:",
    "from:",
    "subject:",
    "confidential",
    "ponfidential",
    "page ",
)

MONTH_NAMES = {
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
}

NUMBER_PATTERN = re.compile(
    r"(?P<currency>\$)?\b(?P<num>\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?P<suffix>[kmbKMB])?(?P<pct>%)?"
)


def parse_corpus_jsonl(
    corpus_input: str | Path | Sequence[dict[str, str] | CorpusPassage],
) -> list[CorpusPassage]:
    """Parse trusted reference knowledge-base JSONL into validated ``CorpusPassage`` records."""
    if isinstance(corpus_input, Path):
        raw_text = corpus_input.read_text(encoding="utf-8")
        return _parse_jsonl_lines(raw_text)

    if isinstance(corpus_input, str):
        # Treat as path only if it has no newlines and points to an existing file.
        if "\n" not in corpus_input and len(corpus_input) < 260:
            candidate = Path(corpus_input)
            if candidate.is_file():
                return _parse_jsonl_lines(candidate.read_text(encoding="utf-8"))
        return _parse_jsonl_lines(corpus_input)

    passages: list[CorpusPassage] = []
    for idx, item in enumerate(corpus_input, start=1):
        if isinstance(item, CorpusPassage):
            passages.append(item)
        elif isinstance(item, dict):
            passages.append(_dict_to_passage(item, idx))
        else:
            raise TypeError(f"Unsupported corpus item type: {type(item).__name__}")
    return passages


def _parse_jsonl_lines(raw_text: str) -> list[CorpusPassage]:
    passages: list[CorpusPassage] = []
    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on corpus line {line_no}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"Corpus line {line_no} must be a JSON object.")
        passages.append(_dict_to_passage(obj, line_no))
    return passages


def _dict_to_passage(obj: Mapping[str, object], index: int) -> CorpusPassage:
    pid = str(obj.get("id") or obj.get("passage_id") or f"KB-{index:03d}")
    title = str(obj.get("title") or "")
    text = str(obj.get("text") or obj.get("content") or "").strip()
    if not text:
        raise ValueError(f"Corpus passage '{pid}' is missing a non-empty 'text' field.")
    return CorpusPassage(id=pid, title=title, text=text)


def _tokenize(text: str) -> list[str]:
    cleaned = text.lower().replace(",", "")
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*(?:\.\d+)?", cleaned)


def _content_tokens(text: str) -> set[str]:
    return {tok for tok in _tokenize(text) if tok not in STOPWORDS and len(tok) > 1}


def _strip_list_prefix(line: str) -> str:
    return re.sub(r"^(?:[-*•]+|\d+[.)])\s+", "", line).strip()


def _is_header_or_metadata(line: str) -> bool:
    lower = line.lower().strip()
    if not lower:
        return True
    if any(lower.startswith(prefix) for prefix in HEADER_PREFIXES):
        return True
    if re.match(r"^(?:document|memo|ref(?:erence)?)\s+[a-z0-9]{1,4}\s*:", lower):
        return True
    words = lower.split()
    if (
        len(words) <= 6
        and not line.endswith((".", "!", "?"))
        and not any(ch.isdigit() for ch in line)
    ):
        return True
    if line.isupper() and not line.endswith((".", "!", "?")):
        return True
    return False


def split_claims(text: str) -> list[str]:
    """Decompose raw or OCR-extracted document text into clean atomic claim sentences."""
    if not text or not text.strip():
        return []

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    raw_lines = [line.strip() for line in normalized.split("\n")]

    # Rejoin wrapped OCR lines into coherent paragraph sentences while skipping banner headers.
    merged_blocks: list[str] = []
    current: list[str] = []
    for raw_line in raw_lines:
        if not raw_line:
            if current:
                merged_blocks.append(" ".join(current))
                current = []
            continue

        cleaned_line = _strip_list_prefix(raw_line)
        if _is_header_or_metadata(cleaned_line):
            # If a preceding unpunctuated title sat above a metadata line, drop it as header chrome.
            if current and not current[-1].endswith((".", "!", "?")):
                current = []
            continue

        # New bullet/numbered item forces a fresh block; discard short unpunctuated preceding title.
        starts_new_item = bool(re.match(r"^(?:[-*•]+|\d+[.)])\s+", raw_line))
        if current and starts_new_item:
            prev_text = " ".join(current)
            if prev_text.endswith((".", "!", "?")) or len(prev_text.split()) >= 11:
                merged_blocks.append(prev_text)
            current = [cleaned_line]
            continue

        current.append(cleaned_line)
        if cleaned_line.endswith((".", "!", "?")):
            merged_blocks.append(" ".join(current))
            current = []

    if current:
        merged_blocks.append(" ".join(current))

    claims: list[str] = []
    for block in merged_blocks:
        for sentence in _split_sentences(block):
            sent = re.sub(r"\s+", " ", sentence).strip()
            word_len = len(sent.split())
            if word_len >= 4 or (word_len >= 3 and sent.endswith((".", "!", "?"))):
                claims.append(sent)
    return claims


def _split_sentences(block: str) -> list[str]:
    """Split a paragraph on sentence boundaries without breaking decimals or abbreviations."""
    sentences: list[str] = []
    start = 0
    n = len(block)
    for i, ch in enumerate(block):
        if ch not in ".!?":
            continue
        prev_ch = block[i - 1] if i > 0 else ""
        next_ch = block[i + 1] if i + 1 < n else ""

        # Do not split decimal numbers like 99.94% or $482,500.00.
        if ch == "." and prev_ch.isdigit() and next_ch.isdigit():
            continue

        # Do not split inside common abbreviations like Inc. or U.S.
        if ch == ".":
            prefix_token = (
                block[max(0, i - 10) : i].split()[-1].lower().strip("(\"'")
                if block[max(0, i - 10) : i].split()
                else ""
            )
            if prefix_token in ABBREVIATIONS:
                continue

        if i + 1 == n or (
            next_ch.isspace() and _looks_like_sentence_start(block[i + 1 :].lstrip())
        ):
            segment = block[start : i + 1].strip()
            if segment:
                sentences.append(segment)
            start = i + 1

    tail = block[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def _looks_like_sentence_start(remainder: str) -> bool:
    if not remainder:
        return True
    first = remainder[0]
    return first.isupper() or first.isdigit() or first in {'"', "'", "$", "("}


class HybridEvidenceRetriever:
    """Okapi BM25 + word/char TF-IDF cosine hybrid retriever over corpus passages."""

    def __init__(self, passages: Sequence[CorpusPassage], k1: float = 1.5, b: float = 0.75) -> None:
        if (
            isinstance(k1, bool)
            or not isinstance(k1, (int, float))
            or not math.isfinite(k1)
            or k1 <= 0
        ):
            raise ValueError("BM25 k1 must be a finite number greater than 0")
        if (
            isinstance(b, bool)
            or not isinstance(b, (int, float))
            or not math.isfinite(b)
            or not 0 <= b <= 1
        ):
            raise ValueError("BM25 b must be a finite number between 0 and 1")

        self.passages = list(passages)
        self.k1 = float(k1)
        self.b = float(b)
        self._doc_tokens: list[list[str]] = []
        self._doc_freqs: dict[str, int] = {}
        self._doc_lens: list[int] = []
        self._avg_dl: float = 1.0
        self._word_vec: TfidfVectorizer | None = None
        self._char_vec: TfidfVectorizer | None = None
        self._word_matrix = None
        self._char_matrix = None

        if self.passages:
            self._build_index()

    def _build_index(self) -> None:
        texts = [f"{p.title} {p.text}".strip() for p in self.passages]
        self._doc_tokens = [_tokenize(t) for t in texts]
        self._doc_lens = [max(len(toks), 1) for toks in self._doc_tokens]
        self._avg_dl = sum(self._doc_lens) / max(len(self._doc_lens), 1)

        for toks in self._doc_tokens:
            for tok in set(toks):
                self._doc_freqs[tok] = self._doc_freqs.get(tok, 0) + 1

        self._word_vec = TfidfVectorizer(
            ngram_range=(1, 2), lowercase=True, token_pattern=r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*"
        )
        self._word_matrix = self._word_vec.fit_transform(texts)

        self._char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
        self._char_matrix = self._char_vec.fit_transform(texts)

    def retrieve(self, query: str, top_k: int = 3) -> list[EvidenceMatch]:
        """Rank passages for ``query`` using normalized BM25 + word/char TF-IDF fusion."""
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
            raise ValueError("top_k must be a non-negative integer")
        if not self.passages or not query.strip() or top_k == 0:
            return []

        n_docs = len(self.passages)
        q_tokens = _tokenize(query)
        bm25_scores = np.zeros(n_docs, dtype=np.float64)

        for idx, doc_toks in enumerate(self._doc_tokens):
            tf_map: dict[str, int] = {}
            for tok in doc_toks:
                tf_map[tok] = tf_map.get(tok, 0) + 1
            dl = self._doc_lens[idx]
            score = 0.0
            for q_tok in q_tokens:
                tf = tf_map.get(q_tok, 0)
                if tf == 0:
                    continue
                df = self._doc_freqs.get(q_tok, 0)
                # Non-negative BM25+ style IDF guarantees positive weights on small corpora.
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self._avg_dl))
                score += idf * (tf * (self.k1 + 1.0)) / denom
            bm25_scores[idx] = score

        max_bm25 = float(np.max(bm25_scores))
        bm25_norm = (
            bm25_scores / max_bm25 if max_bm25 > 1e-9 else np.zeros(n_docs, dtype=np.float64)
        )

        assert self._word_vec is not None and self._char_vec is not None
        q_word = self._word_vec.transform([query])
        q_char = self._char_vec.transform([query])
        word_cos = (self._word_matrix @ q_word.T).toarray().ravel()
        char_cos = (self._char_matrix @ q_char.T).toarray().ravel()
        tfidf_scores = 0.65 * word_cos + 0.35 * char_cos

        hybrid_scores = 0.55 * bm25_norm + 0.45 * tfidf_scores
        order = np.argsort(-hybrid_scores)[:top_k]

        results: list[EvidenceMatch] = []
        for idx in order:
            passage = self.passages[int(idx)]
            results.append(
                EvidenceMatch(
                    passage_id=passage.id,
                    title=passage.title,
                    text=passage.text,
                    bm25_score=round(float(bm25_scores[idx]), 4),
                    tfidf_score=round(float(tfidf_scores[idx]), 4),
                    hybrid_score=round(float(hybrid_scores[idx]), 4),
                )
            )
        return results

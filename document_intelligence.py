"""Document extraction and lightweight intelligence helpers."""

from __future__ import annotations

import io
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from assistant_rag.chunking import normalize_text


_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]*")
_STOPWORDS = {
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
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "with",
}


@dataclass(frozen=True)
class DocumentProfile:
    summary: str
    keywords: list[str]
    stats: dict[str, int]


def extract_text_from_bytes(filename: str, data: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix in {".txt", ".md", ".csv", ".json", ".log"}:
        return data.decode("utf-8", errors="replace")
    if suffix == ".pdf":
        return _extract_pdf(data)
    if suffix == ".docx":
        return _extract_docx(data)
    raise ValueError(f"Unsupported document type: {suffix or 'unknown'}")


def _extract_pdf(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("Install pypdf to ingest PDF files.") from exc

    reader = PdfReader(io.BytesIO(data))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def _extract_docx(data: bytes) -> str:
    try:
        import docx
    except ImportError as exc:
        raise RuntimeError("Install python-docx to ingest DOCX files.") from exc

    document = docx.Document(io.BytesIO(data))
    return "\n".join(paragraph.text for paragraph in document.paragraphs)


class DocumentAnalyzer:
    def profile(self, text: str) -> DocumentProfile:
        return DocumentProfile(
            summary=self.summarize(text),
            keywords=self.keywords(text),
            stats=self.stats(text),
        )

    def summarize(self, text: str, max_sentences: int = 4) -> str:
        normalized = normalize_text(text)
        if not normalized:
            return ""

        sentences = [sentence.strip() for sentence in _SENTENCE_RE.split(normalized) if sentence.strip()]
        if len(sentences) <= max_sentences:
            return " ".join(sentences)

        keyword_scores = Counter(self._important_words(normalized))
        ranked = sorted(
            enumerate(sentences),
            key=lambda item: self._sentence_score(item[1], keyword_scores),
            reverse=True,
        )
        selected_indexes = sorted(index for index, _ in ranked[:max_sentences])
        return " ".join(sentences[index] for index in selected_indexes)

    def keywords(self, text: str, top_n: int = 12) -> list[str]:
        counts = Counter(self._important_words(text))
        return [word for word, _ in counts.most_common(top_n)]

    def stats(self, text: str) -> dict[str, int]:
        normalized = normalize_text(text)
        return {
            "characters": len(normalized),
            "words": len(normalized.split()) if normalized else 0,
            "sentences": len([s for s in _SENTENCE_RE.split(normalized) if s.strip()]) if normalized else 0,
        }

    def _important_words(self, text: str) -> list[str]:
        words = [word.lower() for word in _WORD_RE.findall(text)]
        return [word for word in words if len(word) > 2 and word not in _STOPWORDS]

    def _sentence_score(self, sentence: str, keyword_scores: Counter[str]) -> int:
        return sum(keyword_scores[word] for word in self._important_words(sentence))


def profile_to_metadata(profile: DocumentProfile) -> dict[str, Any]:
    return {
        "summary": profile.summary,
        "keywords": profile.keywords,
        "stats": profile.stats,
    }


def metadata_json(metadata: dict[str, Any]) -> str:
    return json.dumps(metadata, ensure_ascii=True, sort_keys=True)


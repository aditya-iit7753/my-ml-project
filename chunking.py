"""Text normalization and chunking utilities."""

from __future__ import annotations

import re
from dataclasses import dataclass


_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class TextChunk:
    index: int
    content: str

    @property
    def token_count(self) -> int:
        return len(self.content.split())


def normalize_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[TextChunk]:
    normalized = normalize_text(text)
    if not normalized:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap cannot be negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    words = normalized.split()
    chunks: list[TextChunk] = []
    start = 0
    index = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(TextChunk(index=index, content=" ".join(words[start:end])))
        if end == len(words):
            break
        start = end - overlap
        index += 1

    return chunks


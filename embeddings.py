"""Small deterministic embedding provider for local semantic search demos."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable


_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


class HashingEmbeddingProvider:
    """Feature-hashing embeddings with word, phrase, and character features.

    This is dependency-free and deterministic, which makes it excellent for
    demos, tests, and local development. Production systems can replace this
    provider with hosted embeddings while keeping the vector store contract.
    """

    def __init__(self, dimensions: int = 256) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self.dimensions = dimensions

    def embed(self, texts: Iterable[str]) -> list[list[float]]:
        return [self.embed_one(text) for text in texts]

    def embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for feature in self._features(text):
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[bucket] += sign
        return l2_normalize(vector)

    def _features(self, text: str) -> Iterable[str]:
        tokens = [token.lower() for token in _TOKEN_RE.findall(text)]
        for token in tokens:
            yield f"w:{token}"
            if len(token) >= 4:
                for i in range(0, len(token) - 2):
                    yield f"tri:{token[i:i + 3]}"
        for left, right in zip(tokens, tokens[1:]):
            yield f"bi:{left}:{right}"


def l2_normalize(vector: list[float]) -> list[float]:
    magnitude = math.sqrt(sum(value * value for value in vector))
    if magnitude == 0:
        return vector
    return [value / magnitude for value in vector]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("vectors must have the same dimensions")
    return sum(a * b for a, b in zip(left, right))


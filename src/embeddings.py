from __future__ import annotations

from typing import List
import re
import math
import hashlib


class EmbeddingModel:
    """Lightweight hash-based embedding model."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._hash_embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._hash_embed(text)

    def _hash_embed(self, text: str) -> List[float]:
        vector = [0.0] * self.dim
        tokens = re.findall(r"[A-Za-z0-9]+", text.lower())
        if not tokens:
            return vector
        for token in tokens:
            idx = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % self.dim
            vector[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

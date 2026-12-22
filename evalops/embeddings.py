"""Cached local embedding model."""

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=1)
def get_embedder(
    model_name: str = "BAAI/bge-m3", device: str = "cpu"
) -> SentenceTransformer:
    return SentenceTransformer(model_name, device=device)


def embed(
    texts: list[str], model_name: str = "BAAI/bge-m3", device: str = "cpu"
) -> np.ndarray:
    embedder = get_embedder(model_name, device)
    return embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=True)


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    if left.shape != right.shape:
        raise ValueError("embedding shapes must match")
    return float(np.dot(left, right))

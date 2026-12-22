"""Embedding semantic similarity."""

from evalops.embeddings import cosine_similarity, embed
from evalops.metrics.base import Metric
from evalops.schemas import Case, Output, Score


class EmbeddingSimilarity(Metric):
    def __init__(self, model_name: str = "BAAI/bge-m3", device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device

    def score(self, case: Case, output: Output) -> Score:
        if not case.expected_output:
            return Score(value=0, passed=False, reason="no reference answer")
        vectors = embed(
            [output.answer, case.expected_output],
            model_name=self.model_name,
            device=self.device,
        )
        value = max(0.0, cosine_similarity(vectors[0], vectors[1]))
        return Score(value=value, passed=value >= 0.8, reason="cosine similarity")

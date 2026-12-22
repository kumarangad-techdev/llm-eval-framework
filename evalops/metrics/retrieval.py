"""Retrieval metrics using labelled relevant chunk identifiers."""

from evalops.metrics.base import Metric
from evalops.schemas import Case, Output, Score


def _relevant(case: Case) -> set[str]:
    return set(case.relevant_chunk_ids)


class HitRateAtK(Metric):
    def __init__(self, k: int = 10) -> None:
        self.k = k

    def score(self, case: Case, output: Output) -> Score:
        found = set(output.retrieved_chunk_ids[: self.k])
        passed = bool(found & _relevant(case))
        return Score(value=float(passed), passed=passed, reason=f"hit@{self.k}")


class MRR(Metric):
    def score(self, case: Case, output: Output) -> Score:
        relevant = _relevant(case)
        for index, chunk_id in enumerate(output.retrieved_chunk_ids, start=1):
            if chunk_id in relevant:
                return Score(value=1 / index, passed=True, reason="reciprocal rank")
        return Score(value=0, passed=False, reason="no relevant chunk")


class ContextPrecision(Metric):
    def score(self, case: Case, output: Output) -> Score:
        relevant = _relevant(case)
        if not output.retrieved_chunk_ids:
            return Score(value=0, passed=False, reason="no retrieved chunks")
        value = len(set(output.retrieved_chunk_ids) & relevant) / len(
            output.retrieved_chunk_ids
        )
        return Score(
            value=value, passed=value >= 0.5, reason="retrieved relevant fraction"
        )


class ContextRecall(Metric):
    def score(self, case: Case, output: Output) -> Score:
        relevant = _relevant(case)
        if not relevant:
            return Score(value=0, passed=False, reason="no labelled relevant chunks")
        value = len(set(output.retrieved_chunk_ids) & relevant) / len(relevant)
        return Score(
            value=value, passed=value >= 0.5, reason="labelled relevant fraction"
        )

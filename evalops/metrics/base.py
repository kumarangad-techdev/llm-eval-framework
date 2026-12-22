"""Metric interface."""

from abc import ABC, abstractmethod

from evalops.schemas import Case, Output, Score


class Metric(ABC):
    @abstractmethod
    def score(self, case: Case, output: Output) -> Score:
        """Score one case."""

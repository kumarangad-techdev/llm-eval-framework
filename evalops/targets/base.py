"""Target adapter interface."""

from abc import ABC, abstractmethod

from evalops.schemas import Case, Output


class Target(ABC):
    @abstractmethod
    def run(self, case: Case) -> Output:
        """Run one case and return a normalized output."""

"""Adapter for local Python callables."""

from collections.abc import Callable
from typing import Any

from evalops.schemas import Case, Output
from evalops.targets.base import Target


class PythonCallableTarget(Target):
    def __init__(self, callable_target: Callable[[str], Any]) -> None:
        self.callable_target = callable_target

    def run(self, case: Case) -> Output:
        try:
            result = self.callable_target(case.input)
            if isinstance(result, Output):
                return result
            if isinstance(result, dict):
                return Output.model_validate(result)
            return Output(answer=str(result))
        except Exception as exc:
            return Output(error=f"{type(exc).__name__}: {exc}")

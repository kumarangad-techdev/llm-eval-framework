"""HTTP target adapter."""

import httpx

from evalops.schemas import Case, Output
from evalops.targets.base import Target


class HttpTarget(Target):
    def __init__(self, url: str, timeout_seconds: float = 30) -> None:
        self.url = url
        self.timeout_seconds = timeout_seconds

    def run(self, case: Case) -> Output:
        try:
            response = httpx.post(
                self.url,
                json={"input": case.input, "context": case.context},
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            return Output.model_validate(response.json())
        except (httpx.HTTPError, ValueError) as exc:
            return Output(error=f"{type(exc).__name__}: {exc}")

"""Gemini prompt target."""

from evalops.llm import LLMClient
from evalops.schemas import Case, Output
from evalops.targets.base import Target


class PromptTarget(Target):
    def __init__(self, template: str, client: LLMClient) -> None:
        self.template = template
        self.client = client

    def run(self, case: Case) -> Output:
        try:
            prompt = self.template.replace("{input}", case.input)
            return Output(answer=self.client.complete(prompt))
        except Exception as exc:
            return Output(error=f"{type(exc).__name__}: {exc}")

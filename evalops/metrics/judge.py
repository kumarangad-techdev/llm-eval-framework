"""LLM-as-judge metric with JSON repair."""

import json

from pydantic import ValidationError

from evalops.llm import LLMClient
from evalops.metrics.base import Metric
from evalops.prompts import judge_prompt
from evalops.schemas import Case, JudgeResult, Output, Score


class LLMJudge(Metric):
    def __init__(self, client: LLMClient, rubric: str) -> None:
        self.client = client
        self.rubric = rubric

    def _parse(self, text: str) -> JudgeResult:
        try:
            return JudgeResult.model_validate_json(text)
        except ValidationError:
            start = text.find("{")
            end = text.rfind("}")
            if start < 0 or end < start:
                raise
            return JudgeResult.model_validate_json(text[start : end + 1])

    def score(self, case: Case, output: Output) -> Score:
        prompt = judge_prompt(
            self.rubric,
            output.answer,
            case.expected_output or "",
            "\n".join(output.retrieved_contexts),
        )
        try:
            result = self._parse(self.client.complete(prompt))
            return Score(
                value=result.score,
                passed=result.score >= 0.7,
                reason=result.reason,
            )
        except (ValidationError, json.JSONDecodeError) as exc:
            return Score(value=0, passed=False, reason=f"invalid judge output: {exc}")

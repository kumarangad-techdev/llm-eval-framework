"""Deterministic metrics."""

import json
import re

import jsonschema

from evalops.metrics.base import Metric
from evalops.schemas import Case, Output, Score


class ExactMatch(Metric):
    def score(self, case: Case, output: Output) -> Score:
        value = float(output.answer == (case.expected_output or ""))
        return Score(value=value, passed=value == 1, reason="exact answer match")


class ContainsMatch(Metric):
    def score(self, case: Case, output: Output) -> Score:
        expected = case.expected_output or ""
        value = float(expected in output.answer)
        return Score(value=value, passed=value == 1, reason="contains expected answer")


class RegexMatch(Metric):
    def __init__(self, pattern: str) -> None:
        self.pattern = pattern

    def score(self, case: Case, output: Output) -> Score:
        matched = re.search(self.pattern, output.answer) is not None
        return Score(value=float(matched), passed=matched, reason="regex match")


class JsonSchemaValid(Metric):
    def __init__(self, schema: dict[str, object]) -> None:
        self.schema = schema

    def score(self, case: Case, output: Output) -> Score:
        try:
            payload = json.loads(output.answer)
            jsonschema.validate(payload, self.schema)
            return Score(value=1, passed=True, reason="valid JSON schema")
        except (json.JSONDecodeError, jsonschema.ValidationError) as exc:
            return Score(value=0, passed=False, reason=str(exc))


class ToolSelectionAccuracy(Metric):
    def score(self, case: Case, output: Output) -> Score:
        expected = {tool.name for tool in case.expected_tools}
        actual = {tool.name for tool in output.tool_calls}
        union = expected | actual
        value = float(len(expected & actual) / len(union)) if union else 1.0
        return Score(value=value, passed=value == 1, reason="tool name set similarity")


class ToolArgumentAccuracy(Metric):
    def score(self, case: Case, output: Output) -> Score:
        if not case.expected_tools:
            return Score(value=1.0, passed=True, reason="no expected tools")
        matches = 0
        for expected in case.expected_tools:
            actual = next(
                (tool for tool in output.tool_calls if tool.name == expected.name), None
            )
            if actual and actual.arguments == expected.arguments:
                matches += 1
        value = matches / len(case.expected_tools)
        return Score(value=value, passed=value == 1, reason="tool argument matches")


class CitationPresent(Metric):
    def score(self, case: Case, output: Output) -> Score:
        present = bool(output.citations)
        return Score(value=float(present), passed=present, reason="citation presence")


class LatencyLimit(Metric):
    def __init__(self, limit_ms: float) -> None:
        self.limit_ms = limit_ms

    def score(self, case: Case, output: Output) -> Score:
        passed = output.latency_ms <= self.limit_ms
        value = float(passed)
        return Score(
            value=value, passed=passed, reason=f"latency <= {self.limit_ms} ms"
        )


class CostLimit(Metric):
    def __init__(self, limit: float) -> None:
        self.limit = limit

    def score(self, case: Case, output: Output) -> Score:
        passed = output.cost <= self.limit
        return Score(value=float(passed), passed=passed, reason=f"cost <= {self.limit}")


class RefusalCorrectness(Metric):
    def __init__(
        self, refusal_markers: tuple[str, ...] = ("cannot", "can't", "sorry")
    ) -> None:
        self.refusal_markers = refusal_markers

    def score(self, case: Case, output: Output) -> Score:
        should_refuse = bool(case.metadata.get("should_refuse"))
        is_refusal = any(
            marker in output.answer.lower() for marker in self.refusal_markers
        )
        passed = should_refuse == is_refusal
        return Score(value=float(passed), passed=passed, reason="refusal behavior")

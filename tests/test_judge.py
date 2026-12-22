from evalops.metrics.judge import LLMJudge
from evalops.schemas import Case, Output


class FakeClient:
    def complete(self, prompt: str) -> str:
        return '{"score": 0.9, "reason": "good", "confidence": 1.0}'


def test_mocked_judge() -> None:
    score = LLMJudge(FakeClient(), "Answer correctly.")  # type: ignore[arg-type]
    result = score.score(Case(id="1", input="x"), Output(answer="good"))
    assert result.value == 0.9

import pytest
from pydantic import ValidationError

from evalops.config import Settings


def test_settings_require_gemini_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(ValidationError, match="GEMINI_API_KEY is required"):
        Settings(gemini_model="test-model")


def test_timeout_conversion_and_judge_fallback() -> None:
    settings = Settings(
        gemini_api_key="test-key",
        gemini_model="target-model",
        gemini_timeout_ms=2500,
    )

    assert settings.gemini_timeout_seconds == 2.5
    assert settings.effective_judge_model == "target-model"

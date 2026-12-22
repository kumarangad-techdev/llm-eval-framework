"""Environment-backed EvalOps configuration."""

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    embedding_model: str = "BAAI/bge-m3"
    device: str = "cpu"
    batch_size: int = Field(default=16, ge=1)

    collection: str = "eval_cases"
    zilliz_uri: str = ""
    zilliz_token: str = ""

    gemini_api_key: str = ""
    gemini_model: str = ""
    gemini_judge_model: str = ""
    gemini_temperature: float = Field(default=0, ge=0, le=2)
    gemini_max_output_tokens: int = Field(default=800, ge=1)
    gemini_timeout_ms: int = Field(default=30000, ge=1)

    eval_concurrency: int = Field(default=2, ge=1)
    eval_repeats: int = Field(default=1, ge=1)
    eval_cache_dir: str = ".eval_cache"
    eval_db_path: str = "evals.db"
    regression_max_drop: float = Field(default=0.05, ge=0)
    min_cases_for_gate: int = Field(default=30, ge=1)
    bootstrap_samples: int = Field(default=1000, ge=1)

    @model_validator(mode="after")
    def require_gemini_settings(self) -> "Settings":
        """Require Gemini credentials and a model for live API operations."""
        if not self.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required")
        if not self.gemini_model:
            raise ValueError("GEMINI_MODEL is required")
        return self

    @property
    def gemini_timeout_seconds(self) -> float:
        """Convert the configured timeout from milliseconds to seconds."""
        return self.gemini_timeout_ms / 1000

    @property
    def effective_judge_model(self) -> str:
        """Return the configured judge model or the target model fallback."""
        return self.gemini_judge_model or self.gemini_model


def load_settings() -> Settings:
    """Load and validate settings, returning a clear configuration error."""
    return Settings()

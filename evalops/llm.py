"""Gemini calls through the OpenAI-compatible SDK, with disk caching."""

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from openai import OpenAI
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


class LLMClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_seconds: float,
        cache_dir: str = ".eval_cache",
        temperature: float = 0,
        max_tokens: int = 800,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.client = OpenAI(
            api_key=api_key,
            base_url=GEMINI_OPENAI_BASE_URL,
            timeout=timeout_seconds,
        )

    def _cache_key(self, prompt: str, params: dict[str, Any]) -> str:
        payload = json.dumps(
            {"model": self.model, "prompt": prompt, "params": params},
            sort_keys=True,
            ensure_ascii=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential(multiplier=1, min=1, max=30),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def _uncached_complete(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        content = response.choices[0].message.content
        return content or ""

    def complete(self, prompt: str, use_cache: bool = True) -> str:
        params = {"temperature": self.temperature, "max_tokens": self.max_tokens}
        key = self._cache_key(prompt, params)
        cache_file = self.cache_dir / f"{key}.json"
        if use_cache and cache_file.exists():
            return str(json.loads(cache_file.read_text(encoding="utf-8"))["response"])
        response = self._uncached_complete(prompt)
        if use_cache:
            cache_file.write_text(
                json.dumps({"response": response}, ensure_ascii=True),
                encoding="utf-8",
            )
        return response

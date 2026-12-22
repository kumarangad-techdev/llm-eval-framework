"""Phase 0 connectivity smoke test for Gemini and local embeddings."""

import logging

from openai import OpenAI
from sentence_transformers import SentenceTransformer

from evalops.config import load_settings
from evalops.logging_setup import configure_logging

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def main() -> None:
    configure_logging()
    logger = logging.getLogger(__name__)
    settings = load_settings()

    if not settings.gemini_judge_model:
        logger.warning(
            "GEMINI_JUDGE_MODEL is empty; judge calls fall back to GEMINI_MODEL"
        )

    client = OpenAI(
        api_key=settings.gemini_api_key,
        base_url=GEMINI_OPENAI_BASE_URL,
        timeout=settings.gemini_timeout_seconds,
    )
    response = client.chat.completions.create(
        model=settings.gemini_model,
        messages=[{"role": "user", "content": "Reply with exactly: EvalOps OK"}],
        temperature=settings.gemini_temperature,
        max_tokens=settings.gemini_max_output_tokens,
    )
    logger.info("Gemini smoke call succeeded")
    logger.info("Gemini response: %s", response.choices[0].message.content)

    embedder = SentenceTransformer(settings.embedding_model, device=settings.device)
    embeddings = embedder.encode(
        ["EvalOps embedding smoke test"],
        batch_size=settings.batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    logger.info(
        "Embedding smoke call succeeded",
        extra={"embedding_dimensions": embeddings.shape[1]},
    )


if __name__ == "__main__":
    main()

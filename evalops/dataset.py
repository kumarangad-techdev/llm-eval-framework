"""Dataset loading, validation, versioning, splitting and de-duplication."""

import hashlib
from pathlib import Path

from evalops.schemas import Case


def load_jsonl(path: str | Path) -> list[Case]:
    cases: list[Case] = []
    seen: set[str] = set()
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            case = Case.model_validate_json(line)
            if case.id in seen:
                raise ValueEmbeddingError(
                    f"duplicate id {case.id} at line {line_number}"
                )
            seen.add(case.id)
            cases.append(case)
    return cases


class ValueEmbeddingError(ValueError):
    pass


def dataset_hash(cases: list[Case]) -> str:
    canonical = "[" + ",".join(sorted(case.model_dump_json() for case in cases)) + "]"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def split_cases(
    cases: list[Case], dev_fraction: float = 0.2
) -> tuple[list[Case], list[Case]]:
    if not 0 < dev_fraction < 1:
        raise ValueError("dev_fraction must be between 0 and 1")
    split_at = max(1, int(len(cases) * dev_fraction))
    return cases[:split_at], cases[split_at:]


def deduplicate_exact(cases: list[Case]) -> list[Case]:
    unique: list[Case] = []
    seen: set[str] = set()
    for case in cases:
        key = case.input.strip().lower()
        if key not in seen:
            seen.add(key)
            unique.append(case)
    return unique


def deduplicate_semantic(
    cases: list[Case],
    threshold: float = 0.95,
    model_name: str = "BAAI/bge-m3",
    device: str = "cpu",
) -> list[Case]:
    """Remove near-duplicates using normalized local embeddings."""
    if not cases:
        return []
    from evalops.embeddings import cosine_similarity, embed

    vectors = embed(
        [case.input for case in cases],
        model_name=model_name,
        device=device,
    )
    kept: list[Case] = []
    kept_vectors = []
    for case, vector in zip(cases, vectors, strict=True):
        if any(
            cosine_similarity(vector, previous) >= threshold
            for previous in kept_vectors
        ):
            continue
        kept.append(case)
        kept_vectors.append(vector)
    return kept


def synthetic_case_review(case: Case, status: str = "pending") -> dict[str, object]:
    """Mark generated data for manual review; callers must not auto-approve."""
    allowed = {"pending", "approved", "rejected"}
    if status not in allowed:
        raise ValueError(f"status must be one of {sorted(allowed)}")
    return {"case": case.model_dump(), "status": status}

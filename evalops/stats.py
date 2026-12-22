"""Statistics with deterministic bootstrap resampling."""

import random
from statistics import mean


def bootstrap_ci(
    values: list[float], samples: int = 1000, seed: int = 17
) -> tuple[float, float]:
    if not values:
        raise ValueError("values cannot be empty")
    rng = random.Random(seed)
    estimates = [
        mean(rng.choice(values) for _ in range(len(values))) for _ in range(samples)
    ]
    estimates.sort()
    low = estimates[max(0, int(samples * 0.025))]
    high = estimates[min(samples - 1, int(samples * 0.975))]
    return low, high


def paired_differences(baseline: list[float], candidate: list[float]) -> list[float]:
    if len(baseline) != len(candidate):
        raise ValueError("paired samples must have equal length")
    return [
        candidate_value - baseline_value
        for baseline_value, candidate_value in zip(baseline, candidate, strict=True)
    ]


def repeats_variance(repeat_means: list[float]) -> float:
    if len(repeat_means) < 2:
        return 0.0
    average = mean(repeat_means)
    return sum((value - average) ** 2 for value in repeat_means) / (
        len(repeat_means) - 1
    )

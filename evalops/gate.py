"""Baseline comparison and regression gate."""

from dataclasses import dataclass


@dataclass
class GateDecision:
    passed: bool
    reason: str


def regression_gate(
    baseline: dict[str, float],
    candidate: dict[str, float],
    thresholds: dict[str, float],
    max_drop: float,
    case_count: int,
    min_cases: int,
) -> GateDecision:
    if case_count < min_cases:
        return GateDecision(
            False, f"refused: only {case_count} cases; minimum is {min_cases}"
        )
    failures = []
    for metric, baseline_value in baseline.items():
        candidate_value = candidate.get(metric)
        if candidate_value is None:
            failures.append(f"{metric}: missing")
            continue
        allowed_drop = thresholds.get(metric, max_drop)
        if baseline_value - candidate_value > allowed_drop:
            failures.append(f"{metric}: {baseline_value:.3f} -> {candidate_value:.3f}")
    return GateDecision(not failures, "; ".join(failures) if failures else "passed")

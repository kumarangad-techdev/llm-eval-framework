"""Judge calibration analyses."""

from collections import Counter


def accuracy(human: list[int], judge: list[int]) -> float:
    if len(human) != len(judge) or not human:
        raise ValueError("human and judge labels must be non-empty and equal length")
    return sum(left == right for left, right in zip(human, judge, strict=True)) / len(
        human
    )


def cohens_kappa(human: list[int], judge: list[int]) -> float:
    if len(human) != len(judge) or not human:
        raise ValueError("human and judge labels must be non-empty and equal length")
    labels = sorted(set(human) | set(judge))
    n = len(human)
    observed = sum(human[index] == judge[index] for index in range(n)) / n
    human_counts = Counter(human)
    judge_counts = Counter(judge)
    chance = sum(human_counts[label] * judge_counts[label] for label in labels) / (
        n * n
    )
    return 1.0 if chance == 1 else (observed - chance) / (1 - chance)


def position_bias(
    first_judge_winner: list[int], second_judge_winner: list[int]
) -> dict[str, float]:
    if len(first_judge_winner) != len(second_judge_winner):
        raise ValueError("paired comparisons must have equal length")
    changes = sum(
        left != right
        for left, right in zip(first_judge_winner, second_judge_winner, strict=True)
    )
    return {"changed": changes, "change_rate": changes / len(first_judge_winner)}

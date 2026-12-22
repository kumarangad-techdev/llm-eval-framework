"""Concurrent evaluation runner with repeat and budget support."""

from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed

from evalops.metrics.base import Metric
from evalops.schemas import Case, Output, Score
from evalops.targets.base import Target


class BudgetExceeded(RuntimeError):
    pass


def run_cases(
    target: Target,
    cases: Iterable[Case],
    metrics: dict[str, Metric],
    concurrency: int = 2,
    repeats: int = 1,
    max_cost: float | None = None,
    max_tokens: int | None = None,
) -> tuple[list[dict[str, object]], float]:
    rows: list[dict[str, object]] = []
    total_cost = 0.0
    total_tokens = 0
    case_list = list(cases)

    def one(case: Case) -> tuple[Case, Output]:
        return case, target.run(case)

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [
            executor.submit(one, case) for case in case_list for _ in range(repeats)
        ]
        for future in as_completed(futures):
            case, output = future.result()
            scores: dict[str, Score] = {
                name: metric.score(case, output) for name, metric in metrics.items()
            }
            total_cost += output.cost
            total_tokens += output.tokens
            if max_cost is not None and total_cost > max_cost:
                raise BudgetExceeded("cost budget exceeded")
            if max_tokens is not None and total_tokens > max_tokens:
                raise BudgetExceeded("token budget exceeded")
            rows.append({"case": case, "output": output, "scores": scores})
    return rows, total_cost

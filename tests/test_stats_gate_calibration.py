from evalops.gate import regression_gate
from evalops.judge_calibration import accuracy, cohens_kappa
from evalops.stats import bootstrap_ci, paired_differences


def test_stats_gate_and_calibration() -> None:
    assert bootstrap_ci([1.0, 1.0, 1.0], samples=100)[0] == 1.0
    assert paired_differences([1.0, 2.0], [1.5, 2.5]) == [0.5, 0.5]
    decision = regression_gate(
        {"overall": 0.9},
        {"overall": 0.86},
        {},
        0.05,
        30,
        30,
    )
    assert decision.passed
    assert accuracy([1, 0, 1], [1, 0, 1]) == 1
    assert cohens_kappa([1, 0, 1], [1, 0, 1]) == 1

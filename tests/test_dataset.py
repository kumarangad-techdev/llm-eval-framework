from evalops.dataset import deduplicate_exact, split_cases
from evalops.schemas import Case


def test_split_and_deduplicate() -> None:
    cases = [
        Case(id="1", input="Hello"),
        Case(id="2", input="hello"),
        Case(id="3", input="Other"),
    ]
    unique = deduplicate_exact(cases)
    dev, test = split_cases(unique, dev_fraction=0.5)

    assert [case.id for case in unique] == ["1", "3"]
    assert len(dev) == 1
    assert len(test) == 1

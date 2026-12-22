from evalops.metrics.deterministic import (
    ExactMatch,
    ToolArgumentAccuracy,
    ToolSelectionAccuracy,
)
from evalops.metrics.retrieval import MRR, ContextRecall, HitRateAtK
from evalops.schemas import Case, Output, ToolCall
from evalops.targets.python_callable import PythonCallableTarget


def test_python_callable_target() -> None:
    target = PythonCallableTarget(lambda text: {"answer": text})
    assert target.run(Case(id="1", input="hello")).answer == "hello"


def test_deterministic_metrics() -> None:
    case = Case(
        id="1",
        input="x",
        expected_output="answer",
        expected_tools=[ToolCall(name="search", arguments={"q": "x"})],
    )
    output = Output(
        answer="answer",
        tool_calls=[ToolCall(name="search", arguments={"q": "x"})],
    )
    assert ExactMatch().score(case, output).value == 1
    assert ToolSelectionAccuracy().score(case, output).value == 1
    assert ToolArgumentAccuracy().score(case, output).value == 1


def test_retrieval_metrics() -> None:
    case = Case(id="1", input="x", relevant_chunk_ids=["b", "c"])
    output = Output(retrieved_chunk_ids=["a", "b"])
    assert HitRateAtK(2).score(case, output).value == 1
    assert MRR().score(case, output).value == 0.5
    assert ContextRecall().score(case, output).value == 0.5

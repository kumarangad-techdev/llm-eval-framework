"""Minimal callable target for the EvalOps demo."""

from evalops.schemas import Case
from evalops.targets.python_callable import PythonCallableTarget


def answer(text: str) -> str:
    return "EvalOps evaluates LLM applications." if "EvalOps" in text else "No answer"


target = PythonCallableTarget(answer)

if __name__ == "__main__":
    print(target.run(Case(id="demo", input="What is EvalOps?")).answer)

import inspect

import pytest

from goodenough.configs import EXAMPLES
from goodenough.grade.verify import verify
from goodenough.model import Workload

QA = (
    "Port Velmar\nPort Velmar is a harbour town on Ostrel.\n\n"
    "Question: Which island is Port Velmar on, not Skerry?"
)
CODE = (
    "Add two numbers.\nYou should write self-contained code starting with:\n"
    "```\nimport math\ndef task_func(a, b):\n```"
)
EXTRACT = "Find the text about payment.\n\nContract text:\nFees are due monthly. We ship Mondays."


def test_verify_has_no_gold() -> None:
    assert list(inspect.signature(verify).parameters) == ["workload", "body", "output"]
    assert verify("qa", QA, "Answer: harbour town")
    assert verify("code", CODE, "```python\ndef task_func(a, b):\n    return a - b\n```")
    assert verify("extract", EXTRACT, '{"spans": ["We ship Mondays."]}')


@pytest.mark.parametrize(
    ("workload", "body", "output", "expected"),
    [
        ("qa", QA, "Answer: Yes", True),
        ("qa", QA, "Answer: ostrel.", True),
        ("qa", QA, "Answer:", False),
        ("qa", QA, "", False),
        ("qa", QA, "Answer: Atlantis", False),
        ("qa", QA, "Answer: Skerry", False),
        ("qa", QA, "Answer: arbour town", False),
        ("code", CODE, "def task_func(a, b): return a", True),
        ("code", CODE, "task_func = lambda a, b: a", True),
        ("code", CODE, "```python\ndef other(a, b):\n    return a\n```", False),
        ("code", CODE, "```python\ndef task_func(a, b)\n```", False),
        ("code", CODE, "I can't do that.", False),
        ("code", CODE, "", False),
        ("code", CODE, "x = '\0'", False),
        ("code", "Write a function count(text).", "def count(text): return 1", True),
        ("code", "Write a function count(text).", "def other(text): return 1", False),
        ("code", "Write something useful.", "def anything(): return 1", True),
        ("code", "Write something useful.", "x = 1", False),
        ("code", CODE, "```python\ndef task_func(a, b): pass\n```\n```python\nx = 1\n```", True),
        ("qa", "Spider-Man lost. J. K. Rowling won.\nQuestion: Who?", "Answer: spider man", True),
        ("qa", "Spider-Man lost. J. K. Rowling won.\nQuestion: Who?", "Answer: J.K. Rowling", True),
        ("extract", EXTRACT, '{"spans": []}', True),
        ("extract", EXTRACT, '{"spans": ["the text about payment"]}', False),
        ("extract", EXTRACT, '{"spans": ["Fees are due weekly."]}', False),
        ("extract", EXTRACT, '{"spans": [""]}', False),
        ("extract", EXTRACT, "none", False),
    ],
)
def test_verify_cases(workload: Workload, body: str, output: str, expected: bool) -> None:
    assert verify(workload, body, output) is expected


@pytest.mark.parametrize("workload", ["qa", "code", "extract"])
def test_example_answers_in_the_prompts_verify(workload: Workload) -> None:
    for body, answer in EXAMPLES[workload]:
        assert verify(workload, body, answer)

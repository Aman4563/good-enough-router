"""Reading code out of an answer, and what the grader learns from a test file. Nothing is run."""

import time

import pytest

from goodenough.grade.code import grade_code, read_code, read_tests

SOLUTION = "def task_func(n):\n    return n\n"
TESTS = """
import os.path, numpy as np
from unittest import TestCase
from unittest.mock import patch
import unittest

class Base(unittest.TestCase):
    def test_a(self): pass
    def helper(self): pass

class More(Base):
    def test_b(self): pass
    def test_b(self): pass
    async def test_c(self): pass

class Other:
    def test_d(self): pass
"""


@pytest.mark.parametrize(
    ("output", "code"),
    [
        ("```python\nx = 1\n```", "x = 1\n"),
        ("```Python\nx = 1\n```", "x = 1\n"),
        ("Text\n```py\nx = 1\n```\nmore", "x = 1\n"),
        ("```python\nx = 1\n```\n```python\nx = 2\n```", "x = 2\n"),
        ("```python\nx = 1\n```\nRun it:\n```bash\nls\n```", "x = 1\n"),
        ("```python\nx = 1\n```\nIt prints:\n```\n1\n```", "x = 1\n"),
        ("```\nx = 1\n```", "x = 1\n"),
        ("1. Do this:\n   ```python\n   x = 1\n   ```", "x = 1\n"),
        ("```python\nx = 1\n", "x = 1\n"),
        ("```python\r\nx = 1\r\n```", "x = 1\n"),
        ("x = 1", "x = 1"),
        (f"```python\n{SOLUTION}```\nUse it:\n```python\nprint(task_func(2))\n```", SOLUTION),
        (f"```\n{SOLUTION}```\nUse it:\n```python\nprint(task_func(2))\n```", SOLUTION),
        (f"```python\n{SOLUTION}```\nBetter:\n```python\n{SOLUTION}#2\n```", SOLUTION + "#2\n"),
        ("```python\ndef task_func(:\n```\n```python\nx = 1\n```", "x = 1\n"),
    ],
)
def test_read_code(output: str, code: str) -> None:
    assert read_code(output) == code


@pytest.mark.parametrize(
    "body", ["...", "pass", '"""Square it."""', '"""Square it."""\n    ...', "'x'; pass"]
)
def test_an_outline_after_the_answer_is_skipped(body: str) -> None:
    outline = f"def task_func(n):\n    {body}\n"
    both = f"```python\n{SOLUTION}```\nIts outline:\n```python\n{outline}```"
    assert read_code(both) == SOLUTION
    # With nothing better, the outline is the answer.
    assert read_code(f"```python\n{outline}```\n```python\nx = 1\n```") == outline


def test_a_short_answer_is_not_an_outline() -> None:
    for real in ("def task_func(n): return\n", "task_func = max\n", "class task_func: pass\n"):
        assert read_code(f"```python\n{SOLUTION}```\n```python\n{real}```") == real


@pytest.mark.parametrize("filler", [" ", "a", "`", " a", "\n"])
def test_a_broken_fence_takes_no_time(filler: str) -> None:
    start = time.perf_counter()
    read_code("```" + filler * 100_000 + "x`")
    assert time.perf_counter() - start < 2


def test_read_tests() -> None:
    found = read_tests(TESTS + "id = len(abs, __name__)")
    assert found.count == 3
    assert found.builtins == ["abs", "len"]
    assert found.imports == ["os.path", "numpy", "unittest", "unittest.mock"]


def test_read_code_for_another_function() -> None:
    output = "```python\ndef count(): pass\n```\n```python\ndef task_func(): pass\n```"
    assert read_code(output, "count") == "def count(): pass\n"


def test_only_built_ins_that_a_test_means_are_listed() -> None:
    source = """
from numpy import sum
def helper(input, *rest):
    max = 3
    return input, max, sum(rest), min(rest)
class TestCases(TestCase):
    def test_a(self): self.assertTrue([abs(id) for id in range(3)])
"""
    assert read_tests(source).builtins == ["abs", "min", "range"]


@pytest.mark.parametrize("output", ["", "I can't do that.", "```python\ndef f(:\n```", "x='\0'"])
def test_text_that_is_not_python_needs_no_container(
    output: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", "")
    grade = grade_code({"one": (output, TESTS)})["one"]
    assert (grade.passed, grade.score, grade.reason) == (False, 0.0, "not_python")


def test_a_test_file_without_tests_is_refused() -> None:
    with pytest.raises(ValueError, match="one: no tests"):
        grade_code({"one": ("x = 1", "x = 1")})

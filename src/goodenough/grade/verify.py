"""Checks a production system could run on an answer: no reference answer, no tests.

They catch malformed answers, not wrong ones. Nothing here runs the model's code.
"""

import ast
import re

from goodenough.grade.code import ENTRY_POINT, defined, parse, read_code
from goodenough.grade.extract import quote_problem, read_spans
from goodenough.grade.qa import YES_NO, read_answer, words
from goodenough.model import Workload


def _verify_qa(body: str, output: str) -> bool:
    answer = read_answer(output)
    # Repeating words from the question itself is not support from the passages.
    passages = body.rpartition("Question:")[0] or body
    if words(answer) in YES_NO:
        return True
    for hyphen in ("", " "):
        found = " ".join(words(answer, hyphen=hyphen))
        if found and f" {found} " in f" {' '.join(words(passages, hyphen=hyphen))} ":
            return True
    return False


def _verify_code(body: str, output: str) -> bool:
    asked = re.findall(r"\bdef\s+(\w+)\s*\(", body) or re.findall(r"\bfunction\s+(\w+)\(", body)
    tree = parse(read_code(output, asked[-1] if asked else ENTRY_POINT))
    if tree is None:
        return False
    if asked:
        return asked[-1] in defined(tree)
    return any(isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) for node in tree.body)


def _verify_extract(body: str, output: str) -> bool:
    spans = read_spans(output)
    window = body.partition("Contract text:")[2] or body
    return spans is not None and not quote_problem(spans, window)


def verify(workload: Workload, body: str, output: str) -> bool:
    """Whether the answer is well formed, given only what was asked."""
    match workload:
        case "qa":
            return _verify_qa(body, output)
        case "code":
            return _verify_code(body, output)
        case "extract":
            return _verify_extract(body, output)

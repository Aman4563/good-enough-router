"""Checks a production system could run on an answer: no reference answer, no tests.

They catch malformed answers, not wrong ones. Nothing here runs the model's code.
"""

import ast
import re

from goodenough.grade.code import parse, read_code
from goodenough.grade.extract import quote_problem, read_spans
from goodenough.grade.qa import YES_NO, read_answer, words
from goodenough.model import Workload


def _verify_qa(body: str, output: str) -> bool:
    answer = words(read_answer(output))
    # Repeating words from the question itself is not support from the passages.
    passages = words(body.rpartition("Question:")[0] or body)
    return answer in YES_NO or (
        bool(answer) and f" {' '.join(answer)} " in f" {' '.join(passages)} "
    )


def _verify_code(body: str, output: str) -> bool:
    tree = parse(read_code(output))
    if tree is None:
        return False
    functions, names = set(), set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            functions.add(node.name)
        elif isinstance(node, ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(target.id for target in node.targets if isinstance(target, ast.Name))
    asked = re.findall(r"\bdef\s+(\w+)\s*\(", body) or re.findall(r"\bfunction\s+(\w+)\(", body)
    return asked[-1] in functions | names if asked else bool(functions)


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

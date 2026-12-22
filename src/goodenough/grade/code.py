"""Grading Python answers by running the benchmark's tests on them in a container.

Three programs take part. This one, on the host, reads the answer and never runs it. Inside the box,
`supervisor.py` keeps the time and writes the verdict, and starts `child.py`, which runs the answer
and its tests. docs/method.md says what this does and doesn't protect against.
"""

import ast
import builtins
import json
import re
import secrets
import warnings
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from goodenough.grade import Grade
from goodenough.grade.sandbox import IMAGE_FOLDER, MAX_BOXES, SandboxError, check_docker, run_box

LIMIT_S = 30.0
"""Seconds for loading the answer and running its tests. Starting up isn't counted."""
STARTUP_S = 90.0
"""Extra seconds for the container to start and import the packages the tests use."""

KILLED = 137
"""Exit code when the supervisor was killed: by the memory limit, or by the answer."""

FENCE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<ticks>`{3,})[ \t]*(?P<language>[^\s`]*)[^\n`]*\n"
    r"(?P<code>.*?)(?:^[ \t]*(?P=ticks)`*[ \t]*$|\Z)",
    re.MULTILINE | re.DOTALL,
)
PYTHON = {"python", "python3", "py"}


def read_code(output: str) -> str:
    """The last Python block, else the last block with no language, else the whole output."""
    text = output.replace("\r\n", "\n")
    blocks = list(FENCE.finditer(text))
    chosen = [b for b in blocks if b["language"].lower() in PYTHON]
    chosen = chosen or [b for b in blocks if not b["language"]]
    if not chosen:
        return text
    block = chosen[-1]
    # A block inside a list is indented as a whole.
    return re.sub(rf"^{block['indent']}", "", block["code"], flags=re.MULTILINE)


def parse(code: str) -> ast.Module | None:
    """The syntax tree, or None if this isn't Python. Parsing doesn't run anything."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


@dataclass(frozen=True)
class Suite:
    """What the grader must know about a test file before the answer runs."""

    count: int
    """How many test methods it has."""
    imports: list[str]
    builtins: list[str]
    """The built-in names it uses."""


def read_tests(source: str) -> Suite:
    tree = ast.parse(source)
    imports: dict[str, None] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update((alias.name, None) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            imports[node.module] = None
    count, classes = 0, {"TestCase"}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and any(
            (base.id if isinstance(base, ast.Name) else getattr(base, "attr", "")) in classes
            for base in node.bases
        ):
            classes.add(node.name)
            count += len(
                {
                    item.name
                    for item in node.body
                    if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef)
                    and item.name.startswith("test")
                }
            )
    public = {name for name in dir(builtins) if not name.startswith("_")}
    used = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }
    return Suite(count, list(imports), sorted(used & public))


def _failed(reason: str) -> Grade:
    return Grade(passed=False, score=0.0, reason=reason)


def _grade_one(code: str, tests: str, limit_s: float) -> Grade:
    file = read_tests(tests)
    token = secrets.token_hex(16)
    child = {"imports": file.imports, "builtins": file.builtins}
    job = {"token": token, "limit_s": limit_s, "tests": file.count, "child": child}
    files = {
        "supervisor.py": (IMAGE_FOLDER / "supervisor.py").read_bytes(),
        "child.py": (IMAGE_FOLDER / "child.py").read_bytes(),
        "job.json": json.dumps(job).encode(),
        "solution.py": code.encode("utf-8", "replace"),
        "tests.py": tests.encode(),
    }
    argv = ["python", "-I", "/work/supervisor.py"]
    result = run_box(files, argv, timeout_s=limit_s + STARTUP_S)
    if result.capped:
        return _failed("too_much_output")
    if result.timed_out:
        # The supervisor stops slow code itself, so getting here means the box never got going.
        raise SandboxError("the container didn't finish in time")
    # The answer can print anything, but it can't know the token.
    lines = re.findall(rb"^" + token.encode() + rb" (\w+)$", result.stdout, re.MULTILINE)
    if len(lines) != 1:
        check_docker()  # A stopped Docker server also looks like a missing verdict.
        if result.exit_code != KILLED:
            raise SandboxError(f"the box gave no verdict, exit code {result.exit_code}")
        return _failed("crash")
    reason = lines[0].decode()
    if reason == "box_error":
        raise SandboxError("the test process didn't start")
    return Grade(passed=reason == "passed", score=float(reason == "passed"), reason=reason)


def grade_code(
    outputs: Mapping[str, tuple[str, str]], *, limit_s: float = LIMIT_S
) -> dict[str, Grade]:
    """Grade answers by ID. Each value is the model's output and the source of its tests.

    Raises `SandboxError` if Docker fails, because that says nothing about an answer.
    """
    grades: dict[str, Grade] = {}
    code: dict[str, str] = {}
    for key, (output, tests) in outputs.items():
        if read_tests(tests).count == 0:
            raise ValueError(f"{key}: no tests in the test file")
        code[key] = read_code(output)
        if not code[key].strip() or parse(code[key]) is None:
            grades[key] = _failed("not_python")
    with ThreadPoolExecutor(MAX_BOXES) as pool:
        waiting = {
            key: pool.submit(_grade_one, code[key], outputs[key][1], limit_s)
            for key in outputs
            if key not in grades
        }
        try:
            grades.update((key, future.result()) for key, future in waiting.items())
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise
    return {key: grades[key] for key in outputs}

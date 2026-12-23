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
import symtable
import warnings
from collections.abc import Mapping
from concurrent.futures import FIRST_EXCEPTION, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass

from goodenough.grade import GRADER_ERROR, Grade
from goodenough.grade.frames import harmless_reads
from goodenough.grade.sandbox import IMAGE_FOLDER, MAX_BOXES, SandboxError, check_docker, run_box

LIMIT_S = 30.0
"""Seconds for loading the answer and running its tests. Starting up isn't counted."""
STARTUP_S = 90.0
"""Extra seconds for the container to start and import the packages the tests use."""

ENTRY_POINT = "task_func"
"""What the benchmark calls the function under test."""

FENCE = re.compile(
    # A + after a repeat stops it from giving characters back, which would take quadratic time.
    r"^(?P<indent>[ \t]*+)(?P<ticks>`{3,}+)[ \t]*+(?P<language>[^\s`]*+)[^\n`]*+\n"
    r"(?P<code>.*?)(?:^[ \t]*(?P=ticks)`*[ \t]*$|\Z)",
    re.MULTILINE | re.DOTALL,
)
PYTHON = {"python", "python3", "py"}
REASONS = {"passed", "wrong_answer", "import_error", "timeout", "crash", "exited_early"}
REASONS |= {"left_running", "tampered"}


def parse(code: str) -> ast.Module | None:
    """The syntax tree, or None if this isn't Python. Parsing doesn't run anything."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def defined(tree: ast.Module) -> set[str]:
    """The functions, classes and variables a program defines at its top level."""
    names = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(target.id for target in node.targets if isinstance(target, ast.Name))
    return names


def outlined(tree: ast.Module, name: str) -> bool:
    """Whether a function is given without a body: only `...`, `pass` or a docstring."""
    found = [node for node in tree.body if getattr(node, "name", "") == name]
    if not found or not isinstance(found[-1], ast.FunctionDef | ast.AsyncFunctionDef):
        return False
    return all(
        isinstance(item, ast.Pass)
        or (
            isinstance(item, ast.Expr)
            and isinstance(item.value, ast.Constant)
            and (item.value.value is ... or isinstance(item.value.value, str))
        )
        for item in found[-1].body
    )


def read_code(output: str, entry_point: str = ENTRY_POINT) -> str:
    """The last block that defines the function asked for, so an example after it does no harm.

    A block that only outlines the function counts if no other block defines it. If none does: the
    last Python block, else the last with no language, else the whole output.
    """
    text = output.replace("\r\n", "\n")
    blocks: list[tuple[str, str]] = [
        # A block inside a list is indented as a whole.
        (found["language"].lower(), re.sub(rf"(?m)^{found['indent']}", "", found["code"]))
        for found in FENCE.finditer(text)
    ]
    blocks = [(language, code) for language, code in blocks if language in {"", *PYTHON}]
    outline = ""
    for _, code in reversed(blocks):
        tree = parse(code)
        if tree and entry_point in defined(tree):
            if not outlined(tree, entry_point):
                return code
            outline = outline or code
    if outline:
        return outline
    python = [code for language, code in blocks if language]
    choices: list[str] = python or [code for _, code in blocks] or [text]
    return choices[-1]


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
    top = symtable.symtable(source, "tests", "exec")
    own = {symbol.get_name() for symbol in top.get_symbols() if symbol.is_assigned()}
    own |= {symbol.get_name() for symbol in top.get_symbols() if symbol.is_imported()}
    public = {name for name in dir(builtins) if not name.startswith("_")}
    return Suite(count, list(imports), sorted(_global_names(top) & public - own))


def _global_names(table: symtable.SymbolTable) -> set[str]:
    """Names that are looked up outside every function, in this scope and those inside it."""
    names = {
        symbol.get_name()
        for symbol in table.get_symbols()
        if symbol.is_referenced() and (symbol.is_global() or table.get_type() == "module")
    }
    return names.union(*map(_global_names, table.get_children()))


def _failed(reason: str) -> Grade:
    return Grade(passed=False, score=0.0, reason=reason)


class GradingStopped(SandboxError):
    """Docker failed part of the way. `grades` holds what was finished before that."""

    def __init__(self, message: str, grades: dict[str, Grade]) -> None:
        super().__init__(message)
        self.grades = grades


class GradingInterrupted(KeyboardInterrupt):
    """Ctrl-C was pressed. `grades` holds what was finished before that."""

    def __init__(self, grades: dict[str, Grade]) -> None:
        super().__init__("grading was interrupted")
        self.grades = grades


def _grade_one(code: str, tests: str, limit_s: float) -> Grade:
    file = read_tests(tests)
    # Two tokens, so that the line printed before the answer runs gives nothing away.
    token, started = secrets.token_hex(16), secrets.token_hex(16)
    child = {"imports": file.imports, "builtins": file.builtins, "harmless": harmless_reads(code)}
    job = {
        "token": token,
        "started": started,
        "limit_s": limit_s,
        "tests": file.count,
        "child": child,
    }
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
    # The answer can print anything, but it can't know the token.
    lines = re.findall(rb"^" + token.encode() + rb" (\w+)$", result.stdout, re.MULTILINE)
    reason = lines[0].decode() if len(lines) == 1 and not result.timed_out else ""
    if reason in REASONS:
        return Grade(passed=reason == "passed", score=float(reason == "passed"), reason=reason)
    if reason == "box_error":
        raise SandboxError("the test process didn't start")
    if f"{started} started".encode() in result.stdout.splitlines():
        # The box was working when the answer started, so the answer stopped it, or used up its
        # memory. Unless Docker itself has stopped, which looks the same from here.
        check_docker()
        return _failed("crash")
    if result.timed_out:
        raise SandboxError("the container didn't start in time")
    raise SandboxError(f"the box gave no verdict, exit code {result.exit_code}")


def grade_code(
    outputs: Mapping[str, tuple[str, str]], *, limit_s: float = LIMIT_S
) -> dict[str, Grade]:
    """Grade answers by ID. Each value is the model's output and the source of its tests.

    If the grader itself fails on an answer, that answer gets `grader_error` and the rest go on.
    Raises `GradingStopped` if Docker fails, because that says nothing about an answer, and
    `GradingInterrupted` on Ctrl-C. Both carry the grades that were finished.
    """
    for key, (_, tests) in outputs.items():
        if read_tests(tests).count == 0:
            raise ValueError(f"{key}: no tests in the test file")

    def grade(output: str, tests: str) -> Grade:
        try:
            code = read_code(output)
            if not code.strip() or parse(code) is None:
                return _failed("not_python")
            return _grade_one(code, tests, limit_s)
        except SandboxError:
            raise
        except Exception as error:
            detail = f"{type(error).__name__}: {error}"
            return Grade(passed=None, score=None, reason=GRADER_ERROR, detail=detail)

    waiting: dict[str, Future[Grade]] = {}

    def finished() -> dict[str, Grade]:
        done = {k: f for k, f in waiting.items() if f.done() and not f.cancelled()}
        return {key: future.result() for key, future in done.items() if not future.exception()}

    pool = ThreadPoolExecutor(MAX_BOXES)
    try:
        for key, item in outputs.items():
            waiting[key] = pool.submit(grade, *item)
        # Stops at the first failure. Boxes that are already running still finish.
        wait(waiting.values(), return_when=FIRST_EXCEPTION)
        pool.shutdown(cancel_futures=True)
    except KeyboardInterrupt:
        # Ctrl-C reaches Docker's client too, so what a running box says from here on means nothing.
        grades = finished()
        pool.shutdown(wait=False, cancel_futures=True)
        raise GradingInterrupted(grades) from None
    errors = [f.exception() for f in waiting.values() if not f.cancelled() and f.exception()]
    if errors:
        raise GradingStopped(str(errors[0]), finished()) from errors[0]
    return finished()

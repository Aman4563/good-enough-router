"""Running each problem's own reference solution, to drop the problems it doesn't pass here.

Every run is written to a log at once, so that a check that stops goes on where it was.
"""

import hashlib
import json
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from goodenough.data.common import Draft
from goodenough.data.fetch import CACHE
from goodenough.grade import Grade
from goodenough.grade.code import LIMIT_S, GradingInterrupted, GradingStopped, grade_code
from goodenough.grade.sandbox import IMAGE_FOLDER, image_tag

LOG = CACHE.parent / "reference-runs.jsonl"
PASSES = 2
BATCH = 8
TRIES = 3
FENCE = "`" * 12
"""Longer than any fence inside a solution, so the grader reads the solution whole."""
DOUBTFUL = {"timeout", "crash"}
"""A slow or full machine can cause these, so they only count if the problem had it to itself."""

Grader = Callable[[Mapping[str, tuple[str, str]]], dict[str, Grade]]


@dataclass(frozen=True)
class Run:
    reason: str
    alone: bool
    """Whether nothing else ran in a box at the time."""


def missing(runs: Sequence[Run]) -> bool | None:
    """Whether the next run must be alone. None if no more runs are needed."""
    shared = [run.reason for run in runs if not run.alone]
    alone = [run.reason for run in runs if run.alone]
    if len(shared) < PASSES:
        return False
    if {*shared} - {"passed"} - DOUBTFUL or not {*shared} & DOUBTFUL:
        return None
    return None if len(alone) >= PASSES or {*alone} - {"passed"} else True


def verdict(runs: Sequence[Run]) -> str | None:
    """`passed`, or why the problem is dropped. None if more runs are needed.

    A problem that passed once and failed once with nobody short of time or memory is `unstable`.
    """
    if missing(runs) is not None:
        return None
    alone = [run.reason for run in runs if run.alone]
    if alone:
        return next((reason for reason in alone if reason != "passed"), "passed")
    shared = [run.reason for run in runs]
    certain = [reason for reason in shared if reason not in DOUBTFUL and reason != "passed"]
    if not certain:
        return "passed"
    return "unstable" if "passed" in shared else certain[0]


def box_version() -> str:
    """Changes with the image, the programs that run in the box, and the time limit."""
    programs = b"".join(path.read_bytes() for path in sorted(IMAGE_FOLDER.glob("*.py")))
    return f"{image_tag()} {hashlib.sha256(programs).hexdigest()[:12]} {LIMIT_S:g}s"


class Log:
    """The runs so far. Those of other code, or in another version of the box, don't count."""

    def __init__(self, path: Path = LOG, box: str | None = None) -> None:
        self.path = path
        self.box = box or box_version()
        self.found: dict[str, list[Run]] = defaultdict(list)
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        for line in lines:
            try:
                entry = json.loads(line)
            except ValueError:
                continue  # Cut off by an interruption. That run is repeated.
            self.found[entry["key"]].append(Run(entry["reason"], entry["alone"]))

    def key(self, draft: Draft) -> str:
        parts = [self.box, draft.source_row, draft.gold["solution"], draft.gold["tests"]]
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()

    def runs(self, draft: Draft) -> list[Run]:
        return self.found.get(self.key(draft), [])

    def add(self, draft: Draft, run: Run) -> None:
        entry = {"row": draft.source_row, "key": self.key(draft), "reason": run.reason}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a+b") as file:
            # A line that was cut off must not swallow this one.
            if file.tell():
                file.seek(-1, 2)
                if file.read() != b"\n":
                    file.write(b"\n")
            file.write(json.dumps({**entry, "alone": run.alone}).encode() + b"\n")
        self.found[entry["key"]].append(run)

    def verdicts(self, drafts: Sequence[Draft]) -> dict[str, str]:
        """The verdict on each problem that has one."""
        found = {draft.source_row: verdict(self.runs(draft)) for draft in drafts}
        return {row: reason for row, reason in found.items() if reason}


def _run(drafts: Sequence[Draft], log: Log, grade: Grader, *, alone: bool) -> None:
    outputs = {
        draft.source_row: (
            f"{FENCE}python\n{str(draft.gold['solution']).removesuffix(chr(10))}\n{FENCE}\n",
            str(draft.gold["tests"]),
        )
        for draft in drafts
    }
    grades: dict[str, Grade] = {}
    try:
        grades = grade(outputs)
    except (GradingStopped, GradingInterrupted) as stopped:
        grades = stopped.grades
        raise
    finally:
        for draft in drafts:
            if draft.source_row in grades:
                log.add(draft, Run(grades[draft.source_row].reason, alone))


def check(
    drafts: Sequence[Draft],
    log: Log,
    *,
    grade: Grader = grade_code,
    max_minutes: float | None = None,
    pause_s: float = 10,
    say: Callable[[str], None] = lambda _: None,
) -> int:
    """Run what is missing and return how many problems still have no verdict.

    With a time limit, no batch starts after it. Raises `GradingStopped` if Docker keeps failing.
    """
    end = time.monotonic() + 60 * max_minutes if max_minutes is not None else float("inf")
    failures = 0
    while True:
        needs = {draft.source_row: missing(log.runs(draft)) for draft in drafts}
        shared = [draft for draft in drafts if needs[draft.source_row] is False]
        alone = [draft for draft in drafts if needs[draft.source_row] is True]
        left = len(shared) + len(alone)
        if not left or time.monotonic() >= end:
            return left
        say(f"{left} of {len(drafts)} problems left")
        batch = shared[:BATCH] or alone[:1]
        try:
            _run(batch, log, grade, alone=not shared)
            failures = 0
        except GradingStopped:
            failures += 1
            if failures == TRIES:
                raise
            time.sleep(pause_s)

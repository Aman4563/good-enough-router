"""The reference-solution check: two clean passes, resumable, and each kind of failure apart."""

from collections.abc import Mapping
from pathlib import Path

import pytest
from source_rows import problem

from goodenough.data import code
from goodenough.data.common import Draft
from goodenough.data.reference import Log, Run, check, missing, verdict
from goodenough.grade import Grade
from goodenough.grade.code import GradingInterrupted, GradingStopped, read_code


def runs(*reasons: str, alone: tuple[str, ...] = ()) -> list[Run]:
    return [Run(r, alone=False) for r in reasons] + [Run(r, alone=True) for r in alone]


@pytest.mark.parametrize(
    ("done", "expected"),
    [
        (runs("passed", "passed"), "passed"),
        (runs("wrong_answer", "wrong_answer"), "wrong_answer"),
        (runs("passed", "wrong_answer"), "unstable"),
        (runs("tampered", "tampered"), "tampered"),
        (runs("grader_error", "grader_error"), "grader_error"),
        (runs("wrong_answer", "timeout"), "wrong_answer"),
        (runs("timeout", "passed", alone=("passed", "passed")), "passed"),
        (runs("crash", "timeout", alone=("passed", "passed")), "passed"),
        (runs("timeout", "timeout", alone=("timeout",)), "timeout"),
        (runs("timeout", "passed", alone=("passed", "timeout")), "timeout"),
        (runs("crash", "crash", alone=("wrong_answer",)), "wrong_answer"),
    ],
)
def test_verdicts(done: list[Run], expected: str) -> None:
    assert verdict(done) == expected
    assert missing(done) is None


@pytest.mark.parametrize(
    ("done", "alone"),
    [
        ([], False),
        (runs("passed"), False),
        (runs("wrong_answer"), False),
        (runs("timeout"), False),
        (runs("timeout", "passed"), True),
        (runs("passed", "crash", alone=("passed",)), True),
    ],
)
def test_what_is_still_missing(done: list[Run], alone: bool) -> None:
    assert verdict(done) is None
    assert missing(done) is alone


class Grader:
    """Stands in for the container. Gives the reasons planned for each problem, then passes."""

    def __init__(self, plan: dict[str, list[str]] | None = None) -> None:
        self.plan = plan or {}
        self.calls: list[list[str]] = []

    def __call__(self, outputs: Mapping[str, tuple[str, str]]) -> dict[str, Grade]:
        self.calls.append(list(outputs))
        grades = {}
        for key in outputs:
            reasons = self.plan.get(key, [])
            reason = reasons.pop(0) if reasons else "passed"
            grades[key] = Grade(passed=reason == "passed", score=0.0, reason=reason)
        return grades


def drafts(count: int) -> list[Draft]:
    return code.choose([problem(n) for n in range(count)]).items


def test_each_problem_runs_twice_and_doubtful_ones_alone(tmp_path: Path) -> None:
    grader = Grader({"BigCodeBench/1": ["timeout"], "BigCodeBench/2": ["wrong_answer"] * 2})
    log = Log(tmp_path / "runs.jsonl")
    left = check(drafts(4), log, grade=grader)
    assert left == 0
    assert log.verdicts(drafts(4)) == {
        "BigCodeBench/0": "passed",
        "BigCodeBench/1": "passed",
        "BigCodeBench/2": "wrong_answer",
        "BigCodeBench/3": "passed",
    }
    assert grader.calls[-2:] == [["BigCodeBench/1"], ["BigCodeBench/1"]]
    assert sum(map(len, grader.calls)) == 4 * 2 + 2


def test_an_interrupted_check_goes_on(tmp_path: Path) -> None:
    path = tmp_path / "runs.jsonl"
    good = Grade(passed=True, score=1.0, reason="passed")

    def stops(outputs: Mapping[str, tuple[str, str]]) -> dict[str, Grade]:
        raise GradingInterrupted({next(iter(outputs)): good})

    with pytest.raises(KeyboardInterrupt):
        check(drafts(3), Log(path), grade=stops)
    with path.open("a", encoding="utf-8") as file:
        file.write('{"row": "BigCo')  # The machine went off while writing.
    grader = Grader()
    assert check(drafts(3), Log(path), grade=grader) == 0
    assert sum(map(len, grader.calls)) == 3 * 2 - 1
    again = Grader()
    assert check(drafts(3), Log(path), grade=again) == 0
    assert again.calls == []


def test_a_docker_failure_is_tried_again_and_never_a_verdict(tmp_path: Path) -> None:
    log = Log(tmp_path / "runs.jsonl")
    grader, failures = Grader(), 2

    def flaky(outputs: Mapping[str, tuple[str, str]]) -> dict[str, Grade]:
        nonlocal failures
        if failures:
            failures -= 1
            raise GradingStopped("no container", {})
        return grader(outputs)

    assert check(drafts(2), log, grade=flaky, pause_s=0) == 0
    assert set(log.verdicts(drafts(2)).values()) == {"passed"}

    def broken(outputs: Mapping[str, tuple[str, str]]) -> dict[str, Grade]:
        raise GradingStopped("no container", {})

    with pytest.raises(GradingStopped):
        check(drafts(3), log, grade=broken, pause_s=0)
    assert "BigCodeBench/2" not in log.verdicts(drafts(3))


def test_the_time_limit_stops_between_batches(tmp_path: Path) -> None:
    grader = Grader()
    left = check(drafts(20), Log(tmp_path / "runs.jsonl"), grade=grader, max_minutes=0)
    assert left == 20
    assert grader.calls == []


def test_runs_of_other_code_or_another_box_do_not_count(tmp_path: Path) -> None:
    log = Log(tmp_path / "runs.jsonl")
    check(drafts(1), log, grade=Grader())
    changed = code.choose([problem(0, canonical_solution="    return x\n")]).items
    assert log.verdicts(changed) == {}
    other_box = Log(tmp_path / "runs.jsonl", box="another")
    assert other_box.verdicts(drafts(1)) == {}


def test_a_solution_with_code_fences_is_sent_whole(tmp_path: Path) -> None:
    solution = (
        'def task_func(x):\n    """Example:\n\n    ```python\n    task_func(1)\n    ```\n    """\n'
    )
    row = problem(0, code_prompt=solution, canonical_solution="    return x\n")
    sent: list[str] = []

    def look(outputs: Mapping[str, tuple[str, str]]) -> dict[str, Grade]:
        sent.extend(read_code(output) for output, _ in outputs.values())
        return Grader()(outputs)

    check(code.choose([row]).items, Log(tmp_path / "runs.jsonl"), grade=look)
    assert set(sent) == {solution + "    return x\n"}

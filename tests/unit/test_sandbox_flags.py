"""The container command and how its outcome is read. A stand-in `docker` script replaces Docker."""

import io
import signal
import sys
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import accumulate
from pathlib import Path

import pytest

from goodenough.grade import Grade, code, sandbox
from goodenough.grade.code import GradingInterrupted, GradingStopped, grade_code
from goodenough.grade.sandbox import OUTPUT_CAP, SandboxError, docker_command, pack, run_box


def test_flags() -> None:
    command = docker_command("box-1", "image:tag", ["python", "x.py"])
    text = " ".join(command)
    for flags in (
        "--rm",
        "--init",
        "--network none",
        "--user 1000:1000",
        "--read-only",
        "--tmpfs /work",
        "--tmpfs /tmp",
        "--cap-drop ALL",
        "--security-opt no-new-privileges",
        "--pids-limit 256",
        "--memory 1g",
        "--memory-swap 1g",
        "--cpus 1",
        "--pull never",
        "--log-driver none",
        "--name box-1",
    ):
        assert f" {flags} " in text, flags
    for flag in ("--privileged", "--volume", "-v", "--mount", "--env", "-e", "--cap-add"):
        assert flag not in command
    assert command[-2:] == ["python", "x.py"]


def test_base_image_and_packages_are_pinned() -> None:
    dockerfile = (sandbox.IMAGE_FOLDER / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.12-slim@sha256:" in dockerfile
    assert "--require-hashes" in dockerfile
    wanted = (sandbox.IMAGE_FOLDER / "requirements.txt").read_text(encoding="utf-8")
    assert all(f"\n{name}==" in f"\n{wanted}" for name in ("numpy", "pandas", "matplotlib"))


def test_pack() -> None:
    with tarfile.open(fileobj=io.BytesIO(pack({"a.py": b"one", "b.py": b""}))) as tar:
        assert tar.getnames() == ["a.py", "b.py"]
        member = tar.extractfile("a.py")
        assert member is not None and member.read() == b"one"


@pytest.mark.parametrize("name", ["/etc/x", "../x", "a/../../x", ""])
def test_pack_refuses_paths_outside_the_folder(name: str) -> None:
    with pytest.raises(ValueError, match="file name"):
        pack({name: b""})


def fake_docker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run: str) -> Path:
    """Put a `docker` on PATH that logs its arguments and, for `docker run`, does `run`."""
    log = tmp_path / "log"
    script = tmp_path / "docker"
    script.write_text(f'#!/bin/sh\necho "$1 $2" >> "{log}"\n[ "$1" = run ] || exit 0\n{run}\n')
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    return log


def test_output_and_exit_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = fake_docker(tmp_path, monkeypatch, "cat > /dev/null; echo hello; exit 3")
    result = run_box({"a": b"x"}, ["true"])
    assert (result.exit_code, result.stdout) == (3, b"hello\n")
    assert not result.timed_out and not result.capped
    assert "rm --force" in log.read_text()


def test_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = fake_docker(tmp_path, monkeypatch, "exec sleep 30")
    started = time.monotonic()
    result = run_box({}, ["true"], timeout_s=0.5)
    assert time.monotonic() - started < 10
    assert (result.exit_code, result.timed_out, result.capped) == (None, True, False)
    assert "rm --force" in log.read_text()


def test_output_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_docker(tmp_path, monkeypatch, "exec yes")
    result = run_box({}, ["true"])
    assert (result.exit_code, result.timed_out, result.capped) == (None, False, True)
    assert len(result.stdout) == OUTPUT_CAP


def test_docker_failure_is_not_a_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_docker(tmp_path, monkeypatch, "echo 'no such image' >&2; exit 125")
    with pytest.raises(SandboxError, match="no such image"):
        run_box({}, ["true"])


def test_missing_docker_is_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(SandboxError):
        run_box({}, ["true"])


UNIT_TESTS = "class TestCases(TestCase):\n    def test_a(self): pass"
READ_JOB = (
    "import io, json, sys, tarfile; "
    "job = json.load(tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read()))"
    ".extractfile('job.json')); "
)


def box_says(*lines: str) -> str:
    """A `docker run` that prints these lines, with the job's tokens filled in."""
    prints = "; ".join(f"print('{line}'.format(job=job), flush=True)" for line in lines)
    return f'"{sys.executable}" -c "{READ_JOB}{prints}"'


@pytest.mark.parametrize(
    ("said", "exit_code", "expected"),
    [
        (["{job[token]} passed"], 0, "passed"),
        (["{job[started]} started"], 143, "crash"),
        (["{job[started]} started"], 0, "crash"),
        (["{job[started]} started", "{job[token]} timeout"], 0, "timeout"),
        (["{job[started]} started", "{job[started]} passed"], 0, "crash"),
        ([], 143, None),
        ([], 137, None),
        (["{job[token]} box_error"], 0, None),
        (["{job[token]} started"], 0, None),
    ],
)
def test_reading_the_verdict(
    said: list[str],
    exit_code: int,
    expected: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_docker(tmp_path, monkeypatch, f"{box_says(*said)}; exit {exit_code}")
    if expected is None:
        with pytest.raises(SandboxError):
            grade_code({"one": ("x = 1", UNIT_TESTS)})
    else:
        assert grade_code({"one": ("x = 1", UNIT_TESTS)})["one"].reason == expected


@pytest.mark.parametrize(("said", "crash"), [([], False), (["{job[started]} started"], True)])
def test_a_box_that_never_ends(
    said: list[str], crash: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(code, "STARTUP_S", 1.0)
    fake_docker(tmp_path, monkeypatch, f"{box_says(*said)}; exec sleep 30")
    if crash:
        assert grade_code({"one": ("x = 1", UNIT_TESTS)}, limit_s=0)["one"].reason == "crash"
    else:
        with pytest.raises(SandboxError, match="in time"):
            grade_code({"one": ("x = 1", UNIT_TESTS)}, limit_s=0)


def test_finished_grades_are_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    good = box_says("{job[token]} passed")
    count = tmp_path / "count"
    run = f'echo x >> "{count}"; [ $(wc -l < "{count}") -lt 3 ] || exit 2\n{good}'
    fake_docker(tmp_path, monkeypatch, run)
    monkeypatch.setattr(code, "MAX_BOXES", 1)
    items = {name: ("x = 1", UNIT_TESTS) for name in "abcd"}
    with pytest.raises(GradingStopped) as stopped:
        grade_code({"e": ("not valid python", UNIT_TESTS)} | items)
    grades = stopped.value.grades
    assert {name: grade.reason for name, grade in grades.items()} == {
        "a": "passed",
        "b": "passed",
        "e": "not_python",
    }


ITEMS = {name: ("x = 1", UNIT_TESTS) for name in "abcd"}
PASSED = Grade(passed=True, score=1.0, reason="passed")


@pytest.mark.parametrize("step", ["read_code", "harmless_reads"])
def test_an_error_on_one_answer_does_not_stop_the_others(
    step: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_docker(tmp_path, monkeypatch, box_says("{job[token]} passed"))
    real = getattr(code, step)

    def odd(text: str) -> object:
        if "odd" in text:
            raise RecursionError("too deep")
        return real(text)

    monkeypatch.setattr(code, step, odd)
    grades = grade_code(ITEMS | {"b": ("odd = 1", UNIT_TESTS)})
    assert list(grades) == list("abcd")
    # Neither right nor wrong, so a mean over the answers can't take it for either.
    odd_one = grades.pop("b")
    assert (odd_one.passed, odd_one.score, odd_one.reason) == (None, None, "grader_error")
    assert "too deep" in odd_one.detail
    assert all(grade.passed for grade in grades.values())


def test_ctrl_c_stops_the_run_and_keeps_finished_grades(monkeypatch: pytest.MonkeyPatch) -> None:
    started, release = [], threading.Event()

    def grade_one(*_: object) -> Grade:
        started.append(1)
        if len(started) == 3:
            signal.pthread_kill(threading.main_thread().ident or 0, signal.SIGINT)
            release.wait(10)
        return PASSED

    monkeypatch.setattr(code, "_grade_one", grade_one)
    monkeypatch.setattr(code, "MAX_BOXES", 1)
    try:
        with pytest.raises(KeyboardInterrupt) as stopped:
            grade_code(ITEMS)
    finally:
        release.set()
    assert isinstance(stopped.value, GradingInterrupted)
    assert stopped.value.grades == {"a": PASSED, "b": PASSED}
    assert len(started) == 3


def test_at_most_two_boxes_at_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    steps = tmp_path / "steps"
    fake_docker(tmp_path, monkeypatch, f'echo 1 >> "{steps}"; sleep 0.3; echo -1 >> "{steps}"')
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda _: run_box({}, ["true"]), range(6)))
    running = list(accumulate(int(step) for step in steps.read_text().split()))
    assert len(running) == 12
    assert max(running) == 2


def test_a_failed_build_is_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = tmp_path / "docker"
    script.write_text('#!/bin/sh\n[ "$1" = image ] && exit 1\necho "no space" >&2; exit 1\n')
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    with pytest.raises(SandboxError, match="docker build: no space"):
        run_box({}, ["true"])


@pytest.mark.parametrize("exit_code", [0, 1, 2])
def test_a_box_without_a_verdict_is_an_error(
    exit_code: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_docker(tmp_path, monkeypatch, f"exit {exit_code}")
    with pytest.raises(SandboxError, match="no verdict"):
        grade_code({"one": ("x = 1", UNIT_TESTS)})

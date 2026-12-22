"""The container command and how its outcome is read. A stand-in `docker` script replaces Docker."""

import io
import tarfile
import time
from pathlib import Path

import pytest

from goodenough.grade import sandbox
from goodenough.grade.code import grade_code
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


@pytest.mark.parametrize("code", [0, 1, 2])
def test_a_box_without_a_verdict_is_an_error(
    code: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_docker(tmp_path, monkeypatch, f"exit {code}")
    tests = "class TestCases(TestCase):\n    def test_a(self): pass"
    with pytest.raises(SandboxError, match="no verdict"):
        grade_code({"one": ("x = 1", tests)})

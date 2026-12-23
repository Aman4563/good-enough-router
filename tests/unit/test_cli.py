import re
from collections.abc import Mapping
from pathlib import Path

import pytest
from source_rows import problem, write_sources
from typer.testing import CliRunner

import goodenough
from goodenough import cli
from goodenough.cli import app
from goodenough.data import fetch, freeze, reference
from goodenough.data.fetch import CACHE
from goodenough.grade import Grade


def test_version() -> None:
    result = CliRunner().invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output.strip() == "0.1.0"
    assert goodenough.__version__ == "0.1.0"


def test_no_arguments_shows_help() -> None:
    result = CliRunner().invoke(app, [])
    assert result.exit_code == 0
    plain = re.sub(r"\x1b\[[0-9;]*m", "", result.output)  # CI forces colour codes
    assert "--version" in plain


@pytest.fixture
def small(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A project folder with invented sources, in which every reference solution passes."""
    problems = [problem(n) for n in range(30)]
    pins = write_sources(tmp_path, problems=problems)

    def freeze_small(
        folder: Path, sources: object, verdicts: Mapping[str, str], box: str
    ) -> freeze.Frozen:
        sizes: dict[freeze.Split, int] = {"train": 8, "dev": 4, "test": 12}
        return build(tmp_path, pins, verdicts, box, sizes=sizes, ood_size=10)

    def check(problems: object, log: reference.Log, **options: object) -> int:
        return run(problems, log, grade=passes, **options)  # type: ignore[arg-type]

    def passes(outputs: Mapping[str, tuple[str, str]]) -> dict[str, Grade]:
        return {key: Grade(passed=True, score=1.0, reason="passed") for key in outputs}

    build, run, choose, save = freeze.freeze, reference.check, freeze.candidates, freeze.save
    lock = tmp_path / "data.lock.json"
    monkeypatch.setattr(fetch, "CACHE", tmp_path)
    monkeypatch.setattr(freeze, "candidates", lambda *given: choose(*(given or (tmp_path, pins))))
    monkeypatch.setattr(freeze, "freeze", freeze_small)
    monkeypatch.setattr(freeze, "save", lambda found: save(found, lock))
    monkeypatch.setattr(cli, "check", check)
    monkeypatch.setattr(cli, "Log", lambda: reference.Log(tmp_path / "runs.jsonl"))
    return lock


def test_freeze_stops_at_the_time_limit_and_goes_on(small: Path) -> None:
    result = CliRunner().invoke(app, ["data", "freeze", "--max-minutes", "0"])
    assert result.exit_code == cli.UNFINISHED
    assert "30 problems still to run" in result.output
    assert not small.exists()
    result = CliRunner().invoke(app, ["data", "freeze"])
    assert result.exit_code == 0, result.output
    assert "code: 30 of 30 rows can be used" in result.output
    assert small.exists()


def test_the_cache_is_not_tracked() -> None:
    ignored = (fetch.ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert f"{CACHE.relative_to(fetch.ROOT).parts[0]}/" in ignored
    assert reference.LOG.is_relative_to(CACHE.parent)

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path

import httpx
import pyarrow.parquet as pq
import pytest
from recorded_rows import UNREAD, openhands
from source_rows import problem, write_sources
from typer.testing import CliRunner

import goodenough
from goodenough import cli
from goodenough.cli import app
from goodenough.data import fetch, freeze, reference
from goodenough.data.fetch import CACHE
from goodenough.grade import Grade
from goodenough.runs import sources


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


@pytest.fixture
def recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A cache folder with invented runs and a lock file that pins them."""
    path = openhands(tmp_path / "openhands" / "instances.parquet", seed=1)
    content = path.read_bytes()
    pin = {"path": "instances.parquet", "file": "openhands/instances.parquet"}
    pin |= {"size": len(content), "sha256": hashlib.sha256(content).hexdigest()}
    entry = {"host": "huggingface", "repo": "datasets/a/b", "revision": "0" * 40, "files": [pin]}
    lock = tmp_path / "runs.lock.json"
    days = {"2024-12-06": "0" * 40}
    bfcl = {"host": "github", "repo": "a/c", "revision": "0" * 40, "trees": days}
    lock.write_text(json.dumps({"sources": {"openhands": entry, "bfcl": bfcl}}))
    monkeypatch.setattr(sources, "LOCK", lock)
    monkeypatch.setattr(sources, "CACHE", tmp_path)
    return lock


def test_count_shows_and_writes_no_mark_and_no_cost(recorded: Path) -> None:
    # Every unread task of the invented runs has a cost that starts with these digits.
    result = CliRunner().invoke(app, ["runs", "count", "openhands"])
    assert result.exit_code == 0, result.output
    assert "openhands swe-bench: 60 tasks" in result.output
    assert "openhands: written" in result.output
    for text in (result.output, recorded.read_text()):
        assert "7391" not in text
        assert not re.search("solved|passed|true|mean|%", text)
    again = CliRunner().invoke(app, ["runs", "count", "openhands"])
    assert again.exit_code == 0 and "openhands: as recorded" in again.output


def test_count_names_no_task_without_a_cost(recorded: Path) -> None:
    # In some kinds of work no run without a cost had solved its task, so a name would tell a mark.
    path = sources.CACHE / "openhands" / "instances.parquet"
    costs = pq.read_table(path, columns=["instance_id", "cost"]).to_pylist()
    assert {row["instance_id"] for row in costs if not row["cost"]} & set(UNREAD)
    result = CliRunner().invoke(app, ["runs", "count", "openhands"])
    assert result.exit_code == 0 and " no_cost" in result.output
    assert "__proj" not in result.output
    assert not set(re.findall(r"org\d__proj\d-\d+", recorded.read_text())) & set(UNREAD)


def test_count_and_fetch_refuse_a_file_that_isnt_the_pinned_one(recorded: Path) -> None:
    openhands(recorded.parent / "openhands" / "instances.parquet", seed=2)
    for command in ("count", "fetch"):
        result = CliRunner().invoke(app, ["runs", command, "openhands"])
        assert result.exit_code == 1 and isinstance(result.exception, SystemExit)
        assert re.search(r"instances\.parquet: .*Delete it and fetch again", result.output)
        assert "7391" not in result.output


@pytest.mark.parametrize(
    "error",
    [
        httpx.ConnectError("[Errno 8] nodename nor servname provided, or not known"),
        httpx.ReadTimeout(""),
        sources.ArchiveError("git fetch: could not resolve host: github.com"),
        OSError(28, "No space left on device"),
    ],
)
def test_a_fetch_that_fails_shows_the_reason_and_what_to_do(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def fails(*_: object) -> None:
        raise error

    monkeypatch.setattr(sources, "fetch_files", fails)
    monkeypatch.setattr(sources, "fetch_day", fails)
    for name in ("openhands", "bfcl"):
        result = CliRunner().invoke(app, ["runs", "fetch", name])
        assert result.exit_code == 1 and isinstance(result.exception, SystemExit)
        reason, what_to_do = result.output.splitlines()
        assert reason.startswith(f"{name}") and (str(error) or "ReadTimeout") in reason
        assert "the connection and the free disk space" in what_to_do


def test_a_second_fetch_gets_one_plain_line(monkeypatch: pytest.MonkeyPatch) -> None:
    def busy(*_: object) -> None:
        raise sources.Busy("Another fetch is at work. Wait.")

    monkeypatch.setattr(sources, "fetch_files", busy)
    result = CliRunner().invoke(app, ["runs", "fetch"])
    assert result.exit_code == 1
    assert result.output.splitlines() == ["Another fetch is at work. Wait."]


def test_fetch_takes_only_the_small_files_unless_told(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []
    monkeypatch.setattr(
        sources, "fetch_files", lambda pins, *_: [asked.append(p.file) for p in pins]
    )
    monkeypatch.setattr(sources, "fetch_day", lambda _, day, __: asked.append(day) or [])
    assert CliRunner().invoke(app, ["runs", "fetch"]).exit_code == 0
    assert len(asked) == 11 and not [name for name in asked if "rebench" in name]
    asked.clear()
    CliRunner().invoke(app, ["runs", "fetch", "bfcl", "--day", "2024-12-06"])
    assert asked == ["2024-12-06"]


def test_counting_a_day_downloads_nothing(recorded: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # One day is up to 5 GB, so it must be asked for.
    monkeypatch.setattr(sources, "fetch_day", lambda *_: pytest.fail("it went to fetch the day"))
    result = CliRunner().invoke(app, ["runs", "count", "bfcl", "--day", "2024-12-06"])
    assert result.exit_code == 1 and "runs fetch bfcl --day 2024-12-06" in result.output
    assert "counts" not in recorded.read_text()


@pytest.mark.parametrize("args", [["other"], ["bfcl", "--day", "2024-12-07"]])
def test_a_name_or_day_that_isnt_there_is_refused(args: list[str]) -> None:
    result = CliRunner().invoke(app, ["runs", "fetch", *args])
    assert result.exit_code == 2

"""Fetching the recorded runs by revision, checking them, and going on after a break."""

import hashlib
import subprocess
from pathlib import Path

import httpx
import pytest

from goodfornow.runs import sources
from goodfornow.runs.download import SourceChanged
from goodfornow.runs.sources import Archive, ArchiveError, GitHubFile, RunFile

DAY = "2025-01-18"
LIVE = f"{DAY}/result/model-a/BFCL_v3_live_simple_result.json"
FILES = {
    LIVE: b'{"id": "live_simple_0"}\n',
    f"{DAY}/result/model-a/BFCL_v3_multi_turn_base_result.json": b'{"id": "multi_turn_base_0"}\n',
    f"{DAY}/result/model-b/BFCL_v3_live_simple_result.json": b'{"id": "live_simple_1"}\n',
    f"{DAY}/score/model-a/BFCL_v3_live_simple_score.json": b'{"total_count": 1}\n',
    f"{DAY}/result/model-a/BFCL_v3_simple_result.json": b"made-up requests, not wanted\n",
    f"{DAY}/score/data_overall.csv": b"published totals, not wanted\n",
}


def git(folder: Path, *args: str) -> str:
    me = ["-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false"]
    done = subprocess.run(
        ["git", *me, "-c", "core.hooksPath=/dev/null", "-C", str(folder), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


@pytest.fixture
def archive(tmp_path: Path) -> Archive:
    """A small repository on this disk that answers like the real one."""
    remote = tmp_path / "remote"
    for name, content in FILES.items():
        (remote / name).parent.mkdir(parents=True, exist_ok=True)
        (remote / name).write_bytes(content)
    git(tmp_path, "init", "--quiet", "remote")
    git(remote, "config", "uploadpack.allowFilter", "true")
    git(remote, "config", "uploadpack.allowAnySHA1InWant", "true")
    git(remote, "add", ".")
    git(remote, "commit", "--quiet", "-m", "Runs")
    return Archive(
        repo=remote.as_uri(),
        revision=git(remote, "rev-parse", "HEAD"),
        trees={DAY: git(remote, "rev-parse", f"HEAD:{DAY}")},
    )


def test_only_the_two_kinds_of_real_work_are_listed(archive: Archive, tmp_path: Path) -> None:
    found = sources.fetch_day(archive, DAY, tmp_path / "cache")
    assert [(run.part, run.set_up, run.category) for run in found] == [
        ("result", "model-a", "live_simple"),
        ("result", "model-a", "multi_turn_base"),
        ("result", "model-b", "live_simple"),
        ("score", "model-a", "live_simple"),
    ]
    assert {run.day for run in found} == {DAY}
    assert sources.read(tmp_path / "cache", found[0]) == FILES[LIVE]


def test_files_nobody_asked_for_stay_away(archive: Archive, tmp_path: Path) -> None:
    sources.fetch_day(archive, DAY, tmp_path / "cache")
    unwanted = git(tmp_path / "remote", "rev-parse", f"HEAD:{DAY}/score/data_overall.csv")
    run = RunFile(day=DAY, part="score", set_up="x", category="x", blob=unwanted)
    with pytest.raises(ArchiveError):
        sources.read(tmp_path / "cache", run)


@pytest.mark.parametrize(
    "path",
    [
        "result/m/live/BFCL_v4_live_multiple_result.json",
        "result/m/multi_turn/BFCL_v4_multi_turn_miss_func_result.json",
    ],
)
def test_the_newer_layout_is_understood(path: str) -> None:
    run = sources.run_file(DAY, path, "0" * 40)
    assert run is not None and run.set_up == "m" and path.endswith(f"_{run.category}_result.json")


@pytest.mark.parametrize(
    "path",
    [
        "score/data_live.csv",
        "result/m/BFCL_v3_simple_result.json",
        "result/m/BFCL_v3_live_simple_score.json",
        "result/m/agentic/BFCL_v4_memory_kv_result.json",
    ],
)
def test_other_files_are_none_of_ours(path: str) -> None:
    assert sources.run_file(DAY, path, "0" * 40) is None


def test_fetch_goes_on_after_a_break(
    archive: Archive, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real, asked = sources.git, []

    def breaks(folder: Path, *args: str, ask: bytes = b"") -> bytes:
        if "--stdin" in args:
            if len(asked) == 2:
                raise ArchiveError("the line went dead")
            asked.append(ask.split())
        return real(folder, *args, ask=ask)

    monkeypatch.setattr(sources, "git", breaks)
    monkeypatch.setattr(sources, "AT_ONCE", 1)
    with pytest.raises(ArchiveError, match="dead"):
        sources.fetch_day(archive, DAY, tmp_path / "cache", tries=1)
    first = {blob for batch in asked for blob in batch}
    asked.clear()
    monkeypatch.setattr(sources, "AT_ONCE", 100)
    found = sources.fetch_day(archive, DAY, tmp_path / "cache", tries=1)
    assert len(first) == 2 and len(asked) == 1
    assert set(asked[0]) == {run.blob.encode() for run in found} - first
    assert all(sources.read(tmp_path / "cache", run) for run in found)


def test_a_short_break_is_tried_again(
    archive: Archive, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real, calls = sources.git, 0

    def breaks_once(folder: Path, *args: str, ask: bytes = b"") -> bytes:
        nonlocal calls
        calls += "--stdin" in args
        if "--stdin" in args and calls == 1:
            raise ArchiveError("the line went dead")
        return real(folder, *args, ask=ask)

    monkeypatch.setattr(sources, "git", breaks_once)
    assert len(sources.fetch_day(archive, DAY, tmp_path / "cache", pause_s=0)) == 4
    assert calls == 2


def test_a_second_fetch_in_the_same_folder_is_told_to_wait(
    archive: Archive, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Two at once would spoil each other's files, and one of them would blame the source.
    real, cache, refused = sources.git, tmp_path / "cache", []

    def meanwhile(folder: Path, *args: str, ask: bytes = b"") -> bytes:
        if "--stdin" in args:
            with pytest.raises(sources.Busy, match=r"cache\. Wait .* run this again") as error:
                sources.fetch_day(archive, DAY, cache)
            refused.append(error)
        return real(folder, *args, ask=ask)

    monkeypatch.setattr(sources, "git", meanwhile)
    assert len(sources.fetch_day(archive, DAY, cache)) == 4
    assert len(refused) == 1
    # Once the first is done, or has been killed, the next one may start.
    assert len(sources.fetch_day(archive, DAY, cache)) == 4


def test_what_a_broken_download_left_behind_is_cleared(
    archive: Archive, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # On a full disk git leaves up to some GB there and never looks at them again.
    cache, real = tmp_path / "cache", sources.git
    sources.fetch_day(archive, DAY, cache)
    pack = cache / "objects" / "pack"
    before = sorted(pack.iterdir())
    (pack / "tmp_pack_x1").write_bytes(b"half a file")
    sources.fetch_day(archive, DAY, cache)
    assert before and sorted(pack.iterdir()) == before

    def full(folder: Path, *args: str, ask: bytes = b"") -> bytes:
        if "--stdin" in args:
            (folder / "objects" / "pack" / "tmp_pack_x2").write_bytes(b"half a file")
            raise ArchiveError("No space left on device")
        return real(folder, *args, ask=ask)

    monkeypatch.setattr(sources, "git", full)
    with pytest.raises(ArchiveError, match="No space"):
        sources.fetch_day(archive, DAY, tmp_path / "other", tries=2, pause_s=0)
    assert not list((tmp_path / "other").rglob("tmp_*"))


def test_a_fetch_that_was_stopped_at_its_start_goes_on(archive: Archive, tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    # Stopped right after this, the folder doesn't know yet where to ask.
    git(cache, "init", "--quiet", "--bare")
    assert len(sources.fetch_day(archive, DAY, cache)) == 4
    git(cache, "config", "remote.origin.url", "https://example.com/another")
    sources.fetch_day(archive, DAY, cache)
    assert git(cache, "config", "remote.origin.url") == archive.repo


def test_a_day_with_other_content_is_refused(archive: Archive, tmp_path: Path) -> None:
    changed = archive.model_copy(update={"trees": {DAY: "0" * 40}})
    with pytest.raises(SourceChanged, match=DAY):
        sources.fetch_day(changed, DAY, tmp_path / "cache")


def test_a_day_that_isnt_pinned_is_refused(archive: Archive, tmp_path: Path) -> None:
    with pytest.raises(KeyError, match="2025-02-09"):
        sources.fetch_day(archive, "2025-02-09", tmp_path / "cache")


def test_a_day_is_only_listed_once_all_of_it_is_there(
    archive: Archive, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache, command = tmp_path / "cache", f"goodfornow runs fetch bfcl --day {DAY}"
    with pytest.raises(FileNotFoundError, match=command):
        sources.day_files(archive, DAY, cache)
    assert not cache.exists()

    def breaks(folder: Path, *args: str, ask: bytes = b"") -> bytes:
        if "--stdin" in args:
            raise ArchiveError("the line went dead")
        return real(folder, *args, ask=ask)

    real = sources.git
    with monkeypatch.context() as patch, pytest.raises(ArchiveError, match="dead"):
        patch.setattr(sources, "git", breaks)
        sources.fetch_day(archive, DAY, cache, tries=1)
    # The names have come, the files haven't. Listing them must not go and get them.
    with pytest.raises(FileNotFoundError, match=command):
        sources.day_files(archive, DAY, cache)
    fetched = sources.fetch_day(archive, DAY, cache)
    git(tmp_path / "remote", "update-ref", "-d", "HEAD")
    assert sources.day_files(archive, DAY, cache) == fetched


CONTENT = b"one line\n"
PIN = GitHubFile(
    repo="owner/name",
    revision="b" * 40,
    path="data/rows.json",
    file="rows.json",
    size=len(CONTENT),
    sha256=hashlib.sha256(CONTENT).hexdigest(),
)


def test_a_github_file_is_asked_for_by_revision_and_checked(tmp_path: Path) -> None:
    seen: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        with pytest.raises(sources.Busy, match="Wait"):
            sources.fetch_files([PIN], tmp_path, client)
        return httpx.Response(200, content=CONTENT)

    client = httpx.Client(transport=httpx.MockTransport(answer))
    assert sources.fetch_files([PIN], tmp_path, client)[0].read_bytes() == CONTENT
    assert seen == [f"https://raw.githubusercontent.com/owner/name/{'b' * 40}/data/rows.json"]
    assert sources.fetch_files([PIN], tmp_path, client)[0].read_bytes() == CONTENT
    assert len(seen) == 1


def test_a_wrong_file_in_the_cache_is_named_with_what_to_do(tmp_path: Path) -> None:
    path = tmp_path / "rows.json"
    path.write_bytes(b"two lines")
    with pytest.raises(SourceChanged, match=r"rows\.json: .*Delete it and fetch again\."):
        sources.checked(PIN, tmp_path)
    client = httpx.Client(transport=httpx.MockTransport(lambda _: pytest.fail("it asked for it")))
    with pytest.raises(SourceChanged, match=r"rows\.json: .*Delete it and fetch again\."):
        sources.fetch_files([PIN], tmp_path, client)
    # It may be all that somebody has, so only they delete it.
    assert path.read_bytes() == b"two lines"


def test_a_source_that_sends_another_file_is_named_and_nothing_is_kept(tmp_path: Path) -> None:
    client = httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=b"two lines"))
    )
    with pytest.raises(SourceChanged, match=r"rows\.json.* Nothing of it was kept\. Fetch again"):
        sources.fetch_files([PIN], tmp_path, client)
    assert not list(tmp_path.glob("rows*"))


def test_a_missing_file_names_the_command(tmp_path: Path) -> None:
    pin = sources.files("openhands")[0]
    with pytest.raises(FileNotFoundError, match="goodfornow runs fetch openhands"):
        sources.checked(pin, tmp_path, "openhands")


def test_every_pin_is_a_full_revision_and_sum() -> None:
    for name in sources.FILES:
        for pin in sources.files(name):
            assert len(pin.revision) == 40 and len(pin.sha256) == 64 and pin.size > 0
    assert len(sources.files("rebench")) == 46
    assert sum(pin.size for pin in sources.files("rebench")) > 600_000_000
    pinned = sources.archive()
    assert len(pinned.revision) == 40 and len(pinned.trees) == 17
    assert all(len(tree) == 40 for tree in pinned.trees.values())


def test_published_totals_are_not_among_the_files() -> None:
    paths = [pin.path for name in sources.FILES for pin in sources.files(name)]
    assert not [path for path in paths if "test.parquet" in path or "scores" in path]

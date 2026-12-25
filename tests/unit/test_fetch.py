"""Downloading pinned files, one at a time, going on where a download stopped."""

import hashlib
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from goodenough.data.fetch import SOURCES, Source, SourceChanged, fetch, models

CONTENT = bytes(range(256)) * 40
PIN = Source(
    repo="datasets/example/rows",
    revision="a" * 40,
    path="data/rows.bin",
    file="rows.bin",
    size=len(CONTENT),
    sha256=hashlib.sha256(CONTENT).hexdigest(),
)


def client(answer: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(answer))


def serve(seen: list[httpx.Request]) -> Callable[[httpx.Request], httpx.Response]:
    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        asked = request.headers.get("range")
        if asked:
            start = int(asked.removeprefix("bytes=").removesuffix("-"))
            return httpx.Response(206, content=CONTENT[start:])
        return httpx.Response(200, content=CONTENT)

    return answer


def test_fetch_asks_for_the_pinned_revision(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []
    fetch(PIN, tmp_path, client(serve(seen)))
    assert (tmp_path / "rows.bin").read_bytes() == CONTENT
    assert str(seen[0].url) == (
        f"https://huggingface.co/datasets/example/rows/resolve/{'a' * 40}/data/rows.bin"
    )
    assert seen[0].headers["user-agent"].startswith("python-httpx/")
    assert [path.name for path in tmp_path.iterdir()] == ["rows.bin"]


def test_a_file_that_is_there_is_not_fetched_again(tmp_path: Path) -> None:
    (tmp_path / "rows.bin").write_bytes(CONTENT)
    seen: list[httpx.Request] = []
    fetch(PIN, tmp_path, client(serve(seen)))
    assert seen == []


def test_a_changed_file_is_refused_and_kept(tmp_path: Path) -> None:
    (tmp_path / "rows.bin").write_bytes(b"x" + CONTENT[1:])
    with pytest.raises(SourceChanged, match=r"rows\.bin"):
        fetch(PIN, tmp_path, client(serve([])))
    assert (tmp_path / "rows.bin").exists()


def test_fetch_goes_on_where_it_stopped(tmp_path: Path) -> None:
    (tmp_path / "rows.bin.part").write_bytes(CONTENT[:100])
    seen: list[httpx.Request] = []
    fetch(PIN, tmp_path, client(serve(seen)))
    assert seen[0].headers["range"] == "bytes=100-"
    assert (tmp_path / "rows.bin").read_bytes() == CONTENT


def test_a_server_that_ignores_the_range_starts_again(tmp_path: Path) -> None:
    (tmp_path / "rows.bin.part").write_bytes(CONTENT[:100])
    fetch(PIN, tmp_path, client(lambda _: httpx.Response(200, content=CONTENT)))
    assert (tmp_path / "rows.bin").read_bytes() == CONTENT


def test_a_wrong_download_is_refused_and_removed(tmp_path: Path) -> None:
    wrong = CONTENT[:-1] + b"?"
    with pytest.raises(SourceChanged, match=r"rows\.bin"):
        fetch(PIN, tmp_path, client(lambda _: httpx.Response(200, content=wrong)))
    assert list(tmp_path.iterdir()) == []


def test_a_broken_connection_is_tried_again(tmp_path: Path) -> None:
    calls = 0

    def answer(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise httpx.ReadTimeout("slow", request=request)
        return serve([])(request)

    fetch(PIN, tmp_path, client(answer), pause_s=0)
    assert (tmp_path / "rows.bin").read_bytes() == CONTENT


@pytest.mark.parametrize("status", [429, 503])
def test_a_busy_server_is_asked_again(tmp_path: Path, status: int) -> None:
    calls = 0

    def answer(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status) if calls < 3 else serve([])(request)

    fetch(PIN, tmp_path, client(answer), pause_s=0)
    assert (tmp_path / "rows.bin").read_bytes() == CONTENT


def test_a_server_that_stays_busy_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(httpx.HTTPStatusError, match="503"):
        fetch(PIN, tmp_path, client(lambda _: httpx.Response(503)), pause_s=0)


def test_a_missing_file_is_not_tried_again(tmp_path: Path) -> None:
    calls: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(404)

    with pytest.raises(httpx.HTTPStatusError):
        fetch(PIN, tmp_path, client(answer), pause_s=0)
    assert len(calls) == 1


def test_every_pin_is_a_full_revision_and_hash() -> None:
    assert set(SOURCES) == {"hotpotqa", "bigcodebench", "cuad", "oasst2"}
    embedder = models()["embedder"]
    assert embedder
    for pin in [*SOURCES.values(), *embedder]:
        assert len(pin.revision) == 40
        assert len(pin.sha256) == 64
        assert pin.size > 0
    assert {pin.repo for pin in embedder} == {"BAAI/bge-small-en-v1.5"}

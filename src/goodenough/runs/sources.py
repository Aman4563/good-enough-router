"""Where the recorded runs are published, at which revision, and downloading them.

Most come as single files, each checked by its SHA-256. The answers to the tool requests are a git
repository of 108 GB. Of that only the wanted files of one day are asked for, and git compares each
of them with the pinned commit.
"""

import fcntl
import json
import os
import re
import subprocess
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict

from goodenough.data import fetch as download
from goodenough.data.fetch import ROOT, Source, SourceChanged

CACHE = ROOT / ".cache" / "runs"
LOCK = ROOT / "runs.lock.json"
REQUESTS = ("bfcl-requests", "bfcl-conversations")
"""What the models were asked. The two are pinned apart, because the conversations were rewritten
after June 2025 and most of the recorded answers are to the older ones."""
SMALL = ("openhands", *REQUESTS)
"""Fetched unless something else is asked for: 9 MB. The other two are 0.7 and 45 GB."""
FILES = (*SMALL, "rebench")
AT_ONCE = 200
"""Files asked for at a time, so that a break loses little."""

WANTED = re.compile(
    r"(result|score)/([^/]+)/(?:live/|multi_turn/)?BFCL_v\d_((?:live|multi_turn)_\w+)_\1\.json"
)
"""Real users' requests and conversations. Leaves out other categories and the table of totals."""


class GitHubFile(Source):
    """One file at one revision of a repository on GitHub."""

    @property
    def url(self) -> str:
        return f"https://raw.githubusercontent.com/{self.repo}/{self.revision}/{self.path}"


class Archive(BaseModel):
    """A git repository with one folder for each day."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    repo: str
    revision: str
    trees: dict[str, str]
    """The git object of each day's folder."""


class RunFile(BaseModel):
    """One file of an archive: a set-up's answers to one category on one day, or their marks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    day: str
    part: Literal["result", "score"]
    set_up: str
    category: str
    blob: str
    """The git object with its content."""


class ArchiveError(RuntimeError):
    """Git could not do what it was asked."""


class Busy(RuntimeError):
    """Another fetch is at work in the same folder."""


def read_lock() -> dict[str, Any]:
    lock: dict[str, Any] = json.loads(LOCK.read_text(encoding="utf-8"))
    return lock


def files(name: str) -> list[Source]:
    """The pinned files of one collection."""
    entry = read_lock()["sources"][name]
    kind = GitHubFile if entry["host"] == "github" else Source
    shared = {"repo": entry["repo"], "revision": entry["revision"]}
    return [kind.model_validate(shared | file) for file in entry["files"]]


def archive() -> Archive:
    """The pinned answers to the tool requests."""
    entry = read_lock()["sources"]["bfcl"]
    return Archive.model_validate({name: entry[name] for name in Archive.model_fields})


def checked(pin: Source, folder: Path, name: str = "") -> Path:
    """The path of a downloaded file, once its content has been compared with the pin."""
    if not (folder / pin.file).is_file():
        raise FileNotFoundError(f"{pin.file} is missing. Run: goodenough runs fetch {name}".strip())
    try:
        return download.checked(pin, folder)
    except SourceChanged as error:
        raise SourceChanged(f"{error}. Delete it and fetch again.") from None


@contextmanager
def _alone(folder: Path) -> Iterator[None]:
    """Keep other fetches out of a folder. However this program ends, the folder is free again."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "fetch.lock").open("w") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Busy(
                f"Another fetch is at work in {folder}. Wait until it is done, then run this again."
            ) from None
        yield


def fetch_files(pins: Iterable[Source], folder: Path, client: httpx.Client) -> list[Path]:
    """Download these files, or go on with a download that stopped."""
    with _alone(folder):
        return [_fetch_file(pin, folder, client) for pin in pins]


def _fetch_file(pin: Source, folder: Path, client: httpx.Client) -> Path:
    if (folder / pin.file).exists():
        return checked(pin, folder)
    try:
        return download.fetch(pin, folder, client)
    except SourceChanged as error:
        raise SourceChanged(
            f"{error}. Nothing of it was kept. Fetch again. If the same comes, the source changed."
        ) from None


def git(folder: Path, *args: str, ask: bytes = b"") -> bytes:
    """Run git in a folder, without a login and without fetching anything it wasn't asked for."""
    plain = ["-c", "credential.helper=", "-c", "gc.auto=0", "-c", "maintenance.auto=false"]
    done = subprocess.run(  # noqa: S603
        ["git", *plain, "-C", str(folder), *args],  # noqa: S607
        input=ask,
        capture_output=True,
        check=False,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_NO_LAZY_FETCH": "1"},
    )
    if done.returncode:
        raise ArchiveError(f"git {args[0]}: {done.stderr.decode(errors='replace').strip()[-500:]}")
    return done.stdout


def run_file(day: str, path: str, blob: str) -> RunFile | None:
    """What a path in a day's folder holds, or None if it isn't one of the wanted files."""
    match = WANTED.fullmatch(path)
    if not match:
        return None
    return RunFile.model_validate(
        {"day": day, "part": match[1], "set_up": match[2], "category": match[3], "blob": blob}
    )


def _missing(folder: Path, blobs: Iterable[str]) -> list[str]:
    ask = "\n".join(sorted(set(blobs))).encode()
    lines = git(folder, "cat-file", "--batch-check", "--buffer", ask=ask).decode().splitlines()
    return [line.split()[0] for line in lines if line.endswith(" missing")]


def _names(source: Archive, day: str, folder: Path) -> list[RunFile]:
    """One day's wanted files by name, whether their content has been downloaded or not."""
    tree = source.trees[day]
    found = git(folder, "rev-parse", f"{source.revision}:{day}").decode().strip()
    if found != tree:
        raise SourceChanged(f"{day}: expected the folder {tree}, found {found}")
    listing = git(folder, "ls-tree", "-r", "-z", tree).decode().split("\0")
    entries = [entry.split("\t", 1) for entry in listing if entry]
    return [run for about, path in entries if (run := run_file(day, path, about.split()[2]))]


def day_files(source: Archive, day: str, folder: Path) -> list[RunFile]:
    """One day's files if all of them have been downloaded. Never asks for any."""
    if (folder / "HEAD").exists() and not _missing(folder, [source.revision]):
        runs = _names(source, day, folder)
        if not _missing(folder, [run.blob for run in runs]):
            return runs
    raise FileNotFoundError(f"{day} is missing. Run: goodenough runs fetch bfcl --day {day}")


def fetch_day(
    source: Archive, day: str, folder: Path, *, tries: int = download.TRIES, pause_s: float = 5
) -> list[RunFile]:
    """Download one day's wanted files, or those of them that aren't there yet, and list them."""
    if day not in source.trees:
        raise KeyError(day)
    quiet = ("--quiet", "--no-tags", "--no-write-fetch-head", "--filter=blob:none")

    def ask_for(*args: str, ask: bytes = b"") -> None:
        for attempt in range(1, tries + 1):
            try:
                git(folder, *args, ask=ask)
                return
            except ArchiveError:
                _clear(folder)
                if attempt == tries:
                    raise
                time.sleep(pause_s)

    with _alone(folder):
        # All of this every time, because the last fetch may have been stopped anywhere.
        git(folder, "init", "--quiet", "--bare")
        url = source.repo if "://" in source.repo else f"https://github.com/{source.repo}"
        git(folder, "config", "--replace-all", "remote.origin.url", url)
        _clear(folder)
        if _missing(folder, [source.revision]):
            ask_for("fetch", *quiet, "--depth=1", "origin", source.revision)
        runs = _names(source, day, folder)
        missing = _missing(folder, [run.blob for run in runs])
        for start in range(0, len(missing), AT_ONCE):
            ask = "\n".join(missing[start : start + AT_ONCE]).encode()
            # What git itself does for a file it lacks, only for many files at once.
            noop = ("-c", "fetch.negotiationAlgorithm=noop")
            ask_for(*noop, "fetch", *quiet, "--stdin", "origin", ask=ask)
        if left := _missing(folder, [run.blob for run in runs]):
            raise ArchiveError(f"{day}: {len(left)} files didn't come")
        return runs


def _clear(folder: Path) -> None:
    """Remove what a broken download left. Git never looks at it again, and it can be some GB."""
    for left in (folder / "objects" / "pack").glob("tmp_*"):
        left.unlink()


def read(folder: Path, run: RunFile) -> bytes:
    """The content of a file that has been fetched."""
    return git(folder, "cat-file", "blob", run.blob)

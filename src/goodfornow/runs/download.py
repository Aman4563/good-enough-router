"""Downloading the pinned files. Each is checked by its SHA-256 before anything reads it."""

import hashlib
import time
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict

ROOT = Path(__file__).resolve().parents[3]
TRIES = 5


class Source(BaseModel):
    """One file at one revision of a repository on Hugging Face."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    repo: str
    revision: str
    path: str
    file: str
    """What it is called in the cache folder."""
    size: int
    sha256: str

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{self.path}"


class SourceChanged(RuntimeError):
    """A file isn't the one that was pinned."""


def _check(path: Path, source: Source) -> None:
    with path.open("rb") as file:
        found = hashlib.file_digest(file, "sha256").hexdigest()
    if found != source.sha256:
        raise SourceChanged(f"{path}: expected SHA-256 {source.sha256}, found {found}")


def checked(source: Source, folder: Path) -> Path:
    """The path of a downloaded file, once its content has been compared with the pin."""
    path = folder / source.file
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing")
    _check(path, source)
    return path


def fetch(source: Source, folder: Path, client: httpx.Client, *, pause_s: float = 5) -> Path:
    """Download one file, or go on with a download that stopped. Does nothing if it is there."""
    path = folder / source.file
    if path.exists():
        return checked(source, folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    for attempt in range(1, TRIES + 1):
        try:
            _download(source, part, client)
            break
        except (httpx.TransportError, httpx.HTTPStatusError) as error:
            if attempt == TRIES or not _may_pass(error):
                raise
            time.sleep(pause_s)
    try:
        _check(part, source)
    except SourceChanged:
        part.unlink()
        raise
    part.replace(path)
    return path


def _may_pass(error: httpx.HTTPError) -> bool:
    """A broken connection or a busy server is worth another try, a missing file isn't."""
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
        return status == httpx.codes.TOO_MANY_REQUESTS or status >= 500
    return True


def _download(source: Source, part: Path, client: httpx.Client) -> None:
    have = part.stat().st_size if part.exists() else 0
    if have >= source.size:
        return
    headers = {"Accept-Encoding": "identity"}
    if have:
        headers["Range"] = f"bytes={have}-"
    with client.stream("GET", source.url, headers=headers, follow_redirects=True) as response:
        response.raise_for_status()
        resumed = response.status_code == httpx.codes.PARTIAL_CONTENT
        with part.open("ab" if resumed else "wb") as file:
            for chunk in response.iter_bytes():
                file.write(chunk)
                have = file.tell()
                if have > source.size:
                    break  # Too long, so the hash can't match. Don't fill the disk.

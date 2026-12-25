"""Downloading the pinned files. Each is checked by its SHA-256 before anything reads it."""

import hashlib
import json
import time
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / ".cache" / "raw"
MODELS_LOCK = ROOT / "models.lock.json"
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


SOURCES = {
    "hotpotqa": Source(
        repo="datasets/hotpotqa/hotpot_qa",
        revision="1908d6afbbead072334abe2965f91bd2709910ab",
        path="distractor/validation-00000-of-00001.parquet",
        file="hotpotqa.parquet",
        size=27452575,
        sha256="c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6",
    ),
    "bigcodebench": Source(
        repo="datasets/bigcode/bigcodebench",
        revision="b74c0d0bf70d2c0bc459be537895cca163007f1a",
        path="data/v0.1.4-00000-of-00001.parquet",
        file="bigcodebench.parquet",
        size=2362110,
        sha256="d9a4965821c9507ebdfb551c288656b2d5fe553234f5183044333ca8a4018267",
    ),
    "cuad": Source(
        repo="datasets/theatticusproject/cuad",
        revision="a3c393f5d103fd0c516374e4fdff676c8176dcb1",
        path="CUAD_v1/CUAD_v1.json",
        file="cuad.json",
        size=40128638,
        sha256="ed0b77d85bdf4014d7495800e8e4a70565b48ee6f8a2e5dca9cf8655dbf10eae",
    ),
    "oasst2": Source(
        repo="datasets/OpenAssistant/oasst2",
        revision="179dd21fc55192153d94adb0e0ce8f69e222bf75",
        path="data/validation-00000-of-00001-1deeef95c3248fe0.parquet",
        file="oasst2.parquet",
        size=3180111,
        sha256="fd46c63babc0756909a957ee40975bcf5610d58c5d1ab5ff2c57c0f57be1f273",
    ),
}


class SourceChanged(RuntimeError):
    """A file isn't the one that was pinned."""


def models() -> dict[str, list[Source]]:
    """The files of each pinned model, from models.lock.json."""
    lock = json.loads(MODELS_LOCK.read_text(encoding="utf-8"))
    return {
        name: [Source.model_validate({**entry["source"], **file}) for file in entry["files"]]
        for name, entry in lock.items()
    }


def _check(path: Path, source: Source) -> None:
    with path.open("rb") as file:
        found = hashlib.file_digest(file, "sha256").hexdigest()
    if found != source.sha256:
        raise SourceChanged(f"{path}: expected SHA-256 {source.sha256}, found {found}")


def checked(source: Source, folder: Path = CACHE) -> Path:
    """The path of a downloaded file, once its content has been compared with the pin."""
    path = folder / source.file
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run: goodenough data fetch")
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


def fetch_all(folder: Path = CACHE) -> list[Path]:
    """Every pinned file, one after the other."""
    pins = [*SOURCES.values(), *(source for files in models().values() for source in files)]
    with httpx.Client(timeout=60) as client:
        return [fetch(source, folder, client) for source in pins]

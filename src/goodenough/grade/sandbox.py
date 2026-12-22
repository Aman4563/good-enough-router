"""Running untrusted code in a container with no network."""

import hashlib
import io
import os
import subprocess
import tarfile
import threading
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import IO

IMAGE_FOLDER = Path(__file__).parent / "box"
LABEL = "goodenough.box"
OUTPUT_CAP = 2**20
MAX_BOXES = 2
DOCKER_ERROR = 125
"""The exit code of `docker run` when Docker itself failed."""
COMMAND_TIMEOUT_S = 60
BUILD_TIMEOUT_S = 1200

_slots = threading.BoundedSemaphore(MAX_BOXES)
_build = threading.Lock()


class SandboxError(RuntimeError):
    """Docker failed, so nothing is known about the code. Never count this against a model."""


@dataclass(frozen=True)
class BoxResult:
    exit_code: int | None
    """None if we stopped the container."""
    stdout: bytes
    timed_out: bool
    capped: bool


def docker_command(name: str, image: str, argv: Sequence[str]) -> list[str]:
    limits = (
        "--rm --init --network none --user 1000:1000 --read-only --tmpfs /work --tmpfs /tmp "
        "--cap-drop ALL --security-opt no-new-privileges --pids-limit 256 "
        "--memory 1g --memory-swap 1g --cpus 1"
    )
    ours = f"--interactive --pull never --log-driver none --workdir /work --label {LABEL}"
    unpack = ["sh", "-c", 'tar -xf - -C /work && exec "$@"', "box"]
    return ["docker", "run", *limits.split(), *ours.split(), "--name", name, image, *unpack, *argv]


def pack(files: Mapping[str, bytes]) -> bytes:
    """A tar archive of the files, which the container unpacks into /work."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, content in files.items():
            path = PurePosixPath(name)
            if not name or path.is_absolute() or ".." in path.parts:
                raise ValueError(f"not a file name inside the box: {name!r}")
            member = tarfile.TarInfo(name)
            member.size = len(content)
            tar.addfile(member, io.BytesIO(content))
    return buffer.getvalue()


def _docker(*args: str, timeout_s: float = COMMAND_TIMEOUT_S) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(  # noqa: S603
            ["docker", *args],  # noqa: S607
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout_s,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise SandboxError(f"docker {args[0]}: {error}") from error


def image_tag() -> str:
    """A tag that changes with the image's recipe."""
    recipe = b"".join((IMAGE_FOLDER / n).read_bytes() for n in ("Dockerfile", "requirements.txt"))
    return f"goodenough-box:{hashlib.sha256(recipe).hexdigest()[:12]}"


def ensure_image() -> str:
    """Build the image if this machine doesn't have it."""
    tag = image_tag()
    with _build:
        if _docker("image", "inspect", tag).returncode != 0:
            built = _docker("build", "--tag", tag, str(IMAGE_FOLDER), timeout_s=BUILD_TIMEOUT_S)
            if built.returncode != 0:
                raise SandboxError(f"docker build: {built.stderr[-2000:]}")
    return tag


def check_docker() -> None:
    """Raise unless the Docker server answers."""
    found = _docker("version", "--format", "{{.Server.Version}}")
    if found.returncode != 0:
        raise SandboxError(f"docker version: {found.stderr.strip()}")


def _feed(pipe: IO[bytes], content: bytes) -> None:
    try:
        with pipe:
            pipe.write(content)
    except OSError:
        pass  # The container ended before reading everything. Its exit code tells the story.


def _drain(pipe: IO[bytes], kept: list[bytes]) -> None:
    """Read everything, so that the container never blocks, but keep only the first part."""
    while chunk := pipe.read(65536):
        if len(kept) < 4:
            kept.append(chunk)


def run_box(files: Mapping[str, bytes], argv: Sequence[str], *, timeout_s: float = 30) -> BoxResult:
    """Run a command in a new container that holds the files in /work.

    At most `MAX_BOXES` run at once. The container is stopped at the time limit or when it has
    written more than `OUTPUT_CAP` bytes. Raises `SandboxError` if Docker fails.
    """
    archive = pack(files)
    name = f"goodenough-box-{uuid.uuid4().hex}"
    image = ensure_image()
    with _slots:
        try:
            process = subprocess.Popen(  # noqa: S603
                docker_command(name, image, argv),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except OSError as error:
            raise SandboxError(f"docker run: {error}") from error
        assert process.stdin and process.stdout and process.stderr  # noqa: S101
        errors: list[bytes] = []
        expired = threading.Event()

        def stop() -> None:
            expired.set()
            process.kill()

        timer = threading.Timer(timeout_s, stop)
        helpers = [
            threading.Thread(target=_feed, args=(process.stdin, archive), daemon=True),
            threading.Thread(target=_drain, args=(process.stderr, errors), daemon=True),
        ]
        output = b""
        try:
            for thread in (timer, *helpers):
                thread.start()
            while len(output) <= OUTPUT_CAP and (chunk := os.read(process.stdout.fileno(), 65536)):
                output += chunk
            capped = len(output) > OUTPUT_CAP
            if not capped:
                process.wait()
        finally:
            timer.cancel()
            process.kill()
            process.wait()
            # Killing the client leaves the container running, so remove it by name.
            _docker("rm", "--force", name)
            for thread in helpers:
                thread.join(timeout=5)
            process.stdout.close()
            process.stderr.close()
    timed_out = expired.is_set() and process.returncode < 0 and not capped
    if process.returncode == DOCKER_ERROR and not (timed_out or capped):
        raise SandboxError(f"docker run: {b''.join(errors).decode(errors='replace').strip()}")
    return BoxResult(
        exit_code=None if timed_out or capped else process.returncode,
        stdout=output[:OUTPUT_CAP],
        timed_out=timed_out,
        capped=capped,
    )

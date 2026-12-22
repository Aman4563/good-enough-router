"""Runs in the box. Starts the test process, keeps the time, and writes one verdict line.

The verdict line starts with a token that only this process and the host know. The test process gets
a different one. No secret is in a file, an argument or the environment while the answer runs.
"""

import contextlib
import ctypes
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

WORK = Path("/work")
STARTUP_S = 60.0
SETTLE_S = 2.0
"""How long threads and processes started while loading may take to end."""
PR_SET_DUMPABLE = 4


class Ended(Exception):
    """The test process stopped, with the reason."""


class Channel:
    """Messages to and from the test process."""

    def __init__(self, sock: socket.socket, process: subprocess.Popen[bytes]) -> None:
        self.sock = sock
        self.process = process
        self.buffer = b""

    def send(self, message: bytes) -> None:
        try:
            self.sock.settimeout(10)
            self.sock.sendall(len(message).to_bytes(8, "big") + message)
        except OSError:
            pass  # The process has gone. The next read finds out how.

    def line(self, deadline: float) -> list[str]:
        while b"\n" not in self.buffer:
            # Look before reading, so that whatever a finished process sent is still read.
            ended = self.process.poll() is not None
            self.sock.settimeout(0.1)
            try:
                chunk = self.sock.recv(4096)
            except TimeoutError:
                chunk = b""
                if not ended:
                    if time.monotonic() > deadline:
                        raise Ended("timeout") from None
                    continue
            except OSError:
                chunk = b""
            if not chunk:
                self.finish(deadline)
            self.buffer += chunk
            if len(self.buffer) > 65536:
                raise Ended("tampered")
        line, self.buffer = self.buffer.split(b"\n", 1)
        return line.decode(errors="replace").split(" ")

    def finish(self, deadline: float) -> None:
        """The process closed its end. Say whether it crashed, left early or hangs."""
        try:
            code = self.process.wait(max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            raise Ended("timeout") from None
        raise Ended("crash" if code < 0 else "exited_early")


def running(pid: int) -> bool:
    """Whether a process exists and hasn't ended."""
    try:
        return (Path("/proc") / str(pid) / "stat").read_text().rpartition(")")[2].split()[0] != "Z"
    except OSError:
        return False


def settle(child: int, idle: int, deadline: float) -> None:
    """Wait until the answer has nothing running but the thread that waits for the tests.

    `idle` is how many more threads the test process says are pool threads without work. The rest is
    seen from outside the answer's process, so the answer can't change what is found.
    """
    ours = {1, os.getpid(), child}
    while True:
        others = {int(name) for name in os.listdir("/proc") if name.isdigit()} - ours
        try:
            threads = len(os.listdir(f"/proc/{child}/task"))
        except OSError:
            return  # The process ended. The next read says how.
        if threads == 1 + idle and not any(running(pid) for pid in others):
            return
        if time.monotonic() > deadline:
            raise Ended("left_running")
        time.sleep(0.02)


def judge(channel: Channel, token: str, job: dict[str, Any], files: dict[str, bytes]) -> str:
    def expect(stage: str, deadline: float) -> list[str]:
        words = channel.line(deadline)
        if words == ["import_error"] and stage == "loaded":
            raise Ended("import_error")
        if words[:2] != [token, stage]:
            raise Ended("tampered")
        return words[2:]

    try:
        expect("ready", time.monotonic() + STARTUP_S)
    except Ended:
        return "box_error"
    for name in ("supervisor.py", "child.py"):
        (WORK / name).unlink()
    source = files["tests.py"]
    # The answer can find the socket and read what arrives, so the tests travel masked. The mask
    # goes first, while none of the answer's code exists, and is used once.
    mask = secrets.token_bytes(len(source))
    channel.send(mask)
    # From here on, a missing verdict is the answer's doing.
    os.write(1, f"\n{job['started']} started\n".encode())
    deadline = time.monotonic() + job["limit_s"]
    try:
        channel.send(files["solution.py"])
        idle = int(expect("loaded", deadline)[0])
        settle(channel.process.pid, idle, min(deadline, time.monotonic() + SETTLE_S))
        channel.send(bytes(a ^ b for a, b in zip(source, mask, strict=True)))
        ran, passed, other = (int(word) for word in expect("done", deadline))
    except Ended as ended:
        return str(ended)
    except (ValueError, IndexError):
        return "tampered"
    complete = ran == passed and ran >= max(job["tests"], 1) and other == 0
    return "passed" if complete else "wrong_answer"


def main() -> None:
    # The answer could send us these. SIGKILL and SIGSTOP can't be ignored: the host handles those.
    for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(number, signal.SIG_IGN)
    # Other processes of this user can't read our memory or open files through /proc.
    ctypes.CDLL(None).prctl(PR_SET_DUMPABLE, 0, 0, 0, 0)
    files = {}
    for name in ("job.json", "solution.py", "tests.py"):
        files[name] = (WORK / name).read_bytes()
        (WORK / name).unlink()
    job = json.loads(files["job.json"])
    folder = WORK / "run"
    folder.mkdir()
    ours, theirs = socket.socketpair()
    process = subprocess.Popen(  # noqa: S603
        [sys.executable, "-P", "-s", str(WORK / "child.py"), str(theirs.fileno())],
        cwd=folder,
        stdin=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
        pass_fds=[theirs.fileno()],
        start_new_session=True,
    )
    theirs.close()
    channel = Channel(ours, process)
    token = secrets.token_hex(16)
    channel.send(json.dumps(job["child"] | {"token": token}).encode())
    reason = judge(channel, token, job, files)
    # Stop everything the answer started, so that nothing can write into the verdict line.
    with contextlib.suppress(ProcessLookupError):
        os.kill(-1, signal.SIGKILL)
    process.wait()
    os.write(1, f"\n{job['token']} {reason}\n".encode())


if __name__ == "__main__":
    main()

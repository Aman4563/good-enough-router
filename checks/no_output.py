"""Looked-at requests only: what does an answer look like that has no count of output tokens and is no technical error?

If such an answer never holds a call, then "missing" tells the mark: right where no tool fits, wrong everywhere else.
No list of failures is opened. Of unread requests nothing is read but their number.
"""

import collections
import hashlib
import json
import pathlib
import subprocess
import sys

PIN = "cadd76a8dc62984e7bf15ecaf358f070bae745cc"
LOCK = json.loads(pathlib.Path("runs.lock.json").read_text())["counts"]["bfcl"]
seen = lambda name: int(hashlib.sha256(name.encode()).hexdigest(), 16) % 5 == 0  # noqa: E731


def git(*args: str) -> None:
    subprocess.run(["git", "-C", "archive", *args], check=True, stdout=subprocess.DEVNULL)


def numbers(value: object) -> bool:
    if isinstance(value, list):
        return bool(value) and all(map(numbers, value))
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def calls(result: object) -> bool:
    """Whether the answer holds anything that could be read as a call."""
    if isinstance(result, dict):
        return bool(result)
    if isinstance(result, list):
        return any(map(calls, result))
    return isinstance(result, str) and "(" in result


pathlib.Path("archive").mkdir()
git("init", "--quiet")
git("remote", "add", "origin", "https://github.com/HuanzhiMao/BFCL-Result")
git("fetch", "--quiet", "--depth=1", "--filter=blob:none", "origin", PIN)
days = sys.argv[1:]
git("sparse-checkout", "set", "--no-cone", *(f"/{day}/result/**/BFCL_v*_live_*_result.json" for day in days))
git("-c", "advice.detachedHead=false", "checkout", "--quiet", PIN)

for day in days:
    found: collections.Counter = collections.Counter()
    who: collections.Counter = collections.Counter()
    every = 0
    for path in sorted((pathlib.Path("archive") / day / "result").rglob("BFCL_v*_live_*_result.json")):
        for line in path.read_bytes().split(b"\n"):
            if not line.strip():
                continue
            row = json.loads(line)
            if "traceback" in row or str(row.get("result")).startswith("Error during inference"):
                continue
            if numbers(row.get("output_token_count")) or not numbers(row.get("input_token_count")):
                continue
            every += 1
            if seen(row["id"]):
                need = "needs none" if row["id"].startswith("live_irrelevance_") else "needs a call"
                found[need, "with a call" if calls(row.get("result")) else "without any call"] += 1
                who[path.relative_to(pathlib.Path("archive") / day / "result").parts[0]] += 1
    print(f"{day}: answers with an input count, no output count and no error: {every}; lock, without tokens: {LOCK[day]['live']['gaps'].get('no_tokens', 0)}")
    print("   looked-at ones:", {" / ".join(k): v for k, v in sorted(found.items())} or "none", "| set-ups", dict(who), flush=True)

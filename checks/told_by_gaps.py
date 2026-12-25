"""Looked-at tasks only: does a missing count of output tokens tell the leaderboard's own mark?

Marks come through the guard under test, which gives out those of looked-at tasks alone.
"""

import collections
import pathlib
import subprocess
import sys

from goodenough.runs import tasks, veil

PIN = "cadd76a8dc62984e7bf15ecaf358f070bae745cc"
OPEN = veil._looked_at()


def git(*args: str) -> None:
    subprocess.run(["git", "-C", "archive", *args], check=True, stdout=subprocess.DEVNULL)


pathlib.Path("archive").mkdir()
git("init", "--quiet")
git("remote", "add", "origin", "https://github.com/HuanzhiMao/BFCL-Result")
git("fetch", "--quiet", "--depth=1", "--filter=blob:none", "origin", PIN)
days = sys.argv[1:]
git("sparse-checkout", "set", "--no-cone", *(f"/{day}/{part}/**/BFCL_v*_{kind}_*_{part}.json" for day in days for part in ("result", "score") for kind in ("live", "multi_turn")))
git("-c", "advice.detachedHead=false", "checkout", "--quiet", PIN)

for day in days:
    top = pathlib.Path("archive") / day
    every: collections.Counter = collections.Counter()
    told: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for path in sorted((top / "result").rglob("BFCL_v*_result.json")):
        rows = [a for a in veil.answers(path.read_bytes().splitlines(), known=()) if a.answer != "error"]
        gaps = [a.task for a in rows if a.states["tokens_in"] == "present" and a.states["tokens_out"] == "missing"]
        kind = "conversations" if "_multi_turn_" in path.name else "requests that need a call" if "_irrelevance_" not in path.name else "requests that need none"
        every[kind] += len(gaps)
        known = [name for name in gaps if name in OPEN]
        score = top / "score" / path.relative_to(top / "result").with_name(path.name.replace("_result", "_score"))
        if not known or not score.is_file():
            continue
        lost = veil.failures(score.read_bytes().splitlines(), known)[1]
        for name in known:
            told[kind]["failed" if name in lost else "right"] += 1
    print(day, "| answers with an input count and no output count:", dict(every) or "none")
    for kind, marks in told.items():
        print(f"   looked-at {kind}: {sum(marks.values())}, all with the same mark: {len(marks) == 1}" + (f", {next(iter(marks))}" if len(marks) == 1 else ""), flush=True)
assert tasks.LOOKED_AT == 5

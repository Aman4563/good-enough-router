"""Count one day's gaps in the recorded answers to tool requests and compare them with runs.lock.json.

Only files under result/ are opened. An empty or null answer is never counted apart: where no call is needed it is the
right one, so that would count marks. Where a number differs, only that it differs is said, not by how much.
"""

import json
import pathlib
import subprocess
import sys
import urllib.request
from collections import Counter, defaultdict

DAY = sys.argv[1]
PIN = "cadd76a8dc62984e7bf15ecaf358f070bae745cc"
PARTS = {
    "live": ("simple", "multiple", "parallel", "parallel_multiple", "irrelevance", "relevance"),
    "multi_turn": ("base", "miss_func", "miss_param", "long_context"),
}
QUESTIONS = {"live": ("aed2de1fd9a2cc3f510e928952e19242a088ce63", "v4"), "multi_turn": ("1bb65c95e6dd49286eb427b308e6c91001e98ae9", "v3")}
RAW = "https://raw.githubusercontent.com/ShishirPatil/gorilla/{}/berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_{}_{}.json"


def rows(blob: bytes) -> list[dict]:
    return [json.loads(line) for line in blob.split(b"\n") if line.strip()]


def numbers(value: object) -> list[float]:
    if isinstance(value, list):
        return [n for inner in value for n in numbers(inner)]
    return [value] if isinstance(value, (int, float)) and not isinstance(value, bool) else []


def git(*args: str) -> None:
    subprocess.run(["git", "-C", "archive", *args], check=True, stdout=subprocess.DEVNULL)


pathlib.Path("archive").mkdir()
git("init", "--quiet")
git("remote", "add", "origin", "https://github.com/HuanzhiMao/BFCL-Result")
git("fetch", "--quiet", "--depth=1", "--filter=blob:none", "origin", PIN)
git("sparse-checkout", "set", "--no-cone", f"/{DAY}/result/**/BFCL_v*_live_*_result.json", f"/{DAY}/result/**/BFCL_v*_multi_turn_*_result.json")
git("-c", "advice.detachedHead=false", "checkout", "--quiet", PIN)
top = pathlib.Path("archive") / DAY / "result"
lock = json.loads(pathlib.Path("runs.lock.json").read_text())["counts"]["bfcl"][DAY]

for kind, parts in PARTS.items():
    commit, version = QUESTIONS[kind]
    gaps: dict[str, Counter] = defaultdict(Counter)
    folders = sorted(p.name for p in top.iterdir())
    for part in parts:
        with urllib.request.urlopen(RAW.format(commit, version, f"{kind}_{part}"), timeout=120) as answer:
            wanted = {row["id"] for row in rows(answer.read())}
        for name in folders:
            files = [p for v in ("v3", "v4") for p in (top / name).rglob(f"BFCL_{v}_{kind}_{part}_result.json")]
            assert len(files) < 2, files
            got = rows(files[0].read_bytes()) if files else []
            ids = {row["id"] for row in got}
            gap = gaps[name]
            gap["files"] += len(files)
            gap["no_answer"] += len(wanted - ids)
            gap["not_asked"] += len(ids - wanted)
            gap["repeats"] += len(got) - len(ids)
            for row in got:
                gap["failed"] += "traceback" in row or str(row.get("result")).startswith("Error during inference")
                into, out = numbers(row.get("input_token_count")), numbers(row.get("output_token_count"))
                gap["no_tokens"] += not sum(into) or not out
    ours = {name: gap for name, gap in gaps.items() if gap.pop("files")}
    total = sum(ours.values(), Counter())
    theirs = lock[kind]
    print(f"{DAY} {kind}: set-ups {len(ours)}, lock {theirs['set_ups']}")
    for what in ("no_answer", "not_asked", "repeats", "failed", "no_tokens"):
        print(f"  {what}: {'same' if total[what] == theirs['gaps'].get(what, 0) else 'DIFFERENT'}")
    print(f"  other gaps in the lock: {sorted(set(theirs['gaps']) - set(total))}")
    free = sum(not any(gap.values()) for gap in ours.values())
    print(f"  set-ups without a gap: {'same' if free == theirs['complete'] else 'DIFFERENT'}")
    wrong = [name for name, gap in theirs["large_gaps"].items() if {k: n for k, n in gap.items() if k != "no_mark"} != {k: n for k, n in ours.get(name, Counter()).items() if n}]
    print(f"  named set-ups: {len(theirs['large_gaps'])}, of them with other numbers here: {wrong[:5] or 0}", flush=True)

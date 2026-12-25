"""Count, per set-up, how many recorded runs of the fresh issues lack a dollar cost or a token count.

Prints numbers of missing fields only. The outcome of a run is never read, and no cost or token value is kept.
"""

import collections
import concurrent.futures as cf
import io
import json
import sys
import time
import urllib.request

import pyarrow.parquet as pq

BASE = (
    "https://huggingface.co/datasets/nebius/SWE-rebench-leaderboard-trajectories/resolve/"
    "ed7fa382d5a6bbdd1524a0fde184f76fc88982e8/"
)
FIELDS = ("input", "cached_input", "cache_creation", "output", "reasoning")


def fetch(path: str) -> bytes:
    for attempt in range(6):
        try:
            with urllib.request.urlopen(BASE + path, timeout=300) as r:
                return r.read()
        except Exception as error:  # noqa: BLE001
            print("retry", path, type(error).__name__, flush=True)
            time.sleep(5 * (attempt + 1))
    raise SystemExit(f"gave up on {path}")


def one(path: str) -> dict[str, collections.Counter]:
    out: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    data = pq.ParquetFile(io.BytesIO(fetch(path)))
    for group in range(data.metadata.num_row_groups):
        t = data.read_row_group(group, columns=["agent_config_id", "trajectory"])
        for name, text in zip(t["agent_config_id"].to_pylist(), t["trajectory"], strict=True):
            usage = (json.loads(text.as_py()) or {}).get("usage") or {}
            c = out[path.split("/")[1] + "/" + name]
            c["runs"] += 1
            cost = usage.get("cost_usd")
            c["no_dollars"] += cost is None
            c["zero_dollars"] += cost == 0
            tokens = usage.get("tokens") or {}
            for f in FIELDS:
                c["no_" + f] += tokens.get(f) is None
            c["no_seconds"] += usage.get("wall_time_seconds") is None
    print("read", path, flush=True)
    return out


def main() -> None:
    paths = open(sys.argv[1], encoding="utf-8").read().split()
    total: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    with cf.ThreadPoolExecutor(3) as pool:
        for part in pool.map(one, paths):
            for k, v in part.items():
                total[k].update(v)
    json.dump({k: dict(v) for k, v in sorted(total.items())}, open("usage.json", "w"), indent=1)
    runs = sum(v["runs"] for v in total.values())
    print("set-ups", len(total), "runs", runs, "without dollars", sum(v["no_dollars"] for v in total.values()))


main()

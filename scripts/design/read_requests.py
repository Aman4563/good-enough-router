"""Marks and token counts of the looked-at users' requests on one day, from the pinned public results.

read_requests.py <day> <folder>. Of every other request it only learns whether an answer is there. Prints counts.
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from prices import keys

from goodenough.runs import count, sources, veil
from goodenough.runs.tasks import looked_at_ids

LIVE = re.compile(r"(result|score)/([^/]+)/(?:live/)?BFCL_v\d_(live_\w+)_\1\.json")


def main(day: str, folder: Path) -> None:
    sources.WANTED = LIVE  # the conversations are most of the archive and aren't needed here
    every = sources._names
    sources._names = lambda s, d, f: [run for run in every(s, d, f) if keys(run.set_up)]
    asked = count.asked(sources.CACHE, ["bfcl-requests"])
    tasks = [task for part in asked.values() for task in part]
    known = looked_at_ids(tasks)
    repository = sources.CACHE / "bfcl.git"
    runs = sources.fetch_day(sources.archive(), day, repository)
    files = {(run.part, run.set_up, run.category): run for run in runs}
    rows, there, unnamed = [], {}, 0
    for (part, set_up, category), run in files.items():
        if part != "result":
            continue
        answers = list(veil.answers(sources.read(repository, run).splitlines(), known))
        there.setdefault(set_up, Counter()).update(row.answer for row in answers)
        score = files.get(("score", set_up, category))
        try:
            lines = sources.read(repository, score).splitlines() if score else None
            failed = veil.failures(lines, known)[1] if lines else None
        except veil.Unnamed:
            failed, unnamed = None, unnamed + 1
        for row in answers:
            if row.values is None or row.answer != "present":
                continue
            mark = None if failed is None else row.task not in failed
            rows.append(
                {
                    "set_up": set_up,
                    "task": row.task,
                    "solved": mark,
                    "tokens_in": row.values["tokens_in"],
                    "tokens_out": row.values["tokens_out"],
                }
            )
    folder.mkdir(parents=True, exist_ok=True)
    assert {row["task"] for row in rows} <= known
    pq.write_table(pa.Table.from_pylist(rows), folder / f"{day}.parquet", compression="zstd")
    counts = {name: dict(found) for name, found in there.items()}
    (folder / f"{day}.json").write_text(json.dumps({"asked": len(tasks), "answers": counts}))
    print(f"{day}: {len(files)} files, {len(there)} set-ups, {len(rows)} rows of looked-at requests")
    print(f"files whose failures are numbered instead of named: {unnamed}")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))

"""Whatever the marks and costs are, everything that leaves the counting is the same.

Compares the counts with their order, what is printed or logged, the files beside the download and
the text of errors.
"""

import json
import logging
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from recorded_rows import listed

from goodenough.runs import count, sources, veil
from goodenough.runs.sources import RunFile
from goodenough.runs.tasks import looked_at, requests

IDS = [f"org{n % 3}__proj{n % 3}-{n}" for n in range(40)]
SET_UPS = ("a", "b", "c")
Good = dict[str, float]
WORLDS: list[Good] = [
    {"a": 0.9, "b": 0.5, "c": 0.1},
    {"a": 0.1, "b": 0.5, "c": 0.9},
    {"a": 0.0, "b": 0.0, "c": 0.0},
]


def solved(good: Good, name: str, n: int) -> bool:
    return n < good[name] * len(IDS)


def index(path: Path, good: Good) -> None:
    # Each task has its own cost. One that is the same for all of them would count as missing.
    rows = [
        {"language_model": m, "benchmark": "swe-bench", "instance_id": t}
        | {"resolved": solved(good, m, n)}
        | {"cost": (7391.25 if solved(good, m, n) else 0.0004) + n / 1e6}
        for m in SET_UPS
        for n, t in enumerate(IDS)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def traces(path: Path, good: Good) -> None:
    rows: list[dict[str, Any]] = []
    for m in SET_UPS:
        for n, t in enumerate(IDS):
            won = solved(good, m, n)
            usage = {
                "cost_usd": 7391.25 if won else 0.0004,
                "tokens": {"input": 9 if won else 7391, "output": 5},
            }
            rows.append(
                {"instance_id": t, "agent_config_id": m, "canonical_model": m, "scaffold": "x"}
                | {"reasoning_effort": None, "run_index": 0, "resolved": int(won)}
                | {"exit_status": "submit" if won else "exit_context"}
                | {"trajectory": json.dumps({"usage": usage, "evaluation": {"resolved": won}})}
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def day(good: Good) -> tuple[list[RunFile], dict[str, bytes], dict[str, Any]]:
    names = [f"live_irrelevance_{n}-0-0" for n in range(len(IDS))]
    runs, content = [], {}
    for m in SET_UPS:
        # Where no call fits, an empty answer is the right one. It has no output tokens, and some
        # programs write null for that.
        answers = [
            {"id": t, "result": "" if solved(good, m, n) else "f()", "input_token_count": 5}
            | {"output_token_count": 9 if not solved(good, m, n) else 0 if n % 2 else None}
            | {"latency": 1.0}
            # A gap large enough to be named, the same in every world.
            for n, t in enumerate(names[:36])
        ]
        lost = [{"id": t, "valid": False} for n, t in enumerate(names) if not solved(good, m, n)]
        head = {
            "accuracy": good[m],
            "correct_count": len(names) - len(lost),
            "total_count": len(names),
        }
        for part, rows in (("result", answers), ("score", [head, *lost])):
            blob = f"{len(runs):040d}"
            about = {"day": "2025-01-18", "set_up": m, "category": "live_irrelevance"}
            runs.append(RunFile.model_validate(about | {"part": part, "blob": blob}))
            content[blob] = "\n".join(map(json.dumps, rows)).encode()
    asked = {
        "live_irrelevance": requests([{"id": t, "question": t, "function": []} for t in names])
    }
    return runs, content, asked


def everything(folder: Path, good: Good) -> dict[str, Any]:
    index(folder / "openhands" / "instances.parquet", good)
    traces(folder / "python" / "0.parquet", good)
    runs, content, asked = day(good)
    lock = folder / "lock.json"
    lock.write_text("{}")
    found = {
        "openhands": count.openhands(folder / "openhands" / "instances.parquet"),
        "rebench": count.rebench([folder / "python" / "0.parquet"]),
        "bfcl": count.bfcl_day(runs, lambda run: content[run.blob], asked),
    }
    for name, counts in found.items():
        count.record(name, counts, lock)
    shown = [line for name, counts in found.items() for line in count.summary(name, counts)]
    return {"counts": json.dumps(found), "lock": lock.read_text(), "shown": shown}


def test_nothing_that_leaves_the_counting_depends_on_a_mark(
    tmp_path: Path, capfd: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    seen = []
    for number, good in enumerate(WORLDS):
        folder = tmp_path / str(number)
        found = everything(folder, good)
        found["printed"], found["warned"] = capfd.readouterr()
        found["logged"] = [record.getMessage() for record in caplog.records]
        caplog.clear()
        found["files"] = sorted(str(path.relative_to(folder)) for path in folder.rglob("*"))
        seen.append(found)
    assert seen[0] == seen[1] == seen[2]


def test_counting_by_name_leaves_no_file_beside_the_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index(tmp_path / "openhands" / "instances.parquet", WORLDS[0])
    monkeypatch.setattr(sources, "files", lambda _: [None])
    monkeypatch.setattr(sources, "checked", lambda *_: tmp_path / "openhands" / "instances.parquet")
    before = sorted(tmp_path.rglob("*"))
    count.count("openhands", tmp_path)
    assert sorted(tmp_path.rglob("*")) == before


def test_an_error_doesnt_tell_how_many_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    known = {name for name in map(str, range(60)) if looked_at(name)}
    monkeypatch.setattr(sources, "LOCK", listed(tmp_path, known))
    texts = set()
    for lost in (1, 7):
        failed = [{"id": n, "valid": False} for n in range(lost)]
        lines = [json.dumps(row) for row in ({"total_count": 9}, *failed)]
        with pytest.raises(veil.Unnamed) as error:
            veil.failures(lines, known)
        texts.add(str(error.value))
    assert len(texts) == 1

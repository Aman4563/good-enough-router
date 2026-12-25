"""Invented runs with a cost and token counts that occur nowhere else, so that a leak shows."""

import json
import random
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from goodenough.runs.tasks import looked_at

PLANTED = 7391.25
MODELS = ("model-a", "model-b")
IDS = [f"org{n % 3}__proj{n % 3}-{n}" for n in range(60)]
UNREAD = [name for name in IDS if not looked_at(name)]


def listed(folder: Path, known: Iterable[str], repeats: Mapping[str, str] | None = None) -> Path:
    """A lock file that lists these invented tasks as looked at, and no others."""
    seen = {"ids": list(known), "repeats": dict(repeats or {})}
    path = folder / "runs.lock.json"
    path.write_text(json.dumps({"counts": {"invented": {"live": {"looked_at": seen}}}}))
    return path


def openhands(path: Path, seed: int, drop: int = 0) -> Path:
    """Runs of two models on two kinds of work, with marks and costs that differ by seed."""
    chance = random.Random(seed)  # noqa: S311
    rows: list[dict[str, Any]] = []
    for model in MODELS:
        for kind in ("swe-bench", "swt-bench"):
            for name in IDS:
                rows.append(
                    {
                        "id": f"{model}/{kind}/{name}",
                        "language_model": model,
                        "benchmark": kind,
                        "instance_id": name,
                        "resolved": chance.random() < 0.5,
                        "cost": PLANTED + chance.random(),
                    }
                )
    rows[0]["resolved"] = None  # model-a, swe-bench
    rows[1]["cost"] = None
    rows[2]["cost"] = 0.0
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows[: len(rows) - drop]), path)
    return path

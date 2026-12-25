"""Read the large recorded runs once, on a machine that has the room.

Writes counts of everything, and marks and token counts of the tasks that have been looked at. Of
the other tasks it only knows whether a value is there. Prints progress, never a result.
"""

import hashlib
import json
import platform
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from goodenough.runs import count, sources, veil
from goodenough.runs.tasks import issue, looked_at_ids

FEW = 2
"""How deep to look into the steps of a trace: deeper there are the tools' own arguments."""


def machine() -> dict[str, str]:
    cpu = subprocess.run(["lscpu"], capture_output=True, text=True, check=False).stdout
    names = [line.split(":")[1].strip() for line in cpu.splitlines() if "Model name" in line]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return {
        "processor": ", ".join(names),
        "python": platform.python_version(),
        "pyarrow": pa.__version__,
        "commit": commit.stdout.strip(),
    }


def cut(value: Any, depth: int) -> Any:
    """A JSON value down to some depth. What lies deeper becomes null."""
    if isinstance(value, dict):
        return {k: cut(v, depth - 1) for k, v in value.items()} if depth else None
    if isinstance(value, list):
        return [cut(part, depth) for part in value[:50]]
    return value


def save(folder: Path, name: str, table: list[dict[str, Any]], notes: dict[str, Any]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.parquet"
    pq.write_table(pa.Table.from_pylist(table), path, compression="zstd")
    notes |= {"machine": machine(), "rows": len(table)}
    notes["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (folder / f"{name}.json").write_text(json.dumps(notes, indent=1, sort_keys=True) + "\n")
    print(f"{name}: {len(table)} rows, {path.stat().st_size} bytes")


def traces(folder: Path) -> None:
    paths = [sources.checked(pin, sources.CACHE, "rebench") for pin in sources.files("rebench")]
    counted = count.rebench(paths)
    shapes: dict[str, Counter[str]] = {}
    table = []
    keep = ["agent_config_id", "run_index", "instance_id", "resolved", "exit_status", "scaffold"]
    for number, path in enumerate(paths, 1):
        names = pq.read_table(path, columns=["instance_id"])["instance_id"].unique().to_pylist()
        tasks = [issue(name) for name in names]
        known = looked_at_ids(tasks)
        with pq.ParquetFile(path) as file:
            for batch in file.iter_batches(batch_size=16, columns=[*keep, "trajectory"]):
                for row in batch.to_pylist():
                    trace = json.loads(row.pop("trajectory"))
                    steps = cut(trace.pop("events", None), FEW)
                    trace.pop("prompts", None)
                    found = veil.shape(cut(trace, 5)) | veil.shape(steps, "events")
                    shapes.setdefault(row["scaffold"], Counter()).update(found)
                    if row["instance_id"] not in known:
                        continue
                    told = veil.usage(json.dumps({"usage": trace.get("usage")}), known=True)
                    effort = (trace.get("participant") or {}).get("reasoning_effort")
                    row |= {
                        "part": path.parent.name,
                        "effort": None if effort is None else str(effort),
                    }
                    table.append(row | {f"usage.{k}": v for k, v in told.items()})
        print(f"file {number} of {len(paths)}", flush=True)
    names = sorted({name for row in table for name in row})
    table = [{name: row.get(name) for name in names} for row in table]
    common = {k: {n: c for n, c in sorted(v.items()) if c > 1} for k, v in shapes.items()}
    save(folder, "traces", table, {"counts": counted, "names": common})


def answers(day: str, folder: Path) -> None:
    repository = sources.CACHE / "bfcl.git"
    asked = count.asked(sources.CACHE)
    known = {
        kind: looked_at_ids(
            [t for name, part in asked.items() if name.startswith(kind) for t in part]
        )
        for kind in count.KINDS
    }
    runs = sources.fetch_day(sources.archive(), day, repository)
    counted = count.bfcl_day(runs, lambda run: sources.read(repository, run), asked)
    print(f"{day}: counted {len(runs)} files", flush=True)
    files = {(run.part, run.set_up, run.category): run for run in runs}
    table, marked = [], {}
    for (part, set_up, category), run in files.items():
        if part != "result":
            continue
        ours = known["live" if category.startswith("live") else "multi_turn"]
        rows = list(veil.answers(sources.read(repository, run).splitlines(), ours))
        score = files.get(("score", set_up, category))
        content = sources.read(repository, score).splitlines() if score else None
        total, failed = veil.failures(content, ours) if content else (0, {})
        marked[f"{set_up}/{category}"] = [len(rows), len({row.task for row in rows}), total]
        for row in rows:
            if row.values is None:
                continue
            why = failed.get(row.task, {})
            table.append(
                {
                    "set_up": set_up,
                    "category": category,
                    "task": row.task,
                    "answer": row.answer,
                    "solved": None if score is None else row.task not in failed,
                    "why": str(why.get("error_type", "")) or None,
                    "tokens_in": row.values["tokens_in"],
                    "tokens_out": row.values["tokens_out"],
                }
            )
    objects = {f"{r.part}/{r.set_up}/{r.category}": r.blob for r in runs if r.part == "result"}
    save(folder, day, table, {"counts": counted, "marked": marked, "objects": objects})


if __name__ == "__main__":
    if sys.argv[1] == "traces":
        traces(Path(sys.argv[2]))
    else:
        answers(sys.argv[1], Path(sys.argv[2]))

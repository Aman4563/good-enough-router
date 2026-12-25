"""The only way to read the recorded runs before the study is written down.

Of a task that is still unread it tells whether a value is there, and no more. Token counts and
seconds are treated like dollars, because dollars can be worked out from them. Marks and amounts are
dropped where they are read, so no caller ever holds one.
"""

import json
import math
import re
from collections.abc import Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from goodenough.runs.tasks import Task, looked_at_ids

State = Literal["present", "missing", "zero"]
AnswerState = Literal["present", "missing", "error"]

MARKS = frozenset({"resolved", "valid", "passed", "score", "accuracy", "correct_count"})
AMOUNTS = frozenset({"cost", "cost_usd", "total_cost", "cost_per_instance"})
TOKENS = {
    "tokens_in": "input_token_count",
    "tokens_out": "output_token_count",
    "seconds": "latency",
}
"""What the answers to tool requests record, by our name."""
TECHNICAL = frozenset({"error", "init", "infrastructural/inference/not_available"})
"""How a trace ends if the machine or the connection failed. Running out of context isn't here."""


class Hidden(RuntimeError):
    """This would have shown more about unread tasks than whether a value is there."""


class Unnamed(ValueError):
    """A file gives failed requests by their position, so nobody can tell which ones they are."""


def amount(value: object) -> float | None:
    """A number, or the sum of nested lists of them. None if any part of it isn't there."""
    if isinstance(value, bool):
        raise Hidden("a mark isn't an amount: a failure would read as zero")
    if isinstance(value, int | float):
        return None if math.isnan(value) else value
    if isinstance(value, list) and value:
        found = [amount(part) for part in value]
        known = [part for part in found if part is not None]
        return sum(known) if len(known) == len(found) else None
    return None


def state(value: object) -> State:
    found = amount(value)
    if found is None:
        return "missing"
    return "zero" if found == 0 else "present"


def states(
    path: Path, keep: Sequence[str], marks: Sequence[str] = (), amounts: Sequence[str] = ()
) -> pa.Table:
    """Columns of a parquet file: marks as present or missing, amounts also as zero."""
    secret = (MARKS | AMOUNTS) & set(keep) | MARKS & set(amounts)
    if secret:
        raise Hidden(f"not to be read as they are: {', '.join(sorted(secret))}")
    table = pq.read_table(path, columns=[*keep, *marks, *amounts])
    for name in (*marks, *amounts):
        column = table[name].combine_chunks()
        missing = pc.is_null(column, nan_is_null=True)
        found = pc.if_else(missing, "missing", "present")
        if name in amounts:
            zero = pc.fill_null(pc.equal(column, 0), False)
            found = pc.if_else(zero, "zero", found)
        table = table.set_column(table.schema.get_field_index(name), name, found)
    return table


def looked_at_rows(
    path: Path, columns: Sequence[str], name: str, tasks: Iterable[Task]
) -> pa.Table:
    """Whole rows, marks and amounts included, of the looked-at tasks alone.

    `name` is the column with the id. Which of the tasks have been looked at is decided here, not by
    the caller.
    """
    known = pa.array(sorted(looked_at_ids(tasks)), pa.string())
    return pq.read_table(path, columns=list(columns), filters=pc.field(name).isin(known))


@dataclass(frozen=True)
class Answer:
    """One recorded answer to a request. The answer itself isn't kept."""

    task: str
    answer: AnswerState
    states: dict[str, State]
    values: dict[str, float | None] | None
    """The amounts, for looked-at tasks alone."""


def answers(lines: Iterable[str | bytes], known: Collection[str]) -> Iterator[Answer]:
    """The rows of a file with answers to tool requests, one JSON object a line.

    An empty answer is called present like any other. Where no call is needed it is the correct one,
    so counting empty answers would count marks.
    """
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        result = row.get("result")
        failed = "traceback" in row or str(result).startswith("Error during inference")
        amounts = {ours: row.get(theirs) for ours, theirs in TOKENS.items()}
        yield Answer(
            task=row["id"],
            answer="error" if failed else "missing" if result is None else "present",
            states={ours: state(value) for ours, value in amounts.items()},
            values={ours: amount(value) for ours, value in amounts.items()}
            if row["id"] in known
            else None,
        )


def failures(
    lines: Iterable[str | bytes], known: Collection[str]
) -> tuple[int, dict[str, dict[str, Any]]]:
    """From a file of failed requests: how many were marked, and the rows of looked-at ones.

    Its first line also has the share that succeeded, and its length is the number that failed.
    Neither leaves this function. Up to 29 December 2024 the files on users' requests number the
    failures. Those are refused, or every looked-at request in them would seem solved.
    """
    rows = iter(lines)
    head = json.loads(next(rows, b"{}"))
    if "id" in head or "total_count" not in head:
        raise Hidden("the first line isn't the usual one with the number of requests")
    failed = [json.loads(line) for line in rows if line.strip()] if known else []
    if not all(isinstance(row["id"], str) for row in failed):
        raise Unnamed("failed requests are given by their position in the file, not by their id")
    return int(head["total_count"]), {row["id"]: row for row in failed if row["id"] in known}


def usage(trace: str, *, known: bool) -> dict[str, State | float | None]:
    """The usage block of one trace: amounts for a looked-at task, otherwise only their states."""
    found: dict[str, State | float | None] = {}

    def walk(prefix: str, block: dict[str, object]) -> None:
        for name, value in block.items():
            if isinstance(value, dict):
                walk(f"{prefix}{name}.", value)
            else:
                found[prefix + name] = amount(value) if known else state(value)

    walk("", json.loads(trace).get("usage") or {})
    return found


@dataclass(frozen=True)
class Trace:
    """One recorded run of an agent on an issue, without what the agent did."""

    task: str
    names: dict[str, Any]
    mark: State
    failed: bool
    """Whether it ended in a technical error, which says nothing about the model."""
    usage: dict[str, State | float | None]


def traces(path: Path, keep: Sequence[str], known: Collection[str]) -> Iterator[Trace]:
    """The rows of a parquet file with whole traces, a few at a time."""
    if secret := (MARKS | AMOUNTS | {"trajectory", "exit_status"}) & set(keep):
        raise Hidden(f"not to be read as they are: {', '.join(sorted(secret))}")
    columns = ["instance_id", *keep, "resolved", "exit_status", "trajectory"]
    with pq.ParquetFile(path) as file:
        for batch in file.iter_batches(batch_size=16, columns=columns):
            for row in batch.to_pylist():
                yield Trace(
                    task=row["instance_id"],
                    names={name: row[name] for name in keep},
                    mark="missing" if row["resolved"] is None else "present",
                    failed=row["exit_status"] is None or row["exit_status"] in TECHNICAL,
                    usage=usage(row["trajectory"], known=row["instance_id"] in known),
                )


def shape(value: object, path: str = "") -> set[str]:
    """The names inside a JSON value and the kind of thing each holds, without any value."""
    if isinstance(value, dict):
        return {
            line
            for name, part in value.items()
            for line in shape(part, f"{path}.{name}" if path else str(name))
        }
    if isinstance(value, list):
        return {line for part in value for line in shape(part, f"{path}[]")}
    kinds = {bool: "truth", int: "number", float: "number", str: "text", type(None): "null"}
    return {f"{path}: {kinds[type(value)]}"}


def only_counts[T](value: T, where: str = "") -> T:
    """Give back what was counted, or refuse if anything in it could be a share or a price."""
    if isinstance(value, dict):
        for name, part in value.items():
            only_counts(part, f"{where}/{name}")
    elif isinstance(value, list | tuple):
        for part in value:
            only_counts(part, where)
    elif isinstance(value, bool | float) or (
        isinstance(value, str) and re.match(r"[-+$€]?\s*\d+[.,]\d+\s*(?![\d.])|[$€]", value)
    ):
        raise Hidden(f"{where}: not a whole number or a name")
    return value

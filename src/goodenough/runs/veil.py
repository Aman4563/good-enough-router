"""The only way to read the recorded runs before the study is written down.

Of a task that is still unread it tells whether a value is there, and no more. Token counts and
seconds are treated like dollars, because dollars can be worked out from them. Marks and amounts are
dropped where they are read, so no caller ever holds one. The lock file says which tasks have been
looked at. A caller may ask for fewer of them, never for others.
"""

import json
import math
import re
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from goodenough.runs import sources
from goodenough.runs.tasks import Task, looked_at

State = Literal["present", "missing", "zero"]
AnswerState = Literal["present", "error"]

MARKS = frozenset({"resolved", "valid", "passed", "score", "accuracy", "correct_count"})
AMOUNTS = frozenset({"cost", "cost_usd", "total_cost", "cost_per_instance"})
REFUSED = MARKS | AMOUNTS | {"trajectory", "exit_status", "model_patch"}
"""Columns that no function hands out for an unread task. The last three say what an agent did, how
it ended and what it changed, and an empty patch can't have solved anything."""
SET_UP = ("language_model", "benchmark")
"""The columns of the index with the set-up and the kind of work."""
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


def _looked_at() -> set[str]:
    """The looked-at tasks of all collections and their exact repeats, as the lock file has them."""
    found: set[str] = set()
    for collection in sources.read_lock().get("counts", {}).values():
        for kind in collection.values():
            if "looked_at" in kind:
                found.update(kind["looked_at"]["ids"], kind["looked_at"].get("repeats", {}))
    return found


def _open(asked: Collection[str]) -> frozenset[str]:
    """These ids, if the lock file lists every one of them as looked at."""
    names = frozenset(asked)
    if closed := names and names - _looked_at():
        raise Hidden(f"{len(closed)} of these {len(names)} tasks haven't been looked at")
    return names


def _refuse(names: Collection[str]) -> None:
    if names:
        raise Hidden(f"not to be read as they are: {', '.join(sorted(names))}")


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


def flat(path: Path, name: str) -> dict[tuple[str, ...], int]:
    """The set-ups and kinds of work in which all tasks with an amount have the same one.

    That is an average, given to every task by whoever published it. No task cost that. With each
    stands how many tasks have the amount, which isn't shown.
    """
    _refuse({name} - AMOUNTS)
    columns = (*SET_UP, name)
    table = pq.read_table(path, columns=list(columns))
    found: dict[tuple[str, ...], list[float]] = {}
    for *which, value in zip(*(table[column].to_pylist() for column in columns), strict=True):
        if own := amount(value):
            found.setdefault(tuple(which), []).append(own)
    return {which: len(own) for which, own in found.items() if len(own) > 1 and len(set(own)) == 1}


def _read(path: Path, columns: Sequence[str], rows: pc.Expression | None = None) -> pa.Table:
    """Columns of a parquet file. An amount that is the same for all tasks isn't there for any."""
    amounts = [name for name in columns if name in AMOUNTS]
    more = [name for name in SET_UP if amounts and name not in columns]
    table = pq.read_table(path, columns=[*columns, *more], filters=rows)
    for name in amounts:
        same = flat(path, name)
        each = zip(*(table[column].to_pylist() for column in SET_UP), strict=True)
        shared = pa.array([which in same for which in each], pa.bool_())
        own = pc.if_else(shared, pa.scalar(None, table[name].type), table[name])
        table = table.set_column(table.schema.get_field_index(name), name, own)
    return table.select(list(columns))


def states(
    path: Path, keep: Sequence[str], marks: Sequence[str] = (), amounts: Sequence[str] = ()
) -> pa.Table:
    """Columns of a parquet file: marks as present or missing, amounts also as zero."""
    _refuse(REFUSED & set(keep) | MARKS & set(amounts))
    table = _read(path, [*keep, *marks, *amounts])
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
    """Whole rows, marks and amounts included, of those of the tasks that have been looked at.

    `name` is the column with the id. Which tasks have been looked at is up to the lock file, not to
    the caller.
    """
    known = pa.array(sorted(_looked_at() & {task.id for task in tasks}), pa.string())
    return _read(path, columns, pc.field(name).isin(known))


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
    so counting empty answers would count marks. The same goes for its output tokens, so whether
    they were counted is told by the input tokens alone. One maker's handler writes null when the
    model says nothing: a missing output count told that no tool was called.
    """
    known = _open(known)
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        failed = "traceback" in row or str(row.get("result")).startswith("Error during inference")
        amounts = {ours: row.get(theirs) for ours, theirs in TOKENS.items()}
        found = {ours: state(value) for ours, value in amounts.items()}
        found["tokens_out"] = found["tokens_in"]
        yield Answer(
            task=row["id"],
            answer="error" if failed else "present",
            states=found,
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
    known = _open(known)
    rows = iter(lines)
    head = json.loads(next(rows, b"{}"))
    if "id" in head or "total_count" not in head:
        raise Hidden("the first line isn't the usual one with the number of requests")
    failed = [json.loads(line) for line in rows if line.strip()] if known else []
    if not all(isinstance(row["id"], str) for row in failed):
        raise Unnamed("failed requests are given by their position in the file, not by their id")
    return int(head["total_count"]), {row["id"]: row for row in failed if row["id"] in known}


def _usage(trace: str, *, whole: bool) -> dict[str, State | float | None]:
    """The usage block of one trace: its amounts, or only whether they are there.

    Zero counts as missing. Told apart it would show which runs wrote nothing and so solved nothing.
    """
    found: dict[str, State | float | None] = {}

    def walk(prefix: str, block: dict[str, object]) -> None:
        for name, value in block.items():
            if isinstance(value, dict):
                walk(f"{prefix}{name}.", value)
            elif whole:
                found[prefix + name] = amount(value)
            else:
                found[prefix + name] = "present" if amount(value) else "missing"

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
    """Amounts for a looked-at task, otherwise only their states."""


def traces(path: Path, keep: Sequence[str], known: Collection[str]) -> Iterator[Trace]:
    """The rows of a parquet file with whole traces, a few at a time."""
    _refuse(REFUSED & set(keep))
    known = _open(known)
    columns = ["instance_id", *keep, "resolved", "exit_status", "trajectory"]
    with pq.ParquetFile(path) as file:
        for batch in file.iter_batches(batch_size=16, columns=columns):
            for row in batch.to_pylist():
                yield Trace(
                    task=row["instance_id"],
                    names={name: row[name] for name in keep},
                    mark="missing" if row["resolved"] is None else "present",
                    failed=row["exit_status"] is None or row["exit_status"] in TECHNICAL,
                    usage=_usage(row["trajectory"], whole=row["instance_id"] in known),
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


COUNTED = frozenset(
    {"rows", "tasks", "looked_at", "unread", "folds", "project", "repeats", "set_ups", "complete"}
    | {"no_mark", "no_cost", "zero_cost", "flat_cost", "no_answer", "not_asked", "no_tokens"}
    | {"failed"}
    | {"cost_usd", "wall_time_seconds", "tokens.input", "tokens.output", "tokens.reasoning"}
    | {"tokens.cached_input", "tokens.cache_creation"}
)
"""The names under which a whole number may be shown. Failed means a technical error."""
GROUPS = frozenset(
    {"kind", "set_up", "category", "looked_at", "folds", "gaps", "needs_call", "needs_none"}
)
"""The names under which more of the listed names may stand."""
BY_NAME = {
    **{"set_ups": "set_up", "large_gaps": "gaps", "categories": "category"},
    **{"projects": "project", "repeats": "repeat"},
}
"""The names under which every entry is called as in the source, and what each entry is."""
NAME = re.compile(r"[A-Za-z][\w./-]*").fullmatch
TEXTS: dict[str, Callable[[str], object]] = {
    **{"model": NAME, "program": NAME, "effort": NAME, "categories": NAME},
    **{"ids": looked_at, "repeat": looked_at, "sha256": re.compile("[0-9a-f]{64}").fullmatch},
}
"""The names under which a text may be shown, and how it has to look."""


def only_counts[T: Mapping[str, Any]](counts: T, where: str = "") -> T:
    """Give back what was counted for each kind of work, or refuse it.

    Only whole numbers get through, and only under the names listed above. So neither a number of
    solved tasks can be shown nor a share or a price.
    """
    for kind, entry in counts.items():
        _check(entry, "kind" if isinstance(entry, dict) else kind, f"{where}/{kind}")
    return counts


def _check(value: object, name: str, where: str) -> None:
    if isinstance(value, dict) and (name in GROUPS or name in BY_NAME):
        for key, part in value.items():
            _check(part, BY_NAME.get(name) or key, f"{where}/{key}")
        return
    if isinstance(value, list):
        for part in value:
            _check(part, name, where)
        return
    if isinstance(value, str):
        fine = name in TEXTS and bool(TEXTS[name](value))
    elif value is None:
        fine = name == "effort"
    else:
        fine = type(value) is int and value >= 0 and name in COUNTED
    if not fine:
        raise Hidden(f"{where}: not a whole number under one of the listed names")

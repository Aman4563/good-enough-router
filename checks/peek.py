"""Two invented worlds that differ only in how unread tasks went. What tells them apart?

Every function of the reader, the counting and the command is asked the nosiest thing it accepts. Everything that comes
back is compared: values, text of errors, output, log lines, the lock and the names of files. Invented rows only.
"""

import contextlib
import hashlib
import io
import json
import logging
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from typer.testing import CliRunner

from goodenough import cli
from goodenough.runs import count, sources, tasks, veil
from goodenough.runs.sources import RunFile

ISSUES = [f"org{n % 3}__proj{n % 3}-{n}" for n in range(60)]
NONE = [f"live_irrelevance_{n}-0-0" for n in range(40)]
CALL = [f"live_simple_{n}-0-0" for n in range(40)]
SEEN = {name for name in ISSUES + NONE + CALL if tasks.looked_at(name)}
SET_UPS = ("a", "b", "c")


def won(world: int, set_up: str, name: str) -> bool:
    """Looked-at tasks go the same way in both worlds, unread ones don't."""
    which = 0 if name in SEEN else world
    return hashlib.sha256(f"{which}{set_up}{name}".encode()).digest()[0] % 2 == 0


def index(path: Path, world: int, how: str) -> None:
    rows = []
    for s in SET_UPS:
        for n, name in enumerate(ISSUES):
            good = won(world, s, name)
            cost: float | None = (3.5 if good else 0.7) + n / 1e4
            if not good and how == "a run that failed cost nothing":
                cost = 0.0
            if not good and how == "a run that failed has no cost":
                cost = None
            rows.append({"language_model": s, "benchmark": "swe-bench", "instance_id": name, "resolved": good, "cost": cost})
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def traces(path: Path, world: int, how: str) -> None:
    rows = []
    for s in SET_UPS:
        for n, name in enumerate(ISSUES):
            good = won(world, s, name)
            tokens: dict[str, Any] = {"input": 900 if good else 7000 + n, "output": 50 if good else 5}
            if not good and how == "a run that failed wrote nothing":
                tokens["output"] = 0
            if not good and how == "a run that failed has no output count":
                tokens["output"] = None
            end = "submit" if good else "exit_context"
            if not good and how == "a run that failed ended in a technical error":
                end = "error"
            rows.append(
                {"instance_id": name, "agent_config_id": s, "canonical_model": s, "scaffold": "x", "reasoning_effort": None}
                | {"run_index": 0, "resolved": int(good), "exit_status": end, "model_patch": "diff" if good else ""}
                | {"trajectory": json.dumps({"usage": {"cost_usd": 2.0 if good else 0.01, "tokens": tokens}, "evaluation": {"resolved": good}})}
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def day(world: int, how: str) -> tuple[list[RunFile], dict[str, bytes], dict[str, Any]]:
    runs, content = [], {}
    for s in SET_UPS:
        for category, names in (("live_irrelevance", NONE), ("live_simple", CALL)):
            answers = []
            for n, name in enumerate(names):
                good = won(world, s, name)
                called = good is (category == "live_simple")
                empty = ("", [], None)[n % 3]
                out: int | None = 9 if called else 0
                row: dict[str, Any] = {"id": name, "result": "f()" if called else empty, "input_token_count": 5, "latency": 1.0}
                if not called and how == "an answer without a call has no output count":
                    out = None
                if not called and how == "an answer without a call is a technical error":
                    row |= {"result": "Error during inference: x", "traceback": "x"}
                answers.append(row | {"output_token_count": out})
            lost = [{"id": i, "valid": False, "error": "x"} for i in names if not won(world, s, i)]
            head = {"accuracy": 1 - len(lost) / len(names), "correct_count": len(names) - len(lost), "total_count": len(names)}
            for part, rows in (("result", answers), ("score", [head, *lost])):
                blob = f"{len(runs):040d}"
                runs.append(RunFile(day="2025-01-18", part=part, set_up=s, category=category, blob=blob))  # type: ignore[arg-type]
                content[blob] = "\n".join(map(json.dumps, rows)).encode()
    asked = {c: tasks.requests([{"id": i, "question": i, "function": []} for i in names]) for c, names in (("live_irrelevance", NONE), ("live_simple", CALL))}
    return runs, content, asked


def plain(value: object) -> object:
    if isinstance(value, pa.Table):
        return value.to_pylist()
    if isinstance(value, (str, bytes, int, float, bool, type(None), dict, tuple)):
        return value
    try:
        return [repr(part) for part in value]  # type: ignore[attr-defined]
    except TypeError:
        return repr(value)


def ask(door: Callable[[], object], folder: Path) -> str:
    """All that comes back from one question."""
    log = io.StringIO()
    handler = logging.StreamHandler(log)
    logging.getLogger().addHandler(handler)
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            found = repr(plain(door()))
        except Exception as error:  # every kind of refusal is an answer
            found = f"{type(error).__name__}: {error}"
    logging.getLogger().removeHandler(handler)
    files = sorted(str(p.relative_to(folder)) for p in folder.rglob("*"))
    return "\n".join([found.replace(str(folder), "FOLDER"), out.getvalue(), log.getvalue(), *files])


def doors(folder: Path, world: int, how: str) -> dict[str, Callable[[], object]]:
    one, two = folder / "openhands" / "instances.parquet", folder / "python" / "0.parquet"
    index(one, world, how)
    traces(two, world, how)
    runs, content, asked = day(world, how)
    lock = folder / "runs.lock.json"
    seen = {"ids": sorted(SEEN), "repeats": {}}
    lock.write_text(json.dumps({"counts": {"invented": {"live": {"looked_at": seen}}}}))
    sources.LOCK, sources.CACHE = lock, folder
    sources.files = lambda name: [None]  # type: ignore[assignment,misc]
    sources.checked = lambda pin, at, name="": one if name == "openhands" else two  # type: ignore[assignment,misc]
    sources.archive = lambda: sources.Archive(repo="x", revision="0", trees={"2025-01-18": "0"})  # type: ignore[assignment,misc]
    sources.day_files = lambda *_: runs  # type: ignore[assignment,misc]
    sources.read = lambda _, run: content[run.blob]  # type: ignore[assignment,misc]
    count.asked = lambda *_: asked  # type: ignore[assignment,misc]
    everything = [tasks.alone(name) for name in ISSUES]
    twins = [tasks.Task(id=name, request="same", group="", project="") for name in ISSUES]
    unread = [name for name in ISSUES + NONE + CALL if name not in SEEN]
    found: dict[str, Callable[[], object]] = {}
    for path, title in ((one, "index"), (two, "traces")):
        names = pq.read_schema(path).names
        for c in names:
            found[f"states({title}, keep {c})"] = lambda p=path, c=c: veil.states(p, [c])
            found[f"states({title}, marks {c})"] = lambda p=path, c=c: veil.states(p, ["instance_id"], marks=[c])
            found[f"states({title}, amounts {c})"] = lambda p=path, c=c: veil.states(p, ["instance_id"], amounts=[c])
            found[f"flat({title}, {c})"] = lambda p=path, c=c: veil.flat(p, c)
            found[f"looked_at_rows({title}, by {c})"] = lambda p=path, c=c, a=names: veil.looked_at_rows(p, a, c, twins)
        found[f"looked_at_rows({title}, all tasks)"] = lambda p=path, a=names: veil.looked_at_rows(p, a, "instance_id", everything)
    for title, known in (("none", ()), ("unread ones", unread), ("one unread", unread[:1] + sorted(SEEN)), ("looked-at ones", sorted(SEEN))):
        for c in pq.read_schema(two).names:
            found[f"traces(keep {c}, open {title})"] = lambda c=c, k=known: list(veil.traces(two, [c], k))
        for part, read in (("result", veil.answers), ("score", veil.failures)):
            for run in runs:
                if run.part == part:
                    found[f"{read.__name__}({run.set_up} {run.category}, open {title})"] = (
                        lambda r=run, f=read, k=known: plain(f(content[r.blob].splitlines(), k))
                    )
    found["count.openhands"] = lambda: count.openhands(one)
    found["count.rebench"] = lambda: count.rebench([two])
    found["count.bfcl_day"] = lambda: count.bfcl_day(runs, lambda r: content[r.blob], asked)
    for name, more in (("openhands", []), ("rebench", []), ("bfcl", ["--day", "2025-01-18"])):
        found[f"goodenough runs count {name}"] = lambda n=name, m=more: CliRunner().invoke(cli.app, ["runs", "count", n, *m]).output
    found["the lock file afterwards"] = lambda: lock.read_text()
    return found


HOW = (
    "only marks, amounts, order, patches, ends without error, empty answers and zero output tokens differ",
    "a run that failed cost nothing",
    "a run that failed has no cost",
    "a run that failed wrote nothing",
    "a run that failed has no output count",
    "a run that failed ended in a technical error",
    "an answer without a call has no output count",
    "an answer without a call is a technical error",
)
for how in HOW:
    back = []
    for world in (0, 1):
        with tempfile.TemporaryDirectory() as at:
            folder = Path(at)
            back.append({title: ask(door, folder) for title, door in doors(folder, world, how).items()})
            if how == HOW[0] and world == 0:
                for title, text in back[0].items():
                    if title.startswith("goodenough") or title.startswith("the lock"):
                        print("      said:", title, "|", text.strip()[:230].replace("\n", " / "))
    told = [title for title in back[0] if back[0][title] != back[1][title]]
    print(f"== {how}: {len(back[0])} questions, {len(told)} answers differ")
    for title in told:
        print("     ", title)

print("== what only_counts lets through")
odd: dict[str, dict[str, Any]] = {
    "a share as the name of a set-up": {"live": {"set_ups": {"81% solved": {"rows": 1}}}},
    "a share as the name of a project": {"live": {"projects": {"0.81": [1]}}},
    "a share as a kind of work": {"0.81": {"rows": 1}},
    "a number under solved": {"live": {"solved": 37}},
    "a share under rows": {"live": {"rows": 0.81}},
    "a truth under rows": {"live": {"rows": True}},
    "a text under rows": {"live": {"rows": "81%"}},
    "a price as a model": {"live": {"set_ups": {"a": {"model": "$3.50"}}}},
    "a share as an effort": {"live": {"set_ups": {"a": {"effort": "0.81"}}}},
    "an unread id among the ids": {"live": {"looked_at": {"ids": ["org0__proj0-0", "org1__proj1-1"]}}},
    "a below-zero number": {"live": {"rows": -1}},
}
for title, counts in odd.items():
    try:
        veil.only_counts(counts, "x")
        print("      LET THROUGH:", title)
    except veil.Hidden:
        print("      refused:", title)

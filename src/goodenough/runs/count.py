"""Counting what has been downloaded: rows, gaps, and which tasks go where. Never a result."""

import json
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from goodenough.runs import sources, veil
from goodenough.runs.sources import RunFile
from goodenough.runs.tasks import (
    FOLDS,
    Task,
    alone,
    conversation,
    digest,
    issues,
    looked_at,
    looked_at_ids,
    needs_call,
    parts,
    requests,
)

Counts = dict[str, Any]

AMOUNTS = (
    "cost_usd",
    "tokens.input",
    "tokens.cached_input",
    "tokens.cache_creation",
    "tokens.output",
    "tokens.reasoning",
    "wall_time_seconds",
)
"""What a trace may tell about its cost. For the rest of its usage nobody needs the gaps."""
LARGE = 20
"""A gap is large if more than one request in this many is concerned."""


class CountChanged(RuntimeError):
    """What was counted now isn't what the lock file says."""


def split(tasks: Sequence[Task]) -> Counts:
    """Which tasks have been looked at, and how many of the others go into each fold."""
    known = looked_at_ids(tasks)
    folds = parts(tasks)
    names: list[list[str]] = [[] for _ in range(FOLDS)]
    projects: dict[str, list[int]] = {}
    for task in tasks:
        fold = folds[task.id]
        if fold is None:
            continue
        names[fold].append(task.id)
        if task.project:
            projects.setdefault(task.project, [0] * FOLDS)[fold] += 1
    # A repeat is named with the task it repeats, because the rule alone wouldn't pick it.
    first = {task.request: task.id for task in reversed(tasks) if looked_at(task.id)}
    repeats = {
        task.id: first[task.request]
        for task in tasks
        if task.id in known and not looked_at(task.id)
    }
    seen = {
        "tasks": len(known),
        "sha256": digest(known),
        "ids": [task.id for task in tasks if looked_at(task.id)],
    }
    found: Counts = {
        "tasks": len(tasks),
        "looked_at": seen | ({"repeats": repeats} if repeats else {}),
        "unread": len(tasks) - len(known),
        "folds": [{"tasks": len(fold), "sha256": digest(fold)} for fold in names],
    }
    return found | ({"projects": dict(sorted(projects.items()))} if projects else {})


def _unique(names: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(names))


NO_ISSUES = ("gaia", "commit0")
"""What the index has besides issues of projects: research questions and whole libraries."""
NO_TASK = "component_scores"
"""One row of the index. The program that made it took this heading in a report for a task."""


def openhands(path: Path) -> Counts:
    """Rows and gaps of each model in each kind of work of the OpenHands Index."""
    table = veil.states(
        path,
        ["benchmark", "language_model", "instance_id"],
        marks=["resolved"],
        amounts=["cost"],
    )
    rows = [row for row in table.to_pylist() if row["instance_id"] != NO_TASK]
    flat = veil.flat(path, "cost")
    found: Counts = {}
    for kind in _unique(row["benchmark"] for row in rows):
        ours = [row for row in rows if row["benchmark"] == kind]
        set_ups: Counts = {}
        for name in _unique(row["language_model"] for row in ours):
            runs = [row for row in ours if row["language_model"] == name]
            marks = Counter(row["resolved"] for row in runs)
            costs = Counter(row["cost"] for row in runs)
            set_ups[name] = {
                "rows": len(runs),
                "repeats": len(runs) - len({row["instance_id"] for row in runs}),
                "no_mark": marks["missing"],
                "no_cost": costs["missing"],
                "zero_cost": costs["zero"],
                # These are among the missing ones.
                "flat_cost": flat.get((name, kind), 0),
            }
        names = _unique(row["instance_id"] for row in ours)
        tasks = [alone(name) for name in names] if kind in NO_ISSUES else issues(names)
        found[kind] = {"rows": len(ours), "set_ups": set_ups} | split(tasks)
    return found


def rebench(paths: Iterable[Path]) -> Counts:
    """Rows and gaps of each set-up in each part of the SWE-rebench runs. A part is a folder."""
    names = ["agent_config_id", "canonical_model", "scaffold", "reasoning_effort", "run_index"]
    runs: dict[str, dict[str, list[veil.Trace]]] = {}
    for path in paths:
        part = runs.setdefault(path.parent.name, {})
        for run in veil.traces(path, names, known=()):
            part.setdefault(run.names["agent_config_id"], []).append(run)
    found: Counts = {}
    for part_name, by_name in sorted(runs.items()):
        set_ups: Counts = {}
        for name, ours in sorted(by_name.items()):
            about = ours[0].names
            gaps = {
                what: sum(run.usage.get(what, "missing") != "present" for run in ours)
                for what in AMOUNTS
            }
            set_ups[name] = {
                "model": about["canonical_model"],
                "program": about["scaffold"],
                "effort": about["reasoning_effort"],
                "rows": len(ours),
                "tasks": len({run.task for run in ours}),
                "repeats": len(ours) - len({(run.task, run.names["run_index"]) for run in ours}),
                "no_mark": sum(run.mark == "missing" for run in ours),
                "failed": sum(run.failed for run in ours),
                "gaps": {what: n for what, n in gaps.items() if n},
            }
        tasks = sorted({run.task for ours in by_name.values() for run in ours})
        rows = sum(len(ours) for ours in by_name.values())
        found[part_name] = {"rows": rows, "set_ups": set_ups} | split(issues(tasks))
    return found


KINDS = ("live", "multi_turn")
"""Real users' requests for a tool, and conversations with several requests."""


def _of(kind: str, by_category: Mapping[str, Sequence[Task]]) -> dict[str, Sequence[Task]]:
    return {name: found for name, found in by_category.items() if name.startswith(kind)}


def _needs(asked: Mapping[str, Sequence[Task]]) -> Counts:
    """How many of the users' requests need a call and how many need none, also in each fold."""
    folds = parts([task for part in asked.values() for task in part])
    found: Counts = {}
    for name, wanted in (("needs_call", True), ("needs_none", False)):
        ours = {
            category: [folds[task.id] for task in part if needs_call(task.id) is wanted]
            for category, part in asked.items()
        }
        where = Counter(fold for part in ours.values() for fold in part)
        found[name] = {
            "categories": [category for category, part in ours.items() if part],
            "tasks": where.total(),
            "looked_at": where[None],
            "unread": where.total() - where[None],
            "folds": [where[fold] for fold in range(FOLDS)],
        }
    return found


def bfcl_requests(asked: Mapping[str, Sequence[Task]]) -> Counts:
    """How the tool requests are split, per kind, and how many there are of each category."""
    found: Counts = {}
    for kind in KINDS:
        ours = _of(kind, asked)
        if not ours:
            continue
        everything = [task for part in ours.values() for task in part]
        known = looked_at_ids(everything)
        categories = {
            name: {
                "tasks": len(part),
                "looked_at": sum(task.id in known for task in part),
                "unread": sum(task.id not in known for task in part),
            }
            for name, part in ours.items()
        }
        needs = _needs(ours) if kind == "live" else {}
        found[kind] = {"categories": categories} | needs | split(everything)
    return found


def _no_tokens(row: veil.Answer) -> bool:
    """Whether its tokens weren't written down. A failed call has none, which is counted apart."""
    told = row.states["tokens_in"] == "present" and row.states["tokens_out"] != "missing"
    return row.answer != "error" and not told


def bfcl_day(
    runs: Sequence[RunFile],
    read: Callable[[RunFile], bytes],
    asked: Mapping[str, Sequence[Task]],
) -> Counts:
    """How many set-ups have an answer, token counts and a mark for every request on one day.

    What is missing is added up over all set-ups. One with a large gap is also named.
    """
    gaps: dict[tuple[str, str], Counter[str]] = {}
    files = {(run.part, run.set_up, run.category): run for run in runs}
    for name in _unique(run.set_up for run in runs):
        for category, part in asked.items():
            kind = next(kind for kind in KINDS if category.startswith(kind))
            result = files.get(("result", name, category))
            score = files.get(("score", name, category))
            gap = gaps.setdefault((kind, name), Counter())
            wanted = {task.id for task in part}
            rows = list(veil.answers(read(result).splitlines(), known=())) if result else []
            answered = {row.task for row in rows}
            marked = veil.failures(read(score).splitlines(), known=())[0] if score else 0
            gap["files"] += (result is not None) + (score is not None)
            gap["no_answer"] += len(wanted - answered)
            gap["not_asked"] += len(answered - wanted)
            gap["repeats"] += len(rows) - len(answered)
            gap["failed"] += sum(row.answer == "error" for row in rows)
            gap["no_tokens"] += sum(map(_no_tokens, rows))
            gap["no_mark"] += max(0, len(answered) - marked)
    found: Counts = {}
    for kind in KINDS:
        ours = {name: gap for (its, name), gap in gaps.items() if its == kind and gap.pop("files")}
        left = {name: {what: n for what, n in gap.items() if n} for name, gap in ours.items()}
        limit = sum(map(len, _of(kind, asked).values())) / LARGE
        found[kind] = {
            "set_ups": len(ours),
            "complete": sum(not gap for gap in left.values()),
            "gaps": dict(sum((Counter(gap) for gap in left.values()), Counter[str]())),
            "large_gaps": {
                name: gap for name, gap in left.items() if any(n > limit for n in gap.values())
            },
        }
    return found


def asked(folder: Path, names: Iterable[str] = sources.REQUESTS) -> dict[str, list[Task]]:
    """The pinned tool requests by category, from the downloaded files."""
    found = {}
    for name in names:
        for pin in sources.files(name):
            lines = sources.checked(pin, folder, name).read_text(encoding="utf-8")
            rows = [json.loads(line) for line in lines.splitlines() if line.strip()]
            category = Path(pin.file).stem
            talk = category.startswith("multi_turn")
            found[category] = (conversation if talk else requests)(rows)
    return found


def count(name: str, folder: Path, day: str = "") -> Counts:
    """Count one downloaded collection, or one day of the answers to the tool requests."""
    if name in sources.REQUESTS:
        return bfcl_requests(asked(folder, [name]))
    if name == "bfcl":
        repository = folder / "bfcl.git"
        runs = sources.day_files(sources.archive(), day, repository)
        return bfcl_day(runs, lambda run: sources.read(repository, run), asked(folder))
    paths = [sources.checked(pin, folder, name) for pin in sources.files(name)]
    return openhands(paths[0]) if name == "openhands" else rebench(paths)


def _sizes(entry: Counts, known: int, folds: Iterable[int]) -> str:
    unread = f"{entry['unread']} unread ({' '.join(map(str, folds))})"
    return f" {entry['tasks']} tasks, {known} looked at, {unread}"


def summary(name: str, counts: Counts) -> list[str]:
    """What the command shows: how many tasks are read and unread, and how many rows have a gap."""
    lines = []
    for kind, entry in counts.items():
        line = f"{name} {kind}:"
        if "tasks" in entry:
            folds = [fold["tasks"] for fold in entry["folds"]]
            line += _sizes(entry, entry["looked_at"]["tasks"], folds)
        if isinstance(entry.get("set_ups"), dict):
            gaps = Counter[str]()
            for set_up in entry["set_ups"].values():
                told = {f"without {what}": n for what, n in set_up.get("gaps", {}).items()}
                gaps.update({what: n for what, n in (set_up | told).items() if type(n) is int})
            # Failed runs would sound like unsolved tasks.
            gaps["technical errors"] = gaps.pop("failed", 0)
            shown = [f"{n} {what}" for what, n in gaps.items() if n and what != "tasks"]
            line += f"; {len(entry['set_ups'])} set-ups, {', '.join(shown)}"
        elif "complete" in entry:
            line += f" {entry['set_ups']} set-ups, {entry['complete']} without a gap"
            line += f", {len(entry['large_gaps'])} with a large one"
        lines.append(line)
        for need in ("needs_call", "needs_none"):
            if part := entry.get(need):
                lines.append(
                    f"{name} {kind} {need}:" + _sizes(part, part["looked_at"], part["folds"])
                )
    return lines


def _difference(old: Any, new: Any, where: str) -> str:
    """The first place where two counts differ."""
    if isinstance(old, dict) and isinstance(new, dict):
        for name in [*old, *new]:
            if old.get(name) != new.get(name):
                return _difference(old.get(name), new.get(name), f"{where}/{name}")
    return where


def record(name: str, counts: Counts, lock: Path) -> str:
    """Write a count into the lock file, or compare it with the one that is there.

    `name` is a path such as bfcl/2025-01-18. Anything that could be a share of solved tasks or
    a sum of money is refused before it reaches the file.
    """
    veil.only_counts(counts, name)
    entry = json.loads(lock.read_text(encoding="utf-8"))
    *folders, last = name.split("/")
    place = entry.setdefault("counts", {})
    for folder in folders:
        place = place.setdefault(folder, {})
    if last in place:
        if place[last] != counts:
            raise CountChanged(f"{_difference(place[last], counts, name)} isn't as recorded")
        return "as recorded"
    place[last] = counts
    ordered = dict(sorted(place.items()))
    place.clear()
    place.update(ordered)
    lock.write_text(render(entry), encoding="utf-8")
    return "written"


def render(entry: Counts) -> str:
    return json.dumps(entry, indent=1, ensure_ascii=False) + "\n"

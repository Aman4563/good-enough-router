"""Which tasks have been looked at, which repeat each other, and in which fold the rest go."""

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

FOLDS = 5
LOOKED_AT = 5
"""One task in this many has been looked at."""
ISSUE = re.compile(r"(.+?)__(.+)-\d+(?:_interface)?")
"""An issue is called owner__project-number, some with a word that its interface is described."""


@dataclass(frozen=True)
class Task:
    """One task of a source, without anything about how a model did on it."""

    id: str
    """The source's own name for it."""
    request: str
    """Text and tools. Two tasks with the same request are the same task twice."""
    group: str
    """Tasks of one group always go into the same fold."""
    project: str
    """The repository an issue comes from, if it comes from one."""


def _number(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest(), 16)


def looked_at(name: str) -> bool:
    """Whether results on this task were looked at while the study was planned."""
    return _number(name) % LOOKED_AT == 0


def fold_of(group: str) -> int:
    return _number(f"fold:{group}") % FOLDS


def digest(names: Iterable[str]) -> str:
    """One SHA-256 for a list of ids, whatever their order."""
    return hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()


def _text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def alone(name: str, project: str = "") -> Task:
    """A task that is known by its id and has nothing to do with the others."""
    return Task(id=name, request=name, group=name, project=project)


def issues(names: Iterable[str]) -> list[Task]:
    """Issues with their projects. An id that doesn't name a project stops the program."""
    found = {name: ISSUE.fullmatch(name) for name in names}
    if odd := [name for name, match in found.items() if not match]:
        raise ValueError(f"nobody can tell the project of: {', '.join(odd)}")
    return [alone(name, f"{match[1]}/{match[2]}") for name, match in found.items() if match]


def issue(name: str) -> Task:
    return issues([name])[0]


def needs_call(name: str) -> bool:
    """Whether a user's request with this id needs a tool to be called.

    The leaderboard has one category of requests that none of the tools fits. There every call is
    marked wrong, elsewhere a missing one is. So the two are different kinds of work.
    """
    return not name.startswith("live_irrelevance_")


def requests(rows: Sequence[Mapping[str, Any]]) -> list[Task]:
    """Requests with a list of tools. Those whose tools have the same names share a fold.

    How a request goes depends on its tools, so requests on the same ones aren't separate evidence.
    Only the names count, because the same tool is often described in other words. A tool that also
    stands in another set of names isn't kept apart.
    """
    return [
        Task(
            id=row["id"],
            request=_text([row["question"], row["function"]]),
            group=_text(sorted({tool["name"] for tool in row["function"]})),
            project="",
        )
        for row in rows
    ]


def conversation(rows: Sequence[Mapping[str, Any]]) -> list[Task]:
    """Conversations. The four kinds of one scenario are nearly the same, so they share a fold."""
    asked = ("question", "involved_classes", "excluded_function", "missed_function")
    return [
        Task(
            id=row["id"],
            request=_text([row.get(name) for name in asked]),
            group=f"multi_turn_{row['id'].rpartition('_')[2]}",
            project="",
        )
        for row in rows
    ]


def looked_at_ids(tasks: Iterable[Task]) -> set[str]:
    """The tasks the rule picks, and exact repeats of them."""
    tasks = list(tasks)
    known = {task.request for task in tasks if looked_at(task.id)}
    return {task.id for task in tasks if task.request in known}


def parts(tasks: Iterable[Task]) -> dict[str, int | None]:
    """The fold of every unread task, and None for those that have been looked at."""
    tasks = list(tasks)
    known = looked_at_ids(tasks)
    sizes: dict[str, int] = {}
    for task in tasks:
        sizes[task.group] = sizes.get(task.group, 0) + 1
    return {
        # A task that shares nothing with another goes by its id, which is easier to check.
        task.id: None
        if task.id in known
        else fold_of(task.group if sizes[task.group] > 1 else task.id)
        for task in tasks
    }

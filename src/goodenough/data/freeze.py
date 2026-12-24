"""Choosing the train, dev and test items once, and rebuilding exactly those ever after.

data.lock.json holds row numbers, hashes and counts, and no text. An item is rebuilt from the
downloaded source and compared with its hash each time it is loaded.
"""

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, get_args

import pyarrow.compute as pc
import pyarrow.parquet as pq

from goodenough.data import code, extract, ood, qa
from goodenough.data.common import SEED, Draft, Pool, rank
from goodenough.data.fetch import CACHE, ROOT, SOURCES, Source, checked
from goodenough.data.reference import LOG, Log
from goodenough.grade import GRADER_ERROR
from goodenough.grade.code import REASONS
from goodenough.model import Item, Split, Workload

LOCK = ROOT / "data.lock.json"
SIZES: dict[Split, int] = {"train": 120, "dev": 80, "test": 250}
OOD_SIZE = 200
ABSENT = 4
"""One extraction item in this many has no such clause in its window."""

FAILURES = (REASONS - {"passed"}) | {"too_much_output", "not_python", "unstable", GRADER_ERROR}
FAILURES |= {"tests_never_stop_a_patch"}
"""Every way a reference solution can be dropped. All are listed in the lock file, zeros too."""

Lock = dict[str, Any]


class NotFrozen(RuntimeError):
    """What was built now isn't what the lock file says."""


@dataclass(frozen=True)
class Frozen:
    lock: Lock
    items: dict[Workload, dict[Split, list[Item]]]


def _rows(
    name: str, folder: Path, pins: Mapping[str, Source], only: Mapping[str, Sequence[str]] = {}
) -> list[dict[str, Any]]:
    """The rows of a source, or only those with certain values in a column, to save memory."""
    path = checked(pins[name], folder)
    if path.suffix == ".json":
        rows: list[dict[str, Any]] = json.loads(path.read_bytes())["data"]
        return rows
    table = pq.read_table(path)
    for column, values in only.items():
        table = table.filter(pc.field(column).isin(values))
    return list(table.to_pylist())


def _sha256(value: object) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def item_hash(item: Item) -> str:
    return _sha256(item.model_dump())


def _item(workload: Workload, split: Split, draft: Draft) -> Item:
    row = draft.source_row
    if workload == "code":
        name = row.rpartition("/")[2]
    elif workload == "extract":
        number, clause, _ = row.split("/")
        name = f"{number}-{clause.lower().replace(' ', '-')}"
    else:
        name = row
    return Item(
        id=f"{workload}-{name}",
        workload=workload,
        split=split,
        source_row=row,
        router_text=draft.router_text,
        body=draft.body,
        gold=draft.gold,
    )


def _draw[T: (Draft, extract.Pair)](
    name: str, rows: Sequence[T], sizes: Mapping[Split, int]
) -> dict[Split, list[T]]:
    """Put the rows in a fixed random order and cut it into splits.

    Each split keeps that order, so the first items of a split are a random sample of it.
    """
    needed = sum(sizes.values())
    if len(rows) < needed:
        raise ValueError(f"{name}: {len(rows)} eligible rows, {needed} needed")
    order = sorted(rows, key=lambda row: rank("order", name, row.source_row))
    found: dict[Split, list[T]] = {}
    at = 0
    for split, size in sizes.items():
        found[split] = order[at : at + size]
        at += size
    return found


def _draw_groups(
    name: str, rows: Sequence[extract.Pair], group_of: Mapping[str, int], sizes: Mapping[Split, int]
) -> dict[Split, list[extract.Pair]]:
    """Like `_draw`, but each group of rows is in one split.

    Groups come in a fixed random order. Each goes to the first split with room for all of it, and
    is left out if none has.
    """
    members: dict[int, list[extract.Pair]] = {}
    for row in rows:
        members.setdefault(group_of[row.source_row], []).append(row)
    found: dict[Split, list[extract.Pair]] = {split: [] for split in sizes}
    for group in sorted(members, key=lambda group: rank("group", name, group)):
        for split, size in sizes.items():
            if len(found[split]) + len(members[group]) <= size:
                found[split] += members[group]
                break
    if any(len(found[split]) < size for split, size in sizes.items()):
        raise ValueError(f"{name}: {len(rows)} eligible rows don't fill the splits by whole groups")
    return {
        split: sorted(chosen, key=lambda row: rank("order", name, row.source_row))
        for split, chosen in found.items()
    }


def _one_of_each(pairs: Sequence[extract.Pair]) -> list[Draft]:
    """The window without the clause for a random quarter of the contracts."""
    order = sorted(pairs, key=lambda pair: rank("absent", pair.source_row))
    absent = {pair.source_row for pair in order[: len(pairs) // ABSENT]}
    return [pair.absent if pair.source_row in absent else pair.present for pair in pairs]


def _entry(
    pool: Pool[Any], eligible: int, rejected: Counter[str], items: Mapping[Split, list[Item]]
) -> Lock:
    return {
        "rows": pool.rows,
        "eligible": eligible,
        "rejected": dict(sorted(rejected.items())),
        "splits": {
            split: {
                "count": len(found),
                "sha256": _split_hash(map(item_hash, found)),
                "items": [
                    {"id": item.id, "source_row": item.source_row, "sha256": item_hash(item)}
                    for item in found
                ],
            }
            for split, found in items.items()
        },
    }


def _split_hash(hashes: Iterable[str]) -> str:
    return _sha256(list(hashes))


def candidates(folder: Path = CACHE, pins: Mapping[str, Source] = SOURCES) -> list[Draft]:
    """The problems whose reference solution has to be run before `freeze`."""
    return code.choose(_rows("bigcodebench", folder, pins)).items


def freeze(
    folder: Path,
    pins: Mapping[str, Source],
    verdicts: Mapping[str, str],
    box: str,
    *,
    sizes: Mapping[Split, int] = SIZES,
    ood_size: int = OOD_SIZE,
) -> Frozen:
    """Build every split.

    `verdicts` says how each problem's reference solution did, and `box` in which container.
    """
    lock: Lock = {
        "seed": SEED,
        "sources": {name: pins[name].model_dump() for name in sorted(pins)},
        "workloads": {},
    }
    built: dict[Workload, dict[Split, list[Item]]] = {}

    def add(
        workload: Workload,
        pool: Pool[Any],
        eligible: int,
        drawn: Mapping[Split, list[Draft]],
        **more: object,
    ) -> None:
        built[workload] = {
            split: [_item(workload, split, draft) for draft in drafts]
            for split, drafts in drawn.items()
        }
        entry = _entry(pool, eligible, pool.rejected, built[workload])
        lock["workloads"][workload] = {**entry, **more}

    questions = qa.choose(_rows("hotpotqa", folder, pins))
    add("qa", questions, len(questions.items), _draw("qa", questions.items, sizes))

    problem_rows = _rows("bigcodebench", folder, pins)
    problems = code.choose(problem_rows)
    tried = len(problems.items)
    dropped: dict[str, list[str]] = {}
    passed = []
    for draft in problems.items:
        if draft.source_row not in verdicts:
            raise ValueError(f"{draft.source_row}: its reference solution hasn't been checked")
        reason = verdicts[draft.source_row]
        if reason == "tampered" and code.never_stops_a_patch(str(draft.gold["tests"])):
            reason = "tests_never_stop_a_patch"
        if reason == "passed":
            passed.append(draft)
        else:
            dropped.setdefault(reason, []).append(draft.source_row)
            problems.rejected[f"reference_{reason}"] += 1
    bodies = {row["task_id"]: row["canonical_solution"] for row in problem_rows}
    copies = code.near_duplicates(
        [draft.body for draft in passed], [bodies[draft.source_row] for draft in passed]
    )
    different = [draft for i, draft in enumerate(passed) if i not in copies]
    if copies:
        problems.rejected["near_duplicate"] = len(copies)
    add(
        "code",
        problems,
        len(different),
        _draw("code", different, sizes),
        reference_check={
            "problems": tried,
            "box": box,
            "outcomes": {
                "passed": len(passed),
                **{
                    reason: len(dropped.get(reason, ())) for reason in sorted({*FAILURES, *dropped})
                },
            },
            "rejected_rows": dict(sorted(dropped.items())),
            "tests_never_stop_a_patch": {
                "all_problems": sum(code.never_stops_a_patch(r["test"]) for r in problem_rows),
                "problems_run": sum(
                    code.never_stops_a_patch(str(d.gold["tests"])) for d in problems.items
                ),
            },
        },
    )

    contract_rows = _rows("cuad", folder, pins)
    contracts = extract.choose(contract_rows)
    group_of = {str(row): group for row, group in enumerate(extract.groups(contract_rows))}
    pairs = _draw_groups("extract", contracts.items, group_of, sizes)
    counts: dict[str, int] = {"eligible": len({group_of[p.source_row] for p in contracts.items})}
    counts |= {
        split: len({group_of[p.source_row] for p in found}) for split, found in pairs.items()
    }
    drafts = {split: _one_of_each(found) for split, found in pairs.items()}
    add(
        "extract",
        contracts,
        len(contracts.items),
        drafts,
        groups=counts,
        absent={split: sum(not d.gold["spans"] for d in found) for split, found in drafts.items()},
        clauses={
            split: dict(sorted(Counter(str(d.gold["clause"]) for d in found).items()))
            for split, found in drafts.items()
        },
    )

    prompts = ood.choose(_rows("oasst2", folder, pins))
    chosen = _draw("ood", prompts.items, {"test": ood_size})["test"]
    lock["ood"] = {
        "rows": prompts.rows,
        "eligible": len(prompts.items),
        "rejected": dict(sorted(prompts.rejected.items())),
        "count": len(chosen),
        "sha256": _sha256([draft.body for draft in chosen]),
    }
    return Frozen(lock, built)


def _verdicts(lock: Lock, problems: Sequence[Draft]) -> dict[str, str]:
    """What the lock file says about each problem's reference solution, as the box put it."""
    # A problem that was refused for its tests is recognised again from its tests.
    reasons = {
        row: "tampered" if reason == "tests_never_stop_a_patch" else reason
        for reason, rows in lock["workloads"]["code"]["reference_check"]["rejected_rows"].items()
        for row in rows
    }
    return {draft.source_row: reasons.get(draft.source_row, "passed") for draft in problems}


def rebuild(folder: Path, lock: Lock) -> Lock:
    """Do all of it again with the verdicts that the lock file holds, so without Docker."""
    pins = _pins(lock)
    box = lock["workloads"]["code"]["reference_check"]["box"]
    verdicts = _verdicts(lock, candidates(folder, pins))
    splits = lock["workloads"]["qa"]["splits"]
    sizes = {split: splits[split]["count"] for split in get_args(Split)}
    return freeze(folder, pins, verdicts, box, sizes=sizes, ood_size=lock["ood"]["count"]).lock


def verify(folder: Path, lock: Lock, log_path: Path = LOG) -> str:
    """Compare the lock file with a new build, and its verdicts with the log of the runs.

    A build can't tell whether a verdict is true, because it takes the verdicts from the lock file.
    Only the log can, and it exists only where the reference solutions were run. Raises `NotFrozen`
    if anything differs. Returns a sentence about what the verdicts were compared with.
    """
    if rebuild(folder, lock) != lock:
        raise NotFrozen("The prompts chosen now differ from data.lock.json.")
    if not log_path.exists():
        return "Verdicts on the reference solutions: not compared, because this machine has no log."
    check = lock["workloads"]["code"]["reference_check"]
    problems = candidates(folder, _pins(lock))
    logged = Log(log_path, check["box"]).verdicts(problems)
    if not logged:
        raise NotFrozen(f"the log has no runs in the box that data.lock.json names, {check['box']}")
    claimed = _verdicts(lock, problems)
    wrong = [row for row, reason in claimed.items() if logged.get(row) != reason]
    if wrong:
        raise NotFrozen(f"the log of the runs has other verdicts for {', '.join(wrong)}")
    return f"Verdicts on the reference solutions: the same as in the log, {len(problems)} problems."


def save(lock: Lock, path: Path = LOCK) -> None:
    """Write the lock file, or check that it already says the same. It is never replaced."""
    text = json.dumps(lock, indent=1, ensure_ascii=False) + "\n"
    if not path.exists():
        path.write_text(text, encoding="utf-8")
    elif path.read_text(encoding="utf-8") != text:
        raise NotFrozen(f"{path.name} says something else. The splits are frozen, so it was kept.")


def read_lock(path: Path = LOCK) -> Lock:
    lock: Lock = json.loads(path.read_text(encoding="utf-8"))
    return lock


def _pins(lock: Lock) -> dict[str, Source]:
    return {name: Source.model_validate(pin) for name, pin in lock["sources"].items()}


def _drafts(
    workload: Workload, names: Sequence[str], folder: Path, pins: Mapping[str, Source]
) -> list[Draft]:
    """Build the items of certain source rows, as named in the lock file."""
    if workload == "extract":
        contracts = _rows("cuad", folder, pins)
        parts = [name.split("/") for name in names]
        return [
            extract.make(extract.read(int(row), contracts[int(row)]), clause, int(start))
            for row, clause, start in parts
        ]
    if workload == "qa":
        questions = _rows("hotpotqa", folder, pins, {"id": names})
        found = {row["id"]: qa.make(row) for row in questions}
    else:
        problems = _rows("bigcodebench", folder, pins, {"task_id": names})
        found = {row["task_id"]: code.make(row) for row in problems}
    return [found[name] for name in names]


def load_items(
    workload: Workload, split: Split, *, folder: Path = CACHE, lock: Lock | None = None
) -> list[Item]:
    """The items of one split, in their fixed order.

    Raises `SourceChanged` if the download isn't the pinned file, and `NotFrozen` if an item isn't
    the one that was frozen.
    """
    lock = read_lock() if lock is None else lock
    entry = lock["workloads"][workload]["splits"][split]
    names = [line["source_row"] for line in entry["items"]]
    drafts = _drafts(workload, names, folder, _pins(lock))
    items = [_item(workload, split, draft) for draft in drafts]
    for item, line in zip(items, entry["items"], strict=True):
        if item.id != line["id"] or item_hash(item) != line["sha256"]:
            raise NotFrozen(f"{workload} {split}: {line['id']} isn't the item that was frozen")
    if _split_hash(line["sha256"] for line in entry["items"]) != entry["sha256"]:
        raise NotFrozen(f"{workload} {split}: the list of items isn't the one that was frozen")
    return items


def load_ood(*, folder: Path = CACHE, lock: Lock | None = None) -> list[str]:
    """The chat prompts used as unfamiliar input. They are never published."""
    lock = read_lock() if lock is None else lock
    entry = lock["ood"]
    prompts = ood.choose(_rows("oasst2", folder, _pins(lock)))
    texts = [d.body for d in _draw("ood", prompts.items, {"test": entry["count"]})["test"]]
    if _sha256(texts) != entry["sha256"]:
        raise NotFrozen("the unfamiliar input isn't what was frozen")
    return texts

"""Splitting, the lock file, and refusing data that changed."""

import json
from pathlib import Path
from typing import Any

import pytest
from source_rows import contract, problem, question, write_sources

from goodenough.data import freeze as frozen
from goodenough.data.fetch import Source, SourceChanged
from goodenough.data.freeze import Frozen, NotFrozen, freeze, load_items, load_ood
from goodenough.data.reference import Log, Run
from goodenough.model import Item, Split, Workload

SIZES: dict[Split, int] = {"train": 8, "dev": 4, "test": 12}
WORKLOADS: tuple[Workload, ...] = ("qa", "code", "extract")
SPLITS: tuple[Split, ...] = ("train", "dev", "test")


@pytest.fixture
def pins(tmp_path: Path) -> dict[str, Source]:
    return write_sources(tmp_path)


def build(folder: Path, pins: dict[str, Source], verdicts: dict[str, str] | None = None) -> Frozen:
    passed = {f"BigCodeBench/{n}": "passed" for n in range(30)}
    return freeze(folder, pins, passed | (verdicts or {}), "box 1", sizes=SIZES, ood_size=10)


def every(folder: Path, lock: dict[str, Any], workload: Workload) -> dict[Split, list[Item]]:
    return {split: load_items(workload, split, folder=folder, lock=lock) for split in SPLITS}


def test_splits_are_disjoint_and_sized(tmp_path: Path, pins: dict[str, Source]) -> None:
    lock = build(tmp_path, pins).lock
    for workload in WORKLOADS:
        splits = every(tmp_path, lock, workload)
        assert {split: len(items) for split, items in splits.items()} == SIZES
        items = [item for found in splits.values() for item in found]
        assert len({item.id for item in items}) == len(items)
        assert len({item.body for item in items}) == len(items)
        assert all(item.split == split for split, found in splits.items() for item in found)
        assert all(item.workload == workload for item in items)
    assert len(load_ood(folder=tmp_path, lock=lock)) == 10


def test_order_is_not_the_order_of_the_source(tmp_path: Path, pins: dict[str, Source]) -> None:
    rows = [
        i.source_row
        for i in load_items("qa", "test", folder=tmp_path, lock=build(tmp_path, pins).lock)
    ]
    assert rows != sorted(rows)


def test_one_item_per_contract(tmp_path: Path, pins: dict[str, Source]) -> None:
    splits = every(tmp_path, build(tmp_path, pins).lock, "extract")
    contracts = [item.source_row.split("/")[0] for items in splits.values() for item in items]
    assert len(set(contracts)) == sum(SIZES.values())
    for split, items in splits.items():
        assert sum(not item.gold["spans"] for item in items) == SIZES[split] // 4


def test_a_filer_is_never_in_two_splits(tmp_path: Path) -> None:
    names = {n: f"Filer {n // 4}" for n in range(16)}
    rows = [contract(n, filer=names.get(n, "")) for n in range(30)]
    lock = build(tmp_path, write_sources(tmp_path, contracts=rows)).lock
    where: dict[str, set[str]] = {}
    for split, items in every(tmp_path, lock, "extract").items():
        assert len(items) == SIZES[split]
        for item in items:
            row = int(item.source_row.split("/")[0])
            where.setdefault(names.get(row, str(row)), set()).add(split)
    assert all(len(splits) == 1 for splits in where.values())
    assert lock["workloads"]["extract"]["groups"]["eligible"] == 4 + 14


def test_problems_with_the_same_solution_count_once(tmp_path: Path) -> None:
    rows = [problem(n) for n in range(30)]
    rows[10]["canonical_solution"] = rows[3]["canonical_solution"]
    lock = build(tmp_path, write_sources(tmp_path, problems=rows)).lock
    assert lock["workloads"]["code"]["rejected"] == {"near_duplicate": 1}


def test_freeze_is_deterministic(tmp_path: Path) -> None:
    rows = [question(n) for n in range(30)]
    first = write_sources(tmp_path / "a", questions=rows)
    second = write_sources(tmp_path / "b", questions=rows)
    assert build(tmp_path / "a", first).lock == build(tmp_path / "b", second).lock


def test_a_dropped_problem_leaves_the_others_in_order(
    tmp_path: Path, pins: dict[str, Source]
) -> None:
    def rows(lock: dict[str, Any]) -> list[str]:
        return [i.source_row for s in every(tmp_path, lock, "code").values() for i in s]

    before = rows(build(tmp_path, pins).lock)
    after = rows(build(tmp_path, pins, {before[3]: "timeout"}).lock)
    assert before[3] not in after
    assert [*before[:3], *before[4:]] == after[:-1]


def test_changed_source_is_refused(tmp_path: Path, pins: dict[str, Source]) -> None:
    lock = build(tmp_path, pins).lock
    for name, workload in (("cuad", "extract"), ("hotpotqa", "qa"), ("bigcodebench", "code")):
        path = tmp_path / pins[name].file
        content = bytearray(path.read_bytes())
        content[len(content) // 2] ^= 1
        path.write_bytes(content)
        with pytest.raises(SourceChanged, match=pins[name].file):
            build(tmp_path, pins)
        with pytest.raises(SourceChanged, match=pins[name].file):
            load_items(workload, "dev", folder=tmp_path, lock=lock)  # type: ignore[arg-type]
        content[len(content) // 2] ^= 1
        path.write_bytes(content)


def test_missing_source_says_how_to_get_it(tmp_path: Path, pins: dict[str, Source]) -> None:
    (tmp_path / "cuad.json").unlink()
    with pytest.raises(FileNotFoundError, match="goodenough data fetch"):
        build(tmp_path, pins)


def test_an_item_that_differs_from_the_lock_is_refused(
    tmp_path: Path, pins: dict[str, Source]
) -> None:
    lock = json.loads(json.dumps(build(tmp_path, pins).lock))
    lock["workloads"]["qa"]["splits"]["dev"]["items"][1]["sha256"] = "0" * 64
    with pytest.raises(NotFrozen, match=r"qa dev"):
        load_items("qa", "dev", folder=tmp_path, lock=lock)
    lock = json.loads(json.dumps(build(tmp_path, pins).lock))
    lock["workloads"]["qa"]["splits"]["dev"]["items"].reverse()
    with pytest.raises(NotFrozen, match=r"qa dev"):
        load_items("qa", "dev", folder=tmp_path, lock=lock)
    lock["ood"]["sha256"] = "0" * 64
    with pytest.raises(NotFrozen, match="unfamiliar"):
        load_ood(folder=tmp_path, lock=lock)


def test_too_few_rows_is_an_error(tmp_path: Path) -> None:
    pins = write_sources(tmp_path, questions=[question(n) for n in range(5)])
    with pytest.raises(ValueError, match="qa: 5 eligible rows, 24 needed"):
        build(tmp_path, pins)


def test_a_problem_without_a_verdict_is_an_error(tmp_path: Path, pins: dict[str, Source]) -> None:
    with pytest.raises(ValueError, match="BigCodeBench/0"):
        freeze(tmp_path, pins, {}, "box 1", sizes=SIZES, ood_size=10)


def test_counts_add_up_and_hold_no_text(tmp_path: Path) -> None:
    pins = write_sources(
        tmp_path,
        problems=[*(problem(n) for n in range(30)), problem(30, libs="['scipy']")],
        contracts=[*(contract(n) for n in range(30)), contract(7)],
    )
    lock = build(tmp_path, pins, {"BigCodeBench/4": "timeout", "BigCodeBench/9": "tampered"}).lock
    found = lock["workloads"]
    for workload in WORKLOADS:
        assert found[workload]["rows"] == found[workload]["eligible"] + sum(
            found[workload]["rejected"].values()
        )
    assert found["code"]["rejected"] == {
        "other_package": 1,
        "reference_tampered": 1,
        "reference_timeout": 1,
    }
    assert found["code"]["reference_check"]["rejected_rows"] == {
        "tampered": ["BigCodeBench/9"],
        "timeout": ["BigCodeBench/4"],
    }
    assert found["code"]["reference_check"]["box"] == "box 1"
    outcomes = found["code"]["reference_check"]["outcomes"]
    assert {reason: count for reason, count in outcomes.items() if count} == {
        "passed": 28,
        "tampered": 1,
        "timeout": 1,
    }
    # Zeros are listed, so that nobody has to wonder whether a refusal was left out.
    assert {"grader_error", "left_running", "crash", "unstable"} <= outcomes.keys()
    assert found["extract"]["rejected"] == {"near_duplicate": 1}
    text = json.dumps(lock)
    for secret in ("mills", "CONTRACT", "governed", "def ", "Add ", "story", "m0001"):
        assert secret not in text


def test_the_lock_can_be_rebuilt_from_its_own_verdicts(
    tmp_path: Path, pins: dict[str, Source]
) -> None:
    lock = build(tmp_path, pins, {"BigCodeBench/4": "timeout"}).lock
    assert frozen.rebuild(tmp_path, lock) == lock


def test_an_existing_lock_is_never_replaced(tmp_path: Path, pins: dict[str, Source]) -> None:
    path = tmp_path / "data.lock.json"
    frozen.save(build(tmp_path, pins).lock, path)
    before = path.read_bytes()
    frozen.save(build(tmp_path, pins).lock, path)
    with pytest.raises(NotFrozen, match=r"data\.lock\.json"):
        frozen.save(build(tmp_path, pins, {"BigCodeBench/4": "timeout"}).lock, path)
    assert path.read_bytes() == before


def test_near_duplicate_problems_count_once(tmp_path: Path) -> None:
    """The later one is dropped, but only if the earlier one can be used."""
    rows = [problem(n) for n in range(30)]
    for copy, original in ((10, 3), (12, 4)):
        rows[copy]["instruct_prompt"] = "Please. " + rows[original]["instruct_prompt"]
    pins = write_sources(tmp_path, problems=rows)
    lock = build(tmp_path, pins, {"BigCodeBench/4": "timeout"}).lock
    code = lock["workloads"]["code"]
    assert code["rejected"] == {"near_duplicate": 1, "reference_timeout": 1}
    assert code["eligible"] == 28
    assert code["reference_check"]["outcomes"]["passed"] == 29
    used = {i.source_row for items in every(tmp_path, lock, "code").values() for i in items}
    assert "BigCodeBench/10" not in used


def logged(folder: Path, pins: dict[str, Source], failed: dict[str, str]) -> Path:
    """A log in which every problem ran twice, and these failed."""
    path = folder / "runs.jsonl"
    log = Log(path, "box 1")
    for draft in frozen.candidates(folder, pins):
        for _ in range(2):
            log.add(draft, Run(failed.get(draft.source_row, "passed"), alone=False))
    return path


def test_check_accepts_what_the_log_says(tmp_path: Path, pins: dict[str, Source]) -> None:
    failed = {"BigCodeBench/4": "wrong_answer", "BigCodeBench/9": "import_error"}
    lock = build(tmp_path, pins, failed).lock
    assert "30 problems" in frozen.verify(tmp_path, lock, logged(tmp_path, pins, failed))


def test_check_says_when_there_is_no_log(tmp_path: Path, pins: dict[str, Source]) -> None:
    note = frozen.verify(tmp_path, build(tmp_path, pins).lock, tmp_path / "none.jsonl")
    assert "not compared" in note


@pytest.mark.parametrize(
    ("claimed", "match"),
    [
        # Each lock is built from the false claim, so all of its counts agree with each other.
        ({"BigCodeBench/4": "wrong_answer", "BigCodeBench/7": "timeout"}, "BigCodeBench/7"),
        ({"BigCodeBench/4": "import_error"}, "BigCodeBench/4"),
        ({}, "BigCodeBench/4"),
    ],
)
def test_check_refuses_verdicts_that_the_log_contradicts(
    tmp_path: Path, pins: dict[str, Source], claimed: dict[str, str], match: str
) -> None:
    path = logged(tmp_path, pins, {"BigCodeBench/4": "wrong_answer"})
    lock = build(tmp_path, pins, claimed).lock
    assert frozen.rebuild(tmp_path, lock) == lock
    with pytest.raises(NotFrozen, match=match):
        frozen.verify(tmp_path, lock, path)


def test_check_refuses_another_box(tmp_path: Path, pins: dict[str, Source]) -> None:
    path = logged(tmp_path, pins, {})
    lock = build(tmp_path, pins).lock
    lock["workloads"]["code"]["reference_check"]["box"] = "box 2"
    with pytest.raises(NotFrozen, match="box 2"):
        frozen.verify(tmp_path, lock, path)


def test_check_refuses_other_choices(tmp_path: Path, pins: dict[str, Source]) -> None:
    lock = build(tmp_path, pins).lock
    lock["workloads"]["qa"]["eligible"] -= 1
    with pytest.raises(NotFrozen, match="differ"):
        frozen.verify(tmp_path, lock, tmp_path / "none.jsonl")

"""The committed lock file, checked without the downloads."""

import re
from typing import Any

import pytest

from goodenough.data.common import SEED, rank
from goodenough.data.fetch import SOURCES
from goodenough.data.freeze import OOD_SIZE, SIZES, read_lock

LOCK = read_lock()


def lines(workload: str) -> list[dict[str, Any]]:
    splits = LOCK["workloads"][workload]["splits"]
    return [line for split in SIZES for line in splits[split]["items"]]


def test_sources_are_the_pinned_ones() -> None:
    assert LOCK["seed"] == SEED
    assert LOCK["sources"] == {name: pin.model_dump() for name, pin in SOURCES.items()}


@pytest.mark.parametrize("workload", ["qa", "code", "extract"])
def test_every_split_has_its_size_and_no_row_is_used_twice(workload: str) -> None:
    entry = LOCK["workloads"][workload]
    assert {split: len(entry["splits"][split]["items"]) for split in SIZES} == SIZES
    assert entry["rows"] == entry["eligible"] + sum(entry["rejected"].values())
    # A contract is one row, whichever clause and window is used.
    rows = [line["source_row"] for line in lines(workload)]
    rows = [row.split("/")[0] for row in rows] if workload == "extract" else rows
    assert len(set(rows)) == sum(SIZES.values())
    for split in SIZES:
        items = [line["source_row"] for line in entry["splits"][split]["items"]]
        items = [row.split("/")[0] for row in items] if workload == "extract" else items
        assert items == sorted(items, key=lambda row: rank("order", workload, row))


def test_no_dropped_problem_is_used() -> None:
    check = LOCK["workloads"]["code"]["reference_check"]
    dropped = {row for rows in check["rejected_rows"].values() for row in rows}
    assert check["outcomes"]["passed"] == check["problems"] - len(dropped)
    assert not dropped & {line["source_row"] for line in lines("code")}


def test_a_quarter_of_the_windows_lack_the_clause() -> None:
    assert LOCK["workloads"]["extract"]["absent"] == {s: n // 4 for s, n in SIZES.items()}


def test_rows_are_named_by_number_and_not_by_text() -> None:
    assert LOCK["ood"]["count"] == OOD_SIZE
    assert "items" not in LOCK["ood"]
    shapes = {
        "qa": r"[0-9a-f]{24}",
        "code": r"BigCodeBench/\d+",
        "extract": r"\d+/[A-Z][A-Za-z -]{5,30}/\d+",
    }
    for workload, shape in shapes.items():
        for line in lines(workload):
            assert set(line) == {"id", "source_row", "sha256"}
            assert re.fullmatch(shape, line["source_row"])
            assert re.fullmatch(r"[0-9a-f]{64}", line["sha256"])

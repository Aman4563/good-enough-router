"""Counting recorded runs without giving away how an unread task went."""

import json
import random
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from recorded_rows import IDS, PLANTED, UNREAD, openhands

from goodenough.runs import count, sources, tasks
from goodenough.runs.sources import RunFile
from goodenough.runs.tasks import FOLDS, digest, issue, looked_at
from goodenough.runs.veil import Hidden


def test_the_count_is_the_same_whatever_the_marks_and_costs_are(tmp_path: Path) -> None:
    found = [
        json.dumps(count.openhands(openhands(tmp_path / f"{seed}.parquet", seed)))
        for seed in range(4)
    ]
    assert len(set(found)) == 1
    assert "7391" not in found[0]


def test_rows_and_gaps_are_counted_per_model_and_kind(tmp_path: Path) -> None:
    found = count.openhands(openhands(tmp_path / "a.parquet", 1, drop=3))
    assert list(found) == ["swe-bench", "swt-bench"]
    none = {"repeats": 0, "no_mark": 0, "no_cost": 0, "zero_cost": 0, "flat_cost": 0}
    assert found["swe-bench"]["set_ups"] == {
        "model-a": none | {"rows": 60, "no_mark": 1, "no_cost": 1, "zero_cost": 1},
        "model-b": none | {"rows": 60},
    }
    assert found["swt-bench"]["set_ups"]["model-b"]["rows"] == 57


def test_one_single_cost_for_all_tasks_is_counted_as_missing_and_named(tmp_path: Path) -> None:
    path = openhands(tmp_path / "a.parquet", 1)
    rows = pq.read_table(path).to_pylist()
    for row in rows:
        if row["language_model"] == "model-a" and row["benchmark"] == "swt-bench":
            row["cost"] = PLANTED
    pq.write_table(pa.Table.from_pylist(rows), path)
    found = count.openhands(path)
    entry = found["swt-bench"]["set_ups"]["model-a"]
    assert (entry["no_cost"], entry["flat_cost"], entry["zero_cost"]) == (60, 60, 0)
    assert found["swe-bench"]["set_ups"]["model-a"]["flat_cost"] == 0
    assert "60 flat_cost" in count.summary("openhands", found)[1]


def test_a_heading_that_the_index_took_for_a_task_is_left_out(tmp_path: Path) -> None:
    path = openhands(tmp_path / "a.parquet", 1)
    before = count.openhands(path)
    rows = pq.read_table(path).to_pylist()
    rows.insert(9, rows[9] | {"instance_id": "component_scores", "resolved": None, "cost": None})
    pq.write_table(pa.Table.from_pylist(rows), path)
    assert count.openhands(path) == before


def test_only_issues_must_belong_to_a_project(tmp_path: Path) -> None:
    path = openhands(tmp_path / "a.parquet", 1)
    rows = pq.read_table(path).to_pylist()
    for row in rows:
        if row["benchmark"] == "swt-bench":
            row |= {"benchmark": "gaia", "instance_id": row["instance_id"].replace("__", " ")}
    pq.write_table(pa.Table.from_pylist(rows), path)
    found = count.openhands(path)
    assert "projects" not in found["gaia"] and found["gaia"]["tasks"] == 60
    rows[0]["instance_id"] = "a library"
    pq.write_table(pa.Table.from_pylist(rows), path)
    with pytest.raises(ValueError, match="a library"):
        count.openhands(path)


def test_a_row_that_comes_twice_is_counted(tmp_path: Path) -> None:
    path = openhands(tmp_path / "a.parquet", 1)
    table = pq.read_table(path)
    pq.write_table(pa.concat_tables([table, table.slice(5, 2)]), path)
    found = count.openhands(path)["swe-bench"]
    assert found["set_ups"]["model-a"]["rows"] == 62
    assert found["set_ups"]["model-a"]["repeats"] == 2
    assert found["tasks"] == 60


def test_the_split_is_recorded_so_that_it_can_be_checked(tmp_path: Path) -> None:
    found = count.openhands(openhands(tmp_path / "a.parquet", 1))["swe-bench"]
    known = [name for name in IDS if looked_at(name)]
    assert found["looked_at"] == {"tasks": len(known), "sha256": digest(known), "ids": known}
    assert found["unread"] == len(UNREAD) == sum(fold["tasks"] for fold in found["folds"])
    assert len(found["folds"]) == FOLDS
    assert sum(found["projects"]["org1/proj1"]) == sum("org1" in name for name in UNREAD)
    assert not set(UNREAD) & set(found["looked_at"]["ids"])


def test_a_split_lists_repeats_apart() -> None:
    known = next(name for name in IDS if looked_at(name))
    twin = issue(UNREAD[0]).__class__(id=UNREAD[0], request=known, group=known, project="")
    found = count.split([issue(known), twin])
    assert found["looked_at"]["ids"] == [known]
    assert found["looked_at"]["repeats"] == {UNREAD[0]: known}
    assert found["looked_at"]["tasks"] == 2
    assert found["unread"] == 0


def splits() -> list[Any]:
    """Every split of tasks in the lock file of this repository, with its place."""
    found = []

    def look(place: str, entry: Any) -> None:
        if isinstance(entry, dict):
            if "looked_at" in entry and isinstance(entry["looked_at"], dict):
                found.append(pytest.param(entry, id=place))
            for name, part in entry.items():
                look(f"{place}/{name}".strip("/"), part)

    look("", sources.read_lock()["counts"])
    return found


@pytest.mark.parametrize("entry", splits())
def test_the_recorded_lists_follow_the_rule(entry: dict[str, Any]) -> None:
    known, repeats = entry["looked_at"]["ids"], entry["looked_at"].get("repeats", {})
    assert known and all(map(looked_at, known))
    assert not any(map(looked_at, repeats)) and set(repeats.values()) <= set(known)
    assert entry["looked_at"]["tasks"] == len({*known, *repeats}) == len(known) + len(repeats)
    assert entry["looked_at"]["sha256"] == digest([*known, *repeats])
    assert entry["unread"] == entry["tasks"] - entry["looked_at"]["tasks"]
    assert entry["unread"] == sum(fold["tasks"] for fold in entry["folds"])
    if "projects" in entry:
        # Every unread issue belongs to a project.
        for number, fold in enumerate(entry["folds"]):
            assert fold["tasks"] == sum(each[number] for each in entry["projects"].values())
    if "needs_call" in entry:
        call, none = entry["needs_call"], entry["needs_none"]
        for what in ("tasks", "unread"):
            assert call[what] + none[what] == entry[what]
        assert call["looked_at"] + none["looked_at"] == entry["looked_at"]["tasks"]
        assert sorted(call["categories"] + none["categories"]) == sorted(entry["categories"])
        for kind in (call, none):
            assert sum(kind["folds"]) == kind["unread"]
        for number, fold in enumerate(entry["folds"]):
            assert fold["tasks"] == call["folds"][number] + none["folds"][number]


def test_every_pinned_collection_has_been_counted() -> None:
    lock = sources.read_lock()
    assert set(lock["counts"]) == set(lock["sources"])
    assert set(lock["counts"]["bfcl"]) == set(lock["sources"]["bfcl"]["trees"])
    kinds = {(name, kind) for name in sources.FILES for kind in lock["counts"][name]}
    assert len(splits()) == len(kinds) == 9
    assert "needs_call" in lock["counts"]["bfcl-requests"]["live"]
    recorded = [entry.values[0] for entry in splits()]
    assert sum("projects" in entry for entry in recorded) == 5


def test_a_count_with_a_cost_in_it_is_neither_kept_nor_shown(tmp_path: Path) -> None:
    lock = tmp_path / "runs.lock.json"
    lock.write_text("{}")
    for told in ({"mean_cost": PLANTED}, {"rows": PLANTED}, {"solved": 7391}):
        with pytest.raises(Hidden) as error:
            count.record("openhands", {"swe-bench": told}, lock)
        assert "7391" not in str(error.value)
    assert lock.read_text() == "{}"


def test_a_count_is_written_once_and_then_compared(tmp_path: Path) -> None:
    lock = tmp_path / "runs.lock.json"
    lock.write_text('{"sources": {}}')
    assert count.record("openhands", {"rows": 3}, lock) == "written"
    assert json.loads(lock.read_text()) == {"sources": {}, "counts": {"openhands": {"rows": 3}}}
    before = lock.read_bytes()
    assert count.record("openhands", {"rows": 3}, lock) == "as recorded"
    with pytest.raises(count.CountChanged, match=r"openhands/rows"):
        count.record("openhands", {"rows": 4}, lock)
    assert lock.read_bytes() == before


def test_a_day_of_an_archive_is_recorded_on_its_own(tmp_path: Path) -> None:
    lock = tmp_path / "runs.lock.json"
    lock.write_text("{}")
    count.record("bfcl/days/2025-01-18", {"rows": 3}, lock)
    count.record("bfcl/days/2024-12-06", {"rows": 2}, lock)
    count.record("bfcl/requests", {"rows": 1}, lock)
    assert json.loads(lock.read_text())["counts"]["bfcl"] == {
        "days": {"2024-12-06": {"rows": 2}, "2025-01-18": {"rows": 3}},
        "requests": {"rows": 1},
    }


def rebench(path: Path, seed: int, *, model: str = "maker/model-a") -> Path:
    chance = random.Random(seed)  # noqa: S311
    rows: list[dict[str, Any]] = []
    for name in IDS[:20]:
        for run in range(2):
            cost = None if len(rows) == 3 else PLANTED + chance.random()
            tokens = {"input": 7391 + chance.randrange(9), "output": 5}
            usage = {"cost_usd": cost, "tokens": tokens, "steps": 7}
            rows.append(
                {
                    "instance_id": name,
                    "agent_config_id": "program/a",
                    "canonical_model": model,
                    "scaffold": "program",
                    "reasoning_effort": "medium" if model.endswith("a") else None,
                    "run_index": run,
                    "resolved": chance.random() < 0.5,
                    "exit_status": "error" if len(rows) == 5 else "submit",
                    "trajectory": json.dumps({"usage": usage, "evaluation": {"resolved": True}}),
                }
            )
    path.parent.mkdir(exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def test_traces_are_counted_without_marks_or_amounts(tmp_path: Path) -> None:
    found = [
        count.rebench([rebench(tmp_path / f"{seed}" / "python" / "0.parquet", seed)])
        if (tmp_path / f"{seed}").mkdir() is None
        else {}
        for seed in range(3)
    ]
    assert found[0] == found[1] == found[2]
    assert "7391" not in json.dumps(found[0])
    entry = found[0]["python"]["set_ups"]["program/a"]
    assert entry == {
        "model": "maker/model-a",
        "program": "program",
        "effort": "medium",
        "rows": 40,
        "tasks": 20,
        "repeats": 0,
        "no_mark": 0,
        "failed": 1,
        # An amount without a field is a gap as well. Other fields, such as steps, aren't counted.
        "gaps": {
            "cost_usd": 1,
            "tokens.cached_input": 40,
            "tokens.cache_creation": 40,
            "tokens.reasoning": 40,
            "wall_time_seconds": 40,
        },
    }
    assert found[0]["python"]["tasks"] == 20


def test_a_summary_cant_be_misread_as_a_result(tmp_path: Path) -> None:
    # "1 failed" would read like an unsolved task, "1 cost_usd" like a price.
    found = count.rebench([rebench(tmp_path / "python" / "0.parquet", 1)])
    (line,) = count.summary("rebench", found)
    assert ", 1 without cost_usd, 40 without tokens.cached_input, " in line
    assert line.endswith(", 1 technical errors")


def test_parts_of_a_collection_are_counted_apart(tmp_path: Path) -> None:
    paths = [
        rebench(tmp_path / "python" / "0.parquet", 1),
        rebench(tmp_path / "several" / "0.parquet", 1, model="maker/model-b"),
        rebench(tmp_path / "several" / "1.parquet", 2, model="maker/model-b"),
    ]
    found = count.rebench(paths)
    assert list(found) == ["python", "several"]
    entry = found["several"]["set_ups"]["program/a"]
    assert (entry["rows"], entry["repeats"], entry["effort"]) == (80, 40, None)


LIVE = [f"live_simple_{n}-0-0" for n in range(12)]
TALKS = [f"multi_turn_base_{n}" for n in range(6)]


def asked() -> dict[str, list[Any]]:
    """Requests of two kinds, by category, as the pinned files have them."""
    return {
        "live_simple": tasks.requests(
            [{"id": name, "question": name, "function": []} for name in LIVE]
        ),
        "multi_turn_base": tasks.conversation([{"id": name, "question": name} for name in TALKS]),
    }


def answers(names: list[str], tokens: Any = 7391, **more: Any) -> bytes:
    rows = [
        {"id": name, "result": "f()", "input_token_count": tokens, "output_token_count": 7391}
        | {"latency": PLANTED}
        | more
        for name in names
    ]
    return "\n".join(json.dumps(row) for row in rows).encode()


def scores(names: list[str], failed: list[str]) -> bytes:
    head = {"accuracy": 0.7391, "correct_count": 7391, "total_count": len(names)}
    return "\n".join(json.dumps(row) for row in [head, *({"id": n} for n in failed)]).encode()


def day(contents: dict[tuple[str, str, str], bytes]) -> tuple[list[RunFile], Any]:
    runs = [
        RunFile(day="2025-01-18", part=part, set_up=name, category=category, blob=f"{n:040d}")  # type: ignore[arg-type]
        for n, (part, name, category) in enumerate(contents)
    ]
    by_blob = {run.blob: content for run, content in zip(runs, contents.values(), strict=True)}
    return runs, lambda run: by_blob[run.blob]


def test_a_day_of_answers_is_counted_without_marks() -> None:
    found = []
    for failed in ([], LIVE):
        runs, read = day(
            {
                ("result", "model-a", "live_simple"): answers(LIVE),
                ("score", "model-a", "live_simple"): scores(LIVE, failed),
                ("result", "model-a", "multi_turn_base"): answers(TALKS),
                ("score", "model-a", "multi_turn_base"): scores(TALKS, failed and TALKS),
            }
        )
        found.append(count.bfcl_day(runs, read, asked()))
    assert found[0] == found[1]
    assert "7391" not in json.dumps(found[0])
    whole = {"set_ups": 1, "complete": 1, "gaps": {}, "large_gaps": {}}
    assert found[0] == {"live": whole, "multi_turn": whole}


def test_gaps_in_a_day_are_named() -> None:
    odd = [*LIVE[:9], LIVE[0], "live_simple_99-0-0"]
    runs, read = day(
        {
            ("result", "model-a", "live_simple"): answers(odd, tokens=None),
            ("score", "model-a", "live_simple"): scores(LIVE[:7], []),
            ("result", "model-b", "live_simple"): answers(LIVE, tokens=None, traceback="x"),
            ("score", "model-c", "live_simple"): scores(LIVE, []),
        }
    )
    found = count.bfcl_day(runs, read, asked())["live"]
    assert found["set_ups"] == 3 and found["complete"] == 0
    assert found["gaps"]["no_answer"] == 15 and found["gaps"]["failed"] == 12
    assert found["large_gaps"] == {
        "model-a": {"no_answer": 3, "repeats": 1, "not_asked": 1, "no_tokens": 11, "no_mark": 3},
        "model-b": {"failed": 12, "no_mark": 12},
        "model-c": {"no_answer": 12},
    }


def test_a_small_gap_is_added_up_but_not_named() -> None:
    names = [f"live_simple_{n}-0-0" for n in range(40)]
    rows = [{"id": name, "question": name, "function": []} for name in names]
    contents = {}
    for name, lost in (("model-a", 2), ("model-b", 3)):
        contents["result", name, "live_simple"] = answers(names[lost:])
        contents["score", name, "live_simple"] = scores(names[lost:], [])
    found = count.bfcl_day(*day(contents), {"live_simple": tasks.requests(rows)})["live"]
    # Two of forty are 5%, and only more than that is a large gap.
    assert found["gaps"] == {"no_answer": 5}
    assert found["large_gaps"] == {"model-b": {"no_answer": 3}}


def test_requests_are_split_per_kind_and_category() -> None:
    found = count.bfcl_requests(asked())
    assert list(found) == ["live", "multi_turn"]
    assert found["live"]["tasks"] == 12 and found["multi_turn"]["tasks"] == 6
    assert found["live"]["categories"] == {
        "live_simple": {
            "tasks": 12,
            "looked_at": sum(map(looked_at, LIVE)),
            "unread": 12 - sum(map(looked_at, LIVE)),
        }
    }


def test_requests_that_need_a_call_and_those_that_need_none_are_counted_apart() -> None:
    names = {
        "live_simple": LIVE,
        "live_irrelevance": [f"live_irrelevance_{n}-0-0" for n in range(30)],
        "live_multiple": [f"live_multiple_{n}-0-0" for n in range(20)],
    }
    by_category = {
        category: tasks.requests(
            [{"id": name, "question": name, "function": [{"name": name}]} for name in theirs]
        )
        for category, theirs in names.items()
    }
    counts = count.bfcl_requests(by_category)
    found = counts["live"]
    folds = tasks.parts([task for part in by_category.values() for task in part])
    for kind, categories in (
        ("needs_call", ["live_simple", "live_multiple"]),
        ("needs_none", ["live_irrelevance"]),
    ):
        ours = [folds[name] for category in categories for name in names[category]]
        assert found[kind] == {
            "categories": categories,
            "tasks": len(ours),
            "looked_at": ours.count(None),
            "unread": len(ours) - ours.count(None),
            "folds": [ours.count(fold) for fold in range(FOLDS)],
        }
    assert found["needs_none"]["tasks"] == 30
    assert "needs_call" not in count.bfcl_requests(asked())["multi_turn"]
    lines = count.summary("bfcl-requests", counts)
    assert [line.split(":")[0] for line in lines] == [
        "bfcl-requests live",
        "bfcl-requests live needs_call",
        "bfcl-requests live needs_none",
    ]
    assert lines[2].startswith("bfcl-requests live needs_none: 30 tasks, ")

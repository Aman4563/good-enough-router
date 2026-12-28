"""Unread tasks give away nothing but present, missing or zero.

Each test plants a value on one way out.
"""

import json
import math
from collections.abc import Callable, Collection
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from recorded_rows import listed

from goodfornow.runs import sources, veil
from goodfornow.runs.tasks import Task, issue, looked_at

PLANTED = 7391.25
"""A cost and a token count that occur nowhere else, given to unread tasks only."""
KNOWN = next(f"a__a-{n}" for n in range(100) if looked_at(f"a__a-{n}"))
UNREAD = [f"a__a-{n}" for n in range(100) if not looked_at(f"a__a-{n}")][:4]
TWIN = "a__a-twin-1"
"""Repeats the looked-at task. The rule wouldn't pick it, only the list in the lock file does."""
TASKS = [issue(name) for name in (KNOWN, *UNREAD)]


@pytest.fixture
def lists(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A lock file that lists KNOWN and TWIN as looked at."""
    (tmp_path / "lock").mkdir()
    monkeypatch.setattr(sources, "LOCK", listed(tmp_path / "lock", [KNOWN], {TWIN: KNOWN}))


def table(path: Path, marks: list[bool | None], costs: list[float | None]) -> Path:
    names = [KNOWN, *UNREAD]
    columns = {"task": names, "resolved": marks, "cost": costs}
    columns |= {"language_model": ["model-a"] * 5, "benchmark": ["swe-bench"] * 5}
    pq.write_table(pa.table(columns), path)
    return path


def test_marks_and_costs_become_states(tmp_path: Path) -> None:
    path = table(
        tmp_path / "a.parquet",
        [True, True, False, None, False],
        [1.5, PLANTED, 0.0, None, math.nan],
    )
    found = veil.states(path, ["task"], marks=["resolved"], amounts=["cost"]).to_pydict()
    assert found == {
        "task": [KNOWN, *UNREAD],
        "resolved": ["present", "present", "present", "missing", "present"],
        "cost": ["present", "present", "zero", "missing", "missing"],
    }


def test_states_are_the_same_whatever_the_marks_and_costs_are(tmp_path: Path) -> None:
    one = table(tmp_path / "1.parquet", [True] * 5, [PLANTED + n for n in range(5)])
    two = table(tmp_path / "2.parquet", [False] * 5, [0.001 + n / 1000 for n in range(5)])
    found = [
        veil.states(path, ["task"], marks=["resolved"], amounts=["cost"]) for path in (one, two)
    ]
    assert found[0].equals(found[1])
    assert set(found[0]["cost"].to_pylist()) == {"present"}


@pytest.mark.parametrize("name", ["resolved", "cost", "trajectory", "exit_status", "model_patch"])
def test_a_column_that_tells_a_mark_is_refused_by_every_function(tmp_path: Path, name: str) -> None:
    # How a run ended and what it changed tell the mark too: an empty patch solves nothing.
    path = tmp_path / "a.parquet"
    pq.write_table(pa.table({"instance_id": UNREAD, name: ["7391"] * 4}), path)
    with pytest.raises(veil.Hidden, match=name) as error:
        veil.states(path, ["instance_id", name])
    assert "7391" not in str(error.value)
    with pytest.raises(veil.Hidden, match=name):
        list(veil.traces(path, [name], ()))


def by_set_up(path: Path) -> Path:
    """Costs of four set-ups and kinds: each its own, one single amount, nothing, one task."""
    rows: list[dict[str, Any]] = []
    costs = {
        ("model-a", "swe-bench"): [1.5, PLANTED, PLANTED, 0.0, None],
        ("model-a", "commit0"): [PLANTED, PLANTED, None, PLANTED, math.nan],
        ("model-b", "commit0"): [0.0] * 5,
        ("model-c", "commit0"): [PLANTED],
    }
    for (model, kind), amounts in costs.items():
        for name, cost in zip([KNOWN, *UNREAD], amounts, strict=False):
            rows.append(
                {"language_model": model, "benchmark": kind, "instance_id": name, "cost": cost}
            )
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def test_a_cost_that_is_the_same_for_all_tasks_is_missing(tmp_path: Path) -> None:
    # Such an amount is an average, shared out by whoever published it. No task cost that.
    path = by_set_up(tmp_path / "a.parquet")
    found = veil.states(path, ["instance_id"], amounts=["cost"])
    assert found.column_names == ["instance_id", "cost"]
    assert found["cost"].to_pylist() == [
        *("present", "present", "present", "zero", "missing"),
        *["missing"] * 5,
        *["zero"] * 5,
        "present",
    ]


@pytest.mark.usefixtures("lists")
def test_the_same_cost_for_all_tasks_is_missing_in_looked_at_rows_too(tmp_path: Path) -> None:
    # Seen only over all rows: the one looked-at task by itself has an amount like any other.
    path = by_set_up(tmp_path / "a.parquet")
    found = veil.looked_at_rows(path, ["cost", "benchmark"], "instance_id", TASKS)
    assert found.to_pylist() == [
        {"cost": 1.5, "benchmark": "swe-bench"},
        {"cost": None, "benchmark": "commit0"},
        {"cost": 0.0, "benchmark": "commit0"},
        {"cost": PLANTED, "benchmark": "commit0"},
    ]


@pytest.mark.parametrize("name", ["resolved", "steps"])
def test_nothing_but_an_amount_is_compared_between_tasks(tmp_path: Path, name: str) -> None:
    # With marks as 0 and 1 the tasks with the same amount would be the solved ones.
    rows = [
        {"language_model": "model-a", "benchmark": "swe-bench", name: number % 2}
        for number in range(6)
    ]
    path = tmp_path / "a.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    with pytest.raises(veil.Hidden, match=name):
        veil.flat(path, name)


def test_a_mark_isnt_an_amount(tmp_path: Path) -> None:
    # A failed task would read as zero.
    path = table(tmp_path / "a.parquet", [False] * 5, [PLANTED] * 5)
    with pytest.raises(veil.Hidden, match="resolved"):
        veil.states(path, ["task"], amounts=["resolved"])
    with pytest.raises(veil.Hidden):
        veil.state(False)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0, "zero"), ([0, [0.0]], "zero"), (0.0004, "present"), ([0, 0.0004], "present")],
)
def test_only_a_true_zero_is_called_zero(value: object, expected: str) -> None:
    # A limit such as a cent would tell the cheap ones from the others.
    assert veil.state(value) == expected


@pytest.mark.usefixtures("lists")
def test_whole_rows_only_of_looked_at_tasks(tmp_path: Path) -> None:
    path = table(tmp_path / "a.parquet", [True, True, False, False, True], [1.5] + [PLANTED] * 4)
    found = veil.looked_at_rows(path, ["task", "resolved", "cost"], "task", TASKS)
    assert found.to_pylist() == [{"task": KNOWN, "resolved": True, "cost": 1.5}]


@pytest.mark.usefixtures("lists")
def test_an_unread_task_cant_be_asked_for(tmp_path: Path) -> None:
    path = table(tmp_path / "a.parquet", [True] * 5, [PLANTED] * 5)
    unread = [issue(name) for name in UNREAD]
    assert veil.looked_at_rows(path, ["task", "cost"], "task", unread).num_rows == 0
    # Told that all of them repeat the looked-at one, it still goes by the list alone.
    same = [Task(id=name, request="x", group="x", project="") for name in (KNOWN, *UNREAD)]
    found = veil.looked_at_rows(path, ["task", "resolved"], "task", same)
    assert found.to_pylist() == [{"task": KNOWN, "resolved": True}]


def answered(_: Path, known: Collection[str]) -> object:
    return [run.values for run in veil.answers(map(answer, (KNOWN, TWIN, *UNREAD)), known)]


def failed(_: Path, known: Collection[str]) -> object:
    rows = [{"id": name, "valid": False} for name in (KNOWN, TWIN, *UNREAD)]
    return veil.failures(map(json.dumps, [{"total_count": 9}, *rows]), known)


def traced(folder: Path, known: Collection[str]) -> object:
    return [run.usage for run in veil.traces(traces(folder / "t.parquet", PLANTED), [], known)]


DOORS = [answered, failed, traced]
"""Every function that tells more about the tasks its caller names."""


@pytest.mark.usefixtures("lists")
@pytest.mark.parametrize("door", DOORS)
def test_a_caller_cant_open_a_task_that_isnt_on_the_list(
    tmp_path: Path, door: Callable[[Path, Collection[str]], object]
) -> None:
    assert door(tmp_path, {KNOWN, TWIN})
    for known in ({UNREAD[0]}, {KNOWN, *UNREAD}, {KNOWN, "a task that isn't there"}):
        with pytest.raises(veil.Hidden, match="looked at"):
            door(tmp_path, known)


@pytest.mark.parametrize("door", DOORS)
def test_without_a_list_no_task_is_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    door: Callable[[Path, Collection[str]], object],
) -> None:
    (tmp_path / "runs.lock.json").write_text("{}")
    monkeypatch.setattr(sources, "LOCK", tmp_path / "runs.lock.json")
    with pytest.raises(veil.Hidden, match="looked at"):
        door(tmp_path, {KNOWN})
    path = table(tmp_path / "a.parquet", [True] * 5, [PLANTED] * 5)
    assert veil.looked_at_rows(path, ["task"], "task", TASKS).num_rows == 0


def test_the_lists_are_those_of_the_lock_file_in_this_repository() -> None:
    known = sources.read_lock()["counts"]["bfcl-requests"]["live"]["looked_at"]
    named = [*known["ids"], *known["repeats"]]
    assert all(run.values for run in veil.answers(map(answer, named), named))
    with pytest.raises(veil.Hidden, match="looked at"):
        list(veil.answers([], ["live_irrelevance_1-0-1"]))


def answer(name: str, tokens: Any = PLANTED, **more: object) -> str:
    row = {"id": name, "result": "f(x=1)", "input_token_count": tokens, "output_token_count": 3}
    return json.dumps(row | {"latency": PLANTED} | more)


@pytest.mark.usefixtures("lists")
def test_answers_give_token_counts_of_looked_at_tasks_only() -> None:
    lines = [answer(KNOWN, tokens=12), *(answer(name) for name in UNREAD)]
    found = list(veil.answers(lines, {KNOWN}))
    assert [run.task for run in found] == [KNOWN, *UNREAD]
    assert found[0].values == {"tokens_in": 12, "tokens_out": 3, "seconds": PLANTED}
    assert all(run.values is None for run in found[1:])
    assert str(PLANTED) not in repr(found[1:])
    assert found[1].states == {
        "tokens_in": "present",
        "tokens_out": "present",
        "seconds": "present",
    }


@pytest.mark.parametrize("result", ["f()", [], "", [[], []], "I can't do that.", None])
@pytest.mark.parametrize("tokens", [3, 0, [[0], [0, 0]], None, [[5], [None]], []])
def test_an_empty_answer_looks_like_any_other(result: object, tokens: object) -> None:
    # Where no call is needed, an empty answer is a correct one: this would tell the mark. One
    # maker's answers have no output count at all if the model says nothing.
    (run,) = veil.answers([answer(UNREAD[0], result=result, output_token_count=tokens)], ())
    (usual,) = veil.answers([answer(UNREAD[0])], ())
    assert run == usual
    assert run.answer == "present" and set(run.states.values()) == {"present"}


def test_an_answer_that_is_an_error_is_named() -> None:
    (run,) = veil.answers(
        [answer(UNREAD[0], result="Error during inference", traceback="x")], set()
    )
    assert run.answer == "error"


@pytest.mark.usefixtures("lists")
def test_tokens_of_a_conversation_are_added_up() -> None:
    lines = [answer(KNOWN, tokens=[[1, 2], [3]]), answer(UNREAD[0], tokens=[[0], [0, 0]])]
    known, unread = veil.answers(lines, {KNOWN})
    assert known.values is not None and known.values["tokens_in"] == 6
    assert unread.states["tokens_in"] == "zero"


@pytest.mark.parametrize("tokens", [None, [], [[1], [None]], "12"])
def test_tokens_that_arent_all_there_are_missing(tokens: object) -> None:
    (run,) = veil.answers([answer(UNREAD[0], tokens=tokens)], set())
    assert run.states["tokens_in"] == "missing"


@pytest.mark.usefixtures("lists")
def test_a_list_of_failures_shows_only_the_looked_at_ones() -> None:
    head = json.dumps({"accuracy": 0.7391, "correct_count": 7391, "total_count": 9})
    rows = [{"id": name, "valid": False, "error": PLANTED} for name in (KNOWN, *UNREAD)]
    lines = [head, *map(json.dumps, rows)]
    assert veil.failures(lines, {KNOWN}) == (9, {KNOWN: rows[0]})
    # One more unread failure changes nothing.
    assert veil.failures(lines[:-1], {KNOWN}) == (9, {KNOWN: rows[0]})
    assert veil.failures([head], {KNOWN}) == (9, {})


@pytest.mark.usefixtures("lists")
def test_failures_known_by_their_position_alone_are_refused() -> None:
    # Files from before January 2025 number the failed requests. Read as ids, not one of them is a
    # looked-at request, and all of those would seem solved.
    lines = [json.dumps({"total_count": 9}), json.dumps({"id": 3, "valid": False})]
    with pytest.raises(veil.Unnamed, match="position"):
        veil.failures(lines, {KNOWN})
    assert veil.failures(lines, known=()) == (9, {})


@pytest.mark.usefixtures("lists")
def test_a_list_of_failures_without_a_head_is_refused() -> None:
    with pytest.raises(veil.Hidden) as error:
        veil.failures([json.dumps({"id": UNREAD[0], "valid": False})], {KNOWN})
    assert UNREAD[0] not in str(error.value)


def trace(cost: float | None, tokens: dict[str, int | None]) -> str:
    usage = {"steps": 3, "cost_usd": cost, "tokens": tokens}
    return json.dumps({"usage": usage, "evaluation": {"resolved": True, "status": "solved"}})


FINE = {"rows": 12, "sha256": "0" * 64, "model": "qwen2.5-7b", "effort": None}
SET_UP = {"rows": 3, "gaps": {"cost_usd": 1, "tokens.input": 2}}


@pytest.mark.parametrize(
    "bad",
    [
        {"solved": 37},
        {"rows": "81%"},
        {"rows": "12"},
        {"rows": 0.25},
        {"rows": -37},
        {"rows": True},
        {"rows": None},
        {"rows": {"solved": 37}},
        {"model": "81%"},
        {"model": 37},
        {"sha256": "37"},
        {"solved": {"rows": 37}},
        {"set_ups": {"model-a": 37}},
        {"set_ups": {"model-a": SET_UP | {"mean_cost": 37}}},
        {"set_ups": {"model-a": {"gaps": {"right": 37}}}},
        {"projects": {"a/b": [1, 0.25]}},
        {"projects": {"a/b": {"solved": 37}}},
        {"looked_at": {"ids": [UNREAD[0]]}},
        {"looked_at": {"repeats": {UNREAD[0]: UNREAD[1]}}},
        {"81% solved": 12},
        {"set_ups": {"81% solved": SET_UP}},
        {"large_gaps": {"81% solved": {"failed": 1}}},
        {"projects": {"81% solved": [1]}},
        {"categories": {"81% solved": {"tasks": 1}}},
        {"looked_at": {"repeats": {"81% solved": KNOWN}}},
    ],
)
def test_nothing_but_whole_numbers_under_listed_names_may_be_shown(bad: dict[str, object]) -> None:
    with pytest.raises(veil.Hidden) as error:
        veil.only_counts({"swe-bench": FINE | bad}, "openhands")
    assert "openhands/swe-bench" in str(error.value)
    assert not any(value in str(error.value) for value in ("37", "81", "0.25", "12"))


def test_a_result_cant_be_the_name_of_a_kind_of_work() -> None:
    with pytest.raises(veil.Hidden, match=r"^openhands: ") as error:
        veil.only_counts({"81% solved": FINE}, "openhands")
    assert "81" not in str(error.value)


def test_counts_names_and_sums_pass() -> None:
    entry = FINE | {
        "set_ups": {"program/model-a": SET_UP},
        "projects": {"a/b": [1, 0, 2, 0, 0]},
        "looked_at": {"tasks": 2, "ids": [KNOWN], "repeats": {TWIN: KNOWN}},
        "folds": [{"tasks": 3, "sha256": "0" * 64}],
    }
    counts = {"swe-bench": entry}
    assert veil.only_counts(counts) is counts


def test_every_count_in_the_lock_file_may_be_shown() -> None:
    for name, entry in sources.read_lock()["counts"].items():
        for counts in entry.values() if name == "bfcl" else [entry]:
            assert veil.only_counts(counts, name) is counts


def traces(path: Path, seed: float) -> Path:
    rows = [
        {
            "instance_id": name,
            "agent_config_id": "a/b",
            "resolved": seed > 1,
            "exit_status": "error" if name == UNREAD[0] else "submit",
            "trajectory": trace(seed if name != UNREAD[1] else None, {"input": 5, "output": 0}),
            "model_patch": "" if name == UNREAD[0] else "+7391",
        }
        for name in (KNOWN, *UNREAD)
    ]
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def test_traces_are_read_with_states_only(tmp_path: Path) -> None:
    found = [
        list(veil.traces(traces(tmp_path / f"{seed}.parquet", seed), ["agent_config_id"], set()))
        for seed in (PLANTED, 0.5)
    ]
    assert found[0] == found[1]
    assert [run.task for run in found[0]] == [KNOWN, *UNREAD]
    first, failed, unpaid = found[0][:3]
    assert first.names == {"agent_config_id": "a/b"} and first.mark == "present"
    assert first.usage == {
        "steps": "present",
        "cost_usd": "present",
        "tokens.input": "present",
        # A zero, but that would tell too much: a run that wrote nothing solved nothing.
        "tokens.output": "missing",
    }
    assert failed.failed and not first.failed
    assert unpaid.usage["cost_usd"] == "missing"


@pytest.mark.usefixtures("lists")
def test_traces_of_looked_at_tasks_have_amounts_and_no_mark(tmp_path: Path) -> None:
    found = list(veil.traces(traces(tmp_path / "a.parquet", PLANTED), [], {KNOWN}))
    assert found[0].usage == {
        "steps": 3,
        "cost_usd": PLANTED,
        "tokens.input": 5,
        "tokens.output": 0,
    }
    assert str(PLANTED) not in repr(found[1:])


def test_a_trace_without_usage_has_none(tmp_path: Path) -> None:
    path = traces(tmp_path / "a.parquet", PLANTED)
    rows = pq.read_table(path).to_pylist()
    pq.write_table(pa.Table.from_pylist([rows[0] | {"trajectory": "{}"}]), path)
    (run,) = veil.traces(path, [], ())
    assert run.usage == {}

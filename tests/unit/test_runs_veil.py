"""Unread tasks give away nothing but present, missing or zero.

Each test plants a value on one way out.
"""

import json
import math
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from goodenough.runs import veil
from goodenough.runs.tasks import issue, looked_at

PLANTED = 7391.25
"""A cost and a token count that occur nowhere else, given to unread tasks only."""
KNOWN = next(f"a__a-{n}" for n in range(100) if looked_at(f"a__a-{n}"))
UNREAD = [f"a__a-{n}" for n in range(100) if not looked_at(f"a__a-{n}")][:4]
TASKS = [issue(name) for name in (KNOWN, *UNREAD)]


def table(path: Path, marks: list[bool | None], costs: list[float | None]) -> Path:
    columns = {"task": [KNOWN, *UNREAD], "resolved": marks, "cost": costs}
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
    one = table(tmp_path / "1.parquet", [True] * 5, [PLANTED] * 5)
    two = table(tmp_path / "2.parquet", [False] * 5, [0.01] * 5)
    found = [
        veil.states(path, ["task"], marks=["resolved"], amounts=["cost"]) for path in (one, two)
    ]
    assert found[0].equals(found[1])


@pytest.mark.parametrize("name", ["resolved", "cost"])
def test_a_mark_or_cost_cant_be_kept_as_it_is(tmp_path: Path, name: str) -> None:
    path = table(tmp_path / "a.parquet", [True] * 5, [PLANTED] * 5)
    with pytest.raises(veil.Hidden, match=name):
        veil.states(path, ["task", name])


def test_a_mark_isnt_an_amount(tmp_path: Path) -> None:
    # A failed task would read as zero.
    path = table(tmp_path / "a.parquet", [False] * 5, [PLANTED] * 5)
    with pytest.raises(veil.Hidden, match="resolved"):
        veil.states(path, ["task"], amounts=["resolved"])
    with pytest.raises(veil.Hidden):
        veil.state(False)


def test_whole_rows_only_of_looked_at_tasks(tmp_path: Path) -> None:
    path = table(tmp_path / "a.parquet", [True, True, False, False, True], [1.5] + [PLANTED] * 4)
    found = veil.looked_at_rows(path, ["task", "resolved", "cost"], "task", TASKS)
    assert found.to_pylist() == [{"task": KNOWN, "resolved": True, "cost": 1.5}]


def test_an_unread_task_cant_be_asked_for(tmp_path: Path) -> None:
    path = table(tmp_path / "a.parquet", [True] * 5, [PLANTED] * 5)
    unread = [issue(name) for name in UNREAD]
    assert veil.looked_at_rows(path, ["task", "cost"], "task", unread).num_rows == 0


def answer(name: str, tokens: Any = PLANTED, **more: object) -> str:
    row = {"id": name, "result": "f(x=1)", "input_token_count": tokens, "output_token_count": 3}
    return json.dumps(row | {"latency": PLANTED} | more)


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


@pytest.mark.parametrize("result", ["f()", [], "", [[], []], "I can't do that."])
def test_an_empty_answer_looks_like_any_other(result: object) -> None:
    # Where no call is needed, an empty answer is a correct one: this would tell the mark.
    (run,) = veil.answers([answer(UNREAD[0], result=result)], set())
    (usual,) = veil.answers([answer(UNREAD[0])], set())
    assert run == usual


def test_a_row_without_an_answer_is_missing() -> None:
    (run,) = veil.answers([answer(UNREAD[0], result=None)], set())
    assert run.answer == "missing"


def test_an_answer_that_is_an_error_is_named() -> None:
    (run,) = veil.answers(
        [answer(UNREAD[0], result="Error during inference", traceback="x")], set()
    )
    assert run.answer == "error"


def test_tokens_of_a_conversation_are_added_up() -> None:
    lines = [answer(KNOWN, tokens=[[1, 2], [3]]), answer(UNREAD[0], tokens=[[0], [0, 0]])]
    known, unread = veil.answers(lines, {KNOWN})
    assert known.values is not None and known.values["tokens_in"] == 6
    assert unread.states["tokens_in"] == "zero"


@pytest.mark.parametrize("tokens", [None, [], [[1], [None]], "12"])
def test_tokens_that_arent_all_there_are_missing(tokens: object) -> None:
    (run,) = veil.answers([answer(UNREAD[0], tokens=tokens)], set())
    assert run.states["tokens_in"] == "missing"


def test_a_list_of_failures_shows_only_the_looked_at_ones() -> None:
    head = json.dumps({"accuracy": 0.7391, "correct_count": 7391, "total_count": 9})
    rows = [{"id": name, "valid": False, "error": PLANTED} for name in (KNOWN, *UNREAD)]
    lines = [head, *map(json.dumps, rows)]
    assert veil.failures(lines, {KNOWN}) == (9, {KNOWN: rows[0]})
    # One more unread failure changes nothing.
    assert veil.failures(lines[:-1], {KNOWN}) == (9, {KNOWN: rows[0]})
    assert veil.failures([head], {KNOWN}) == (9, {})


def test_failures_known_by_their_position_alone_are_refused() -> None:
    # Files from before January 2025 number the failed requests. Read as ids, not one of them is a
    # looked-at request, and all of those would seem solved.
    lines = [json.dumps({"total_count": 9}), json.dumps({"id": 3, "valid": False})]
    with pytest.raises(veil.Unnamed, match="position"):
        veil.failures(lines, {KNOWN})
    assert veil.failures(lines, known=()) == (9, {})


def test_a_list_of_failures_without_a_head_is_refused() -> None:
    with pytest.raises(veil.Hidden) as error:
        veil.failures([json.dumps({"id": UNREAD[0], "valid": False})], {KNOWN})
    assert UNREAD[0] not in str(error.value)


def trace(cost: float | None, tokens: dict[str, int | None]) -> str:
    usage = {"steps": 3, "cost_usd": cost, "tokens": tokens}
    return json.dumps({"usage": usage, "evaluation": {"resolved": True, "status": "solved"}})


def test_usage_of_an_unread_trace_is_states_only() -> None:
    text = trace(PLANTED, {"input": 7391, "output": 0, "cached": None})
    found = veil.usage(text, known=False)
    assert found == {
        "steps": "present",
        "cost_usd": "present",
        "tokens.input": "present",
        "tokens.output": "zero",
        "tokens.cached": "missing",
    }


def test_usage_of_a_looked_at_trace_has_no_mark() -> None:
    found = veil.usage(trace(1.5, {"input": 12}), known=True)
    assert found == {"steps": 3, "cost_usd": 1.5, "tokens.input": 12}
    assert veil.usage("{}", known=True) == {}


def test_a_shape_has_names_and_no_values() -> None:
    value = {"b": [1, PLANTED], "a": {"resolved": True, "when": "2026-07-01", "none": None}}
    assert veil.shape(value) == {
        "a.none: null",
        "a.resolved: truth",
        "a.when: text",
        "b[]: number",
    }


@pytest.mark.parametrize("bad", [0.5, "0.83", "12.5 dollars", {"a": [1, 0.25]}, True, "$3"])
def test_only_whole_numbers_and_names_may_be_shown(bad: object) -> None:
    with pytest.raises(veil.Hidden) as error:
        veil.only_counts({"fine": 3, "bad": bad})
    assert "0.25" not in str(error.value) and "0.83" not in str(error.value)


def test_counts_names_and_versions_pass() -> None:
    entry = {"rows": 12, "ids": "0" * 64, "v": "v1.8.3", "model": "qwen2.5-7b", "none": None}
    assert veil.only_counts(entry) is entry


def traces(path: Path, seed: float) -> Path:
    rows = [
        {
            "instance_id": name,
            "agent_config_id": "a/b",
            "resolved": seed > 1,
            "exit_status": "error" if name == UNREAD[0] else "submit",
            "trajectory": trace(seed if name != UNREAD[1] else None, {"input": 5, "output": 0}),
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
        "tokens.output": "zero",
    }
    assert failed.failed and not first.failed
    assert unpaid.usage["cost_usd"] == "missing"


def test_traces_of_looked_at_tasks_have_amounts(tmp_path: Path) -> None:
    found = list(veil.traces(traces(tmp_path / "a.parquet", PLANTED), [], {KNOWN}))
    assert found[0].usage["cost_usd"] == PLANTED
    assert str(PLANTED) not in repr(found[1:])


def test_a_trace_cant_be_read_with_its_mark(tmp_path: Path) -> None:
    path = traces(tmp_path / "a.parquet", PLANTED)
    with pytest.raises(veil.Hidden, match="resolved"):
        list(veil.traces(path, ["resolved"], set()))
    with pytest.raises(veil.Hidden, match="trajectory"):
        list(veil.traces(path, ["trajectory"], set()))

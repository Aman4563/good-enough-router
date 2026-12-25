"""Which tasks have been looked at, which repeat each other, and in which fold the rest go."""

import hashlib
from typing import Any

import pytest

from goodenough.runs.tasks import (
    FOLDS,
    Task,
    conversation,
    digest,
    fold_of,
    issue,
    issues,
    looked_at,
    looked_at_ids,
    needs_call,
    parts,
    requests,
)


def request(name: str, text: str, tools: str = "a") -> dict[str, Any]:
    return {
        "id": name,
        "question": [[{"role": "user", "content": text}]],
        "function": [{"name": tools}],
    }


def talk(kind: str, number: int, turns: list[str], held_out: str = "") -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": f"multi_turn_{kind}_{number}",
        "question": [[{"role": "user", "content": turn}] for turn in turns],
        "involved_classes": ["Files"],
        "excluded_function": [],
        "initial_config": {"kind": kind},
        "path": ["Files.open"],
    }
    if held_out:
        entry["missed_function"] = {"1": [held_out]}
    return entry


def seen(prefix: str, wanted: bool) -> str:
    """An id with this beginning that the rule puts in the looked-at part, or keeps out of it."""
    return next(f"{prefix}{n}" for n in range(1000) if looked_at(f"{prefix}{n}") is wanted)


def test_the_rule_is_the_hash_of_the_id() -> None:
    for name in ("django__django-11019", "live_simple_0-0-0", "7"):
        number = int(hashlib.sha256(name.encode()).hexdigest(), 16)
        assert looked_at(name) is (number % 5 == 0)
    # Worked out with `shasum`, not with this code, so that a change of the rule shows.
    assert [n for n in range(40) if looked_at(str(n))] == [0, 1, 14, 18, 24, 31, 39]


def test_a_repeat_of_a_looked_at_request_is_looked_at_too() -> None:
    known, unread = seen("live_simple_", True), seen("live_simple_", False)
    other = seen("live_multiple_", False)
    tasks = requests([request(known, "Hi"), request(unread, "Hi"), request(other, "Hi", tools="b")])
    assert looked_at_ids(tasks) == {known, unread}


def test_requests_on_the_same_tools_share_a_fold() -> None:
    names = [n for n in (f"live_simple_{n}" for n in range(60)) if not looked_at(n)]
    tasks = requests([request(name, f"Text of {name}") for name in names])
    assert looked_at_ids(tasks) == set()
    assert len({task.group for task in tasks}) == 1
    assert len(set(parts(tasks).values())) == 1


def test_only_the_names_of_the_tools_count_not_their_order_or_description() -> None:
    first, second = request("live_simple_1", "Hi"), request("live_simple_2", "Bye")
    first["function"] = [{"name": "open", "description": "Opens a file."}, {"name": "close"}]
    second["function"] = [{"name": "close", "parameters": {}}, {"name": "open"}, {"name": "open"}]
    tasks = requests([first, second])
    assert tasks[0].group == tasks[1].group
    # They stay two different requests: only an exact repeat counts as one.
    assert tasks[0].request != tasks[1].request


def test_a_tool_that_also_stands_in_another_set_does_not_join_the_two() -> None:
    both, one = request("live_simple_1", "Hi"), request("live_simple_2", "Hi", tools="open")
    both["function"] = [{"name": "open"}, {"name": "close"}]
    joined = request("live_simple_3", "Hi", tools="close,open")
    assert len({task.group for task in requests([both, one, joined])}) == 3


def test_requests_on_other_tools_go_their_own_way_even_with_the_same_text() -> None:
    names = [n for n in (f"live_simple_{n}" for n in range(60)) if not looked_at(n)]
    tasks = requests([request(name, "Hi", tools=name) for name in names])
    assert looked_at_ids(tasks) == set()
    assert set(parts(tasks).values()) == set(range(FOLDS))


def test_a_looked_at_request_leaves_the_others_on_its_tools_unread_in_one_fold() -> None:
    known = seen("live_simple_", True)
    names = [n for n in (f"live_multiple_{n}" for n in range(60)) if not looked_at(n)]
    found = parts(requests([request(name, f"Text of {name}") for name in [known, *names]]))
    assert found.pop(known) is None
    assert len(set(found.values())) == 1
    assert None not in found.values()


def test_order_of_keys_makes_no_difference_to_a_repeat() -> None:
    first = request(seen("live_simple_", True), "Hi")
    second = dict(reversed(request(seen("live_simple_", False), "Hi").items()))
    assert len(looked_at_ids(requests([first, second]))) == 2


def test_conversations_of_one_scenario_share_a_fold() -> None:
    tasks = conversation(
        [
            talk("base", 3, ["Open it", "Close it"]),
            talk("long_context", 3, ["Open it", "Close it"]),
            talk("miss_func", 3, ["Open it", "Close it", ""], held_out="close"),
            talk("base", 4, ["Open it", "Close it now"]),
        ]
    )
    assert len({task.group for task in tasks[:3]}) == 1
    assert tasks[3].group != tasks[0].group
    # The start of the scenario and the solution aren't part of the request.
    assert tasks[0].request == tasks[1].request != tasks[2].request


def test_an_unread_task_has_a_fold_and_a_looked_at_one_has_none() -> None:
    names = [f"django__django-{n}" for n in range(200)]
    found = parts([issue(name) for name in names])
    assert list(found) == names
    for name, fold in found.items():
        if looked_at(name):
            assert fold is None
        else:
            assert fold == int(hashlib.sha256(f"fold:{name}".encode()).hexdigest(), 16) % 5
    assert {fold for fold in found.values() if fold is not None} == set(range(FOLDS))


def test_an_issue_knows_its_project() -> None:
    assert issue("scikit-learn__scikit-learn-10297").project == "scikit-learn/scikit-learn"
    assert issue("astropy__astropy-1").group == "astropy__astropy-1"
    # Some ids say that a description of the interface comes with the issue.
    assert issue("owner__name-662_interface").project == "owner/name"


def test_ids_without_a_project_stop_the_program_and_are_all_named() -> None:
    names = ["astropy__astropy-1", "plain", "owner__name-1_other", "owner__name"]
    with pytest.raises(ValueError, match=r"of: plain, owner__name-1_other, owner__name$"):
        issues(names)


def test_only_requests_of_one_category_need_no_call() -> None:
    assert not needs_call("live_irrelevance_0-0-0")
    for name in ("live_simple_0-0-0", "live_relevance_0-0-0", "live_parallel_multiple_1-0-1"):
        assert needs_call(name)


def test_fold_of_is_stable() -> None:
    assert (
        fold_of("astropy__astropy-12907")
        == int(hashlib.sha256(b"fold:astropy__astropy-12907").hexdigest(), 16) % 5
    )


def test_the_digest_doesnt_depend_on_the_order() -> None:
    assert digest(["b", "a"]) == digest(["a", "b"]) == hashlib.sha256(b"a\nb").hexdigest()
    assert digest(["a"]) != digest(["a", "b"])


def test_tasks_are_plain_values() -> None:
    task = Task(id="a", request="a", group="a", project="")
    assert task == Task(id="a", request="a", group="a", project="")

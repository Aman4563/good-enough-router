import json
import re
from typing import get_args

import pytest
from pydantic import ValidationError

from goodenough.configs import CONCISE, CONFIGS, EXPLAIN, INCUMBENT, render
from goodenough.model import Config, Item, Workload

GOLD_MARKER = "GOLD-7f3a91"
BODY = 'Body with {braces}, 100% signs and "quotes".'


def item(workload: Workload) -> Item:
    return Item(
        id=f"{workload}-1",
        workload=workload,
        split="dev",
        source_row="row-1",
        router_text="ROUTER-TEXT",
        body=BODY,
        gold={"answer": GOLD_MARKER, "spans": [GOLD_MARKER], "nested": {"test": GOLD_MARKER}},
    )


def config(label: str) -> Config:
    return next(config for config in CONFIGS if config.label == label)


WORKLOADS: tuple[Workload, ...] = get_args(Workload)
each_workload = pytest.mark.parametrize("workload", WORKLOADS)


def test_seven_configs() -> None:
    cells = [(c.label, c.model, c.think, c.prompt, c.num_predict) for c in CONFIGS]
    assert cells == [
        ("L1·off·P0", "qwen3.5:4b-q4_K_M", False, "P0", 1024),
        ("L1·off·P1", "qwen3.5:4b-q4_K_M", False, "P1", 1024),
        ("L1·think·P0", "qwen3.5:4b-q4_K_M", True, "P0", 2048),
        ("L2·off·P0", "qwen3.5:9b-q4_K_M", False, "P0", 1024),
        ("L2·off·P2", "qwen3.5:9b-q4_K_M", False, "P2", 1024),
        ("L2·think·P0", "qwen3.5:9b-q4_K_M", True, "P0", 2048),
        ("L3·off·P0", "gemma4:e4b-it-q4_K_M", False, "P0", 1024),
    ]


def test_incumbent_is_a_config() -> None:
    assert INCUMBENT == "L2·think·P0"
    assert INCUMBENT in {c.label for c in CONFIGS}


@each_workload
def test_render_never_leaks_gold(workload: Workload) -> None:
    for c in CONFIGS:
        messages = render(item(workload), c)
        assert GOLD_MARKER not in json.dumps(messages), c.label


@each_workload
def test_render_sends_the_body_unchanged_in_the_last_message(workload: Workload) -> None:
    for c in CONFIGS:
        messages = render(item(workload), c)
        assert messages[-1]["role"] == "user"
        assert messages[-1]["content"].startswith(BODY)
        assert "ROUTER-TEXT" not in json.dumps(messages)


def example_pairs(workload: Workload) -> list[tuple[str, str]]:
    texts = [m["content"] for m in render(item(workload), config("L2·off·P2"))]
    return [(texts[0], texts[1]), (texts[2], texts[3])]


@each_workload
def test_each_style_has_one_difference(workload: Workload) -> None:
    [plain] = render(item(workload), config("L2·off·P0"))
    [concise] = render(item(workload), config("L1·off·P1"))
    *examples, last = render(item(workload), config("L2·off·P2"))
    # P2 only adds examples. P1 only asks for no explanation where P0 asks for a short one.
    assert last == plain
    assert [m["role"] for m in examples] == ["user", "assistant"] * 2
    assert CONCISE in concise["content"] and CONCISE not in plain["content"]
    words = " ".join(concise["content"].replace(CONCISE, EXPLAIN[workload]).split())
    assert words == " ".join(plain["content"].split())


def test_every_style_asks_for_a_short_answer() -> None:
    for c in CONFIGS:
        ask = render(item("qa"), c)[-1]["content"]
        assert "shortest phrase" in ask, c.label
        assert "yes or no" in ask, c.label


@each_workload
def test_requests_have_no_placeholder_to_copy(workload: Workload) -> None:
    for c in CONFIGS:
        ask = render(item(workload), c)[-1]["content"].removeprefix(BODY)
        assert not re.search(r"`|<[^>]*>|\.\.\.", ask), c.label


@each_workload
def test_thinking_and_model_do_not_change_the_prompt(workload: Workload) -> None:
    plain = [render(item(workload), c) for c in CONFIGS if c.prompt == "P0"]
    assert all(messages == plain[0] for messages in plain)


def test_example_answers_do_what_the_plain_prompt_asks() -> None:
    for _, answer in example_pairs("qa"):
        reason, final = answer.splitlines()
        assert reason.endswith(".")
        assert re.fullmatch(r"Answer: [\w ]{1,30}", final)
    for _, answer in example_pairs("code"):
        reason, code = answer.split("\n\n```python\n")
        assert reason.endswith(".") and "\n" not in reason
        assert code.endswith("\n```")
        compile(code.removesuffix("\n```"), "example", "exec")
    spans = [(prompt, json.loads(answer)["spans"]) for prompt, answer in example_pairs("extract")]
    assert sorted(len(found) for _, found in spans) == [0, 1]  # one shows "no such clause"
    assert all(span in prompt for prompt, found in spans for span in found)


def test_extraction_examples_avoid_benchmark_clause_types() -> None:
    clause = re.compile(
        r"terminat|end this|expir|renew|effective|govern|law|insur|liab|licen[cs]e|audit|assign"
        r"|exclusiv|compet|solicit|disparag|warrant|damages|minimum|volume|price|revenue|profit"
        r"|control|escrow|beneficiar|sue|ownership|refusal|most favou?red|parties|date",
        re.IGNORECASE,
    )
    for prompt, _ in example_pairs("extract"):
        assert clause.findall(prompt) == []


def test_types_are_frozen_and_strict_about_fields() -> None:
    with pytest.raises(ValidationError):
        item("qa").id = "other"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        CONFIGS[0].model_copy().label = "other"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        Config.model_validate({**CONFIGS[0].model_dump(), "temprature": 1})
    with pytest.raises(ValidationError):
        Item.model_validate({**item("qa").model_dump(), "workload": "chat"})

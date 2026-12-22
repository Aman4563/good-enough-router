import json
from typing import get_args

import pytest
from pydantic import ValidationError

from goodenough.configs import CONFIGS, INCUMBENT, render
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
        ("L1·off·P0", "qwen3.5:4b", False, "P0", 1024),
        ("L1·off·P1", "qwen3.5:4b", False, "P1", 1024),
        ("L1·think·P0", "qwen3.5:4b", True, "P0", 2048),
        ("L2·off·P0", "qwen3.5:9b", False, "P0", 1024),
        ("L2·off·P2", "qwen3.5:9b", False, "P2", 1024),
        ("L2·think·P0", "qwen3.5:9b", True, "P0", 2048),
        ("L3·off·P0", "gemma4:e4b", False, "P0", 1024),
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


@each_workload
def test_prompt_styles_differ(workload: Workload) -> None:
    plain = render(item(workload), config("L2·off·P0"))
    concise = render(item(workload), config("L1·off·P1"))
    examples = render(item(workload), config("L2·off·P2"))
    assert len(plain) == len(concise) == 1
    assert concise[0]["content"].startswith(plain[0]["content"])
    assert len(concise[0]["content"]) > len(plain[0]["content"])
    assert [m["role"] for m in examples] == ["user", "assistant"] * 2 + ["user"]
    assert examples[-1] == plain[0]


@each_workload
def test_thinking_and_model_do_not_change_the_prompt(workload: Workload) -> None:
    plain = [render(item(workload), c) for c in CONFIGS if c.prompt == "P0"]
    assert all(messages == plain[0] for messages in plain)


def test_example_answers_follow_the_requested_format() -> None:
    def pairs(workload: Workload) -> list[tuple[str, str]]:
        texts = [m["content"] for m in render(item(workload), config("L2·off·P2"))]
        return [(texts[0], texts[1]), (texts[2], texts[3])]

    for _, answer in pairs("qa"):
        assert answer.splitlines()[-1].startswith("Answer: ")
    for _, answer in pairs("code"):
        assert answer.startswith("```python\n") and answer.endswith("\n```")
        compile(answer.removeprefix("```python\n").removesuffix("\n```"), "example", "exec")
    spans = [(prompt, json.loads(answer)["spans"]) for prompt, answer in pairs("extract")]
    assert sorted(len(found) for _, found in spans) == [0, 1]  # one shows "no such clause"
    assert all(span in prompt for prompt, found in spans for span in found)


def test_types_are_frozen_and_strict_about_fields() -> None:
    with pytest.raises(ValidationError):
        item("qa").id = "other"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        CONFIGS[0].model_copy().label = "other"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        Config.model_validate({**CONFIGS[0].model_dump(), "temprature": 1})
    with pytest.raises(ValidationError):
        Item.model_validate({**item("qa").model_dump(), "workload": "chat"})

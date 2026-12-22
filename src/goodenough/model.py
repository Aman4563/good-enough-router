"""Types shared by the whole package."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

Workload = Literal["qa", "code", "extract"]
Split = Literal["train", "dev", "test"]
PromptStyle = Literal["P0", "P1", "P2"]


class Item(BaseModel):
    """One benchmark question."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    workload: Workload
    split: Split
    source_row: str
    router_text: str
    """What the router sees when it picks a configuration."""
    body: str
    """The question text, before a prompt template is applied."""
    gold: dict[str, object]
    """The reference answer. Only graders read it; it is never sent to a model."""


class Config(BaseModel):
    """One way to answer a prompt: a model, thinking on or off, and a prompt style."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str
    model: str
    think: bool
    prompt: PromptStyle
    num_predict: int
    """Most tokens the model may write, thinking included."""

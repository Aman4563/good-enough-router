"""Graders with fixed rules. They read the reference answer; the checks in `verify` don't."""

from pydantic import BaseModel, ConfigDict


class Grade(BaseModel):
    """The verdict on one answer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passed: bool
    score: float
    """F1 for questions and extraction, 1 or 0 for code. An answer can score well and still fail."""
    reason: str
    """A short fixed code, listed in docs/method.md."""

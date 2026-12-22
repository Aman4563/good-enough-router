"""Graders with fixed rules. They read the reference answer; the checks in `verify` don't."""

from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict


class Grade(BaseModel):
    """The verdict on one answer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passed: bool
    score: float
    """F1 for questions and extraction, 1 or 0 for code. An answer can score well and still fail."""
    reason: str
    """A short fixed code, listed in docs/method.md."""
    exact: bool | None = None
    """For questions, whether the words are the same as the reference's. Stricter than `passed`."""


REFUSED = ("tampered", "left_running")
"""The grader refused to judge. Honest code can get these too, so always report how many."""


def refusals(rows: Iterable[tuple[str, str]]) -> dict[str, dict[str, int]]:
    """How often each configuration got each `REFUSED` reason, from (configuration, reason) rows.

    Every configuration is listed, zeros included, so that a table can't leave the column out.
    """
    counts: dict[str, dict[str, int]] = {}
    for config, reason in rows:
        row = counts.setdefault(config, dict.fromkeys(REFUSED, 0))
        if reason in row:
            row[reason] += 1
    return counts

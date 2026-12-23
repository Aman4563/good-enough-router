"""Graders with fixed rules. They read the reference answer; the checks in `verify` don't."""

from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict


class Grade(BaseModel):
    """The verdict on one answer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passed: bool | None
    """None if the grader itself failed. Such an answer is neither right nor wrong."""
    score: float | None
    """F1 for questions and extraction, 1 or 0 for code. An answer can score well and still fail."""
    reason: str
    """A short fixed code, listed in docs/method.md."""
    exact: bool | None = None
    """For questions, whether the words are the same as the reference's. Stricter than `passed`."""
    detail: str = ""
    """What went wrong, if the grader failed."""


REFUSED = ("tampered", "left_running")
"""The grader refused to judge. Honest code can get these too, so always report how many."""
GRADER_ERROR = "grader_error"
"""The grader failed on this answer, which has to be looked at by hand."""


def refusals(rows: Iterable[tuple[str, str]]) -> dict[str, dict[str, int]]:
    """How often each configuration got a `REFUSED` reason or a grader error.

    The rows are (configuration, reason). Every configuration is listed, zeros included, so that a
    table can't leave the column out.
    """
    counts: dict[str, dict[str, int]] = {}
    for config, reason in rows:
        row = counts.setdefault(config, dict.fromkeys((*REFUSED, GRADER_ERROR), 0))
        if reason in row:
            row[reason] += 1
    return counts

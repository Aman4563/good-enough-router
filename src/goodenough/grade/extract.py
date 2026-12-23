"""Grading text copied out of a contract."""

import json
import re
from collections.abc import Sequence

from goodenough.grade import Grade

FENCE = "```"
WORD = re.compile(r"\w+")
INSIDE = re.compile(r"\w\w")
"""Two characters with no word boundary between them."""


def _no_repeated_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    found = {key.lower(): value for key, value in pairs}
    if len(found) != len(pairs):
        raise ValueError("repeated key")
    return found


def read_spans(output: str) -> list[str] | None:
    """The spans in ``{"spans": [...]}``, bare or in one code fence. None for anything else.

    A line break inside a string is accepted, though JSON asks for it to be escaped.
    """
    text = output.lstrip("\ufeff").strip()
    # Not a pattern: with many blank lines, one that fits here takes far too long to fail.
    if len(text) >= 2 * len(FENCE) and text.startswith(FENCE) and text.endswith(FENCE):
        text = text.removeprefix(FENCE).removesuffix(FENCE).lstrip(" \t")
        text = (text[4:] if text[:4].lower() == "json" else text).strip()
    try:
        data = json.loads(text, object_pairs_hook=_no_repeated_keys, strict=False)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or list(data) != ["spans"]:
        return None
    spans = data["spans"]
    if not isinstance(spans, list) or not all(isinstance(span, str) for span in spans):
        return None
    return spans


def _squash(text: str) -> str:
    return " ".join(text.casefold().split())


def _words(text: str) -> set[str]:
    return set(WORD.findall(text.casefold()))


def _quoted(quote: str, text: str) -> bool:
    """Whether the quote is in the text without starting or ending inside a word."""
    at = text.find(quote)
    while at >= 0:
        if at and INSIDE.match(text, at - 1):
            # No later place in this word can do either, so go on after it.
            word = WORD.match(text, at)
            at = text.find(quote, word.end() if word else at + 1)
        elif INSIDE.match(text, at + len(quote) - 1):
            at = text.find(quote, at + 1)
        else:
            return True
    return False


def quote_problem(spans: Sequence[str], window: str) -> str:
    """Why the spans aren't quotes from the window, or an empty string.

    Case and spacing may differ. A span may not start or end inside a word.
    """
    text = _squash(window)
    for span in spans:
        if not _words(span):
            return "empty_span"
        if not _quoted(_squash(span), text):
            return "not_verbatim"
    return ""


def _matches(spans: Sequence[str], gold: Sequence[str]) -> int:
    """The most spans that can be paired one-to-one with references they half overlap."""
    wanted = [_words(text) for text in gold]
    fits = []
    for span in spans:
        given = _words(span)
        fits.append([j for j, g in enumerate(wanted) if 2 * len(given & g) >= len(given | g)])
    owner: dict[int, int] = {}

    def place(i: int, tried: set[int]) -> bool:
        for j in fits[i]:
            if j not in tried:
                tried.add(j)
                if j not in owner or place(owner[j], tried):
                    owner[j] = i
                    return True
        return False

    return sum(place(i, set()) for i in range(len(spans)))


def grade_extract(output: str, window: str, gold: Sequence[str]) -> Grade:
    """Pass if F1 over spans is at least 2/3. With no gold spans, only an empty list passes."""
    if not all(_words(text) for text in gold):
        raise ValueError("a gold span has no words")
    spans = read_spans(output)
    problem = "bad_json" if spans is None else quote_problem(spans, window)
    if spans is None or problem:
        return Grade(passed=False, score=0.0, reason=problem)
    total = len(spans) + len(gold)
    if total == 0:
        return Grade(passed=True, score=1.0, reason="match")
    found = _matches(spans, gold)
    # Whole numbers, so that exactly 2/3 passes: 2 * found / total >= 2/3.
    passed = 3 * found >= total
    return Grade(passed=passed, score=2 * found / total, reason="match" if passed else "different")

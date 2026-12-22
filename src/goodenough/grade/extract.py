"""Grading text copied out of a contract."""

import json
import re
from collections.abc import Sequence

from goodenough.grade import Grade

FENCED = re.compile(r"```[ \t]*(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)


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
    fenced = FENCED.fullmatch(text)
    try:
        data = json.loads(
            fenced[1] if fenced else text, object_pairs_hook=_no_repeated_keys, strict=False
        )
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
    return set(re.findall(r"\w+", text.casefold()))


def quote_problem(spans: Sequence[str], window: str) -> str:
    """Why the spans aren't quotes from the window, or an empty string.

    Case and spacing may differ. A span may not start or end inside a word.
    """
    text = _squash(window)
    for span in spans:
        if not _words(span):
            return "empty_span"
        quote = _squash(span)
        start = r"(?<!\w)" if re.match(r"\w", quote) else ""
        end = r"(?!\w)" if re.search(r"\w\Z", quote) else ""
        if not re.search(start + re.escape(quote) + end, text):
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

"""Grading short answers to questions by the words they share with the reference."""

import re
import string
import unicodedata
from collections import Counter

from goodenough.grade import Grade

MARKER = re.compile(r"\banswer[*_]*\s*:", re.IGNORECASE)
LATEX = re.compile(r"\\(?:boxed|text|textbf|mathrm)\s*\{([^{}]*)\}")
# "J. K." or "J K", but not "C. A" at the end of one sentence and the start of the next.
INITIALS = re.compile(r"\b(?:[^\W\d_]\.\s*){2,}|\b[A-Z](?:[ ][A-Z])+\b")
_NUMBER = r"(\d+(?:\.\d+)?)"
RANGES = (
    re.compile(rf"\bbetween\s+{_NUMBER}\s+and\s+{_NUMBER}"),
    re.compile(rf"(?:\bfrom\s+)?(?<![\d.-]){_NUMBER}(?:\s*-\s*|\s+(?:to|until)\s+){_NUMBER}"),
)
ARTICLES = {"a", "an", "the"}
YES_NO = (["yes"], ["no"])
NEGATIONS = {"no", "not", "never", "neither", "nor", "none", "cannot", "without"}
NEGATIONS |= {"isnt", "wasnt", "arent", "werent", "didnt", "doesnt", "dont", "cant", "wont"}


def read_answer(output: str) -> str:
    """The first line with words after the last "Answer:", or the whole output if there is none."""
    before, *after = MARKER.split(output)
    text = before
    if after:
        lines = after[-1].splitlines()
        text = next((line for line in lines if any(map(str.isalnum, line))), "")
    while (plain := LATEX.sub(r"\1", text)) != text:
        text = plain
    return text.strip()


def words(text: str, *, hyphen: str = "") -> list[str]:
    """Lowercase words without punctuation or articles.

    Kept: punctuation inside a number, so 3.5 is not 35, except the comma in 1,500; a minus sign;
    and the ends of C++ and C#. Initials become one word and a range of numbers becomes 1986-2013.
    Articles stay if there is nothing else, as in the band name "The The". A hyphen between words
    becomes `hyphen`: nothing or a space.
    """
    text = unicodedata.normalize("NFKC", text)
    text = INITIALS.sub(lambda run: re.sub(r"[.\s]", "", run[0]) + " ", text).lower()
    text = re.sub("[\u2010-\u2015\u2212]", "-", text)
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    for span in RANGES:
        text = span.sub(r"\1-\2", text)
    kept: list[str] = []
    for i, char in enumerate(text):
        if char in string.punctuation or unicodedata.category(char).startswith("P"):
            before, after = text[i - 1 : i] if i else "", text[i + 1 : i + 2]
            in_number = before.isdigit() or (char == "-" and not before.strip())
            in_name = char in "+#" and (before.isalnum() or before == "+")
            if not (in_name or (in_number and after.isdigit())):
                kept.append(hyphen if char == "-" else "")
                continue
        kept.append(char)
    found = "".join(kept).split()
    return [word for word in found if word not in ARTICLES] or found


def _flaw(answer: list[str], gold: list[str]) -> str:
    """Why an answer that shares enough words is still wrong, or an empty string."""
    if answer.count("or") > gold.count("or"):
        return "hedged"
    if NEGATIONS.intersection(answer) != NEGATIONS.intersection(gold):
        return "negated"
    return "" if _numbers(answer) == _numbers(gold) else "wrong_number"


def _numbers(found: list[str]) -> set[str]:
    return {word for word in found if any(char.isdigit() for char in word)}


def _compare(given: list[str], wanted: list[str]) -> Grade:
    shared = (Counter(wanted) & Counter(given)).total()
    total = len(wanted) + len(given)
    # Whole numbers, so that exactly 0.8 passes: 2 * shared / total >= 0.8.
    reason = _flaw(given, wanted) or "match" if 10 * shared >= 4 * total else "different"
    return Grade(
        passed=reason == "match", score=2 * shared / total, reason=reason, exact=given == wanted
    )


def grade_qa(answer: str, gold: str) -> Grade:
    """Pass if the token F1 is at least 0.8. A yes or no reference needs exactly that word."""
    text = read_answer(answer)
    wanted, given = words(gold), words(text)
    if not wanted:
        raise ValueError("the gold answer has no words")
    if not given:
        return Grade(passed=False, score=0.0, reason="empty", exact=False)
    if wanted in YES_NO:
        same = given == wanted
        reason = "match" if same else "not_yes_no"
        return Grade(passed=same, score=float(same), reason=reason, exact=same)
    # Spider-Man can be written as one word or two, so each side is read both ways.
    grades = [
        _compare(words(text, hyphen=one), words(gold, hyphen=other))
        for one in ("", " ")
        for other in ("", " ")
    ]
    return max(grades, key=lambda grade: (grade.passed, grade.exact, grade.score))

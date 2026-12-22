"""Grading short answers to questions by the words they share with the reference."""

import re
import string
import unicodedata
from collections import Counter

from goodenough.grade import Grade

MARKER = re.compile(r"\banswer[*_]*\s*:", re.IGNORECASE)
ARTICLES = {"a", "an", "the"}
YES_NO = (["yes"], ["no"])
NEGATIONS = {"no", "not", "never", "neither", "nor", "none", "cannot", "without"}
NEGATIONS |= {"isnt", "wasnt", "arent", "werent", "didnt", "doesnt", "dont", "cant", "wont"}


def read_answer(output: str) -> str:
    """The text after the last "Answer:", or the whole output if there is none."""
    return MARKER.split(output)[-1].strip()


def words(text: str) -> list[str]:
    """Lowercase words without punctuation or articles.

    Punctuation inside a number stays, so 3.5 is not 35, except the comma in 1,500. So does a minus
    sign. Articles stay if there is nothing else, as in the band name "The The".
    """
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub("[\u2010-\u2015\u2212]", "-", text)
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    kept = []
    for i, char in enumerate(text):
        if char in string.punctuation or unicodedata.category(char).startswith("P"):
            before, after = text[i - 1 : i], text[i + 1 : i + 2]
            in_number = before.isdigit() or (char == "-" and not before.strip())
            if not (in_number and after.isdigit()):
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
    numbers = {word for word in gold if any(char.isdigit() for char in word)}
    return "" if numbers <= set(answer) else "wrong_number"


def grade_qa(answer: str, gold: str) -> Grade:
    """Pass if the token F1 is at least 0.8. A yes or no reference needs exactly that word."""
    wanted, given = words(gold), words(read_answer(answer))
    if not wanted:
        raise ValueError("the gold answer has no words")
    if not given:
        return Grade(passed=False, score=0.0, reason="empty")
    if wanted in YES_NO:
        same = given == wanted
        return Grade(passed=same, score=float(same), reason="match" if same else "not_yes_no")
    shared = (Counter(wanted) & Counter(given)).total()
    total = len(wanted) + len(given)
    # Whole numbers, so that exactly 0.8 passes: 2 * shared / total >= 0.8.
    reason = _flaw(given, wanted) or "match" if 10 * shared >= 4 * total else "different"
    return Grade(passed=reason == "match", score=2 * shared / total, reason=reason)

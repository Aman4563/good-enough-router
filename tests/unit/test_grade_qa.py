import json
from pathlib import Path

import pytest

from goodenough.grade.qa import grade_qa, read_answer

GOLDEN = Path(__file__).resolve().parents[1] / "fixtures/golden/qa.jsonl"


@pytest.mark.parametrize(
    ("answer", "gold", "passed", "reason"),
    [
        ("Answer: The Eiffel Tower.", "Eiffel Tower", True, "match"),
        ("It is in Paris.\nanswer :  EIFFEL   tower", "Eiffel Tower", True, "match"),
        ("**Answer:** Eiffel Tower", "Eiffel Tower", True, "match"),
        ("**Answer**: Eiffel Tower", "Eiffel Tower", True, "match"),
        ("Answer:\nEiffel Tower\n", "Eiffel Tower", True, "match"),
        ("Eiffel Tower", "Eiffel Tower", True, "match"),
        ("Answer: Yes.", "yes", True, "match"),
        ("Answer: yes, both", "yes", False, "not_yes_no"),
        ("Answer: yes or no", "yes", False, "not_yes_no"),
        ("Answer: yes no", "no", False, "not_yes_no"),
        ("", "yes", False, "empty"),
        ("", "Eiffel Tower", False, "empty"),
        ("Eiffel Tower\nAnswer:", "Eiffel Tower", False, "empty"),
        ("Answer: ...", "Eiffel Tower", False, "empty"),
        ("Answer: the", "The The", False, "different"),
    ],
)
def test_qa_cases(answer: str, gold: str, passed: bool, reason: str) -> None:
    grade = grade_qa(answer, gold)
    assert (grade.passed, grade.reason) == (passed, reason)


@pytest.mark.parametrize(
    ("answer", "gold", "reason"),
    [
        ("Answer: Paris\nAnswer: London", "Paris", "different"),
        ("Answer: Paris, London, Rome, Berlin", "Paris", "different"),
        ("Answer: Paris/London", "Paris", "different"),
        # Each of these four has a token F1 of at least 0.8.
        ("Answer: John Fitzgerald Kennedy Junior or Nixon", "John Fitzgerald Kennedy Junior", "or"),
        ("Answer: not the Royal Albert Hall", "Royal Albert Hall", "negated"),
        ("Answer: it isn't Royal Albert Concert Hall", "Royal Albert Concert Hall", "negated"),
        ("Answer: 6 March 1836 in San Antonio", "5 March 1836 in San Antonio", "wrong_number"),
        ("Answer: 35 million", "3.5 million", "different"),
        (
            "Answer: 35 million people in Lagos city",
            "3.5 million people in Lagos city",
            "num",
        ),
        ("Answer: 5", "-5", "different"),
    ],
)
def test_qa_tricks(answer: str, gold: str, reason: str) -> None:
    grade = grade_qa(answer, gold)
    names = {"or": "hedged", "num": "wrong_number"}
    assert (grade.passed, grade.reason) == (False, names.get(reason, reason))


@pytest.mark.parametrize(
    ("answer", "gold"),
    [
        ("1,500", "1500"),
        ("1990\u20131995", "1990-1995"),
        ("U.S.", "US"),
        ("\u201cHello\u201d", "Hello"),
        ("No Country for Old Men", "No Country for Old Men"),
        ("The The", "The The"),
        ("Pride or Prejudice", "Pride or Prejudice"),
    ],
)
def test_qa_reads_fairly(answer: str, gold: str) -> None:
    assert grade_qa(f"Answer: {answer}", gold).passed


@pytest.mark.parametrize(
    ("answer", "gold"),
    [
        ("J. K. Rowling", "J.K. Rowling"),
        ("J K Rowling", "J. K. Rowling"),
        ("A. A. Milne", "A.A. Milne"),
        ("Spider Man", "Spider-Man"),
        ("Spiderman", "Spider-Man"),
        ("1986\u20132013", "from 1986 to 2013"),
        ("between 1986 and 2013", "1986-2013"),
        ("\\boxed{Paris}", "Paris"),
        ("$\\boxed{\\text{Paris}}$", "Paris"),
        ("Paris\nParis is the capital of France.", "Paris"),
        ("\n\n  Paris\n\nI hope this helps!", "Paris"),
        ("C++", "C++"),
        ("Spider-Man", "Spider Man"),
        ("Spider-Man", "Spiderman"),
        ("non fiction book", "non-fiction book"),
        ("1st Baron Foo of Bar", "first Baron Foo of Bar"),
        ("Third Baron Foo of Bar", "3rd Baron Foo of Bar"),
        ("\uff30aris", "Paris"),
        ("Zu\u0308rich", "Z\u00fcrich"),
    ],
)
def test_same_answer_written_differently(answer: str, gold: str) -> None:
    grade = grade_qa(f"Answer: {answer}", gold)
    assert grade.passed and grade.exact


@pytest.mark.parametrize(
    ("answer", "gold"),
    [
        ("C", "C++"),
        ("C++", "C"),
        ("C", "C#"),
        ("3-1", "1-3"),
        ("Super Bowl 50 1999", "Super Bowl 50"),
        ("16 March 1990", "March 1990"),
        ("2013 to 1986", "1986 to 2013"),
        ("non-fiction book", "fiction book"),
        ("anti-war film", "war film"),
        ("co-founder of Apple", "founder of Apple"),
        ("half-brother of Napoleon", "brother of Napoleon"),
        ("fiction book", "non-fiction book"),
        ("2nd Baron Foo of Bar", "first Baron Foo of Bar"),
        ("1st Baron Foo of Bar", "second Baron Foo of Bar"),
    ],
)
def test_different_answers_that_look_alike(answer: str, gold: str) -> None:
    assert not grade_qa(f"Answer: {answer}", gold).passed


@pytest.mark.parametrize(
    "word", ["no", "not", "never", "neither", "nor", "none", "cannot", "without", "isn't", "don't"]
)
def test_an_added_negation_fails(word: str) -> None:
    gold = "Royal Albert Concert Hall"
    assert grade_qa(f"Answer: {word} {gold}", gold).reason == "negated"
    assert grade_qa(f"Answer: {gold}", f"{word} {gold}").reason == "negated"


@pytest.mark.parametrize(
    ("answer", "gold"),
    [
        ("John Quincy Adams", "John Adams"),
        ("Vice President of the United States", "President of the United States"),
        ("South Korea national football team", "North Korea national football team"),
        ("Royal Hall", "Royal Albert Hall"),
    ],
)
def test_wrong_answers_that_pass(answer: str, gold: str) -> None:
    """Not wanted, but what an F1 of 0.8 allows. docs/method.md lists them; `exact` is False."""
    grade = grade_qa(f"Answer: {answer}", gold)
    assert grade.passed and grade.exact is False


@pytest.mark.parametrize(
    ("answer", "gold"),
    [("Paris, France", "Paris"), ("two", "2"), ("Zurich", "Z\u00fcrich"), ("Smith", "John Smith")],
)
def test_right_answers_that_fail(answer: str, gold: str) -> None:
    """Too strict, but kept. docs/method.md lists them."""
    assert not grade_qa(f"Answer: {answer}", gold).passed


def test_score_is_token_f1() -> None:
    assert grade_qa("Answer: red blue", "red green").score == pytest.approx(0.5)
    # Four of six words right is exactly 0.8, which passes.
    four_of_six = grade_qa("Answer: big old red barn near town", "big old red barn")
    assert (four_of_six.passed, four_of_six.score) == (True, pytest.approx(0.8))
    assert not grade_qa("Answer: one two three four five six seven", "one two three four").passed


def test_empty_gold_is_refused() -> None:
    with pytest.raises(ValueError, match="gold"):
        grade_qa("Answer: x", " ")


def test_read_answer() -> None:
    assert read_answer("Answer: a\nAnswer: b") == "b"
    assert read_answer("no marker") == "no marker"
    assert read_answer("The answers: a") == "The answers: a"


def test_golden() -> None:
    rows = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 20
    wrong = [r["id"] for r in rows if grade_qa(r["output"], r["gold"]).passed != r["passed"]]
    assert wrong == []

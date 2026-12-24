import json
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from goodenough.grade.extract import grade_extract, read_spans, sentence_starts

GOLDEN = Path(__file__).resolve().parents[1] / "fixtures/golden/extract.jsonl"
WINDOW = (
    "This Agreement is governed by the laws of Ostrel.\n"
    "Either party may end it on ten days'  written notice. Fees are due monthly. "
    "Goods ship on Mondays."
)
LAW = "This Agreement is governed by the laws of Ostrel."
NOTICE = "Either party may end it on ten days' written notice."
FEES = "Fees are due monthly."
GOODS = "Goods ship on Mondays."


def spans(*texts: object) -> str:
    return json.dumps({"spans": list(texts)})


@pytest.mark.parametrize(
    ("output", "gold", "passed", "reason"),
    [
        (spans(LAW), [LAW], True, "match"),
        (spans(NOTICE), [NOTICE], True, "match"),
        (spans(LAW.upper()), [LAW], True, "match"),
        (spans("governed by  the laws\nof Ostrel"), [LAW], True, "match"),
        (f"```json\n{spans(LAW)}\n```", [LAW], True, "match"),
        (f"  ```\n{spans(LAW)}\n```\n", [LAW], True, "match"),
        ('{ "Spans" : [] }', [], True, "match"),
        (spans(), [], True, "match"),
        ("\ufeff" + spans(LAW), [LAW], True, "match"),
        (f"```json {spans(LAW)} ```", [LAW], True, "match"),
        (f"```{spans(LAW)}```", [LAW], True, "match"),
        ('{"spans": ["This Agreement is governed\nby the laws of Ostrel."]}', [LAW], True, "match"),
        (spans(), [LAW], False, "different"),
        (spans(LAW), [], False, "different"),
        (spans("Ostrel law governs this Agreement."), [LAW], False, "not_verbatim"),
        (spans(LAW, FEES), [LAW], True, "match"),
        (spans(LAW, FEES, GOODS), [LAW], False, "different"),
        (spans(FEES), [LAW], False, "different"),
        (f"Here it is: {spans(LAW)}", [LAW], False, "bad_json"),
        (f"```json\n{spans(LAW)}\n```\nDone.", [LAW], False, "bad_json"),
        (f"```json\n{spans(LAW)}\n```\n```json\n{spans(LAW)}\n```", [LAW], False, "bad_json"),
        ("", [], False, "bad_json"),
        ("[]", [], False, "bad_json"),
        ("{}", [], False, "bad_json"),
        ("null", [], False, "bad_json"),
        ('{"spans": null}', [], False, "bad_json"),
        ('{"spans": [], "note": "none"}', [], False, "bad_json"),
        (spans(1), [LAW], False, "bad_json"),
        (json.dumps({"spans": LAW}), [LAW], False, "bad_json"),
        ("[" * 200_000, [LAW], False, "bad_json"),
    ],
)
def test_extract_cases(output: str, gold: list[str], passed: bool, reason: str) -> None:
    grade = grade_extract(output, WINDOW, gold)
    assert (grade.passed, grade.reason) == (passed, reason)


@pytest.mark.parametrize(
    ("output", "gold", "reason"),
    [
        (spans(WINDOW), [LAW], "different"),
        (spans(LAW, NOTICE, FEES, GOODS), [FEES], "different"),
        (spans(LAW, LAW, LAW), [LAW], "different"),
        (spans(""), [], "empty_span"),
        (spans("   "), [], "empty_span"),
        (spans("."), [LAW], "empty_span"),
        (spans(LAW, ""), [LAW], "empty_span"),
        (spans("greement is governed by the laws of Ostrel"), [LAW], "not_verbatim"),
        (spans("This Agreement is governed by the laws of Ost"), [LAW], "not_verbatim"),
        ('{"spans": ["Fees are due monthly."], "spans": []}', [], "bad_json"),
        ('{"spans": ["Fees are due monthly."], "SPANS": []}', [], "bad_json"),
    ],
)
def test_extract_tricks(output: str, gold: list[str], reason: str) -> None:
    grade = grade_extract(output, WINDOW, gold)
    assert (grade.passed, grade.reason) == (False, reason)


@pytest.mark.parametrize(
    "output",
    [
        "```json" + "\n" * 100_000 + "x",
        "```json" + " " * 100_000 + "x```",
        "```json\n{" + "\n" * 100_000 + "``` x",
        "```" * 100_000,
        "```" * 100_000 + "x",
        "\n" * 100_000 + "x",
        spans("a " * 50_000 + "b"),
        spans("a" * 50_000),
        spans("." * 100_000),
        spans(*["a"] * 20_000),
    ],
)
def test_no_reply_takes_long(output: str) -> None:
    start = time.perf_counter()
    assert not grade_extract(output, "a " * 100_000 + "a" * 100_000, ["a c d"]).passed
    assert time.perf_counter() - start < 2


@pytest.mark.parametrize("fence", ["``", "```", "````", "`````", "```json", "```json```x"])
def test_part_of_a_fence_is_not_json(fence: str) -> None:
    assert read_spans(fence) is None


def test_a_quote_may_start_inside_a_word_and_again_outside() -> None:
    assert grade_extract(spans("due"), "undue, overdue, due.", ["due"]).passed
    assert not grade_extract(spans("due"), "undue, overdue, dues.", ["due"]).passed


def test_matching_is_the_best_one_to_one() -> None:
    # The first span fits both references. Taking the first fit would leave the second with none.
    window = "a b c d e f g"
    gold = ["a b c d", "a b c"]
    assert grade_extract(spans("a b c", "a b c d e f g"), window, gold).score == 1.0


def test_half_the_words_in_common_is_enough() -> None:
    window = "a b c d e f g"
    assert grade_extract(spans("a b"), window, ["a b c d"]).passed
    assert not grade_extract(spans("a b"), window, ["a b c d e"]).passed


def test_score_is_f1() -> None:
    assert grade_extract(spans(LAW, FEES), WINDOW, [LAW]).score == pytest.approx(2 / 3)


def test_gold_without_words_is_refused() -> None:
    with pytest.raises(ValueError, match="gold"):
        grade_extract(spans(), WINDOW, [" "])


def test_golden() -> None:
    rows = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 20
    wrong = [
        r["id"]
        for r in rows
        if grade_extract(r["output"], r["window"], r["gold"]).passed != r["passed"]
    ]
    assert wrong == []


LEASE = (
    "This Lease is made on May 2, 2019 between Harrow Mills, Inc. and Ida B. Tolquist (the "
    '"Tenant"). Rent is due on Mondays. The Tenant keeps the keys.'
)
MADE = LEASE.partition(" Rent")[0]


def _spans(*spans: str) -> str:
    return json.dumps({"spans": spans})


@pytest.mark.parametrize(
    ("quote", "passed"),
    [
        ("May 2, 2019", True),
        ("made on May 2, 2019 between Harrow Mills", True),
        (MADE, True),
        (MADE.upper(), True),
        (f"{MADE} Rent is due on Mondays.", False),
        (LEASE, False),
        ("Rent is due on Mondays.", False),
    ],
)
def test_a_short_span_may_be_quoted_with_its_sentence(quote: str, passed: bool) -> None:
    assert grade_extract(_spans(quote), LEASE, ["May 2, 2019"]).passed is passed


def test_the_sentence_counts_as_one_span() -> None:
    assert grade_extract(_spans(MADE), LEASE, ["May 2, 2019", "Mondays"]).passed
    assert not grade_extract(_spans(MADE), LEASE, ["May 2, 2019", "Mondays", "the keys"]).passed
    many = _spans(MADE, "Rent is due on Mondays.", "The Tenant keeps the keys.")
    assert not grade_extract(many, LEASE, ["May 2, 2019"]).passed


def test_a_long_span_needs_half_of_the_words_as_before() -> None:
    six = "made on May 2, 2019 between"
    assert len(six.split()) == 6
    assert not grade_extract(_spans(MADE), LEASE, [six]).passed
    assert grade_extract(_spans(MADE), LEASE, ["made on May 2, 2019"]).passed


def test_a_span_inside_a_longer_word_is_not_held() -> None:
    text = "The term runs until 12 May 20190 at the mill in Ostrel, by the lake and the road."
    assert not grade_extract(_spans(text), text, ["May 2019"]).passed


def test_endless_text_without_a_full_stop_is_not_a_sentence() -> None:
    text = "May 2, 2019 " + " ".join(f"mill{i}" for i in range(300))
    assert not grade_extract(_spans(text), text, ["May 2, 2019"]).passed


@pytest.mark.parametrize("piece", ["_", ".", ". ", " ", ".' ", "a.", '"', ".)"])
def test_finding_sentences_takes_linear_time(piece: str) -> None:
    text = f"May 2, 2019 {piece * 200_000} x"
    started = time.monotonic()
    sentence_starts(text)
    assert time.monotonic() - started < 2


def test_where_sentences_start() -> None:
    text = (
        'Mr. J. Hesk of Merrin Inc. (U.S. Division) agrees. See Section 5. "Mill" is defined. x. y'
    )
    assert [text[at:][:6] for at in sentence_starts(text)] == ["See Se", '"Mill"']


NEXT = "Rent is due on Mondays."


@pytest.mark.parametrize(
    "change",
    [str.lower, str.upper, str.title, lambda text: text.replace(" ", " \n  ")],
    ids=["lower", "upper", "title", "spacing"],
)
def test_a_second_sentence_is_seen_whatever_the_case_or_spacing(
    change: Callable[[str], str],
) -> None:
    gold = ["May 2, 2019"]
    assert grade_extract(_spans(change(MADE)), LEASE, gold).passed
    assert not grade_extract(_spans(change(f"{MADE} {NEXT}")), LEASE, gold).passed
    assert not grade_extract(_spans(change(LEASE)), LEASE, gold).passed


def test_sentences_are_those_of_the_contract_when_its_spacing_differs() -> None:
    window = LEASE.replace(" ", "\n\n   ")
    assert grade_extract(_spans(MADE.lower()), window, ["May 2, 2019"]).passed
    assert not grade_extract(_spans(LEASE.lower()), window, ["May 2, 2019"]).passed


def test_a_quote_found_twice_needs_one_place_inside_a_sentence() -> None:
    quote = "ends on may 2, 2019. rent is due"
    two = "It ends on May 2, 2019. Rent is due."
    one = "The list: ends on May 2, 2019. rent is due then"
    gold = ["May 2, 2019"]
    assert not grade_extract(_spans(quote), two, gold).passed
    assert not grade_extract(_spans(quote), f"{two} {two}", gold).passed
    assert grade_extract(_spans(quote), f"{two} {one}", gold).passed
    assert grade_extract(_spans(quote), f"{one}. {two}", gold).passed


def test_letters_that_grow_in_lower_case_do_not_shift_the_place() -> None:
    window = f"{'Stra\u00dfe \u0130 ' * 20}End. {LEASE}"
    assert grade_extract(_spans(MADE.lower()), window, ["May 2, 2019"]).passed
    assert not grade_extract(_spans(f"{MADE} {NEXT}".lower()), window, ["May 2, 2019"]).passed


@pytest.mark.parametrize(("words", "passed"), [(150, True), (151, False)])
def test_the_longest_text_that_counts_as_a_sentence(words: int, passed: bool) -> None:
    text = "May 2, 2019 " + " ".join(f"mill{i}" for i in range(words - 3))
    assert grade_extract(_spans(text), text, ["May 2, 2019"]).passed is passed

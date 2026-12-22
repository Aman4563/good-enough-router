import json
from pathlib import Path

import pytest

from goodenough.grade.extract import grade_extract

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

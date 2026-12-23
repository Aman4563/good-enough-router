"""How rows of each source become items, and which rows are left out."""

import json
from typing import Any

import pytest
from source_rows import LAW, contract, message, problem, question

from goodenough.data import code, extract, ood, qa
from goodenough.data.common import private_detail
from goodenough.grade.extract import grade_extract
from goodenough.grade.qa import grade_qa
from goodenough.grade.verify import verify


@pytest.mark.parametrize(
    "text",
    [
        "write to ida.tolquist+mill@example.co.uk now",
        "call 212-555-0100",
        "call (212) 555-0100 today",
        "call 212.555.0100",
        "+44 20 7946 0958",
        "Fax: 5550100",
        "telephone no. 555 0100",
        "AKIA" + "ABCDEFGHIJKLMNOP",
        "ghp_" + "a1" * 18,
        "-----BEGIN RSA " + "PRIVATE KEY-----",
        "api_key = '" + "q8Zx71LmP0" * 2 + "'",
    ],
)
def test_private_details_are_found(text: str) -> None:
    assert private_detail(text)


@pytest.mark.parametrize(
    "text",
    [
        "from 1995-1998 and 2001\u20132005",
        "on 2020-01-15 at 10:30",
        "a population of 1,234,567 in 2010",
        "Section 12.3.4 and 100 200 300",
        "ISBN 978-3-16-148410-0",
        "@decorator and a @ b",
        "the key is under the mat",
        "[1000, 2000, 3000]",
        "rose by 172 (+10.8%) from 2010",
        "worth +1000 or -500 points",
        "a change of +0.33% and +444",
    ],
)
def test_ordinary_text_is_kept(text: str) -> None:
    assert not private_detail(text)


def test_question_layout() -> None:
    made = qa.make(question(3))
    assert made.router_text == "How many mills does Velmar number 3 have?"
    parts = made.body.split("\n\n")
    assert len(parts) == 11
    assert parts[1] == "Velmar\nVelmar number 3 is a town.  It has 4 mills."
    assert parts[-1] == f"Question: {made.router_text}"
    assert made.gold == {"answer": "4"}
    assert grade_qa("Answer: 4", str(made.gold["answer"])).passed


def test_filters_drop_contact_details() -> None:
    mail = "Write to ida@example.org. "
    pages = question(1)["context"]
    pages = {**pages, "sentences": [[mail], *pages["sentences"][1:]]}
    chosen = qa.choose([question(1, context=pages), question(2)])
    assert [row.source_row for row in chosen.items] == ["q0002"]
    assert chosen.rejected == {"contact_details": 1}

    rows = [
        problem(1, instruct_prompt="Mail ida@example.org"),
        problem(2, test=problem(2)["test"] + "# 212-555-0100\n"),
        problem(3),
    ]
    picked = code.choose(rows)
    assert [row.source_row for row in picked.items] == ["BigCodeBench/3"]
    assert picked.rejected == {"contact_details": 2}

    texts = ood.choose([message(1, text="I am ida@example.org"), message(2)])
    assert [row.source_row for row in texts.items] == ["m0002"]
    assert texts.rejected == {"contact_details": 1}


def test_question_rejections() -> None:
    few = question(1)["context"]
    few = {"title": few["title"][:4], "sentences": few["sentences"][:4]}
    rows = [
        question(1, context=few),
        question(2, answer="?!"),
        question(3, answer="Nowhere at all"),
        question(4, answer="yes"),
        question(5),
        question(6, question=question(5)["question"].upper()),
    ]
    chosen = qa.choose(rows)
    assert [row.source_row for row in chosen.items] == ["q0004", "q0005"]
    assert chosen.rejected == {
        "answer_not_in_passages": 1,
        "duplicate": 1,
        "not_ten_paragraphs": 1,
        "unusable_answer": 1,
    }
    assert chosen.rows == 6


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"libs": "['requests']"}, "network_library"),
        ({"code_prompt": "import urllib.request\ndef task_func(x):\n"}, "network_library"),
        ({"canonical_solution": "    from http import client\n"}, "network_library"),
        ({"libs": "['sklearn']"}, "other_package"),
        ({"canonical_solution": "    import scipy.stats\n"}, "other_package"),
        ({"test": "from faker import Faker\n" + problem(1)["test"]}, "tests_need_other_package"),
        ({"test": "import socket\n" + problem(1)["test"]}, "network_library"),
        ({"entry_point": "other"}, "other_entry_point"),
    ],
)
def test_problems_that_are_left_out(changes: dict[str, Any], reason: str) -> None:
    assert code.choose([problem(1, **changes)]).rejected == {reason: 1}


def test_problem_layout() -> None:
    tests = "import pytz\nfrom mpl_toolkits import mplot3d\n" + problem(1)["test"]
    row = problem(1, libs="['numpy', 'pandas', 'matplotlib', 're']", test=tests)
    (made,) = code.choose([row]).items
    assert made.router_text == made.body == row["instruct_prompt"]
    assert made.gold == {
        "solution": row["code_prompt"] + row["canonical_solution"],
        "tests": tests,
    }


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("p = patch(f'{__name__}.print')\n        p.start()", True),
        ("self.p = patch('__main__.open')\n        self.p.start()", True),
        ("patch(f'{__name__}.print').start()", True),
        ("p = patch(f'{__name__}.print')\n        p.start()\n        p.stop()", False),
        (
            "p = patch(f'{__name__}.print')\n        p.start()\n        self.addCleanup(p.stop)",
            False,
        ),
        ("p = patch(f'{__name__}.print')\n        p.start()\n        patch.stopall()", False),
        ("p = patch('os.getcwd')\n        p.start()", False),
        ("p = patch(f'{__name__}.helper')\n        p.start()", False),
        ("with patch(f'{__name__}.print'):\n            pass", False),
    ],
)
def test_patches_that_never_stop(body: str, expected: bool) -> None:
    source = (
        "import unittest\nfrom unittest.mock import patch\n"
        f"class TestCases(unittest.TestCase):\n    def test_one(self):\n        {body}\n"
    )
    assert code.never_stops_a_patch(source) is expected


def test_gold_inside_window() -> None:
    pool = extract.choose([contract(n) for n in range(20)])
    assert len(pool.items) == 20
    for pair in pool.items:
        for present, made in ((True, pair.present), (False, pair.absent)):
            window = str(made.gold["window"])
            spans = made.gold["spans"]
            assert isinstance(spans, list)
            assert bool(spans) is present
            assert all(span in window for span in spans)
            assert len(window.split()) <= extract.WINDOW_WORDS
            assert made.body.partition("Contract text:\n")[2] == window
            reply = json.dumps({"spans": spans})
            assert grade_extract(reply, window, spans).passed
            assert verify("extract", made.body, reply)


def test_a_window_never_cuts_a_clause() -> None:
    long = "This Agreement is governed by " + " ".join(f"law{i}" for i in range(300)) + "."
    pool = extract.choose([contract(n, law=long) for n in range(20)])
    for pair in pool.items:
        for made in (pair.present, pair.absent):
            if made.gold["clause"] == "Governing Law":
                assert ("law150" in str(made.gold["window"])) is bool(made.gold["spans"])
                assert made.gold["spans"] in ([], [long])


def test_a_clause_longer_than_the_window_is_never_used() -> None:
    long = " ".join(f"law{i}" for i in range(950))
    book = extract.read(0, contract(0, law=long))
    assert extract.starts(book, "Governing Law", present=True) == []
    assert extract.starts(book, "Renewal Term", present=True)


def test_window_text_repeated_without_a_label_is_not_absent() -> None:
    """The label marks one of two copies, so a window with the other doesn't lack the clause."""
    copy = LAW.format("Velmar 1")
    book = extract.read(1, contract(1, extra=copy.upper().replace(" ", "\n")))
    for start in extract.starts(book, "Governing Law", present=False):
        window = str(extract.make(book, "Governing Law", start).gold["window"])
        assert copy.lower() not in " ".join(window.lower().split())


def test_windows_avoid_contact_details() -> None:
    pool = extract.choose([contract(n, extra="call 212-555-0100 now") for n in range(20)])
    assert pool.items
    for pair in pool.items:
        for made in (pair.present, pair.absent):
            assert "212-555-0100" not in str(made.gold["window"])


def test_contract_rejections() -> None:
    empty = contract(3)
    for asked in empty["paragraphs"][0]["qas"]:
        asked["answers"] = []
    copy = contract(1)
    short = contract(4, filler=20, extra="call 212-555-0100 now")
    pool = extract.choose([contract(1), copy, empty, short])
    assert [pair.source_row for pair in pool.items] == ["0"]
    assert pool.rejected == {"contact_details": 1, "near_duplicate": 1, "no_window_with_clause": 1}


def test_repeated_and_overlapping_labels_are_one_span() -> None:
    row = contract(5)
    page = row["paragraphs"][0]
    law = LAW.format("Pellan 5")
    start = page["context"].index(law)
    page["context"] += f" {law}"
    page["qas"][0]["answers"] = [
        {"text": law[:20], "answer_start": start},
        {"text": law[15:], "answer_start": start + 15},
        {"text": law, "answer_start": page["context"].rindex(law)},
    ]
    row["paragraphs"][0]["context"] = page["context"]
    book = extract.read(5, row)
    spans = [extract.make(book, "Governing Law", s).gold["spans"] for s in range(690, 700)]
    assert all(found == [law] for found in spans)


@pytest.mark.parametrize(
    ("first", "gap", "second", "joined"),
    [
        ("Hesk Mills may", "\n   ", "inspect the books.", True),
        ("Hesk Mills may inspect", ", ", "once a year, the books.", True),
        ("Hesk Mills may inspect the books.", " ", "It must ask first.", False),
        ('Hesk Mills may "inspect the books."', "\n", "It must ask first.", False),
        ("Hesk Mills may inspect the books", ". ", "It must ask first.", False),
        ("Hesk Mills may", " never ", "inspect the books.", False),
    ],
)
def test_a_sentence_labelled_in_two_parts_is_one_span(
    first: str, gap: str, second: str, joined: bool
) -> None:
    row = contract(5, law=f"{first}{gap}{second}")
    page = row["paragraphs"][0]
    page["qas"][0]["answers"] = [
        {"text": text, "answer_start": page["context"].index(text)} for text in (first, second)
    ]
    book = extract.read(5, row)
    expected = [f"{first}{gap}{second}"] if joined else [first, second]
    assert extract.make(book, "Governing Law", 0).gold["spans"] == expected


def test_a_label_that_cuts_a_word_is_never_used() -> None:
    row = contract(6)
    page = row["paragraphs"][0]
    law = LAW.format("Drovik 6")
    page["qas"][0]["answers"] = [{"text": law[2:], "answer_start": page["context"].index(law) + 2}]
    book = extract.read(6, row)
    assert extract.starts(book, "Governing Law", present=True) == []


def test_router_text_of_a_contract() -> None:
    book = extract.read(2, contract(2))
    made = extract.make(book, "Governing Law", 0)
    question = 'Find "Governing Law". Details: which one?'
    first = " ".join(f"a2w{i}" for i in range(60))
    assert made.router_text == f"{question}\n\n{first}"
    assert made.body.startswith(f"{question}\n\nContract text:\na2w0 a2w1")
    assert made.source_row == "2/Governing Law/0"


def test_unfamiliar_input_is_english_first_prompts() -> None:
    rows = [
        message(1),
        message(2, lang="es"),
        message(3, parent_id="m0001"),
        message(4, role="assistant"),
        message(5, text=" tell me STORY number 1. "),
        message(6, text="  "),
        message(7),
    ]
    chosen = ood.choose(rows)
    assert [row.source_row for row in chosen.items] == ["m0001", "m0007"]
    assert chosen.rejected == {"duplicate": 1, "empty": 1, "not_an_english_first_prompt": 3}

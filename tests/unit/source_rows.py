"""Invented rows in each source's layout. All of the text was written for these tests."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from goodenough.data.fetch import Source

PLACES = [
    "Ostrel",
    "Velmar",
    "Merrin",
    "Tolquay",
    "Hesk",
    "Pellan",
    "Drovik",
    "Sarnow",
    "Ulm",
    "Ybb",
]


def question(n: int, **changes: Any) -> dict[str, Any]:
    paragraphs = [
        [f"{p} number {n} is a town. ", f" It has {n + i} mills."] for i, p in enumerate(PLACES)
    ]
    row = {
        "id": f"q{n:04}",
        "question": f"How many mills does Velmar number {n} have? ",
        "answer": str(n + 1),
        "type": "bridge",
        "level": "hard",
        "supporting_facts": {"title": ["Velmar"], "sent_id": [1]},
        "context": {"title": PLACES, "sentences": paragraphs},
    }
    return row | changes


def problem(n: int, **changes: Any) -> dict[str, Any]:
    row = {
        "task_id": f"BigCodeBench/{n}",
        "complete_prompt": "",
        "instruct_prompt": (
            f"Add {n} to a number. {' '.join(f'Note{n}n{i}' for i in range(20))}\n"
            "```\nimport math\ndef task_func(x):\n```"
        ),
        "canonical_solution": (
            f"    steps = [{', '.join(f'step{n}n{i}' for i in range(9))}]\n    return x + {n}\n"
        ),
        "code_prompt": "import math\ndef task_func(x):\n",
        "test": (
            "import unittest\nclass TestCases(unittest.TestCase):\n"
            f"    def test_one(self):\n        self.assertEqual(task_func(1), {n + 1})\n"
        ),
        "entry_point": "task_func",
        "doc_struct": "{}",
        "libs": "['math']",
    }
    return row | changes


LAW = "This Agreement is governed by the laws of {}."
RENEWAL = "The term renews for {} years at a time."


def contract(
    n: int, *, filler: int = 700, law: str | None = None, extra: str = "", filer: str = ""
) -> dict[str, Any]:
    """A contract with a Governing Law clause in the middle and a Renewal Term clause at the end."""
    law = LAW.format(f"{PLACES[n % 10]} {n}") if law is None else law
    renewal = RENEWAL.format(n + 2)

    def pad(part: str) -> str:
        return " ".join(f"{part}{n}w{i}" for i in range(filler))

    context = f"{pad('a')}\n{law}\n{pad('b')} {extra} {pad('c')}\n{renewal}"

    def ask(clause: str, text: str) -> dict[str, Any]:
        found = [{"text": text, "answer_start": context.index(text)}] if text else []
        return {
            "id": f"CONTRACT {n}__{clause}",
            "question": f'Find "{clause}".\u00a0 Details: which one? ',
            "answers": found,
            "is_impossible": not found,
        }

    clauses = {"Governing Law": law, "Renewal Term": renewal, "Audit Rights": "", "Parties": ""}
    asked = [ask(clause, text) for clause, text in clauses.items()]
    title = f"{filer or f'Contract{n}'}, INC_01_02_2003-EX-10.{n}-CONTRACT"
    return {"title": title, "paragraphs": [{"context": context, "qas": asked}]}


def message(n: int, **changes: Any) -> dict[str, Any]:
    row = {
        "message_id": f"m{n:04}",
        "parent_id": None,
        "text": f"Tell me story number {n}.",
        "role": "prompter",
        "lang": "en",
        "deleted": False,
    }
    return row | changes


def write_sources(
    folder: Path,
    *,
    questions: list[dict[str, Any]] | None = None,
    problems: list[dict[str, Any]] | None = None,
    contracts: list[dict[str, Any]] | None = None,
    messages: list[dict[str, Any]] | None = None,
) -> dict[str, Source]:
    """Write the four files and return their pins."""
    folder.mkdir(parents=True, exist_ok=True)
    tables = {
        "hotpotqa": questions or [question(n) for n in range(30)],
        "bigcodebench": problems or [problem(n) for n in range(30)],
        "oasst2": messages or [message(n) for n in range(12)],
    }
    for name, rows in tables.items():
        pq.write_table(pa.Table.from_pylist(rows), folder / f"{name}.parquet")
    data = {"version": "test", "data": contracts or [contract(n) for n in range(30)]}
    (folder / "cuad.json").write_text(json.dumps(data), encoding="utf-8")
    pins = {}
    for name in ("hotpotqa", "bigcodebench", "cuad", "oasst2"):
        file = f"{name}.json" if name == "cuad" else f"{name}.parquet"
        content = (folder / file).read_bytes()
        pins[name] = Source(
            repo=f"datasets/example/{name}",
            revision="0" * 40,
            path=f"data/{file}",
            file=file,
            size=len(content),
            sha256=hashlib.sha256(content).hexdigest(),
        )
    return pins

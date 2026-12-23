"""Finding a clause in a piece of a contract, from CUAD. Each contract gives at most one item."""

import json
import re
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from goodenough.data.common import (
    PRIVATE,
    Draft,
    Pool,
    near_duplicates,
    private_detail,
    rank,
)
from goodenough.grade.extract import grade_extract, quote_problem, sentence_starts

CLAUSES = (
    "Governing Law",
    "Expiration Date",
    "Effective Date",
    "Anti-Assignment",
    "Cap On Liability",
    "License Grant",
    "Audit Rights",
    "Termination For Convenience",
    "Post-Termination Services",
    "Renewal Term",
)
WINDOW_WORDS = 900
ROUTER_WORDS = 60

GROUP_RUN_WORDS = 5
SAME_TEMPLATE = 0.25
"""Contracts that share this part of the shorter one's runs of words are of one group."""
COMPANY_FORM = re.compile(
    r"(?:incorporated|inc|corporation|corp|company|co|limited|ltd|llc|plc|lp|sa|ag|nv)$"
)

SENTENCE_END = re.compile(r"[.;:!?][^\w.;:!?]*$")

Span = tuple[int, int]


@dataclass(frozen=True)
class Contract:
    row: int
    text: str
    words: list[Span]
    """Where each word starts and ends."""
    questions: dict[str, str]
    labels: dict[str, list[Span]]
    """Where the labelled text of each clause type is, with parts of one sentence joined."""


@dataclass(frozen=True)
class Pair:
    """The two items a contract can give: one with the clause in the window and one without."""

    source_row: str
    present: Draft
    absent: Draft


def _joined(text: str, spans: Iterable[Span]) -> list[Span]:
    """Join labels that overlap, and labels that are parts of one sentence with nothing between.

    The source often labels a sentence in two parts where a line or page ends. Someone who quotes
    the sentence whole would then find only one of two answers.
    """
    found: list[Span] = []
    for start, end in sorted(spans):
        if found:
            before = found[-1]
            between = text[before[1] : start]
            unfinished = not SENTENCE_END.search(text[before[0] : max(start, before[1])])
            if start < before[1] or (unfinished and not re.search(r"\w", between)):
                found[-1] = (before[0], max(end, before[1]))
                continue
        found.append((start, end))
    return found


def filer(title: str) -> str:
    """The company that a contract's title starts with, without its legal form."""
    name = "".join(re.findall(r"[^\W_]", re.split(r"_|\s-\s", title)[0].casefold()))
    while (shorter := COMPANY_FORM.sub("", name)) and shorter != name:
        name = shorter
    return name


def groups(entries: Sequence[Mapping[str, Any]]) -> list[int]:
    """The group of each contract, named by its first row.

    Contracts of one filer or from one template are alike, so a group must stay in one split.
    """
    leader = list(range(len(entries)))

    def find(row: int) -> int:
        while leader[row] != row:
            row = leader[row]
        return row

    def join(one: int, other: int) -> None:
        first, second = sorted((find(one), find(other)))
        leader[second] = first

    first_of: dict[str, int] = {}
    texts: list[set[tuple[str, ...]]] = []
    for row, entry in enumerate(entries):
        join(row, first_of.setdefault(filer(entry["title"]), row))
        words = re.findall(r"\w+", entry["paragraphs"][0]["context"].casefold())
        ends = range(GROUP_RUN_WORDS, len(words) + 1)
        texts.append({tuple(words[end - GROUP_RUN_WORDS : end]) for end in ends})
    uses = Counter(run for runs in texts for run in runs)
    place = {run: at for at, run in enumerate(run for run, count in uses.items() if count > 1)}
    # Each contract as one long number, a bit for each run that is also elsewhere. Comparing two
    # of these is much faster than comparing two sets.
    bits = []
    for runs in texts:
        marks = bytearray(len(place) // 8 + 1)
        for run in runs & place.keys():
            marks[place[run] >> 3] |= 1 << (place[run] & 7)
        bits.append(int.from_bytes(marks, "little"))
    for row, theirs in enumerate(bits):
        for other in range(row):
            shorter = min(len(texts[row]), len(texts[other]))
            if (theirs & bits[other]).bit_count() >= SAME_TEMPLATE * max(1, shorter):
                join(row, other)
    return [find(row) for row in range(len(entries))]


def read(row: int, entry: Mapping[str, Any]) -> Contract:
    (page,) = entry["paragraphs"]
    text = page["context"]
    questions, labels = {}, {}
    for asked in page["qas"]:
        clause = asked["id"].rpartition("__")[2]
        if clause not in CLAUSES:
            continue
        spans = []
        for answer in asked["answers"]:
            start, end = answer["answer_start"], answer["answer_start"] + len(answer["text"])
            if text[start:end] != answer["text"]:
                raise ValueError(f"contract {row}: a label isn't where the source says it is")
            spans.append((start, end))
        questions[clause] = " ".join(asked["question"].split())
        labels[clause] = _joined(text, spans)
    words = [match.span() for match in re.finditer(r"\S+", text)]
    return Contract(row, text, words, questions, labels)


def _touching(contract: Contract, spans: Iterable[Span]) -> set[int]:
    """The windows, by their first word, that hold any part of one of the spans."""
    last = max(0, len(contract.words) - WINDOW_WORDS)
    found: set[int] = set()
    for start, end in spans:
        first_word = bisect_right(contract.words, start, key=lambda word: word[1])
        last_word = bisect_left(contract.words, end, key=lambda word: word[0]) - 1
        found.update(range(max(0, first_word - WINDOW_WORDS + 1), min(last, last_word) + 1))
    return found


def _holding(contract: Contract, span: Span) -> set[int]:
    """The windows that hold all of the span."""
    last = max(0, len(contract.words) - WINDOW_WORDS)
    first_word = bisect_right(contract.words, span[0], key=lambda word: word[1])
    last_word = bisect_left(contract.words, span[1], key=lambda word: word[0]) - 1
    return set(range(max(0, last_word - WINDOW_WORDS + 1), min(last, first_word) + 1))


def _copies(contract: Contract, spans: Iterable[Span]) -> Iterator[Span]:
    """Everywhere the labelled words appear, whatever their case and spacing."""
    for words in {tuple(contract.text[a:b].casefold().split()) for a, b in spans}:
        if words:
            pattern = r"\s+".join(map(re.escape, words))
            for match in re.finditer(pattern, contract.text, re.IGNORECASE):
                yield match.span()


def _sentences(contract: Contract, spans: Iterable[Span]) -> Iterator[Span]:
    """The whole sentences that the spans are in."""
    edges = [0, *sentence_starts(contract.text), len(contract.text)]
    for start, end in spans:
        yield edges[bisect_right(edges, start) - 1], edges[bisect_left(edges, end)]


def _private(contract: Contract) -> list[Span]:
    return [match.span() for pattern in PRIVATE for match in pattern.finditer(contract.text)]


def starts(
    contract: Contract, clause: str, *, present: bool, private: Sequence[Span] | None = None
) -> list[int]:
    """The windows that can be used, by their first word.

    With the clause: at least one label is inside, and none crosses the edge or cuts a word.
    Without it: no part of a sentence with a label is inside, nor is a copy of a label's words.
    """
    labels = contract.labels[clause]
    private = _private(contract) if private is None else private
    bad = _touching(contract, private)
    if present:
        good: set[int] = set()
        for span in labels:
            inside = _holding(contract, span)
            good |= inside
            bad |= _touching(contract, [span]) - inside
            if quote_problem([contract.text[slice(*span)]], contract.text):
                bad |= inside
    else:
        good = set(range(max(0, len(contract.words) - WINDOW_WORDS) + 1))
        bad |= _touching(contract, _sentences(contract, labels))
        bad |= _touching(contract, _copies(contract, labels))
    return sorted(good - bad)


def make(contract: Contract, clause: str, start: int) -> Draft:
    """The item for one clause type and one window."""
    words = contract.words[start : start + WINDOW_WORDS]
    begin, end = words[0][0], words[-1][1]
    window = contract.text[begin:end]
    spans: dict[str, str] = {}
    for a, b in contract.labels[clause]:
        if begin <= a and b <= end:
            text = contract.text[a:b].strip()
            # The same words twice are one answer, because a reader would give them once.
            spans.setdefault(" ".join(text.casefold().split()), text)
    question = contract.questions[clause]
    opening = contract.text[begin : words[:ROUTER_WORDS][-1][1]]
    return Draft(
        source_row=f"{contract.row}/{clause}/{start}",
        router_text=f"{question}\n\n{opening}",
        body=f"{question}\n\nContract text:\n{window}",
        gold={"clause": clause, "spans": list(spans.values()), "window": window},
    )


def _usable(draft: Draft, *, present: bool) -> bool:
    spans = draft.gold["spans"]
    assert isinstance(spans, list)  # noqa: S101
    reply = json.dumps({"spans": spans})
    return (
        bool(spans) is present
        and not private_detail(draft.body)
        and grade_extract(reply, str(draft.gold["window"]), spans).passed is True
    )


def _pick(contract: Contract, *, present: bool, private: Sequence[Span]) -> Draft | None:
    """One clause type and one window, each picked at random among those that can be used."""
    kind = "present" if present else "absent"
    for clause in sorted(
        contract.labels, key=lambda name: rank("clause", kind, contract.row, name)
    ):
        found = starts(contract, clause, present=present, private=private)
        if found:
            first = rank("window", kind, contract.row, clause) % len(found)
            for start in (found[first:] + found[:first])[:50]:
                draft = make(contract, clause, start)
                if _usable(draft, present=present):
                    return draft
    return None


def choose(entries: Sequence[Mapping[str, Any]]) -> Pool[Pair]:
    """The contracts that can give both kinds of item, so that which one is used says nothing."""
    pool: Pool[Pair] = Pool(rows=len(entries))
    copies = near_duplicates([entry["paragraphs"][0]["context"] for entry in entries])
    for row, entry in enumerate(entries):
        if row in copies:
            pool.rejected["near_duplicate"] += 1
            continue
        contract = read(row, entry)
        private = _private(contract)
        present = _pick(contract, present=True, private=private)
        absent = _pick(contract, present=False, private=private)
        if present and absent:
            pool.items.append(Pair(str(row), present, absent))
            continue
        kind = present is None
        if any(starts(contract, clause, present=kind, private=()) for clause in contract.labels):
            pool.rejected["contact_details"] += 1
        else:
            pool.rejected[f"no_window_with{'' if kind else 'out'}_clause"] += 1
    return pool

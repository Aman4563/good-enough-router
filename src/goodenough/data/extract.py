"""Finding a clause in a piece of a contract, from CUAD. Each contract gives at most one item."""

import json
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from goodenough.data.common import PRIVATE, Draft, Pool, private_detail, rank
from goodenough.grade.extract import grade_extract, quote_problem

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
RUN_WORDS = 8
SAME_SHARE = 0.5
"""Two contracts are near duplicates if they share this part of the shorter one's runs of words."""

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


def _private(contract: Contract) -> list[Span]:
    return [match.span() for pattern in PRIVATE for match in pattern.finditer(contract.text)]


def starts(
    contract: Contract, clause: str, *, present: bool, private: Sequence[Span] | None = None
) -> list[int]:
    """The windows that can be used, by their first word.

    With the clause: at least one label is inside, and none crosses the edge or cuts a word.
    Without it: no label touches the window, and no copy of a label's words does either.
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
        bad |= _touching(contract, labels) | _touching(contract, _copies(contract, labels))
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


def _near_duplicates(texts: Sequence[str]) -> set[int]:
    """Contracts that share half of their runs of eight words with an earlier one that is kept."""
    kept_with: dict[tuple[str, ...], list[int]] = defaultdict(list)
    sizes: dict[int, int] = {}
    dropped = set()
    for row, text in enumerate(texts):
        words = text.casefold().split()
        runs = {tuple(words[i : i + RUN_WORDS]) for i in range(max(1, len(words) - RUN_WORDS + 1))}
        shared: dict[int, int] = defaultdict(int)
        for run in runs:
            for other in kept_with.get(run, ()):
                shared[other] += 1
        if any(n >= SAME_SHARE * min(len(runs), sizes[other]) for other, n in shared.items()):
            dropped.add(row)
            continue
        sizes[row] = len(runs)
        for run in runs:
            kept_with[run].append(row)
    return dropped


def choose(entries: Sequence[Mapping[str, Any]]) -> Pool[Pair]:
    """The contracts that can give both kinds of item, so that which one is used says nothing."""
    pool: Pool[Pair] = Pool(rows=len(entries))
    copies = _near_duplicates([entry["paragraphs"][0]["context"] for entry in entries])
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

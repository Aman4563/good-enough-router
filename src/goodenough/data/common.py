"""What the builders share: a fixed random order, the contact-details filter and their results."""

import hashlib
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

SEED = 20261222

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(
    r"(?<![\w.-])(?:\+?\d{1,3}[ .-]?)?(?:\(\d{3}\)\s?[ .-]?|\d{3}[ .-])\d{3}[ .-]\d{4}(?![\w-])"
    # An international number has at least eight digits. Fewer is a change, such as +10.8%.
    r"|(?<!\w)\+(?:[ ().-]{0,2}\d){8}"
    r"|\b(?:tel|telephone|phone|fax|facsimile|mobile)\b\W{0,8}(?:(?:no|number)\b\W{0,5})?"
    r"\+?\(?\d[\d ().-]{5,}\d",
    re.IGNORECASE,
)
KEY = re.compile(
    r"\bAKIA[0-9A-Z]{16}\b|\bgh[pousr]_\w{36}|\bgithub_pat_\w{22}|\bsk-[\w-]{20}|\bxox[abprs]-[\w-]{10}"
    r"|\bAIza[\w-]{35}|-----BEGIN [A-Z ]*PRIVATE KEY"
    r"|(?i:\b(?:api|secret|access|private)[_-]?(?:key|token)\b['\"]?\s*[:=]\s*['\"][\w+/=-]{16})"
)
PRIVATE = (EMAIL, PHONE, KEY)

RUN_WORDS = 8
SAME_SHARE = 0.5
"""Two texts are near duplicates if they share this part of the shorter one's runs of words."""


def private_detail(text: str) -> bool:
    """Whether the text has something like an email address, a phone number or a secret key."""
    return any(pattern.search(text) for pattern in PRIVATE)


def rank(*key: object) -> int:
    """A fixed random number for a key.

    It comes from a hash and not from `random`, so it is the same in every Python version, and
    leaving one row out doesn't change the order of the others.
    """
    text = "\x1f".join(map(str, (SEED, *key)))
    return int.from_bytes(hashlib.sha256(text.encode()).digest())


def share_of_runs[T](one: set[T], other: set[T]) -> float:
    """How much of the shorter text's runs of words is in the other text too."""
    return len(one & other) / min(len(one), len(other)) if one and other else 0.0


def near_duplicates(texts: Sequence[str]) -> set[int]:
    """The texts that share half of their runs of eight words with an earlier one that is kept."""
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


@dataclass(frozen=True)
class Draft:
    """An item before it has a place in a split."""

    source_row: str
    router_text: str
    body: str
    gold: dict[str, object]


@dataclass
class Pool[T]:
    """The rows of a source that can be used, and how many can't, by reason."""

    rows: int
    items: list[T] = field(default_factory=list)
    rejected: Counter[str] = field(default_factory=Counter)

"""Chat prompts that are unlike the three kinds of work, from OASST2. No model ever answers them."""

from collections.abc import Iterable, Mapping
from typing import Any

from goodenough.data.common import Draft, Pool, private_detail


def choose(rows: Iterable[Mapping[str, Any]]) -> Pool[Draft]:
    pool: Pool[Draft] = Pool(rows=0)
    seen: set[str] = set()
    for row in rows:
        pool.rows += 1
        text = row["text"].strip()
        words = " ".join(text.casefold().split())
        if (
            row["parent_id"] is not None
            or row["role"] != "prompter"
            or row["lang"] != "en"
            or row["deleted"]
        ):
            problem = "not_an_english_first_prompt"
        elif not text:
            problem = "empty"
        elif private_detail(text):
            problem = "contact_details"
        else:
            problem = "duplicate" if words in seen else ""
        if problem:
            pool.rejected[problem] += 1
        else:
            seen.add(words)
            pool.items.append(Draft(row["message_id"], text, text, {}))
    return pool

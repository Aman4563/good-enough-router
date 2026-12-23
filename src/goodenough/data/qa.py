"""Questions with ten short passages, from HotpotQA."""

from collections.abc import Iterable, Mapping
from typing import Any

from goodenough.data.common import Draft, Pool, private_detail
from goodenough.grade.qa import grade_qa
from goodenough.grade.verify import verify

PASSAGES = 10


def make(row: Mapping[str, Any]) -> Draft:
    question = row["question"].strip()
    pages = zip(row["context"]["title"], row["context"]["sentences"], strict=True)
    passages = [f"{title}\n{''.join(sentences).strip()}" for title, sentences in pages]
    return Draft(
        source_row=row["id"],
        router_text=question,
        body="\n\n".join([*passages, f"Question: {question}"]),
        gold={"answer": row["answer"]},
    )


def _problem(row: Mapping[str, Any], draft: Draft) -> str:
    """Why the row can't be used, or an empty string."""
    if len(row["context"]["title"]) != PASSAGES:
        return "not_ten_paragraphs"
    if private_detail(f"{draft.body}\n{row['answer']}"):
        return "contact_details"
    reply = f"Answer: {row['answer']}"
    try:
        if not grade_qa(reply, row["answer"]).passed:
            return "unusable_answer"
    except ValueError:
        return "unusable_answer"
    return "" if verify("qa", draft.body, reply) else "answer_not_in_passages"


def choose(rows: Iterable[Mapping[str, Any]]) -> Pool[Draft]:
    pool: Pool[Draft] = Pool(rows=0)
    seen: set[str] = set()
    for row in rows:
        pool.rows += 1
        draft = make(row)
        words = " ".join(draft.router_text.casefold().split())
        problem = _problem(row, draft) or ("duplicate" if words in seen else "")
        if problem:
            pool.rejected[problem] += 1
        else:
            seen.add(words)
            pool.items.append(draft)
    return pool

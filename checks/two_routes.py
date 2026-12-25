"""Invented rows only: can what the reader gives back about unread requests tell which were answered rightly?

Where no tool fits, an answer without a call is the right one. It is empty or null and often has no output tokens.
"""

import json

from goodenough.runs import tasks, veil

unread = [i for i in (f"live_irrelevance_{n}-0-0" for n in range(40)) if not tasks.looked_at(i)]
right = set(unread[:9])


def lines(empty: object, tokens: int) -> list[str]:
    usual = {"result": "f()", "input_token_count": 5, "output_token_count": 7, "latency": 1.0}
    rightly = {"result": empty, "output_token_count": tokens}
    return [json.dumps({"id": i} | usual | (rightly if i in right else {})) for i in unread]


told = {a.task for a in veil.answers(lines("", 0), known=()) if a.states["tokens_out"] == "zero"}
print(f"output tokens called zero: {len(told & right)} of {len(right)} right answers told, {len(told - right)} wrongly")
told = {a.task for a in veil.answers(lines(None, 7), known=()) if a.answer == "missing"}
print(f"null answers called missing: {len(told & right)} of {len(right)} right answers told, {len(told - right)} wrongly")

made = tasks.conversation([{"id": f"multi_turn_base_{n}"} for n in range(50)])
picked = sum(tasks.looked_at(t.id) for t in made)
print(f"50 conversations without their question: the rule picks {picked}, given as looked at {len(tasks.looked_at_ids(made))}")

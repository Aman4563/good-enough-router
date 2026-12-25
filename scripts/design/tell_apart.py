"""How well can plain words tell whether a request needs a call? Looked-at requests only, their text and kind, no mark.

tell_apart.py. Learns on four fifths of the sets of tools and is judged on the last one, in turn. Words, how well they fit the
tools, lengths and the number of tools; a straight line. An embedding should do better, so this is a floor.
"""

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from goodenough.runs import count, sources
from goodenough.runs.tasks import fold_of, looked_at_ids, requests

WIDTH = 256


def words(value: object) -> list[str]:
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", json.dumps(value, ensure_ascii=False))
    return [w[:6].lower() for w in re.findall(r"[^\W\d_]{3,}", text)]


rows, kinds = {}, {}
for pin in sources.files("bfcl-requests"):
    lines = sources.checked(pin, sources.CACHE, "bfcl-requests").read_text(encoding="utf-8")
    for line in filter(str.strip, lines.splitlines()):
        row = json.loads(line)
        rows[row["id"]], kinds[row["id"]] = row, "irrelevance" in Path(pin.file).stem
tasks = [task for part in count.asked(sources.CACHE, ["bfcl-requests"]).values() for task in part]
known = looked_at_ids(tasks)
tasks = [task for task in tasks if task.id in known]
asked = [words(rows[t.id]["question"]) for t in tasks]
tools = [[words(tool) for tool in rows[t.id]["function"]] for t in tasks]
often = Counter(w for a, b in zip(asked, tools, strict=True) for w in {*a, *sum(b, [])})
rare = {w: np.log(len(tasks) / n) for w, n in often.items()}
table = []
for a, b in zip(asked, tools, strict=True):
    own = set(a)
    total = sum(rare[w] for w in own) or 1
    fit = sorted((sum(rare[w] for w in own & set(tool)) / total for tool in b), reverse=True) or [0]
    line = np.zeros(6 + 2 * WIDTH)
    line[:6] = 1, fit[0], np.mean(fit), np.log1p(len(b)), np.log1p(len(a)), fit[0] - (fit[1] if len(fit) > 1 else 0)
    for start, found in ((6, own), (6 + WIDTH, set(sum(b, [])))):
        for w in found:
            line[start + int.from_bytes(w.encode()[:6], "big") % 251] += 0.3 * rare[w] / len(rare) ** 0.25
    table.append(line)
x, y = np.array(table), np.array([kinds[t.id] for t in tasks], float)
part = np.array([fold_of(t.group) for t in tasks])
for name, use in (("fit, number of tools and lengths", range(6)), ("the same and the words themselves", range(x.shape[1]))):
    z, guess = x[:, list(use)], np.zeros(len(y))
    for f in range(5):
        a, b = part != f, part == f
        guess[b] = z[b] @ np.linalg.solve(z[a].T @ z[a] + 2 * np.eye(z.shape[1]), z[a].T @ y[a])
    up, down = guess[y == 1], guess[y == 0]
    ranked = (up[:, None] > down[None]).mean()
    best = max(((guess > c) == y).mean() for c in (0.4, 0.45, 0.5))
    print(f"{name}: right in {((guess > 0.5) == y).mean():.0%} of {len(y)} looked-at requests (best cut {best:.0%}, always 'call' {1 - y.mean():.0%}), ranks a pair rightly in {ranked:.0%}")

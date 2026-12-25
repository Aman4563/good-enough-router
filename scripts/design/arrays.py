"""Looked-at marks and dollars of the users' requests on nine days as arrays, and how the unread requests hang together.

arrays.py <folder with one parquet a day> <out.npz>. Of an unread request only its tools, kind and fold are used.
Prints counts and no name of a set-up.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from prices import HIDDEN, keys, plain, price, tables

from goodenough.runs import count, sources
from goodenough.runs.tasks import looked_at_ids, parts


def main(folder: Path, out: Path) -> None:
    asked = count.asked(sources.CACHE, ["bfcl-requests"])
    kind = {task.id: category for category, part in asked.items() for task in part}
    tasks = [task for part in asked.values() for task in part]
    known, fold = looked_at_ids(tasks), parts(tasks)
    groups: dict[str, int] = {}
    kinds = {name: number for number, name in enumerate(sorted(asked))}
    seen = [task for task in tasks if task.id in known]
    left = [task for task in tasks if task.id not in known]
    number = lambda task: groups.setdefault(task.group, len(groups))  # noqa: E731
    at = {task.id: i for i, task in enumerate(seen)}
    days = sorted(path.stem for path in folder.glob("20*.parquet"))
    have = tables()
    data = {
        "days": np.array(days),
        "group": np.array([number(t) for t in seen]),
        "left_group": np.array([number(t) for t in left]),
        "cat": np.array([kinds[kind[t.id]] for t in seen]),
        "left_cat": np.array([kinds[kind[t.id]] for t in left]),
        "left_fold": np.array([fold[t.id] for t in left]),
        "no_call": np.array([n for name, n in kinds.items() if "irrelevance" in name]),
    }
    rows = {day: pq.read_table(folder / f"{day}.parquet").to_pylist() for day in days}
    if "2024-12-29" in rows:  # numbers its failures; the answers are those of 18 January
        later = {(r["set_up"], r["task"]): r["solved"] for r in rows["2025-01-18"]}
        for row in rows["2024-12-29"]:
            row["solved"] = later.get((row["set_up"], row["task"]))
    for i, day in enumerate(days):
        there = json.loads((folder / f"{day}.json").read_text())
        total = there["asked"]
        few = {
            name: found.get("present", 0) >= 0.95 * total
            for name, found in there["answers"].items()
        }
        cost = {name: price(day, name, have) for name in few if few[name] and keys(name)}
        names = sorted(name for name, found in cost.items() if found)
        column = {name: j for j, name in enumerate(names)}
        marks = np.full((len(seen), len(names)), np.nan, np.float32)
        usd = np.full_like(marks, np.nan)
        for row in rows[day]:
            j = column.get(row["set_up"])
            if j is None or row["solved"] is None:
                continue
            marks[at[row["task"]], j] = row["solved"]
            if row["tokens_in"] is not None and row["tokens_out"] is not None:
                into, outof = cost[row["set_up"]]
                usd[at[row["task"]], j] = row["tokens_in"] * into + row["tokens_out"] * outof
        full = [j for j in range(len(names)) if (~np.isnan(marks[:, j])).mean() > 0.9]
        names, marks, usd = [names[j] for j in full], marks[:, full], usd[:, full]
        n, told, spent = (~np.isnan(marks)).sum(0), (~np.isnan(usd)).sum(0), np.nansum(usd, 0)
        whole = (told >= 0.9 * n) & (spent > 0)
        whole &= np.array([not plain(name).startswith(HIDDEN) for name in names])
        mean = np.where(whole, spent / np.maximum(told, 1), spent / np.maximum(n, 1))
        data |= {
            f"names{i}": np.array(names),
            f"marks{i}": marks,
            f"usd{i}": mean,
            f"whole{i}": whole,
            f"each{i}": np.where(np.isnan(usd), np.where(whole, mean, 0), usd),
        }
        print(f"{day}: {len(names)} set-ups compared, {int(whole.sum())} with a whole cost")
    np.savez_compressed(out, **data)
    none = np.isin(data["left_cat"], data["no_call"])
    print(
        f"{len(seen)} looked at, {len(left)} unread in {len(set(data['left_group'].tolist()))} "
        f"sets of tools; {int((~none).sum())} need a call, {int(none.sum())} need none"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

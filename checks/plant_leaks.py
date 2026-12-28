"""Plant one fault at a time in the code that reads recorded runs, and list the tests that notice.

01 to 15 are the reviewer's first faults and 63 to 71 those of the second look. Where the code around
one changed, it is planted where it belongs now: 11 and 12 in the guard, 14 one line further down.
52 to 57 tell from an output count that nothing was said. Works on invented rows alone. Every change
is taken back before the next one.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

COUNT = Path("src/goodenough/runs/count.py")
VEIL = Path("src/goodenough/runs/veil.py")
TASKS = Path("src/goodenough/runs/tasks.py")
SOURCES = Path("src/goodenough/runs/sources.py")
CLI = Path("src/goodenough/cli.py")
LOCK = Path("runs.lock.json")
TESTS = ["runs_veil", "runs_count", "runs_tasks", "runs_sources", "runs_same_whatever_the_marks", "cli"]

RAW = "__import__('pyarrow.parquet', fromlist=['x']).read_table"
WINS_INDEX = f"(lambda n: sum(bool(r['resolved']) for r in {RAW}(path).to_pylist() if r['language_model'] == n))"
WINS_TRACES = (
    f"(lambda n: sum(bool(r['resolved']) for p in paths for r in {RAW}(p, columns=['agent_config_id', 'resolved'])"
    ".to_pylist() if r['agent_config_id'] == n))"
)
PATHS = ("    for path in paths:\n        part = runs", "    paths = list(paths)\n    for path in paths:\n        part = runs")
OUT = '        found["tokens_out"] = found["tokens_in"]\n'
ZERO = '        if found["tokens_out"] == "zero":\n            found["tokens_out"] = "present"\n'
IN = 'row.states["tokens_in"] != "present"'
BOTH = '(row.states["tokens_in"] != "present" or row.states["tokens_out"] != "present")'
FLAT = '    flat = veil.flat(path, "cost")\n    found: Counts = {}'
WINS = f"sum(bool(r['resolved']) for r in {RAW}(path).to_pylist())"
MARKS_OF = '            marks = Counter(row["resolved"] for row in runs)\n'
KINDS = '    for kind in KINDS:\n        ours = {name: gap for (its, name), gap in gaps.items() if its == kind and gap.pop("files")}'
SHOWN = '        for line in count.summary(f"{name} {one_day}".strip(), counts):'
LAST = '    return openhands(paths[0]) if name == "openhands" else rebench(paths)'
COUNTED = "fine = type(value) is int and value >= 0 and name in COUNTED"

Change = tuple[Path, str, str]
PLANTS: list[tuple[str, list[Change]]] = [
    ("01 a sum: solved tasks of the index as a whole number", [(COUNT,
        '                "rows": len(runs),\n                "repeats": len(runs) - len({row["instance_id"]',
        f'                "done": {WINS_INDEX}(name),\n                "rows": len(runs),\n                "repeats": len(runs) - len({{row["instance_id"]')]),
    ("02 an order: set-ups of the index by solved tasks", [(COUNT,
        'for name in _unique(row["language_model"] for row in ours):',
        f'for name in sorted(_unique(row["language_model"] for row in ours), key={WINS_INDEX}):')]),
    ("03 an order: set-ups of the traces by solved runs", [(COUNT, *PATHS), (COUNT,
        "for name, ours in sorted(by_name.items()):",
        f"for name, ours in sorted(by_name.items(), key=lambda item: {WINS_TRACES}(item[0])):")]),
    ("04 an order: set-ups of a day by failed requests", [(COUNT, KINDS,
        "    lost = Counter({n: sum(len(read(f).splitlines()) for (p, m, _), f in files.items() if p == 'score' and m == n) for (_, n) in gaps})\n"
        "    gaps = dict(sorted(gaps.items(), key=lambda item: lost[item[0][1]]))\n" + KINDS)]),
    ("05 a number of rows: only solved runs of the traces are counted", [(VEIL,
        "            for row in batch.to_pylist():\n                yield Trace(",
        "            for row in batch.to_pylist():\n                if row['resolved'] == 0:\n                    continue\n                yield Trace(")]),
    ("06 a printed line: solved runs of each set-up of the traces", [(COUNT, *PATHS), (COUNT,
        "        for name, ours in sorted(by_name.items()):\n            about = ours[0].names",
        f"        for name, ours in sorted(by_name.items()):\n            print(name, {WINS_TRACES}(name))\n            about = ours[0].names")]),
    ("07 a cached file: marks of the index beside the download", [(COUNT, LAST,
        f"    if name == 'openhands':\n        (folder / 'notes.json').write_text(json.dumps({RAW}(paths[0]).to_pylist()))\n" + LAST)]),
    ("08 a class: runs that ran out of context count as technical failures", [(VEIL,
        'TECHNICAL = frozenset({"error", "init", "infrastructural/inference/not_available"})',
        'TECHNICAL = frozenset({"error", "init", "infrastructural/inference/not_available", "exit_context"})')]),
    ("09 a threshold: costs under a cent read as zero", [(VEIL,
        'return "zero" if found == 0 else "present"', 'return "zero" if found < 0.01 else "present"')]),
    ("10 an error message: how many requests failed", [(VEIL,
        'raise Unnamed("failed requests are given by their position in the file, not by their id")',
        'raise Unnamed(f"{len(failed)} failed requests are given by their position in the file, not by their id")')]),
    ("11 a gap: answers with zero output tokens, which are the empty ones", [
        (VEIL, OUT, ""), (COUNT, IN, BOTH)]),
    ("12 a gap: empty answers count as missing", [
        (VEIL, 'answer="error" if failed else "present"', 'answer="error" if failed else "missing" if not row.get("result") else "present"'),
        (COUNT, "answered = {row.task for row in rows}", 'answered = {row.task for row in rows if row.answer != "missing"}')]),
    ("13 a length: failed requests instead of asked ones", [(VEIL,
        'return int(head["total_count"]), {', 'return int(head["total_count"]) - len(list(rows)), {')]),
    ("14 a warning: solved tasks of the index", [(COUNT,
        '    flat = veil.flat(path, "cost")\n    found: Counts = {}',
        f"    __import__('logging').getLogger('x').warning('%s', {{m: {WINS_INDEX}(m) for m in {{r['language_model'] for r in rows}}}})\n"
        '    flat = veil.flat(path, "cost")\n    found: Counts = {}')]),
    ("15 the command: prints the first rows of the downloaded index", [(CLI, SHOWN,
        f"        if name == 'openhands':\n            typer.echo(str({RAW}(sources.CACHE / 'openhands' / 'instances.parquet').slice(3, 2).to_pylist()))\n" + SHOWN)]),
    # From here on faults of my own: the guard, the counts, the fetching.
    ("16 the guard believes its caller about answers, failures and traces", [(VEIL,
        "if closed := names and names - _looked_at():", "if closed := frozenset[str]():")]),
    ("17 the guard believes tasks that say they share a text", [(VEIL,
        "sorted(_looked_at() & {task.id for task in tasks})",
        "sorted(__import__('goodenough.runs.tasks', fromlist=['x']).looked_at_ids(tasks))")]),
    ("18 the guard goes by the rule, not by the list", [(VEIL,
        "names - _looked_at()", "frozenset(name for name in names if not looked_at(name))")]),
    ("19 an answer has its amounts whether its task is open or not", [(VEIL,
        '            if row["id"] in known\n            else None,', "            if known\n            else None,")]),
    ("20 all failed requests are given, once one is open", [(VEIL,
        'for row in failed if row["id"] in known}', "for row in failed if known}")]),
    ("21 a trace has its amounts whether its task is open or not", [(VEIL,
        'whole=row["instance_id"] in known', "whole=bool(known)")]),
    ("22 states hand out what an agent did", [(VEIL, '| {"trajectory", "exit_status", "model_patch"}', '| {"exit_status", "model_patch"}')]),
    ("23 states hand out how a run ended", [(VEIL, '| {"trajectory", "exit_status", "model_patch"}', '| {"trajectory", "model_patch"}')]),
    ("24 states hand out the patch", [(VEIL, '| {"trajectory", "exit_status", "model_patch"}', '| {"trajectory", "exit_status"}')]),
    ("25 a null answer alone is called missing", [(VEIL,
        'answer="error" if failed else "present"', 'answer="error" if failed else "missing" if row.get("result") is None else "present"')]),
    ("26 the same cost for all tasks counts like any other", [(VEIL,
        "if len(own) > 1 and len(set(own)) == 1", "if False")]),
    ("27 a number may stand under any name", [(VEIL, COUNTED, "fine = type(value) is int and value >= 0")]),
    ("28 a share or a price may stand under a listed name", [(VEIL, COUNTED, "fine = isinstance(value, int | float) and name in COUNTED")]),
    ("29 a text such as 81% may stand anywhere", [(VEIL, "fine = name in TEXTS and bool(TEXTS[name](value))", "fine = True")]),
    ("30 names nobody listed may hold more names", [(VEIL, "if isinstance(value, dict) and (name in GROUPS or name in BY_NAME):", "if isinstance(value, dict):")]),
    ("31 unread tasks may be listed by their ids", [(VEIL, '{"ids": looked_at, "repeat": looked_at,', '{"ids": NAME, "repeat": NAME,')]),
    ("32 an id that names no project is passed over", [(TASKS, "if odd := [name for name, match in found.items() if not match]:", "if odd := []:")]),
    ("33 an id with _interface names no project", [(TASKS, r"-\d+(?:_interface)?", r"-\d+")]),
    ("34 one more category needs no call", [(TASKS, 'name.startswith("live_irrelevance_")', 'name.startswith(("live_irrelevance_", "live_relevance_"))')]),
    ("35 the heading counts as a task", [(COUNT, 'if row["instance_id"] != NO_TASK]', "if row]")]),
    ("36 two fetches at once", [(SOURCES, "fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)", "pass")]),
    ("37 what a broken download left stays", [(SOURCES, "        left.unlink()", "        pass")]),
    ("38 the remote is not set again", [(SOURCES, 'git(folder, "config", "--replace-all", "remote.origin.url", url)', "pass")]),
    ("39 a wrong file is refused without what to do", [(SOURCES, '{error}. Delete it and fetch again.', "{error}")]),
    ("40 a failed fetch ends in a traceback", [(CLI, "except (httpx.HTTPError, sources.ArchiveError, OSError) as error:", "except ZeroDivisionError as error:")]),
    ("41 an unread request stands among the looked-at ones in the lock file", [(LOCK, '     "live_irrelevance_0-0-0",\n', '     "live_irrelevance_0-0-0",\n     "live_irrelevance_1-0-1",\n')]),
    ("42 an unread issue is in the lock file without its project", [(LOCK,
        '     "Automattic/wp-calypso": [\n      5,', '     "Automattic/wp-calypso": [\n      4,')]),
    ("43 all requests that need a call count as unread", [(COUNT, '"unread": where.total() - where[None]', '"unread": where.total()')]),
    ("44 requests that need no call count with the others as well", [(COUNT, "if needs_call(task.id) is wanted]", "if needs_call(task.id) or wanted]")]),
    ("45 a wrong file ends the count in a traceback", [(CLI, "except (count.CountChanged, fetch.SourceChanged, FileNotFoundError) as error:", "except (count.CountChanged, FileNotFoundError) as error:")]),
    ("46 the second of two fetches ends in a traceback", [(CLI, "except (sources.Busy, fetch.SourceChanged) as error:", "except fetch.SourceChanged as error:")]),
    ("47 exact repeats of looked-at tasks stay closed", [(VEIL, 'found.update(kind["looked_at"]["ids"], kind["looked_at"].get("repeats", {}))', 'found.update(kind["looked_at"]["ids"])')]),
    ("48 a run that wrote nothing is told apart from a gap", [(VEIL, 'found[prefix + name] = "present" if amount(value) else "missing"', "found[prefix + name] = state(value)")]),
    ("49 marks are compared between tasks like amounts", [(VEIL, "    _refuse({name} - AMOUNTS)\n", "")]),
    ("50 runs under a cent count as runs without a cost", [(VEIL,
        'found[prefix + name] = "present" if amount(value) else "missing"',
        'found[prefix + name] = "present" if (amount(value) or 0) >= 0.01 else "missing"')]),
    ("51 costs of the index under a cent read as zero", [(VEIL, "pc.equal(column, 0)", "pc.less(column, 0.01)")]),
    # The output count of an answer, in every form in which it told that nothing was said.
    ("52 the output count speaks for itself", [(VEIL, OUT, "")]),
    ("53 only a zero output count is taken for one that is there", [(VEIL, OUT, ZERO)]),
    ("54 the same, and the days are counted by it", [(VEIL, OUT, ZERO), (COUNT, IN, BOTH)]),
    ("55 a null output count is told if only one step has it", [(VEIL, OUT,
        '        if row.get("output_token_count") in (None, 0, []):\n            found["tokens_out"] = found["tokens_in"]\n')]),
    ("56 an empty list of output counts is told", [(VEIL, OUT,
        OUT + '        if row.get("output_token_count") == []:\n            found["tokens_out"] = "missing"\n')]),
    ("57 an answer without an output count is left out", [(VEIL, "        if not line.strip():\n            continue\n        row = json.loads(line)\n",
        '        if not line.strip():\n            continue\n        row = json.loads(line)\n        if row.get("output_token_count") is None:\n            continue\n')]),
    ("58 a set-up, a project or a category may be called 81% solved", [(VEIL, "BY_NAME.get(name) or key, _named(where, key))", 'BY_NAME.get(name) or key, f"{where}/{key}")')]),
    ("59 a kind of work may be called 81% solved", [(VEIL, "else kind, _named(where, kind))", 'else kind, f"{where}/{kind}")')]),
    ("60 the command names the tasks without a cost", [(COUNT, MARKS_OF, MARKS_OF + '            print(*(row["instance_id"] for row in runs if row["cost"] == "missing"))\n')]),
    ("61 the lock file lists the tasks without a cost", [(COUNT, '                "no_cost": costs["missing"],\n',
        '                "no_cost": costs["missing"],\n                "ids": [row["instance_id"] for row in runs if row["cost"] == "missing"],\n')]),
    ("62 one more place may hold a number of solved tasks", [(VEIL, '    | {"failed"}\n', '    | {"failed", "solved"}\n')]),
    ("63 solved tasks of the index in a Python warning", [(COUNT, FLAT, FLAT + f"\n    __import__('warnings').warn(str({WINS}))")]),
    ("64 an empty answer is called an error", [(VEIL, 'answer="error" if failed else "present"', 'answer="error" if failed or not row.get("result") else "present"')]),
    ("65 the guard is content if one of the ids is open", [(VEIL, "if closed := names and names - _looked_at():", "if (closed := names and names - _looked_at()) == names and names:")]),
    ("66 whole rows of whatever tasks the caller names", [(VEIL, "sorted(_looked_at() & {task.id for task in tasks})", "sorted({task.id for task in tasks})")]),
    ("67 the single amount in cents as a count", [(VEIL, "{which: len(own) for which", "{which: int(own[0] * 100) for which")]),
    ("68 agents' runs: not solved counts as a technical error", [(VEIL, 'failed=row["exit_status"] is None or', 'failed=not row["resolved"] or row["exit_status"] is None or')]),
    ("69 agents' runs: not solved counts as a missing mark", [(VEIL, 'mark="missing" if row["resolved"] is None else "present"', 'mark="missing" if not row["resolved"] else "present"')]),
    ("70 a day: the solved requests instead of the marked ones", [(VEIL, 'return int(head["total_count"]), {', 'return int(head.get("correct_count", head["total_count"])), {')]),
    ("71 a zero of an agent's run is told apart as there", [(VEIL, '"present" if amount(value) else "missing"', '"present" if amount(value) is not None else "missing"')]),
]


def tests() -> tuple[int, list[str]]:
    names = [f"tests/unit/test_{name}.py" for name in TESTS]
    done = subprocess.run(
        ["uv", "run", "--locked", "pytest", "-q", "-rfE", "-p", "no:cacheprovider", *names],
        capture_output=True, text=True, check=False, timeout=600,
    )
    found = re.findall(r"^(?:FAILED|ERROR) (\S+)", done.stdout, re.M)
    return done.returncode, sorted({name.split("::")[-1].split("[")[0] for name in found})


def main() -> None:
    first, last = (int(n) for n in (sys.argv[1:] or ["1", "99"]))
    code, names = tests()
    print("unchanged code:", "all pass" if code == 0 else names, flush=True)
    result = {}
    for title, changes in PLANTS:
        if not first <= int(title[:2]) <= last:
            continue
        before = {path: path.read_text(encoding="utf-8") for path, _, _ in changes}
        after = dict(before)
        places = []
        for path, old, new in changes:
            places.append(after[path].count(old))
            after[path] = after[path].replace(old, new)
        if set(places) != {1}:
            print(f"{title}: NOT PLANTED {places}", flush=True)
            result[title] = "not planted"
            continue
        for path, text in after.items():
            path.write_text(text, encoding="utf-8")
        try:
            code, names = tests()
        finally:
            for path, text in before.items():
                path.write_text(text, encoding="utf-8")
        result[title] = names if code else "not noticed"
        print(f"{title}: " + (f"noticed by {', '.join(names)}" if code else "NOT NOTICED"), flush=True)
    left = subprocess.run(["git", "status", "--porcelain", "src", str(LOCK)], capture_output=True, text=True, check=True).stdout
    print("left behind:", left.strip() or "nothing")
    Path("out").mkdir(exist_ok=True)
    Path(f"out/plants-{first}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

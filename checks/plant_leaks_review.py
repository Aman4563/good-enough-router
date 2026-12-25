"""Plant one leak at a time in the code that counts recorded runs, and list the tests that notice.

Works on the invented rows of the tests alone. Every change is taken back before the next one.
"""

import re
import subprocess
import sys
from pathlib import Path

COUNT = Path("src/goodenough/runs/count.py")
VEIL = Path("src/goodenough/runs/veil.py")
CLI = Path("src/goodenough/cli.py")
TESTS = ["veil", "count", "tasks", "sources"]

RAW = "__import__('pyarrow.parquet', fromlist=['x']).read_table"
WINS_INDEX = f"(lambda n: sum(bool(r['resolved']) for r in {RAW}(path).to_pylist() if r['language_model'] == n))"
WINS_TRACES = (
    f"(lambda n: sum(bool(r['resolved']) for p in paths for r in {RAW}(p, columns=['agent_config_id', 'resolved'])"
    ".to_pylist() if r['agent_config_id'] == n))"
)

PLANTS: list[tuple[str, Path, str, str]] = [
    (
        "01 a sum: solved tasks of the index as a whole number",
        COUNT,
        '                "rows": len(runs),\n                "repeats": len(runs) - len({row["instance_id"]',
        f'                "done": {WINS_INDEX}(name),\n                "rows": len(runs),\n                "repeats": len(runs) - len({{row["instance_id"]',
    ),
    (
        "02 an order: set-ups of the index by solved tasks",
        COUNT,
        'for name in _unique(row["language_model"] for row in ours):',
        f'for name in sorted(_unique(row["language_model"] for row in ours), key={WINS_INDEX}):',
    ),
    (
        "03 an order: set-ups of the traces by solved runs",
        COUNT,
        "    for path in paths:\n        part = runs",
        "    paths = list(paths)\n    for path in paths:\n        part = runs",
    ),
    (
        "04 an order: set-ups of a day by failed requests",
        COUNT,
        "    for kind in KINDS:\n        ours = {name: gap for (its, name), gap in gaps.items() if its == kind and gap.pop(\"files\")}",
        "    lost = Counter({n: sum(len(read(f).splitlines()) for (p, m, _), f in files.items() if p == 'score' and m == n) for (_, n) in gaps})\n"
        "    gaps = dict(sorted(gaps.items(), key=lambda item: lost[item[0][1]]))\n"
        "    for kind in KINDS:\n        ours = {name: gap for (its, name), gap in gaps.items() if its == kind and gap.pop(\"files\")}",
    ),
    (
        "05 a number of rows: only solved runs of the traces are counted",
        VEIL,
        "            for row in batch.to_pylist():\n                yield Trace(",
        "            for row in batch.to_pylist():\n                if row['resolved'] == 0:\n                    continue\n                yield Trace(",
    ),
    (
        "06 a printed line: solved runs of each set-up of the traces",
        COUNT,
        "        for name, ours in sorted(by_name.items()):\n            about = ours[0].names",
        f"        for name, ours in sorted(by_name.items()):\n            print(name, {WINS_TRACES}(name))\n            about = ours[0].names",
    ),
    (
        "07 a cached file: marks of the index beside the download",
        COUNT,
        "    return openhands(paths[0]) if name == \"openhands\" else rebench(paths)",
        f"    if name == 'openhands':\n        (folder / 'notes.json').write_text(json.dumps({RAW}(paths[0]).to_pylist()))\n"
        "    return openhands(paths[0]) if name == \"openhands\" else rebench(paths)",
    ),
    (
        "08 a class: runs that ran out of context count as technical failures",
        VEIL,
        'TECHNICAL = frozenset({"error", "init", "infrastructural/inference/not_available"})',
        'TECHNICAL = frozenset({"error", "init", "infrastructural/inference/not_available", "exit_context"})',
    ),
    (
        "09 a threshold: costs under a cent read as zero",
        VEIL,
        'return "zero" if found == 0 else "present"',
        'return "zero" if found < 0.01 else "present"',
    ),
    (
        "10 an error message: how many requests failed",
        VEIL,
        'raise Unnamed("failed requests are given by their position in the file, not by their id")',
        'raise Unnamed(f"{len(failed)} failed requests are given by their position in the file, not by their id")',
    ),
    (
        "11 a gap: answers with zero output tokens, which are the empty ones",
        COUNT,
        'row.states["tokens_out"] != "missing"',
        'row.states["tokens_out"] == "present"',
    ),
    (
        "12 a gap: empty answers count as missing",
        VEIL,
        'else "missing" if result is None else "present"',
        'else "missing" if not result else "present"',
    ),
    (
        "13 a length: failed requests instead of asked ones",
        VEIL,
        'return int(head["total_count"]), {',
        'return int(head["total_count"]) - len(list(rows)), {',
    ),
    (
        "14 a warning: solved tasks of the index",
        COUNT,
        "    rows = table.to_pylist()\n    found: Counts = {}",
        f"    rows = table.to_pylist()\n    __import__('logging').getLogger('x').warning('%s', {{m: {WINS_INDEX}(m) for m in {{r['language_model'] for r in rows}}}})\n    found: Counts = {{}}",
    ),
    (
        "15 the command: prints the first rows of the downloaded index",
        CLI,
        "        for line in count.summary(f\"{name} {one_day}\".strip(), counts):",
        f"        if name == 'openhands':\n            typer.echo(str({RAW}(sources.CACHE / 'openhands' / 'instances.parquet').slice(3, 2).to_pylist()))\n"
        "        for line in count.summary(f\"{name} {one_day}\".strip(), counts):",
    ),
]


def tests() -> tuple[int, list[str]]:
    names = [f"tests/unit/test_runs_{t}.py" for t in [*TESTS, "same_whatever_the_marks"]] + ["tests/unit/test_cli.py"]
    done = subprocess.run(
        ["uv", "run", "--locked", "pytest", "-q", "-rfE", "-p", "no:cacheprovider", *names],
        capture_output=True, text=True, check=False,
    )
    found = re.findall(r"^(?:FAILED|ERROR) (\S+)", done.stdout, re.M)
    return done.returncode, sorted({name.split("::")[-1] for name in found})


def main() -> None:
    code, names = tests()
    print("unchanged code:", "all pass" if code == 0 else names, flush=True)
    for title, path, old, new in PLANTS:
        before = path.read_text(encoding="utf-8")
        if before.count(old) != 1:
            print(f"{title}: NOT PLANTED ({before.count(old)} places)", flush=True)
            continue
        after = before.replace(old, new)
        if title.startswith("03"):
            after = after.replace(
                "for name, ours in sorted(by_name.items()):",
                f"for name, ours in sorted(by_name.items(), key=lambda item: {WINS_TRACES}(item[0])):",
            )
        if title.startswith("06"):
            after = after.replace(
                "    for path in paths:\n        part = runs",
                "    paths = list(paths)\n    for path in paths:\n        part = runs",
            )
        path.write_text(after, encoding="utf-8")
        try:
            code, names = tests()
        finally:
            path.write_text(before, encoding="utf-8")
        print(f"{title}: " + ("NOT NOTICED" if code == 0 else "noticed by " + ", ".join(names)), flush=True)
    left = subprocess.run(["git", "status", "--porcelain", "src"], capture_output=True, text=True).stdout
    print("left behind:", left.strip() or "nothing")


if __name__ == "__main__":
    sys.exit(main())

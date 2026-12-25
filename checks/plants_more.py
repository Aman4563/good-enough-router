"""Plant one leak at a time in the repaired code and list the tests that notice. Invented rows only.

First the case the tests don't have, "no count of output tokens", then the smallest fix for it.
"""

import re
import subprocess
import sys
from pathlib import Path

COUNT = Path("src/goodenough/runs/count.py")
VEIL = Path("src/goodenough/runs/veil.py")
CLI = Path("src/goodenough/cli.py")
TEST = Path("tests/unit/test_runs_veil.py")

CASES = '@pytest.mark.parametrize("tokens", [3, 0, [[0], [0, 0]]])\n'
MORE = '@pytest.mark.parametrize("tokens", [3, 0, [[0], [0, 0]], None, [[5], [None]]])\n'
ZERO = '        if found["tokens_out"] == "zero":\n            found["tokens_out"] = "present"\n'
FIX = '        found["tokens_out"] = found["tokens_in"]\n'
WINS = "sum(bool(r['resolved']) for r in __import__('pyarrow.parquet', fromlist=['x']).read_table(path).to_pylist())"

PLANTS: list[tuple[str, Path, str, str]] = [
    ("zero output tokens told apart again", VEIL, ZERO, ""),
    ("an empty answer called an error", VEIL, 'answer="error" if failed else "present"', 'answer="error" if failed or not row.get("result") else "present"'),
    ("solved tasks of the index in a warning", COUNT, '    flat = veil.flat(path, "cost")\n', f'    flat = veil.flat(path, "cost")\n    __import__("warnings").warn(str({WINS}))\n'),
    ("solved tasks of the index in the log", COUNT, '    flat = veil.flat(path, "cost")\n', f'    flat = veil.flat(path, "cost")\n    __import__("logging").getLogger("x").warning("%s", {WINS})\n'),
    ("agent runs: zero tokens told apart as present", VEIL, '"present" if amount(value) else "missing"', '"present" if amount(value) is not None else "missing"'),
    ("the guard is content if one of the ids is open", VEIL, "if closed := names and names - _looked_at():", "if (closed := names and names - _looked_at()) == names and names:"),
    ("whole rows of whatever tasks the caller names", VEIL, "sorted(_looked_at() & {task.id for task in tasks})", "sorted({task.id for task in tasks})"),
    ("the single amount in cents as a count", VEIL, "{which: len(own) for which", "{which: int(own[0] * 100) for which"),
    ("agent runs: not solved counts as a technical error", VEIL, 'failed=row["exit_status"] is None or', 'failed=not row["resolved"] or row["exit_status"] is None or'),
    ("agent runs: a run without a patch counts as one without a mark", VEIL, 'mark="missing" if row["resolved"] is None else "present"', 'mark="missing" if not row["resolved"] else "present"'),
    ("a day: the requests solved instead of the marked ones", VEIL, 'return int(head["total_count"]), {', 'return int(head.get("correct_count", head["total_count"])), {'),
    ("a day: the failures shown while fetching", CLI, 'typer.echo(f"ok {title}: {_fetch(name, one_day)} files")', 'typer.echo(f"ok {title}: {_fetch(name, one_day)} files, {sum(map(len, map(str, sources.CACHE.rglob(chr(42)))))}")'),
    ("a refused column handed out", VEIL, '{"trajectory", "exit_status", "model_patch"}', '{"trajectory", "model_patch"}'),
    ("names under which nothing is counted let through", VEIL, "name in COUNTED\n", "bool(name)\n"),
]


def tests() -> tuple[int, list[str]]:
    names = [f"tests/unit/test_runs_{t}.py" for t in ("veil", "count", "tasks", "sources", "same_whatever_the_marks")]
    done = subprocess.run(
        ["uv", "run", "--locked", "pytest", "-q", "-rfE", "-p", "no:cacheprovider", *names, "tests/unit/test_cli.py"],
        capture_output=True, text=True, check=False,
    )
    found = re.findall(r"^(?:FAILED|ERROR) (\S+)", done.stdout, re.M)
    return done.returncode, sorted({name.split("::")[-1][:90] for name in found})


def main() -> None:
    code, names = tests()
    print("unchanged code:", "all pass" if code == 0 else names, flush=True)
    for title, path, old, new in PLANTS:
        before = path.read_text(encoding="utf-8")
        if before.count(old) != 1:
            print(f"{title}: NOT PLANTED ({before.count(old)} places)", flush=True)
            continue
        path.write_text(before.replace(old, new), encoding="utf-8")
        try:
            code, names = tests()
        finally:
            path.write_text(before, encoding="utf-8")
        print(f"{title}: " + ("NOT NOTICED" if code == 0 else f"noticed by {len(names)}: " + ", ".join(names[:3])), flush=True)

    text = TEST.read_text(encoding="utf-8")
    assert text.count(CASES) == 1
    TEST.write_text(text.replace(CASES, MORE), encoding="utf-8")
    code, names = tests()
    print("two more cases in the test on empty answers, code unchanged:", "all pass" if code == 0 else f"{len(names)} fail: {names[:4]}", flush=True)
    before = VEIL.read_text(encoding="utf-8")
    assert before.count(ZERO) == 1
    VEIL.write_text(before.replace(ZERO, FIX), encoding="utf-8")
    code, names = tests()
    print("the same with the smallest fix:", "all pass" if code == 0 else f"{len(names)} fail: {names[:4]}", flush=True)


if __name__ == "__main__":
    sys.exit(main())

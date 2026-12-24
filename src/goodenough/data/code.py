"""Programming problems with tests, from BigCodeBench. Nothing here runs their code."""

import ast
import builtins
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from goodenough.data.common import Draft, Pool, private_detail, share_of_runs
from goodenough.grade.code import ENTRY_POINT, parse

PACKAGES = {"numpy", "pandas", "matplotlib", "mpl_toolkits"}
"""What a problem may use besides the standard library. mpl_toolkits is a part of matplotlib."""
COME_WITH_THEM = {"pytz", "dateutil"}
"""Pandas needs these, so the box has them, and a test may use them."""
NETWORK = {"requests", "urllib", "socket", "http", "smtplib", "ftplib", "ssl", "bs4"}

RUN_TOKENS = 5
SAME_PROMPT = 0.5
SAME_SOLUTION = 0.6
"""Two problems are near duplicates if they share this part of the shorter one's runs of tokens."""

OWN_NAME = re.compile(r"(?:__main__|__test__|\{__name__\})\.(\w+)$")


def imported(source: str) -> set[str]:
    """The top-level names of the modules a program imports, inside functions too."""
    tree = parse(source)
    if tree is None:
        raise ValueError("not Python")
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name.partition(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            found.add(node.module.partition(".")[0])
    return found


def _patched_name(call: ast.Call) -> str:
    """The X in `patch(f"{__name__}.X")`, or an empty string."""
    function, target = call.func, call.args[0] if call.args else None
    if (
        function.id if isinstance(function, ast.Name) else getattr(function, "attr", "")
    ) != "patch":
        return ""
    if isinstance(target, ast.JoinedStr):
        # The source of an f-string, without its quotes.
        text = ast.unparse(target)[2:-1]
    else:
        text = str(getattr(target, "value", ""))
    found = OWN_NAME.search(text)
    return found[1] if found else ""


def never_stops_a_patch(tests: str) -> bool:
    """Whether the tests patch a built-in in their own file with `start` and never use `stop`.

    The grader refuses every answer to such a problem, right or wrong. See docs/method.md.
    """
    tree = ast.parse(tests)
    used = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    return (
        "start" in used
        and not used & {"stop", "stopall"}
        and any(
            hasattr(builtins, _patched_name(node) or "?")
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
        )
    )


def _runs(text: str) -> set[tuple[str, ...]]:
    tokens = re.findall(r"\w+|[^\w\s]", text.casefold())
    return {tuple(tokens[i : i + RUN_TOKENS]) for i in range(len(tokens) - RUN_TOKENS + 1)}


def near_duplicates(prompts: Sequence[str], solutions: Sequence[str]) -> set[int]:
    """The problems whose prompt or solution is close to that of an earlier one that is kept."""
    texts = [(_runs(a), _runs(b)) for a, b in zip(prompts, solutions, strict=True)]
    kept: list[int] = []
    for i, (prompt, solution) in enumerate(texts):
        if not any(
            share_of_runs(prompt, texts[j][0]) >= SAME_PROMPT
            or share_of_runs(solution, texts[j][1]) >= SAME_SOLUTION
            for j in kept
        ):
            kept.append(i)
    return set(range(len(texts))) - set(kept)


def make(row: Mapping[str, Any]) -> Draft:
    prompt = row["instruct_prompt"]
    solution = row["code_prompt"] + row["canonical_solution"]
    return Draft(row["task_id"], prompt, prompt, {"solution": solution, "tests": row["test"]})


def _problem(row: Mapping[str, Any]) -> str:
    """Why the problem can't be used, or an empty string."""
    if row["entry_point"] != ENTRY_POINT:
        return "other_entry_point"
    draft = make(row)
    solution = set(ast.literal_eval(row["libs"])) | imported(str(draft.gold["solution"]))
    tests = imported(row["test"])
    if (solution | tests) & NETWORK:
        return "network_library"
    usable = PACKAGES | sys.stdlib_module_names
    if solution - usable:
        return "other_package"
    if tests - usable - COME_WITH_THEM:
        return "tests_need_other_package"
    if private_detail("\n".join([draft.body, *map(str, draft.gold.values())])):
        return "contact_details"
    return ""


def choose(rows: Iterable[Mapping[str, Any]]) -> Pool[Draft]:
    """The problems whose reference solution is worth running."""
    pool: Pool[Draft] = Pool(rows=0)
    seen: set[str] = set()
    for row in rows:
        pool.rows += 1
        draft = make(row)
        problem = _problem(row) or ("duplicate" if draft.body in seen else "")
        if problem:
            pool.rejected[problem] += 1
        else:
            seen.add(draft.body)
            pool.items.append(draft)
    return pool

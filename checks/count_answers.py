"""Count, per publication date and set-up, which recorded answers to tool-call requests are missing.

Only files under result/ are opened. For each recorded answer the program keeps whether it is there, whether it is an
error message of the runner, and whether token counts are there. No answer, token count or grade is kept or printed.
"""

import collections
import json
import re
import sys
import tarfile
import urllib.request

PIN = "cadd76a8dc62984e7bf15ecaf358f070bae745cc"
LIVE = ("live_simple", "live_multiple", "live_parallel", "live_parallel_multiple", "live_irrelevance", "live_relevance")
TALK = ("multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param", "multi_turn_long_context")
RAW = "https://raw.githubusercontent.com/ShishirPatil/gorilla/{}/berkeley-function-call-leaderboard/bfcl_eval/data/{}"
PATH = re.compile(r"^[^/]+/(\d{4}-\d\d-\d\d)/result/([^/]+)/(?:.*/)?BFCL_v[34]_(live_\w+|multi_turn_\w+)_result\.json$")


def ids(commit: str, version: str, names: tuple[str, ...]) -> set[str]:
    found: set[str] = set()
    for n in names:
        with urllib.request.urlopen(RAW.format(commit, f"BFCL_{version}_{n}.json"), timeout=120) as r:
            found |= {json.loads(line)["id"] for line in r.read().decode().splitlines() if line.strip()}
    return found


def has_number(x: object) -> bool:
    if isinstance(x, list):
        return any(has_number(y) for y in x)
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def failed(x: object) -> bool:
    if isinstance(x, str):
        return x.startswith("Error during inference")
    if isinstance(x, list):
        return any(failed(y) for y in x)
    return False


def empty(x: object) -> bool:
    return x is None or x == "" or x == [] or (isinstance(x, list) and all(empty(y) for y in x))


def main() -> None:
    wanted = {
        "live": ids("aed2de1fd9a2cc3f510e928952e19242a088ce63", "v4", LIVE),
        "multi_turn": ids("1bb65c95e6dd49286eb427b308e6c91001e98ae9", "v3", TALK),
    }
    print({k: len(v) for k, v in wanted.items()}, flush=True)
    rows: dict[tuple[str, str, str], dict[str, tuple[bool, bool, bool]]] = collections.defaultdict(dict)
    extra: collections.Counter = collections.Counter()
    twice: collections.Counter = collections.Counter()
    url = f"https://codeload.github.com/HuanzhiMao/BFCL-Result/tar.gz/{PIN}"
    with urllib.request.urlopen(url, timeout=600) as r, tarfile.open(fileobj=r, mode="r|gz") as tar:
        for m in tar:
            hit = PATH.match(m.name)
            if not hit or not m.isfile():
                continue
            date, name, cat = hit.groups()
            kind = "live" if cat.startswith("live_") else "multi_turn"
            if cat not in LIVE + TALK:
                continue
            f = tar.extractfile(m)
            assert f is not None
            for line in f.read().decode("utf-8", "replace").splitlines():
                if not line.strip():
                    continue
                o = json.loads(line)
                key = (date, kind, name)
                if o["id"] not in wanted[kind]:
                    extra[(date, kind)] += 1
                    continue
                if o["id"] in rows[key]:
                    twice[(date, kind)] += 1
                a = o.get("result")
                rows[key][o["id"]] = (
                    empty(a),
                    failed(a) or "traceback" in o,
                    has_number(o.get("input_token_count")) and has_number(o.get("output_token_count")),
                )
    out: dict[str, dict] = {}
    for (date, kind, name), got in sorted(rows.items()):
        asked_here = set().union(*(g.keys() for (d, k, _), g in rows.items() if d == date and k == kind))
        c = {
            "absent": len(wanted[kind] - got.keys()),
            "absent_but_asked_of_others": len(asked_here - got.keys()),
            "empty": sum(v[0] for v in got.values()),
            "failed": sum(v[1] for v in got.values()),
            "no_tokens": sum(not v[2] for v in got.values()),
        }
        d = out.setdefault(date, {}).setdefault(kind, {"not_asked_of_anyone": len(wanted[kind] - asked_here), "set_ups": {}})
        d["set_ups"][name] = c
    json.dump(out, open("answers.json", "w"), indent=1)
    for date, kinds in out.items():
        for kind, d in kinds.items():
            s = d["set_ups"].values()
            print(
                date, kind, "set-ups", len(s), "asked of nobody", d["not_asked_of_anyone"],
                "| set-ups with every id", sum(c["absent"] == 0 for c in s),
                "| every asked id", sum(c["absent_but_asked_of_others"] == 0 for c in s),
                "| sums: absent-but-asked", sum(c["absent_but_asked_of_others"] for c in s),
                "failed", sum(c["failed"] for c in s), "empty", sum(c["empty"] for c in s),
                "no tokens", sum(c["no_tokens"] for c in s),
                "| rows for other ids", extra[(date, kind)], "twice", twice[(date, kind)], flush=True,
            )


main()

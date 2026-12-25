"""Count again without the code under test: rows that are no run, single amounts, projects, calls and no calls.

Prints numbers of tasks, never a mark or an amount. Where marks are needed at all, only looked-at tasks are read.
"""

import collections
import hashlib
import io
import json
import re
import sys
import time
import urllib.request

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

LOCK = json.load(open("runs.lock.json"))
HOST = "https://huggingface.co/datasets"
seen = lambda name: int(hashlib.sha256(name.encode()).hexdigest(), 16) % 5 == 0  # noqa: E731
fold = lambda group: int(hashlib.sha256(f"fold:{group}".encode()).hexdigest(), 16) % 5  # noqa: E731


def get(url: str) -> bytes:
    for wait in (5, 15, 30, 60, None):
        try:
            with urllib.request.urlopen(url, timeout=300) as answer:
                return answer.read()
        except OSError:
            if wait is None:
                raise
            time.sleep(wait)
    raise AssertionError


def known(name: str, split: str) -> set[str]:
    """The ids that the maker of a set of issues lists."""
    urls = json.loads(get(f"https://huggingface.co/api/datasets/{name}/parquet/default/{split}"))
    return {i for u in urls for i in pq.read_table(io.BytesIO(get(u)), columns=["instance_id"])["instance_id"].to_pylist()}


def the_index() -> None:
    entry = LOCK["sources"]["openhands"]
    (pin,) = entry["files"]
    blob = get(f"{HOST}/OpenHands/openhands-index/resolve/{entry['revision']}/{pin['path']}")
    assert hashlib.sha256(blob).hexdigest() == pin["sha256"]
    names = pq.read_schema(io.BytesIO(blob)).names
    print("columns", names)
    table = pq.read_table(io.BytesIO(blob), columns=["benchmark", "language_model", "instance_id"]).to_pylist()
    ids = collections.defaultdict(set)
    for row in table:
        ids[row["benchmark"]].add(row["instance_id"])
    print("rows", len(table), "| tasks by kind", {k: len(v) for k, v in sorted(ids.items())}, "| in all", sum(map(len, ids.values())))
    verified = known("princeton-nlp/SWE-bench_Verified", "test")
    pictures = known("princeton-nlp/SWE-bench_Multimodal", "dev")
    print("makers' lists: verified", len(verified), "pictures", len(pictures))
    odd = {
        "swe-bench": ids["swe-bench"] - verified,
        "swt-bench": ids["swt-bench"] - verified,
        "swe-bench-multimodal": ids["swe-bench-multimodal"] - pictures,
        "gaia": {i for i in ids["gaia"] if not re.fullmatch(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", i)},
    }
    print("ids that the makers don't list:", {k: sorted(v) for k, v in odd.items()}, "| pictures missing here", len(pictures - ids["swe-bench-multimodal"]))
    print("libraries", sorted(ids["commit0"]))
    heading = [row for row in table if row["instance_id"] == "component_scores"]
    print("rows called component_scores", len(heading), "in", [(r["benchmark"], r["language_model"]) for r in heading])
    print("ids without a digit or a dash", sorted({r["instance_id"] for r in table if r["benchmark"] != "commit0" and not re.search(r"\d", r["instance_id"])}))

    # Single amounts. The amounts are compared with each other and dropped at once.
    own = collections.defaultdict(list)
    for row in pq.read_table(io.BytesIO(blob), columns=["benchmark", "language_model", "instance_id", "cost"]).to_pylist():
        if row["cost"] and row["instance_id"] != "component_scores":
            own[row["benchmark"], row["language_model"]].append(row.pop("cost"))
    single = {key: len(v) for key, v in own.items() if len(v) > 1 and len(set(v)) == 1}
    close = {key: len(v) for key, v in own.items() if len(v) > 1 and max(v) - min(v) < 1e-9 * max(v)}
    most = {key: max(collections.Counter(v).values()) for key, v in own.items()}
    alone = [key for key, v in own.items() if len(v) == 1]
    print("one single amount for all tasks with one:", {" ".join(k): n for k, n in single.items()}, "| the same if rounding is allowed:", single == close, "| with one task that has an amount:", alone)
    print("set-ups and kinds where more than two tasks share an amount, single ones aside:", {" ".join(k): n for k, n in most.items() if n > 2 and k not in single})

    # What a gap says about the mark, on looked-at tasks only.
    rows = pq.read_table(io.BytesIO(blob), columns=["benchmark", "instance_id", "resolved", "cost"], filters=pc.field("instance_id").isin([i for v in ids.values() for i in v if seen(i)])).to_pylist()
    assert all(seen(row["instance_id"]) for row in rows)
    for title, those in (("a cost of zero", [r for r in rows if r["cost"] == 0]), ("no cost", [r for r in rows if r["cost"] is None])):
        marked = [r for r in those if r["resolved"] is not None]
        print(f"looked-at runs with {title}: {len(those)}, with a mark {len(marked)}, all of them the same mark: {len({r['resolved'] for r in marked}) < 2}, that mark is 'not solved': {not any(r['resolved'] for r in marked)}")


    for kind in sorted(ids):
        ours = [r for r in rows if r["benchmark"] == kind and r["resolved"] is not None]
        for title, wanted in (("missing", lambda c: c is None), ("zero", lambda c: c == 0)):
            those = [r["resolved"] for r in ours if wanted(r["cost"])]
            others = [r["resolved"] for r in ours if r["cost"]]
            if len(those) > 2 and len(set(those)) == 1:
                same = sum(mark == those[0] for mark in others)
                print(f"   looked-at {kind}, cost {title}: all {len(those)} are {'solved' if those[0] else 'not solved'}; of the {len(others)} with a cost {same} are")
            elif those:
                print(f"   looked-at {kind}, cost {title}: {len(those)}, " + ("both marks occur" if len(set(those)) > 1 else "too few to say"))


def the_requests() -> None:
    raw = "https://raw.githubusercontent.com/ShishirPatil/gorilla/{}/berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_{}.json"
    commit = "aed2de1fd9a2cc3f510e928952e19242a088ce63"
    rows = []
    for part in ("simple", "multiple", "parallel", "parallel_multiple", "irrelevance", "relevance"):
        rows += [(part, json.loads(line)) for line in get(raw.format(commit, f"live_{part}")).split(b"\n") if line.strip()]
    text = {r["id"]: json.dumps([r["question"], r["function"]], sort_keys=True) for _, r in rows}
    tools = {r["id"]: json.dumps(sorted({f["name"] for f in r["function"]}), ensure_ascii=False, separators=(",", ":")) for _, r in rows}
    picked = {text[i] for i in text if seen(i)}
    open_ = {i for i in text if text[i] in picked}
    size = collections.Counter(tools.values())
    where = {i: None if i in open_ else fold(tools[i] if size[tools[i]] > 1 else i) for i in text}
    for title, those in (("need a call", [r["id"] for p, r in rows if p != "irrelevance"]), ("need none", [r["id"] for p, r in rows if p == "irrelevance"])):
        c = collections.Counter(where[i] for i in those)
        print(title, "all", len(those), "looked at", c[None], "unread", len(those) - c[None], "parts", [c[n] for n in range(5)])
    names = collections.defaultdict(set)
    for i in text:
        names[where[i]].add(tools[i])
    print("unread with the tool names of a looked-at one", sum(where[i] is not None and tools[i] in names[None] for i in text))


def the_projects() -> None:
    entry = LOCK["sources"]["rebench"]
    at = collections.defaultdict(dict)
    state = collections.Counter()
    for pin in entry["files"]:
        blob = get(f"{HOST}/nebius/SWE-rebench-leaderboard-trajectories/resolve/{entry['revision']}/{pin['path']}")
        assert hashlib.sha256(blob).hexdigest() == pin["sha256"]
        part = pin["path"].split("/")[-2]
        with pq.ParquetFile(io.BytesIO(blob)) as file:
            if not state["columns shown"]:
                print("columns", file.schema_arrow.names)
                state["columns shown"] = 1
            for group in range(file.num_row_groups):
                few = file.read_row_group(group, columns=["instance_id", "repo"])
                for i, repo in zip(few["instance_id"].to_pylist(), few["repo"].to_pylist(), strict=True):
                    at[part].setdefault(i, set()).add(repo)
                if not any(seen(i) for i in few["instance_id"].to_pylist()):
                    continue
                whole = file.read_row_group(group, columns=["instance_id", "resolved", "exit_status", "trajectory"])
                for row in whole.filter(pc.is_in(whole["instance_id"], pa.array([i for i in set(few["instance_id"].to_pylist()) if seen(i)]))).to_pylist():
                    usage = json.loads(row["trajectory"]).get("usage") or {}
                    out = (usage.get("tokens") or {}).get("output")
                    broken = row["exit_status"] in (None, "error", "init", "infrastructural/inference/not_available")
                    kind = "technical error" if broken else "output tokens missing" if out is None else "output tokens zero" if out == 0 else "the rest"
                    state[kind, "marks" if row["resolved"] is not None else "no marks"] += 1
                    state[kind, "solved at least once"] |= bool(row["resolved"])
    for part, found in sorted(at.items()):
        unread = [i for i in found if not seen(i)]
        mine = {i: re.sub(r"-\d+(_interface)?$", "", i).replace("__", "/", 1) for i in unread}
        print(part, "issues", len(found), "unread", len(unread), "| projects by the files' own column", len({r for i in unread for r in found[i]}), "by the id", len(set(mine.values())), "| ids with two projects", sum(len(v) > 1 for v in found.values()))
        listed = LOCK["counts"]["rebench"][part]["projects"]
        print("   lock:", len(listed), "projects,", sum(map(sum, listed.values())), "tasks | same names as the column:", {r.lower() for i in unread for r in found[i]} == {n.lower() for n in listed})
    print("looked-at runs only:", {" / ".join(k): v for k, v in sorted((k, v) for k, v in state.items() if isinstance(k, tuple))})


{"index": the_index, "requests": the_requests, "projects": the_projects}[sys.argv[1]]()

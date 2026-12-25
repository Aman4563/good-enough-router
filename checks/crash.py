"""What does the command show if a file has a broken line? Invented rows, the real command, one process each."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

DRIVER = '''
import json, sys
from pathlib import Path
import pyarrow as pa, pyarrow.parquet as pq
from goodenough import cli
from goodenough.runs import count, sources, tasks
from goodenough.runs.sources import RunFile

folder, how = Path(sys.argv[1]), sys.argv[2]
names = [f"live_irrelevance_{n}-0-0" for n in range(12)]
answers = [json.dumps({"id": n, "result": "PLANTEDCALL()", "input_token_count": 5, "output_token_count": 7391}) for n in names]
scores = [json.dumps({"accuracy": 0.7391, "correct_count": 9, "total_count": 12}), json.dumps({"id": names[3], "valid": False, "error": "PLANTEDFAIL"})]
if how == "an answer cut off":
    answers[-1] = answers[-1][:30]
if how == "the head of a list of failures cut off":
    scores[0] = scores[0][:-4]
content = {"0" * 40: "\\n".join(answers).encode(), "1" * 40: "\\n".join(scores).encode()}
runs = [RunFile(day="2025-01-18", part=p, set_up="a", category="live_irrelevance", blob=b) for p, b in (("result", "0" * 40), ("score", "1" * 40))]
trace = json.dumps({"usage": {"cost_usd": 7391.25}, "evaluation": {"resolved": True}})
rows = [
    {"instance_id": f"org__proj-{n}", "agent_config_id": "a", "canonical_model": "a", "scaffold": "x", "reasoning_effort": None, "run_index": 0}
    | {"resolved": 1, "exit_status": "submit", "model_patch": "PLANTEDPATCH", "trajectory": trace[:-3] if how == "a trace cut off" and n == 3 else trace}
    for n in range(6)
]
(folder / "python").mkdir()
pq.write_table(pa.Table.from_pylist(rows), folder / "python" / "0.parquet")
odd = "org__proj-x" if how == "an id of the index that fits no pattern" else "org__proj-9"
index = [{"language_model": "a", "benchmark": "swe-bench", "instance_id": i, "resolved": True, "cost": 7391.25 + n} for n, i in enumerate(["org__proj-1", "org__proj-2", odd])]
pq.write_table(pa.Table.from_pylist(index), folder / "index.parquet")
sources.LOCK, sources.CACHE = folder / "lock.json", folder
sources.LOCK.write_text("{}")
sources.files = lambda name: [None]
sources.checked = lambda pin, at, name="": folder / ("index.parquet" if name == "openhands" else "python/0.parquet")
sources.archive = lambda: sources.Archive(repo="x", revision="0", trees={"2025-01-18": "0"})
sources.day_files = lambda *_: runs
sources.read = lambda _, run: content[run.blob]
count.asked = lambda *_: {"live_irrelevance": tasks.requests([{"id": n, "question": n, "function": []} for n in names])}
which = ["bfcl", "--day", "2025-01-18"] if how.startswith(("an answer", "the head")) else ["rebench"] if "trace" in how else ["openhands"]
sys.argv = ["goodenough", "runs", "count", *which]
cli.app()
'''
SECRET = {
    "an answer": "PLANTEDCALL",
    "a token count": "7391,",
    "the share that succeeded": "0.7391",
    "which request failed": "PLANTEDFAIL",
    "a cost": "7391.25",
    "a patch": "PLANTEDPATCH",
    "a mark": "'resolved': 1",
}

with tempfile.TemporaryDirectory() as at:
    driver = Path(at) / "driver.py"
    driver.write_text(DRIVER)
    for how in ("nothing broken", "an answer cut off", "the head of a list of failures cut off", "a trace cut off", "an id of the index that fits no pattern"):
        for screen in ("a terminal's width", "plain"):
            folder = Path(tempfile.mkdtemp(dir=at))
            more = {"COLUMNS": "220"} if screen != "plain" else {"_TYPER_STANDARD_TRACEBACK": "1"}
            done = subprocess.run([sys.executable, str(driver), str(folder), how], capture_output=True, text=True, env=os.environ | more, check=False)
            said = done.stdout + done.stderr
            shown = [title for title, text in SECRET.items() if text in said]
            if how == "nothing broken" or screen == "plain":
                print("      last line:", (said.strip().splitlines() or ["nothing"])[-1][:200])
            print(f"{how}, {screen}: exit {done.returncode}, {len(said.splitlines())} lines, box with variables: {'locals' in said}, shows: {shown or 'nothing'}")

from goodenough.runs import veil  # noqa: E402

print("== shape of whole rows, a function that no program calls")
kinds = {
    "an empty answer": {"id": "x", "result": []},
    "a call": {"id": "x", "result": [{"get_weather": '{"city": "Rome"}'}]},
    "an empty text": {"id": "x", "result": ""},
    "no answer": {"id": "x", "result": None},
}
for title, row in kinds.items():
    print(f"   {title}: {sorted(veil.shape(json.loads(json.dumps(row))))}")

"""What the publisher says about its token counts, and which kinds of steps the traces have.

Reads looked-at tasks only. Keeps names, short notes and how often each occurs. No text of a trace,
no mark, no amount.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from goodenough.runs import sources
from goodenough.runs.tasks import looked_at


def main(folder: Path) -> None:
    found: dict[str, dict[str, Counter[str]]] = {}
    paths = [sources.checked(pin, sources.CACHE, "rebench") for pin in sources.files("rebench")]
    for number, path in enumerate(paths, 1):
        columns = ["instance_id", "agent_config_id", "trajectory"]
        with pq.ParquetFile(path) as file:
            for batch in file.iter_batches(batch_size=16, columns=columns):
                for row in batch.to_pylist():
                    if not looked_at(row["instance_id"]):
                        continue
                    trace = json.loads(row["trajectory"])
                    name = f"{path.parent.name}/{row['agent_config_id']}"
                    entry = found.setdefault(name, {})
                    tokens = trace["usage"]["tokens"]
                    entry.setdefault("source", Counter())[str(tokens.get("source"))[:300]] += 1
                    entry.setdefault("note", Counter())[str(tokens.get("note"))[:600]] += 1
                    who = json.dumps(trace["participant"], sort_keys=True)
                    entry.setdefault("participant", Counter())[who[:400]] += 1
                    retry = trace["run"].get("retry_number")
                    entry.setdefault("retry", Counter())[str(retry)] += 1
                    kinds = entry.setdefault("steps", Counter())
                    for step in trace.get("events") or []:
                        filled = sorted(k for k, v in step.items() if v not in (None, "", [], {}))
                        kinds[f"{step.get('type')}: {' '.join(filled)}"[:200]] += 1
        print(f"file {number} of {len(paths)}", flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    short = {n: {k: dict(c.most_common(25)) for k, c in e.items()} for n, e in found.items()}
    (folder / "notes.json").write_text(json.dumps(short, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

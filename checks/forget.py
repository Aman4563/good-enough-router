"""Take one entry out of the lock's counts, so that the next count writes it anew."""

import json
import sys
from pathlib import Path

lock = Path("runs.lock.json")
entry = json.loads(lock.read_text(encoding="utf-8"))
*folders, last = sys.argv[1].split("/")
place = entry["counts"]
for folder in folders:
    place = place[folder]
del place[last]
lock.write_text(json.dumps(entry, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

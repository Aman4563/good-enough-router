"""Compare one entry of the lock's counts with the committed one and keep the new one. Counts only.

The log says how many places differ and how many answers lack a token count in all, no set-up.
"""

import json
import subprocess
import sys
from pathlib import Path


def entry(text: str, name: str) -> dict:
    found = json.loads(text)["counts"]
    for part in name.split("/"):
        found = found[part]
    return found


def differences(old, new, where=()):
    if isinstance(old, dict) and isinstance(new, dict):
        for name in [*old, *(name for name in new if name not in old)]:
            if old.get(name) != new.get(name):
                yield from differences(old.get(name), new.get(name), (*where, name))
    else:
        yield where


name = sys.argv[1]
before = subprocess.run(["git", "show", "HEAD:runs.lock.json"], capture_output=True, text=True, check=True)
old = entry(before.stdout, name)
new = entry(Path("runs.lock.json").read_text(encoding="utf-8"), name)
found = list(differences(old, new))
print(f"{name}: " + (f"{len(found)} places differ" if found else "as recorded"))
for kind in new:
    was, now = (part[kind]["gaps"].get("no_tokens", 0) for part in (old, new))
    print(f"  {kind}: {was} answers without token counts, now {now}")
print("  what differs:", sorted({where[1] if len(where) < 4 else f"{where[1]}/{where[3]}" for where in found}))
out = Path("out")
out.mkdir(exist_ok=True)
text = json.dumps({"name": name, "same": not found, "counts": new}, ensure_ascii=False)
(out / (name.replace("/", "-") + ".json")).write_text(text, encoding="utf-8")

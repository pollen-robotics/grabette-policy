"""Old vs new eval run dirs, full per-episode comparison (wall_s excluded): how many episode JSONs
are identical, how many have an identical "arm" record, and the task / clean counts.
Backs the "identical" claims of the Task 29 report. Usage: python compare_full.py OLD NEW [label]"""
import json
import sys
from pathlib import Path


def load(d: Path):
    eps = {}
    for f in sorted((d / "episodes").glob("*.json")):
        e = json.loads(f.read_text())
        e.pop("wall_s", None)
        eps[f.name] = e
    return json.loads((d / "summary.json").read_text()), eps


old, new = Path(sys.argv[1]), Path(sys.argv[2])
label = sys.argv[3] if len(sys.argv) > 3 else new.name
so, eo = load(old)
sn, en = load(new)
full = sum(eo[k] == en.get(k) for k in eo)
arm = sum(eo[k].get("arm") == (en.get(k) or {}).get("arm") for k in eo)
print(f"{label}: episodes {len(eo)}/{len(en)}, full-equal {full}, arm-record-equal {arm} | "
      f"old {so['successes']}/{so['episodes']} task {so['clean_successes']} clean | "
      f"new {sn['successes']}/{sn['episodes']} task {sn['clean_successes']} clean")

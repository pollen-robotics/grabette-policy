"""Compare episode JSONs (wall_s excluded) of run dirs: python cmp3.py A B [C ...] (A = reference)."""
import json
import sys
from pathlib import Path


def load(d, run):
    return {f.name: {k: v for k, v in json.loads(f.read_text()).items() if k != "wall_s"}
            for f in sorted((Path(d) / run / "episodes").glob("*.json"))}


ref = sys.argv[1]
for run in ("arm_stored", "arm_t23"):
    a = load(ref, run)
    for other in sys.argv[2:]:
        b = load(other, run)
        same = sum(a[n] == b.get(n) for n in a)
        print(f"{run}: {Path(ref).name} vs {Path(other).name}: {same}/{len(a)} identical")

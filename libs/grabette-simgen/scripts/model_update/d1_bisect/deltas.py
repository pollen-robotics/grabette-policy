"""Compare the t23 placement corrections (choose_delta) per seed of two run_evals output dirs.
Usage: python deltas.py A B   (arm_t23 of each)"""
import json
import sys
from pathlib import Path


def deltas(d):
    return {f.name: json.loads(f.read_text())["arm"]["placement"]["delta"]
            for f in sorted((Path(d) / "arm_t23" / "episodes").glob("*.json"))}


a, b = deltas(sys.argv[1]), deltas(sys.argv[2])
same = [n for n in a if a[n] == b.get(n)]
print(f"t23 delta: {Path(sys.argv[1]).name} vs {Path(sys.argv[2]).name}: {len(same)}/{len(a)} equal")
for n in a:
    if a[n] != b.get(n):
        print("  ", n, a[n], "|", b.get(n))

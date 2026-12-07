"""S1: passing_tests_before.json vs passing_tests_after.json, per suite: counts, removed / added."""
import json
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
b = json.loads((H / "passing_tests_before.json").read_text())
a = json.loads((H / "passing_tests_after.json").read_text())
tb = ta = 0
for s in sorted(set(b) | set(a)):
    pb, pa = set(b.get(s, {}).get("passed", [])), set(a.get(s, {}).get("passed", []))
    tb, ta = tb + len(pb), ta + len(pa)
    print(f"{s}: {len(pb)} -> {len(pa)} (failed after {len(a.get(s, {}).get('failed', []))})")
    if "-v" in sys.argv:
        for t in sorted(pb - pa):
            print("   -", t)
        for t in sorted(pa - pb):
            print("   +", t)
print(f"total {tb} -> {ta}")

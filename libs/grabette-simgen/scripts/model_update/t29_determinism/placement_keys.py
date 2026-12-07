"""Which arm.placement keys differ between two run dirs, and how often. Usage: python placement_keys.py OLD NEW"""
import collections
import json
import sys
from pathlib import Path

old, new = Path(sys.argv[1]), Path(sys.argv[2])
c = collections.Counter()
for f in sorted((old / "episodes").glob("*.json")):
    a = json.loads(f.read_text())["arm"]["placement"]
    b = json.loads((new / "episodes" / f.name).read_text())["arm"]["placement"]
    for k in sorted(set(a) | set(b)):
        if a.get(k) != b.get(k):
            c[k] += 1
print(dict(c))

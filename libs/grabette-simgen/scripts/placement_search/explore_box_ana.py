"""On the coarse explore data: best margin within L1 radius R (coarse steps) of the first feasible candidate,
vs the global best; where the global best lies."""
import json
import sys

T23 = (0.42, 0.05, -0.2875, -11.25)
SC = (0.04, 0.05, 0.05, 15.0)


def dist(a, b):
    return sum(abs(a[i] - b[i]) / SC[i] for i in range(4))


for f in sys.argv[1:]:
    d = json.load(open(f))
    for s, e in d["eps"].items():
        rows = sorted(e["rows"], key=lambda r: dist(r, T23))
        ok = [r for r in rows if r[4]]
        first = ok[0]
        gb = max(ok, key=lambda r: r[7])
        out = [s, "global best %.3f at %s (d %.1f)" % (gb[7], [round(v, 3) for v in gb[:4]], dist(gb, first))]
        for R in (1, 2, 3, 4):
            nb = [r for r in rows if dist(r, first) <= R + 1e-9]
            okn = [r for r in nb if r[4]]
            out.append("R%d: n %d best %.3f" % (R, len(nb), max(r[7] for r in okn)))
        print(*out)

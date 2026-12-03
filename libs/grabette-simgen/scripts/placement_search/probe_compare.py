"""Compare reach_probe.py outputs (Task 24 review C1 determinism check), e.g. the same seeds with 1 and 2 workers:
every seed's keep / reject decision, placement, base, margin, stage, chain count and failure, bit for bit.

  probe_compare.py A.json B.json [C.json ...]
"""
import json
import sys

runs = [json.load(open(f)) for f in sys.argv[1:]]
keys = ("feasible", "placement", "T_L_base", "min_joint_margin", "stage", "n_chains", "failure")
seeds = sorted(set(runs[0]), key=int)
same = 0
for s in seeds:
    ref = {k: runs[0][s][k] for k in keys}
    ok = all(s in r and {k: r[s][k] for k in keys} == ref for r in runs[1:])
    same += ok
    if not ok:
        print("DIFF seed", s, [(r[s]["feasible"], r[s]["placement"], r[s]["min_joint_margin"]) for r in runs if s in r])
print(f"{same}/{len(seeds)} seeds identical across {len(runs)} runs; rejected (unreachable): "
      f"{[s for s in seeds if not runs[0][s]['feasible']]}")

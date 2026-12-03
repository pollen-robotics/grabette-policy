"""Task 25: summary of gate_probe.py outputs.

usage: gap_stats.py PROBE.json [--dataset RAW_DIR] [--vs OTHER_PROBE.json]
  feasibility by cause; search time; at the chosen placements, the closest-pair gap distribution
  (overall and per kind; capped at the probe's GAP_CAP) and the closest pairs; with --dataset, how
  many placements equal a dataset's stored meta/simgen.json arm_placement; with --vs, the
  decisions / placements compared with another probe (e.g. gate off vs on).
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

BINS = (-1e9, 0.0, 2.0, 5.0, 10.0, 15.0, 20.0)


def hist(xs) -> str:
    xs = np.asarray(xs, float)
    out = []
    for a, b in zip(BINS, BINS[1:] + (1e9,)):
        lab = f"<{b:g}" if a < -1e8 else (f">={a:g}(cap)" if b > 1e8 else f"{a:g}-{b:g}")
        out.append(f"{lab}: {int(np.sum((xs >= a) & (xs < b)))}")
    return ", ".join(out)


def load(p):
    d = json.loads(Path(p).read_text())
    return d["args"], {int(k): v for k, v in d["results"].items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probe")
    ap.add_argument("--dataset")
    ap.add_argument("--vs")
    a = ap.parse_args()
    args, res = load(a.probe)
    print(f"{a.probe}: gate {args['gate']}, relax_roll {args['relax_roll']}, {len(res)} seeds")
    causes = collections.Counter("feasible" if r["feasible"] else (r["failure"] or {}).get("cause", "unreachable_arm")
                                 for r in res.values())
    print("  outcome:", dict(causes))
    for c in ("unreachable_arm", "arm_collision"):
        s = [k for k, r in sorted(res.items()) if not r["feasible"] and (r["failure"] or {}).get("cause", "unreachable_arm") == c]
        if s:
            print(f"  {c} seeds: {s}")
            if c == "arm_collision":
                for k in s:
                    f = res[k]["failure"]
                    print(f"    {k}: {f['n_chain_feasible']} reaching placements, kinds {f['collision_kinds']}; first {f['reason']}")
    feas = {k: r for k, r in res.items() if r["feasible"]}
    t = np.array([r["time_s"] for r in feas.values()])
    if len(t):
        print(f"  search time feasible: p50 {np.median(t):.2f} s, p90 {np.percentile(t, 90):.2f} s, max {t.max():.2f} s; "
              f"stages {dict(collections.Counter(r['stage'] for r in feas.values()))}")
    ti = np.array([r["time_s"] for r in res.values() if not r["feasible"]])
    if len(ti):
        print(f"  search time infeasible: {', '.join(f'{x:.0f}' for x in sorted(ti))} s")
    gaps = [r["gap"] for r in feas.values() if r.get("gap")]
    if gaps:
        print(f"  closest gap per episode (mm): {hist([g['min_mm'] for g in gaps])}")
        for kind in ("self", "body", "table"):
            ks = [g["by_kind_mm"].get(kind, g["cap_mm"]) for g in gaps]
            print(f"    {kind}: {hist(ks)}; min {min(ks):.1f}")
        pairs = collections.Counter((g["kind"], tuple(g["pair"])) for g in gaps if g["pair"] and g["min_mm"] < 10)
        print("  closest pair when < 10 mm:", {f"{k}:{a}/{b}": n for (k, (a, b)), n in pairs.most_common()})
        print("  episodes below 10 mm:", sorted(k for k, r in feas.items() if r.get("gap") and r["gap"]["min_mm"] < 10))
    if a.dataset:
        sj = json.loads((Path(a.dataset) / "meta" / "simgen.json").read_text())
        stored = {int(s): p for s, p in zip(sj["seeds"], sj.get("arm_placement") or []) if p}
        same = [s for s, p in stored.items() if s in res and res[s]["placement"] == p["placement"]]
        print(f"  placements equal to {a.dataset}'s stored ones: {len(same)}/{len(stored)}")
        print("    different:", sorted(set(stored) - set(same)))
    if a.vs:
        _, other = load(a.vs)
        common = sorted(set(res) & set(other))
        flips = [s for s in common if res[s]["feasible"] != other[s]["feasible"]]
        moved = [s for s in common if res[s]["feasible"] and other[s]["feasible"] and res[s]["placement"] != other[s]["placement"]]
        print(f"  vs {a.vs}: {len(common)} common seeds, feasibility differs {flips}, placement differs {len(moved)}: {moved}")


if __name__ == "__main__":
    main()

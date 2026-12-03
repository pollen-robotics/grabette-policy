"""Per-episode OpenArm placements of a dataset generated with the arm_reachable filter (Task 24).

  eye_placements.py DATASET [--eval RUN_DIR ...] [--fig OUT.png]

Reads DATASET/meta/simgen.json "arm_placement" (the generation's search per episode) and prints the
distribution of the placement (table depth below the shoulder, anchor x, y, psi in the robot base
frame; the base in L: x, y, yaw), the min joint margin, the search stage and its time; and the
failures (unreachable_arm) counted at generation. --eval: `simgen eval --embodiment openarm` runs
(per_episode) of this dataset: checks that each episode's eval placement is the generation's.
--fig: histograms (needs `--with matplotlib`).
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np


def hist(name, v, bins):
    h, e = np.histogram(v, bins=bins)
    cells = " ".join(f"{a:g}:{n}" for a, n in zip(e[:-1], h) if n)
    print(f"  {name:22s} p10/p50/p90 {np.percentile(v, 10):8.3f} {np.percentile(v, 50):8.3f} "
          f"{np.percentile(v, 90):8.3f} | {cells}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", type=Path)
    p.add_argument("--eval", nargs="*", type=Path, default=[])
    p.add_argument("--fig", type=Path, default=None)
    a = p.parse_args()
    sj = json.loads((a.dataset / "meta" / "simgen.json").read_text())
    arm, seeds = sj["arm_placement"], sj["seeds"]
    print(f"{a.dataset.name}: {len(seeds)} episodes; generation failures {sj['failures']}")
    P = np.array([[r["placement"][k] for k in ("table_below_shoulder", "x", "y", "psi_deg")] for r in arm])
    B = np.array([[r["base_in_L"][k] for k in ("x", "y", "yaw_deg")] for r in arm])
    m = np.array([r["min_joint_margin"] for r in arm])
    t = np.array([r.get("time_s", np.nan) for r in arm])      # not recorded since Task 24 round 1
    print("placement (anchor = the plan's frame-0 control frame, in the robot base frame):")
    hist("table below shoulder m", P[:, 0], np.arange(0.33, 0.52, 0.02))
    hist("x m", P[:, 1], np.arange(-0.175, 0.43, 0.025))
    hist("y m", P[:, 2], np.arange(-0.625, 0.13, 0.025))
    hist("psi deg", P[:, 3], np.arange(-78.75, 63, 7.5))
    print("robot base in L:")
    hist("x m", B[:, 0], np.arange(-0.4, 0.2, 0.025))
    hist("y m", B[:, 1], np.arange(-0.1, 0.6, 0.025))
    hist("yaw deg", B[:, 2], np.arange(-60, 80, 7.5))
    print(f"min joint margin (rad): p10/p50/p90 {np.percentile(m, 10):.3f} {np.percentile(m, 50):.3f} "
          f"{np.percentile(m, 90):.3f}; >= 0.1 rad: {(m >= 0.1 - 1e-6).sum()}, > 0.0: {(m > 1e-6).sum()}")
    print(f"stage {dict(collections.Counter(r['stage'] for r in arm))}; t23 itself: "
          f"{sum(r['stage'] == 'warm' for r in arm)}; chains p50 {np.median([r['n_chains'] for r in arm]):.0f}"
          + (f"; search time s p50 {np.median(t):.2f} p90 {np.percentile(t, 90):.2f} max {t.max():.2f}"
             if not np.isnan(t).any() else ""))
    for run in a.eval:
        same = diff = 0
        by_seed = dict(zip(seeds, arm))
        for f in sorted((run / "episodes").glob("*.json")):
            e = json.loads(f.read_text())
            pe = e.get("arm", {}).get("placement", {}).get("per_episode")
            if pe is None:
                continue
            g = by_seed[e["seed"]]
            ok = pe["placement"] == g["placement"] and np.allclose(pe["T_L_base"], g["T_L_base"], atol=1e-9)
            same += ok
            diff += not ok
        print(f"eval {run.name}: placement = generation's on {same}, differs on {diff}")
    if a.fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 5, figsize=(18, 3.2))
        for i, (v, name, bins) in enumerate([(P[:, 0], "table below shoulder (m)", np.arange(0.33, 0.52, 0.02)),
                                             (P[:, 1], "anchor x (m)", np.arange(-0.175, 0.43, 0.025)),
                                             (P[:, 2], "anchor y (m)", np.arange(-0.625, 0.13, 0.025)),
                                             (P[:, 3], "anchor psi (deg)", np.arange(-78.75, 63, 7.5)),
                                             (m, "min joint margin (rad)", np.arange(0, 0.45, 0.025))]):
            ax[i].hist(v, bins=bins, color="#4a7ab5")
            ax[i].set_xlabel(name)
        ax[0].set_ylabel("episodes")
        fig.suptitle(f"{a.dataset.name}: per-episode OpenArm placement (t23 = 0.42, 0.05, -0.2875, -11.25)")
        fig.tight_layout()
        fig.savefig(a.fig, dpi=110)
        print(f"-> {a.fig}")


if __name__ == "__main__":
    main()

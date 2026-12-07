"""#42 D1 gate: S1's results (after/, 634e493) vs the dcam-depth models (d1/), same seeds.

Gated (PASS/FAIL): geometry (every numeric array of snapshot_geom: poses in P, Y, gate gaps) within
1e-9, and the floating replay identical episode for episode (wall_s excluded).
Reported as data only, NOT gated: the arm replays (arm_stored / arm_t23 / arm_search). Arm results
depend on the process context on every branch (pre-D1 included: d1_bisect/README.md), so they are
not comparable episode by episode across runs; compare success counts.
Writes d1/gate.txt. Usage: python d1_gate.py
"""
import json
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
ARM = ("arm replays: data only (not gated). Arm results depend on the process context on every "
       "branch, pre-D1 included (d1_bisect/README.md), so after/ vs d1/ is not an episode-by-episode "
       "comparison; compare success counts.")


def main():
    out = []
    a, b = np.load(H / "after/geom.npz"), np.load(H / "d1/geom.npz")
    assert set(a.files) == set(b.files)
    worst = max((float(np.abs(a[k].astype(float) - b[k].astype(float)).max()), k)
                for k in a.files if a[k].dtype.kind in "fiub")
    out.append(f"geometry: {len(a.files)} arrays, max |diff| {worst[0]:.3g} ({worst[1]})")
    bad = worst[0] > 1e-9
    for run in ("floating", "arm_stored", "arm_search", "arm_t23"):
        eps = {}
        for tag in ("after", "d1"):
            eps[tag] = {f.name: {k: v for k, v in json.loads(f.read_text()).items() if k != "wall_s"}
                        for f in sorted((H / tag / run / "episodes").glob("*.json"))}   # wall clock
        same = sum(eps["after"][n] == eps["d1"].get(n) for n in eps["after"])
        succ = [sum(bool(e["success"]) for e in eps[t].values()) for t in ("after", "d1")]
        out.append(f"replay {run}: {same}/{len(eps['after'])} episode JSONs identical "
                   f"(d1 has {len(eps['d1'])}); success {succ[0]} -> {succ[1]}")
        if run == "floating":
            bad |= same != len(eps["after"]) or len(eps["d1"]) != len(eps["after"])
    out.append(ARM)
    out.append("FAIL" if bad else "PASS: geometry <= 1e-9 and floating replay identical to S1 (same seeds)")
    (H / "d1" / "gate.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()

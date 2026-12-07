"""S1 (#42) gate, geometry part: before/geom vs after/geom (snapshot_geom.py).

Prints, per item, the max translation (mm) / rotation (deg) difference, and the collision gate's
gap differences on the 300 fixed q (pair names mapped old -> new by openarm names.RIGHT_ALIASES).

Usage: python geom_diff.py BEFORE_STEM AFTER_STEM
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from openarm_gripette_model import names
from scipy.spatial.transform import Rotation


def dT(a, b):
    t = float(np.linalg.norm(a[:3, 3] - b[:3, 3])) * 1e3
    r = float(np.degrees(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()))
    return t, r


def main():
    b_stem, a_stem = Path(sys.argv[1]), Path(sys.argv[2])
    B, A = np.load(b_stem.with_suffix(".npz")), np.load(a_stem.with_suffix(".npz"))
    for k in sorted(set(B.files) | set(A.files)):
        if k.startswith("gate/"):
            continue
        if k not in B.files or k not in A.files:
            print(f"{k}: only in {'after' if k in A.files else 'before'}")
            continue
        b, a = B[k], A[k]
        if k.endswith("/camera") and k.startswith("floating/q"):
            continue                  # mj_kinematics leaves cam_xmat empty: floating/Y is the camera check
        if b.shape == (4, 4):
            t, r = dT(b, a)
            print(f"{k:32s} {t:9.4f} mm {r:8.4f} deg")
        elif b.dtype.kind in "US":
            print(f"{k:32s} {'same' if str(a) == str(b) else 'changed'}")
        else:
            print(f"{k:32s} before {np.round(b, 6).tolist()} after {np.round(a, 6).tolist()}")
    alias = dict(names.RIGHT_ALIASES)
    alias["j7_e_2_step"] = names.link("r", "link5")         # merged into link5 (N2)
    rows_b = json.loads(b_stem.with_suffix(".json").read_text())["gate"]
    rows_a = json.loads(a_stem.with_suffix(".json").read_text())["gate"]
    for mode in ("default", "none"):
        for f in (0, 1):
            rb = [r for r in rows_b if r["mode"] == mode and r["fingers"] == f]
            ra = [r for r in rows_a if r["mode"] == mode and r["fingers"] == f]
            d = np.array([x["dist"] - y["dist"] for x, y in zip(ra, rb)]) * 1e3
            same_pair = sum((tuple(alias.get(n, n) for n in (y["pair"] or ())) == tuple(x["pair"] or ()))
                            for x, y in zip(ra, rb))
            refuse_b = sum(r["dist"] < 0.010 for r in rb)
            refuse_a = sum(r["dist"] < 0.010 for r in ra)
            print(f"gate {mode:7s} fingers{f}: |d gap| max {np.abs(d).max():.3f} mm, p50 {np.median(np.abs(d)):.3f} mm;"
                  f" same closest pair {same_pair}/{len(ra)}; refused (< 10 mm) before {refuse_b} after {refuse_a}")
            changed = Counter((tuple(y["pair"] or ()), tuple(x["pair"] or ())) for x, y in zip(ra, rb)
                              if tuple(alias.get(n, n) for n in (y["pair"] or ())) != tuple(x["pair"] or ()))
            for (pb, pa), n in changed.most_common(5):
                print(f"    {n:3d} x closest pair {pb} -> {pa}")


if __name__ == "__main__":
    main()

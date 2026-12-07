"""S1 (#42) gate, replay part: per-seed comparison of two `simgen eval` output dirs (run_evals.py).

Prints per seed: success / reason before -> after, the change of the tracking / lift metrics, and
for the arm runs the placement (base in L) and gate gap; then the summary rates.

Usage: python eval_diff.py BEFORE_DIR AFTER_DIR
"""
import json
import sys
from pathlib import Path


def load(d):
    return {json.loads(f.read_text())["seed"]: json.loads(f.read_text()) for f in sorted((Path(d) / "episodes").glob("*.json"))}


def main():
    b, a = load(sys.argv[1]), load(sys.argv[2])
    same = 0
    for s in sorted(b):
        x, y = b[s], a.get(s)
        if y is None:
            print(s, "missing after")
            continue
        out = []
        if (x["success"], x["reason"]) != (y["success"], y["reason"]):
            out.append(f"{x['success']}/{x['reason']} -> {y['success']}/{y['reason']}")
        for k in ("max_lift", "track_pos_mm", "max_table_penetration"):
            if json.dumps(x.get(k), sort_keys=True) != json.dumps(y.get(k), sort_keys=True):
                out.append(f"{k} {json.dumps(x.get(k))} -> {json.dumps(y.get(k))}")
        xa, ya = x.get("arm", {}), y.get("arm", {})
        if xa:
            pb = (xa["placement"].get("per_episode") or {}).get("placement")
            pa = (ya["placement"].get("per_episode") or {}).get("placement")
            if pb != pa:
                out.append(f"placement {pb} -> {pa}")
            if xa.get("gate", {}).get("min_gap_mm") is not None and ya.get("gate", {}).get("min_gap_mm") is not None:
                g = ya["gate"]["min_gap_mm"] - xa["gate"]["min_gap_mm"]
                if abs(g) > 1e-6:
                    out.append(f"gate gap {xa['gate']['min_gap_mm']:.2f} -> {ya['gate']['min_gap_mm']:.2f} mm")
            out.append(f"ctrl track p50 {xa['ctrl_track_pos_mm']['p50']:.2f} -> {ya['ctrl_track_pos_mm']['p50']:.2f} mm")
        if not out or (xa and len(out) == 1 and out[0].startswith("ctrl")):
            same += not xa or (xa and xa["ctrl_track_pos_mm"] == ya["ctrl_track_pos_mm"])
        print(s, "; ".join(out) if out else "identical")
    sb = json.loads((Path(sys.argv[1]) / "summary.json").read_text())
    sa = json.loads((Path(sys.argv[2]) / "summary.json").read_text())
    print(f"success {sb['successes']}/{sb['episodes']} -> {sa['successes']}/{sa['episodes']}; "
          f"identical episodes {same}/{len(b)}")


if __name__ == "__main__":
    main()

"""Magnitude of per-episode differences between two run dirs: python mag.py A B run"""
import json
import sys
from pathlib import Path

a_dir, b_dir, run = sys.argv[1:4]
worst = {}
placed = 0
reasons = 0
for f in sorted((Path(a_dir) / run / "episodes").glob("*.json")):
    a, b = json.loads(f.read_text()), json.loads((Path(b_dir) / run / "episodes" / f.name).read_text())
    pa, pb = a["arm"]["placement"], b["arm"]["placement"]
    placed += (pa.get("delta"), pa.get("start_joint_margin")) != (pb.get("delta"), pb.get("start_joint_margin"))
    reasons += a["reason"] != b["reason"]
    for k in ("track_pos_mm", "track_rot_deg"):
        for s in ("p50", "max"):
            worst[f"{k}.{s}"] = max(worst.get(f"{k}.{s}", 0), abs(a[k][s] - b[k][s]))
    worst["lift"] = max(worst.get("lift", 0), abs(a["max_lift"]["cube"] - b["max_lift"]["cube"]))
print(f"{Path(a_dir).name} vs {Path(b_dir).name} {run}: placement/start differ {placed}, reasons differ {reasons}, "
      + ", ".join(f"{k} {v:.3g}" for k, v in worst.items()))

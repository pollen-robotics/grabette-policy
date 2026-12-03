"""Task 25: collision gate time per call on the configurations the episodes actually use (the 10 Hz
IK chains of a gate_probe.py output's feasible placements, first N seeds), for the decision gate
(detect = margin) and the 20 mm gap gauge; plus the gate's model size.

usage: gate_speed.py PROBE.json [N]
"""
import contextlib
import io
import os
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))


def main():
    from hull_vs_mesh import probe_configs
    import json
    from pathlib import Path
    path, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20
    d = json.loads(Path(path).read_text())
    keep = sorted(int(s) for s, r in d["results"].items() if r["feasible"])[:n]
    sub = Path(path).with_suffix(".speed_subset.json")
    sub.write_text(json.dumps({"args": d["args"], "results": {str(s): d["results"][str(s)] for s in keep}}))
    qs = [q for _, q in probe_configs(sub)]
    with contextlib.redirect_stdout(io.StringIO()):
        from openarm_gripette_simu.collision_gate import ArmCollisionGate
    for name, g in (("gate (detect = margin 10 mm)", ArmCollisionGate(table_z=0.27)),
                    ("gauge (detect 20 mm)", ArmCollisionGate(detect=0.02, table_z=0.27)),
                    ("gate, unpruned", ArmCollisionGate(table_z=0.27, prune=False))):
        t = []
        for q in qs:
            t0 = time.perf_counter()
            g.check(q)
            t.append(time.perf_counter() - t0)
        t = np.array(t) * 1e6
        print(f"{name}: ngeom {g.model.ngeom}; {len(qs)} configurations of {len(keep)} episodes: "
              f"p50 {np.median(t):.0f} us, p90 {np.percentile(t, 90):.0f} us, max {t.max():.0f} us per call", flush=True)


if __name__ == "__main__":
    main()

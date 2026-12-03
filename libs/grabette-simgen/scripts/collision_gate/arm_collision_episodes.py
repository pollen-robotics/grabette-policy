"""arm_collision_episodes.py RUN_DIR [RUN_DIR...] (`simgen eval --embodiment openarm` outputs): one line per
episode that ended as `arm_collision` (Task 27).

Per episode: the colliding pair and its depth (hull distance at the end, mesh-confirmed by the eval), the
collision time and episode phase, the gate's first near-miss frame (margin 10 mm) and its lead over the
collision, the pedestal clearance, the joints the driver clipped / the IK held at a limit, the placement,
and whether a video was recorded.

Phase (the episode ends at the collision, so the run's predicates and the cube's max lift are the state
at that moment): carry = the cube was lifted > 2 cm and not yet inside the tray; approach = no lift yet;
place = inside the tray."""
import collections
import json
import sys
from pathlib import Path

JOINTS = ("pitch", "roll", "yaw", "elbow", "w_yaw", "w_pitch", "w_roll")   # ArmSpec order, short names

for run in sys.argv[1:]:
    run = Path(run)
    vids = {p.stem for p in (run / "videos").glob("*.mp4")}
    pairs = collections.Counter()
    phases = collections.Counter()
    n = 0
    for p in sorted((run / "episodes").glob("*.json")):
        e = json.loads(p.read_text())
        if e["reason"] != "arm_collision":
            continue
        n += 1
        a = e["arm"]
        g = a["gate"]
        c = g["collision"]
        lift = e["max_lift"].get("cube", 0.0)
        phase = ("place" if e["predicates"].get("inside") else "carry" if lift > 0.02 else "approach")
        phases[phase] += 1
        pairs[tuple(c["pair"])] += 1
        lead = c["t_s"] - g["first_s"] if g.get("first_s") is not None else None
        clips = {JOINTS[i]: k for i, k in enumerate(a["driver_limit_clips"]) if k}
        iklim = {JOINTS[i]: k for i, k in enumerate(a["ik_limit_frames"]) if k}
        pl = a["placement"]["per_episode"]["placement"]
        print(f"{run.name} seed {e['seed']}: {c['kind']} {c['pair'][0]} / {c['pair'][1]} "
              f"{c['dist_mm']:.1f} mm at {c['t_s']:.1f} s ({e['steps']} steps), phase {phase} "
              f"(cube lift {lift * 100:.1f} cm), gate first {g.get('first_s')} s "
              f"(lead {lead if lead is None else round(lead, 2)} s, {sum(g['violation_frames'].values())} "
              f"violation frames), pedestal clearance {a['pedestal_min_clearance_mm']:.1f} mm, "
              f"driver clips {clips}, IK at limit {iklim}, placement y {pl['y']} psi {pl['psi_deg']} "
              f"depth {pl['table_below_shoulder']}, video {p.stem in vids}")
    print(f"{run.name}: {n} arm_collision episodes; pairs {dict(pairs)}; phases {dict(phases)}")

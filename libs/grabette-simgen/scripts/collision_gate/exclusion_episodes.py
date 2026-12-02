"""Task 25: on real episodes, the closest pair with no pair excluded vs with the gate's exclusions.

For each feasible placement of a gate_probe.py output, the episode is re-chained in a search
process (chain_at_base, the plan's finger angles) and every 30 fps frame (ReachSearch's
_gate_frames: the 10 Hz IK joints + interpolation) is measured, table plane at the placement's
depth, by three 20 mm gauges: ArmCollisionGate(exclude=()), EXCLUDED_PAIRS minus the wrist
yoke / Gripette pair, and the default (EXCLUDED_PAIRS).
Prints, per gauge, the closest-pair distribution and which pairs are closest.

usage: exclusion_episodes.py PROBE.json
"""
import collections
import contextlib
import io
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np  # noqa: E402

CAP = 0.02


def main():
    import grabette_simgen
    from grabette_simgen.arm_reach import ReachSearch, SearchProcess, control_trajectory, finger_trajectory
    from grabette_simgen.embodiments.openarm import control_from_pose_frame
    from grabette_simgen.grounding import load_grounding
    from grabette_simgen.runner import plan_episode, sample_episode
    from grabette_simgen.spec import load_task
    with contextlib.redirect_stdout(io.StringIO()):
        from openarm_gripette_simu.collision_gate import ArmCollisionGate
    task = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"
    spec = load_task(task)
    gr = load_grounding(task, spec)
    res = json.loads(Path(sys.argv[1]).read_text())["results"]
    from openarm_gripette_simu.collision_gate import EXCLUDED_PAIRS
    no_wrist = tuple(p for p in EXCLUDED_PAIRS if set(p) != {"j6_a_3_step", "j8_a_2_step"})
    gauges = {"no exclusion": ArmCollisionGate(detect=CAP, exclude=()),
              "gate exclusions except the wrist pair": ArmCollisionGate(detect=CAP, exclude=no_wrist),
              "gate exclusions": ArmCollisionGate(detect=CAP)}
    sp = SearchProcess()
    shoulder_z = sp.info["shoulder_z"]
    best = {k: {} for k in gauges}                     # gauge -> seed -> (dist, kind, pair)
    for seed, r in sorted(res.items(), key=lambda kv: int(kv[0])):
        if not r["feasible"]:
            continue
        scene, _, style = sample_episode(spec, gr, int(seed), gr.rig)
        plan = plan_episode(spec, scene, style, gr.rig.scene_xml)
        C = control_trajectory(plan, gr.rig, control_from_pose_frame(gr.rig))
        tb = r["placement"]["table_below_shoulder"]
        ch = sp.chain_at_base(C, np.array(r["T_L_base"]), tb)
        for name, g in gauges.items():
            g.table_z = shoulder_z - tb
            b = (CAP, None, None)
            for _, q, f in ReachSearch._gate_frames(ch.q, finger_trajectory(plan)):
                x = g.gap(q, f)
                if x.dist < b[0]:
                    b = (x.dist, x.kind, x.pair)
            best[name][int(seed)] = b
    sp.close()
    for name, bs in best.items():
        d = np.array([v[0] for v in bs.values()]) * 1000
        print(f"{name}: {len(d)} episodes; closest pair < 0: {int(np.sum(d < 0))}, 0-10 mm: "
              f"{int(np.sum((d >= 0) & (d < 10)))}, 10-17 mm: {int(np.sum((d >= 10) & (d < 17)))}, "
              f"17-20 mm: {int(np.sum((d >= 17) & (d < 20)))}, >= 20 (cap): {int(np.sum(d >= 20))}; "
              f"min {d.min():.1f} mm")
        c = collections.Counter((v[1], v[2]) for v in bs.values() if v[1])
        print("  closest pairs:", {f"{k}:{p[0]}/{p[1]}": n for (k, p), n in c.most_common()})
        c10 = collections.Counter(v[2] for v in bs.values() if v[1] and v[0] < 0.010)
        print("  closest pair when < 10 mm:", {f"{p[0]}/{p[1]}": n for p, n in c10.most_common()})


if __name__ == "__main__":
    main()

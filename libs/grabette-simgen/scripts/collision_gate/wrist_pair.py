"""Task 25: the wrist pair j6_a_3_step (wrist yaw link) / j8_a_2_step (the Gripette).

Their relative pose depends on r_wrist_roll and r_wrist_pitch only, so a grid over those two joints
covers every configuration. Over the URDF ranges (1 deg grid): the gate's hull distance and the
exact distance between the original triangle meshes (coal BVH), with both fingers open and closed.

usage: wrist_pair.py [STEP_DEG]
"""
import contextlib
import io
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from hull_vs_mesh import bvh, tf  # noqa: E402

import coal  # noqa: E402
import mujoco  # noqa: E402


def exact_geoms(d, models, g1, g2) -> float:
    return coal.distance(models[g1], tf(d, g1), models[g2], tf(d, g2), coal.DistanceRequest(), coal.DistanceResult())


def main():
    step = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    with contextlib.redirect_stdout(io.StringIO()):
        from openarm_gripette_simu.collision_gate import ArmCollisionGate
        from openarm_gripette_simu.kinematics import ARM_JOINT_NAMES
    gate = ArmCollisionGate(detect=0.03, prune=False)
    m, d = gate.model, gate.data
    models = {g: bvh(m, g) for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH}
    b6, b9 = m.body("j6_a_3_step").id, m.body("j8_a_2_step").id
    r, p = (m.jnt_range[m.joint(n).id] for n in ("r_wrist_roll", "r_wrist_pitch"))
    iroll, ipitch = ARM_JOINT_NAMES.index("r_wrist_roll"), ARM_JOINT_NAMES.index("r_wrist_pitch")
    # the driver's own clips (RIGHT_DEFAULT_JOINTS_LIMITS joint_6, joint_7; symmetric): the real
    # arm never goes beyond them, whatever its IK asks
    from openarm_gripette.config_openarm7_follower import RIGHT_DEFAULT_JOINTS_LIMITS as LIM
    drv = (LIM["joint_6"][1], LIM["joint_7"][1])
    for fingers in ((0.0, 0.0), (1.56, 1.30)):
        H, E, cfg = [], [], []
        for a in np.radians(np.arange(np.degrees(r[0]), np.degrees(r[1]) + 1e-9, step)):
            for b in np.radians(np.arange(np.degrees(p[0]), np.degrees(p[1]) + 1e-9, step)):
                q = np.zeros(7)
                q[iroll], q[ipitch] = a, b
                gs = gate.gaps(q, fingers)
                h = min((g.dist for g in gs.values() if g.kind == "self" and set(g.pair) == {"j6_a_3_step", "j8_a_2_step"}),
                        default=0.03)
                H.append(h)
                # the exact distance over the geom pairs whose hulls are within 30 mm (farther hull
                # pairs are farther still as meshes)
                gp = {tuple(sorted((int(c.geom[0]), int(c.geom[1])))) for c in d.contact[:d.ncon]
                      if {m.geom_bodyid[c.geom[0]], m.geom_bodyid[c.geom[1]]} == {b6, b9}}
                E.append(min((exact_geoms(d, models, g1, g2) for g1, g2 in gp), default=np.nan) if h < 0.03 else np.nan)
                cfg.append((np.degrees(a), np.degrees(b)))
        H, E = np.array(H) * 1000, np.array(E) * 1000
        k = int(np.nanargmin(E))
        print(f"fingers {fingers}: {len(H)} (roll, pitch) cells at {step:g} deg over roll {np.degrees(r).round(1)}, "
              f"pitch {np.degrees(p).round(1)}: hull min {H.min():.1f} mm, hull < 10 mm in {int(np.sum(H < 10))}, "
              f"< 0 in {int(np.sum(H < 0))}; exact mesh min {np.nanmin(E):.2f} mm at roll/pitch {np.round(cfg[k], 1)}, "
              f"exact < 10 mm in {int(np.sum(E < 10))}, exact <= 0 in {int(np.sum(E <= 0))}", flush=True)
        cfg = np.array(cfg)
        ins = (np.abs(cfg[:, 0]) <= drv[0] + 1e-6) & (np.abs(cfg[:, 1]) <= drv[1] + 1e-6)
        k = int(np.nanargmin(np.where(ins, E, np.nan)))
        print(f"  inside the driver limits (|roll| <= {drv[0]:.0f}, |pitch| <= {drv[1]:.0f} deg; {int(ins.sum())} "
              f"cells): hull min {H[ins].min():.1f} mm, hull < 10 mm in {int(np.sum(H[ins] < 10))}; exact mesh min "
              f"{E[k]:.2f} mm at {np.round(cfg[k], 1)}, exact < 5 mm in {int(np.sum(E[ins] < 5))}", flush=True)


if __name__ == "__main__":
    main()

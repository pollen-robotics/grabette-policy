"""Task 25: the evidence behind collision_gate.EXCLUDED_PAIRS, measured with a gate that excludes
nothing (ArmCollisionGate(exclude=())). For each excluded pair, the joints its relative pose
depends on are gridded over their URDF ranges, and the pair's own distance is measured directly
(not the closest pair of a kind):
  hull  = min over the two links' collision geom pairs of mj_geomDistance (the convex hulls the
          gate collides; capped at CAP),
  exact = min over the same geom pairs of coal's BVH distance between the original triangle meshes
          (computed for the geom pairs whose hulls are within CAP: farther hulls are farther meshes).
Pairs:
  1. wrist yoke j6_a_3_step / Gripette j8_a_2_step: r_wrist_roll x r_wrist_pitch (also reported
     inside the driver clips, RIGHT_DEFAULT_JOINTS_LIMITS joint_6 / joint_7);
  2. base hfsb6_6060_750_1_step / shoulder pitch link dm_j8009p_2_step_1: r_arm_pitch;
  3. Gripette j8_a_2_step / distal finger distal_soft_tip: proximal x distal (open to closed).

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

CAP = 0.03


def pair_distance(gate, models, b1: int, b2: int, q, fingers) -> tuple[float, float]:
    """(hull, exact) distance (m) of links b1, b2 at arm joints q and finger joints `fingers`;
    hull capped at CAP, exact NaN when every hull pair is beyond CAP. Negative hull = overlap;
    exact 0 = touching / interpenetrating meshes."""
    gate.gap(q, fingers)                          # poses the model (mj_kinematics)
    m, d = gate.model, gate.data
    g1s = [g for g in models if m.geom_bodyid[g] == b1]
    g2s = [g for g in models if m.geom_bodyid[g] == b2]
    hull, exact = CAP, np.nan
    for g1 in g1s:
        for g2 in g2s:
            h = mujoco.mj_geomDistance(m, d, g1, g2, CAP, None)
            hull = min(hull, h)
            if h < CAP:
                e = coal.distance(models[g1], tf(d, g1), models[g2], tf(d, g2), coal.DistanceRequest(),
                                  coal.DistanceResult())
                exact = max(e, 0.0) if np.isnan(exact) else min(exact, max(e, 0.0))
    return hull, exact


def grid(gate, models, b1, b2, axes, setter):
    """axes: [(name, lo, hi, step rad)]; setter(values) -> (q, fingers). Returns (cfg deg, H mm, E mm)."""
    vals = np.array(np.meshgrid(*[np.arange(lo, hi + 1e-9, st) for _, lo, hi, st in axes], indexing="ij")
                    ).reshape(len(axes), -1).T
    H, E = [], []
    for v in vals:
        h, e = pair_distance(gate, models, b1, b2, *setter(v))
        H.append(h)
        E.append(e)
    return np.degrees(vals), np.array(H) * 1000, np.array(E) * 1000


def summary(name, cfg, H, E, mask=None) -> str:
    if mask is not None:
        cfg, H, E = cfg[mask], H[mask], E[mask]
    k = int(np.nanargmin(E)) if np.any(~np.isnan(E)) else None
    ex = "exact mesh beyond the cap everywhere" if k is None else (
        f"exact mesh min {E[k]:.2f} mm at {np.round(cfg[k], 1)} deg, max {np.nanmax(E):.2f} mm, "
        f"exact <= 0 in {int(np.sum(E <= 0))}, < 5 mm in {int(np.sum(E < 5))}")
    return (f"{name}: {len(H)} cells; hull min {H.min():.1f} mm, max {H.max():.1f} mm, hull < 0 in "
            f"{int(np.sum(H < 0))} ({100 * np.mean(H < 0):.0f} %), < 10 mm in {int(np.sum(H < 10))} "
            f"({100 * np.mean(H < 10):.0f} %); {ex}")


def main():
    step = np.radians(float(sys.argv[1]) if len(sys.argv) > 1 else 2.0)
    with contextlib.redirect_stdout(io.StringIO()):
        from openarm_gripette.config_openarm7_follower import RIGHT_DEFAULT_JOINTS_LIMITS as LIM
        from openarm_gripette_simu.collision_gate import ArmCollisionGate
        from openarm_gripette_simu.kinematics import ARM_JOINT_NAMES
    gate = ArmCollisionGate(detect=CAP, prune=False, exclude=())
    m = gate.model
    models = {g: bvh(m, g) for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH}
    rng = lambda n: tuple(m.jnt_range[m.joint(n).id])                   # noqa: E731
    bid = lambda n: m.body(n).id                                         # noqa: E731

    # 1. wrist yoke / Gripette (fingers do not move either link)
    iroll, ipitch = ARM_JOINT_NAMES.index("r_wrist_roll"), ARM_JOINT_NAMES.index("r_wrist_pitch")

    def wrist(v):
        q = np.zeros(7)
        q[iroll], q[ipitch] = v
        return q, (0.0, 0.0)
    cfg, H, E = grid(gate, models, bid("j6_a_3_step"), bid("j8_a_2_step"),
                     [("r_wrist_roll", *rng("r_wrist_roll"), step), ("r_wrist_pitch", *rng("r_wrist_pitch"), step)], wrist)
    print(summary("wrist j6_a_3_step / j8_a_2_step, URDF ranges (roll, pitch)", cfg, H, E), flush=True)
    drv = (LIM["joint_6"][1], LIM["joint_7"][1])
    ins = (np.abs(cfg[:, 0]) <= drv[0] + 1e-6) & (np.abs(cfg[:, 1]) <= drv[1] + 1e-6)
    print("  " + summary(f"inside the driver clips |roll| <= {drv[0]:.0f}, |pitch| <= {drv[1]:.0f} deg", cfg, H, E, ins),
          flush=True)

    # 2. base / shoulder pitch link
    ipit = ARM_JOINT_NAMES.index("r_arm_pitch")

    def shoulder(v):
        q = np.zeros(7)
        q[ipit] = v[0]
        return q, (0.0, 0.0)
    cfg, H, E = grid(gate, models, bid("hfsb6_6060_750_1_step"), bid("dm_j8009p_2_step_1"),
                     [("r_arm_pitch", *rng("r_arm_pitch"), step)], shoulder)
    print(summary("base hfsb6_6060_750_1_step / shoulder dm_j8009p_2_step_1, URDF r_arm_pitch", cfg, H, E), flush=True)

    # 3. Gripette / distal finger (the arm joints do not move them relative to each other)
    def fingers(v):
        return np.zeros(7), (v[0], v[1])
    cfg, H, E = grid(gate, models, bid("j8_a_2_step"), bid("distal_soft_tip"),
                     [("proximal", *rng("proximal"), step), ("distal", *rng("distal"), step)], fingers)
    print(summary("Gripette j8_a_2_step / distal finger distal_soft_tip, (proximal, distal) ranges", cfg, H, E), flush=True)


if __name__ == "__main__":
    main()

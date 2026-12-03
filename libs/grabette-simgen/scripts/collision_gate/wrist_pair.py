"""Task 25: the evidence behind collision_gate.EXCLUDED_PAIRS, measured with a gate that excludes
nothing (ArmCollisionGate(exclude=())). For each excluded pair, the joints its relative pose
depends on are gridded over their URDF ranges, and the pair's own distance is measured directly
(not the closest pair of a kind):
  hull  = min over the two links' collision geom pairs of mj_geomDistance (the convex hulls the
          gate collides; capped at CAP),
  exact = min over the same geom pairs of coal's BVH distance between the original triangle meshes
          (computed for the geom pairs whose hulls are within CAP: farther hulls are farther meshes).
Pairs (pre-#42 names in brackets):
  1. wrist yoke link5 [j6_a_3_step] / Gripette link7 [j8_a_2_step]: wrist roll x wrist pitch
     (also reported inside the driver clips, RIGHT_DEFAULT_JOINTS_LIMITS joint_6 / joint_7);
     1b (S1): the same, link5's J7_E part only (its own body before the 2026-12-03 export, checked
     by the gate then; now inside the excluded link5), vs link7 and vs link6;
  2. base base_link [hfsb6_6060_750_1_step] / shoulder pitch link link1 [dm_j8009p_2_step_1]:
     arm pitch;
  3. Gripette link7 / distal finger distal_part [distal_soft_tip]: proximal x distal.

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


def pair_distance(gate, models, b1: int, b2: int, q, fingers, mesh1: str | None = None) -> tuple[float, float]:
    """(hull, exact) distance (m) of links b1, b2 at arm joints q and finger joints `fingers`;
    hull capped at CAP, exact NaN when every hull pair is beyond CAP. Negative hull = overlap;
    exact 0 = touching / interpenetrating meshes. mesh1: only b1's geoms on that mesh (one CAD
    part of a link)."""
    gate.gap(q, fingers)                          # poses the model (mj_kinematics)
    m, d = gate.model, gate.data
    g1s = [g for g in models if m.geom_bodyid[g] == b1
           and (mesh1 is None or m.mesh(m.geom_dataid[g]).name == mesh1)]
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


def grid(gate, models, b1, b2, axes, setter, mesh1=None):
    """axes: [(name, lo, hi, step rad)]; setter(values) -> (q, fingers). Returns (cfg deg, H mm, E mm)."""
    vals = np.array(np.meshgrid(*[np.arange(lo, hi + 1e-9, st) for _, lo, hi, st in axes], indexing="ij")
                    ).reshape(len(axes), -1).T
    H, E = [], []
    for v in vals:
        h, e = pair_distance(gate, models, b1, b2, *setter(v), mesh1=mesh1)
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


J7_E_MESH = "j7_e_2_step"        # the former wrist-roll side branch, a CAD part of link5 since #42


def main():
    step = np.radians(float(sys.argv[1]) if len(sys.argv) > 1 else 2.0)
    with contextlib.redirect_stdout(io.StringIO()):
        from openarm_gripette.config_openarm7_follower import RIGHT_DEFAULT_JOINTS_LIMITS as LIM
        from openarm_gripette_model import names
        from openarm_gripette_simu.collision_gate import ArmCollisionGate
        from openarm_gripette_simu.kinematics import ARM_JOINT_NAMES
    gate = ArmCollisionGate(detect=CAP, prune=False, exclude=())
    m = gate.model
    models = {g: bvh(m, g) for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH}
    rng = lambda n: tuple(m.jnt_range[m.joint(n).id])                   # noqa: E731
    link = lambda b: m.body(names.link("r", b)).id                       # noqa: E731
    pitch_j, roll_j, wpitch_j = ARM_JOINT_NAMES[0], names.wrist_roll("r"), ARM_JOINT_NAMES[6]
    prox_j, dist_j = names.gripper_joints("r")

    # 1. wrist yoke / Gripette (fingers do not move either link)
    iroll, ipitch = ARM_JOINT_NAMES.index(roll_j), ARM_JOINT_NAMES.index(wpitch_j)

    def wrist(v):
        q = np.zeros(7)
        q[iroll], q[ipitch] = v
        return q, (0.0, 0.0)
    axes = [(roll_j, *rng(roll_j), step), (wpitch_j, *rng(wpitch_j), step)]
    drv = (LIM["joint_6"][1], LIM["joint_7"][1])
    for label, b1, b2, mesh1 in (("wrist link5 / link7", link("link5"), link("link7"), None),
                                 ("J7_E part of link5 / link7", link("link5"), link("link7"), J7_E_MESH),
                                 ("J7_E part of link5 / link6", link("link5"), link("link6"), J7_E_MESH)):
        cfg, H, E = grid(gate, models, b1, b2, axes, wrist, mesh1)
        print(summary(f"{label}, URDF ranges (roll, pitch)", cfg, H, E), flush=True)
        ins = (np.abs(cfg[:, 0]) <= drv[0] + 1e-6) & (np.abs(cfg[:, 1]) <= drv[1] + 1e-6)
        print("  " + summary(f"inside the driver clips |roll| <= {drv[0]:.0f}, |pitch| <= {drv[1]:.0f} deg",
                             cfg, H, E, ins), flush=True)

    # 2. base / shoulder pitch link
    ipit = ARM_JOINT_NAMES.index(pitch_j)

    def shoulder(v):
        q = np.zeros(7)
        q[ipit] = v[0]
        return q, (0.0, 0.0)
    cfg, H, E = grid(gate, models, m.body(names.BASE_LINK).id, link("link1"),
                     [(pitch_j, *rng(pitch_j), step)], shoulder)
    print(summary("base base_link / shoulder link1, URDF arm pitch", cfg, H, E), flush=True)

    # 3. Gripette / distal finger (the arm joints do not move them relative to each other)
    def fingers(v):
        return np.zeros(7), (v[0], v[1])
    cfg, H, E = grid(gate, models, link("link7"), link("distal_part"),
                     [(prox_j, *rng(prox_j), step), (dist_j, *rng(dist_j), step)], fingers)
    print(summary("Gripette link7 / distal finger distal_part, (proximal, distal) ranges", cfg, H, E), flush=True)


if __name__ == "__main__":
    main()

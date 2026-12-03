"""Finger collision of the floating Grabette (Task 18, gen_floating_scene LINK_HULLS /
SELF_HULLS; Task 22, PAD_HULLS, no pad-pad pairs): the open hand has no self-contact, a full
close with no object is stopped by the housing (it used to pass through), a close with the
distal straight reaches the proximal joint limit (the soft pads squeeze into each other)."""
import json

import mujoco
import numpy as np

from grabette_simgen import names  # noqa: E402
from grabette_simgen.gen_floating_scene import HULL_MESHES, HULLS_DIR, PAD_HULLS
from grabette_simgen.rig import default_rig

# True-mesh boundary (Task 18's libigl grid on the visual meshes, real convention): first
# proximal angle (deg) with a pair > 0.5 mm deep, per distal angle (deg), the pad-pad contact
# (no pair since Task 22) excluded; with it, 57-58 deg at distal 90.
BOUNDARY_D_DEG = [60, 65, 70, 75, 80, 85, 90]
BOUNDARY_P_DEG = [68, 65, 63, 62, 62, 61, 61]


def _model():
    return mujoco.MjModel.from_xml_path(str(default_rig().scene_xml))


def _self_contacts(m, d):
    root = m.body("grabette_root").id
    on_gripper = lambda g: m.body_rootid[m.geom_bodyid[g]] == m.body_rootid[root]
    return [d.contact[i] for i in range(d.ncon)
            if on_gripper(d.contact[i].geom1) and on_gripper(d.contact[i].geom2)]


def test_hulls_match_provenance():
    meta = json.loads((HULLS_DIR / "hulls.json").read_text())["meshes"]
    m = _model()
    for mesh in HULL_MESHES:
        n = meta[mesh]["hulls"]
        assert n > 1
        for k in range(n):
            g = m.geom(f"{mesh}_hull{k}")
            assert m.geom_group[g.id] == 3                     # never rendered
    assert m.npair > 0
    # pad and link hulls collide with the world; self hulls only through the pairs
    assert m.geom_contype[m.geom("distal_r_hull0").id] == 2
    assert m.geom_contype[m.geom("grip_soft_tip_r_hull0").id] == 2
    assert m.geom_contype[m.geom("distal_soft_tip_hull0").id] == 2
    assert m.geom_contype[m.geom("pivot_bot_r_hull0").id] == 2       # Task 22 round 2
    # Task 22: the pad hulls are as stiff as the free objects (no wedged cube after a release)
    np.testing.assert_allclose(m.geom_solref[m.geom("grip_soft_tip_r_hull0").id], [0.005, 1.0])
    assert m.geom_contype[m.geom("grip_r_hull0").id] == 0
    assert m.geom_conaffinity[m.geom("grip_r_hull0").id] == 0


def test_no_pad_pad_pair_and_no_single_hull_pad():
    """Task 22: the pads collide only as their hulls (no single-hull pad geom left), and no
    explicit pair joins the two pads."""
    m = _model()
    pad_meshes = {m.mesh(m.geom_dataid[g]).name for g in range(m.ngeom)
                  if m.geom_contype[g] != 0 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH}
    assert not pad_meshes & set(PAD_HULLS)
    pad = lambda g: m.geom(g).name.rsplit("_hull", 1)[0] in PAD_HULLS
    assert not any(pad(m.pair_geom1[i]) and pad(m.pair_geom2[i]) for i in range(m.npair))


def _close(m, d, distal_target):
    """Fingers driven to proximal 90 deg and distal_target (rad, sim) under the eval torque cap,
    root in the air, no gravity; returns (real proximal, distal) deg."""
    d.qpos[m.joint("grabette_freejoint").qposadr[0] + 2] += 1.0
    m.opt.gravity[:] = 0.0                                        # the free root stays put
    for a in (names.PROXIMAL, names.DISTAL):
        i = m.actuator(a).id
        m.actuator_forcelimited[i] = 1
        m.actuator_forcerange[i] = [-0.8, 0.8]
    for k in range(3000):
        s = min(1.0, k / 1500)
        d.ctrl[m.actuator(names.PROXIMAL).id] = -s * np.pi / 2
        d.ctrl[m.actuator(names.DISTAL).id] = s * distal_target
        mujoco.mj_step(m, d)
    return -np.degrees(d.qpos[m.joint(names.PROXIMAL).qposadr[0]]), np.degrees(d.qpos[m.joint(names.DISTAL).qposadr[0]])


def test_close_on_nothing_reaches_the_joint_limit():
    """Task 22: distal held straight, a full close on nothing reaches the proximal joint limit
    (90 deg; the real data reach 89.4 deg with the pads squeezed): no pad-pad pair stops it."""
    m = _model()
    d = mujoco.MjData(m)
    P, D = _close(m, d, 0.0)
    assert P > 89.0 and abs(D) < 2.0, (P, D)


def test_open_hand_has_no_self_contact():
    m = _model()
    d = mujoco.MjData(m)
    d.qpos[m.joint("grabette_freejoint").qposadr[0] + 2] += 1.0   # well above the table
    mujoco.mj_forward(m, d)
    assert _self_contacts(m, d) == []


def test_full_close_is_stopped_by_the_housing():
    """Fingers driven to their limits (90, 90 deg) under the eval torque cap stop at the
    housing within 1.5 deg of the true-mesh boundary instead of reaching 90 deg. Measured
    (Task 22 review round 1): proximal 61.2, distal 74.5 deg; the distal pad (hull 23) presses
    on the housing (grip_r hull 29) and the distal actuator sits at its 0.8 N.m cap, so the
    distal stops short of its limit (at the 1.6 N.m generation cap: 60.6 / 89.7 deg). Before
    Task 22 the pad-pad contact stopped the proximal at 57 deg, before that contact."""
    m = _model()
    d = mujoco.MjData(m)
    P, D = _close(m, d, np.pi / 2)
    assert D > 60.0, (P, D)
    assert abs(P - np.interp(D, BOUNDARY_D_DEG, BOUNDARY_P_DEG)) < 1.5, (P, D)
    assert min(c.dist for c in _self_contacts(m, d)) > -0.003     # stopped, not passing through

"""Finger-link collision of the floating Grabette (Task 18, gen_floating_scene LINK_HULLS /
SELF_HULLS): the open hand has no self-contact, a full close with no object is stopped by
the housing / fixed finger (it used to pass through)."""
import json

import mujoco
import numpy as np

from grabette_simgen.gen_floating_scene import HULLS_DIR, LINK_HULLS, SELF_HULLS
from grabette_simgen.rig import default_rig

# True-mesh boundary (Task 18 report, libigl signed distance on the visual meshes): at distal
# 90 deg the distal link meets the housing at proximal 57-58 deg (real convention).
BOUNDARY_P_AT_D90_DEG = 57.5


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
    for mesh in LINK_HULLS + SELF_HULLS:
        n = meta[mesh]["hulls"]
        assert n > 1
        for k in range(n):
            g = m.geom(f"{mesh}_hull{k}")
            assert m.geom_group[g.id] == 3                     # never rendered
    assert m.npair > 0
    # link hulls collide with the world like the pads; self hulls only through the pairs
    assert m.geom_contype[m.geom("distal_r_hull0").id] == 2
    assert m.geom_contype[m.geom("grip_r_hull0").id] == 0
    assert m.geom_conaffinity[m.geom("grip_r_hull0").id] == 0


def test_open_hand_has_no_self_contact():
    m = _model()
    d = mujoco.MjData(m)
    d.qpos[m.joint("grabette_freejoint").qposadr[0] + 2] += 1.0   # well above the table
    mujoco.mj_forward(m, d)
    assert _self_contacts(m, d) == []


def test_full_close_is_stopped_by_the_housing():
    """Fingers driven to their limits (90, 90 deg) under the eval torque cap stop at the
    housing within 1.5 deg of the true-mesh boundary instead of reaching 90 deg."""
    m = _model()
    d = mujoco.MjData(m)
    d.qpos[m.joint("grabette_freejoint").qposadr[0] + 2] += 1.0
    m.opt.gravity[:] = 0.0                                        # the free root stays put
    for a in ("proximal", "distal"):
        i = m.actuator(a).id
        m.actuator_forcelimited[i] = 1
        m.actuator_forcerange[i] = [-0.8, 0.8]
    for k in range(3000):
        s = min(1.0, k / 1500)
        d.ctrl[m.actuator("proximal").id] = -s * np.pi / 2
        d.ctrl[m.actuator("distal").id] = s * np.pi / 2
        mujoco.mj_step(m, d)
    P = -np.degrees(d.qpos[m.joint("proximal").qposadr[0]])
    D = np.degrees(d.qpos[m.joint("distal").qposadr[0]])
    assert D > 85.0
    assert abs(P - BOUNDARY_P_AT_D90_DEG) < 1.5, (P, D)
    assert min(c.dist for c in _self_contacts(m, d)) > -0.003     # stopped, not passing through

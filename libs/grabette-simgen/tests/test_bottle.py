"""Bottle M1 Task 2: bottle + hinged cap geometry from a fused episode, the bimanual scene, and
the cap_angle predicate.

Every episode here is SYNTHETIC: built from a known geometry through the Grabette models, so the
estimator must give that geometry back. The physics tests drive the scene the way the bimanual
replay will: the left hand holds the bottle at its estimated grasp, the right hand pinches the
cap and its mocap turns about the bottle axis.
"""
import mujoco
import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from grabette_simgen import bottle, names
from grabette_simgen.registry import PREDICATES

FPS = 30.0
TABLE_Z = -0.14                       # the synthetic truth (world = the left hand's SLAM world)
AXIS = np.array([0.25, -0.20])
CAP_Z = 0.11                          # the cap centre (the right tip-pinch point) height
REST_Q = (1.53, -0.01)                # real (proximal, distal): fingers closed at rest
LEFT_GRASP_Q = (0.47, 0.44)           # the left hand's opening on the bottle (day-1 episode 0)
RIGHT_TWIST_Q = (1.41, 0.01)          # the right hand's opening on the cap
LEFT_GC_ABOVE_TABLE = 0.07
LEFT_YAW_DEG = -50.0
# Right hand at the twist: gc x horizontal, gc y pointing DOWN, gc z horizontal (the real
# twists' hand is above the cap, its tips pinching it horizontally).
R_RIGHT0 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
TWIST_DEG = 120.0
CAP_FRICTIONLOSS = 0.05                # N.m breakaway; 0.02 lets the open thumb pad drag it 14 deg
CAP_DAMPING = 0.002
PAD_FRICTION = (1.5, 0.05, 0.001)


def Rz(deg):
    return Rotation.from_euler("z", deg, degrees=True).as_matrix()


def _hand_rows(prefix, P, Rm, q):
    quat = Rotation.from_matrix(Rm).as_quat()                       # xyzw
    out = {f"{prefix}_gc_{c}": P[:, i] for i, c in enumerate("xyz")}
    out.update({f"{prefix}_gc_q{c}": quat[:, i] for i, c in enumerate("xyzw")})
    out.update({f"{prefix}_source": "slam", f"{prefix}_reliable": True, f"{prefix}_is_lost": False,
                f"{prefix}_proximal": q[:, 0], f"{prefix}_distal": q[:, 1]})
    return out


def _interp(a, b, n):
    s = np.linspace(0.0, 1.0, n)[:, None]
    return (1 - s) * np.asarray(a, float) + s * np.asarray(b, float)


def synthetic_episode(table_z=TABLE_Z, axis=AXIS, cap_z=CAP_Z, twist_deg=TWIST_DEG, n_twist=40,
                      right_twist_q=RIGHT_TWIST_Q, noise_m=0.0, seed=0):
    """A fused episode of the known geometry: both hands stand at rest, the left grasps the
    bottle (jaw circle centred on the axis), the right approaches open, closes on the cap
    (tip-pinch point on the axis, at cap_z) and turns `twist_deg` about the vertical axis, then
    holds. Returns (DataFrame, dict of the hands' poses used)."""
    rng = np.random.default_rng(seed)
    n_rest, n_move, n_hold = 30, 30, 20
    n = n_rest + n_move + n_twist + n_hold
    c = np.array([*axis, cap_z])

    # left: rest standing (gc z up), then to the grasp, then holds
    l_rest = np.array([0.05, 0.0, table_z + bottle.rest_height("l", REST_Q)])
    R_l = Rz(LEFT_YAW_DEG)
    r_jaw, jaw_c = bottle.jaw_circle("l", LEFT_GRASP_Q)
    l_grasp = np.array([*axis, table_z + LEFT_GC_ABOVE_TABLE]) - R_l @ np.array([*jaw_c, 0.0])
    lP = np.vstack([np.tile(l_rest, (n_rest, 1)), _interp(l_rest, l_grasp, n_move),
                    np.tile(l_grasp, (n_twist + n_hold, 1))])
    lR = np.concatenate([np.tile(np.eye(3), (n_rest, 1, 1)),
                         Rotation.from_euler("z", np.linspace(0, LEFT_YAW_DEG, n_move)[:, None], degrees=True).as_matrix(),
                         np.tile(R_l, (n_twist + n_hold, 1, 1))])
    lq = np.vstack([np.tile(REST_Q, (n_rest, 1)), _interp(REST_Q, LEFT_GRASP_Q, n_move),
                    np.tile(LEFT_GRASP_Q, (n_twist + n_hold, 1))])

    # right: rest, approach open (orientation slerped, fingers 0.9: not "closed"), twist, hold
    r_rest = np.array([0.03, -0.35, table_z + bottle.rest_height("r", REST_Q)])
    m = bottle.pinch_point("r", right_twist_q)
    p0 = c - R_RIGHT0 @ m
    th = np.linspace(0.0, twist_deg, n_twist)
    tw_R = np.stack([Rz(a) @ R_RIGHT0 for a in th])
    tw_P = np.stack([c + Rz(a) @ (p0 - c) for a in th])
    key = Rotation.from_matrix(np.stack([np.eye(3), R_RIGHT0]))
    from scipy.spatial.transform import Slerp
    app_R = Slerp([0, 1], key)(np.linspace(0, 1, n_move)).as_matrix()
    rP = np.vstack([np.tile(r_rest, (n_rest, 1)), _interp(r_rest, p0, n_move), tw_P,
                    np.tile(tw_P[-1], (n_hold, 1))])
    rR = np.concatenate([np.tile(np.eye(3), (n_rest, 1, 1)), app_R, tw_R, np.tile(tw_R[-1], (n_hold, 1, 1))])
    rq = np.vstack([np.tile(REST_Q, (n_rest, 1)), np.tile((0.9, 0.0), (n_move, 1)),
                    np.tile(right_twist_q, (n_twist + n_hold, 1))])

    if noise_m:
        lP = lP + rng.normal(0, noise_m, lP.shape)
        rP = rP + rng.normal(0, noise_m, rP.shape)
    df = pd.DataFrame({"episode_index": 0, "frame_index": np.arange(n), "t": np.arange(n) / FPS,
                       **_hand_rows("left", lP, lR, lq), **_hand_rows("right", rP, rR, rq)})
    poses = {"left": (R_l, l_grasp), "right": (R_RIGHT0, p0), "c": c, "jaw_r": r_jaw}
    return df, poses


# --- the estimate --------------------------------------------------------------------------

def test_estimate_recovers_synthetic_geometry():
    df, _ = synthetic_episode(noise_m=0.0005)
    g = bottle.estimate_bottle(df)
    cap_h = bottle.pad_half_width()
    want = {"table_z": TABLE_Z, "height": CAP_Z - cap_h / 2 - TABLE_Z, "cap_height": cap_h,
            "radius": bottle.jaw_circle("l", LEFT_GRASP_Q)[0],
            "cap_radius": bottle.pad_gap("r", RIGHT_TWIST_Q) / 2}
    for k, v in want.items():
        assert abs(getattr(g, k) - v) < 0.005, (k, getattr(g, k), v)
    np.testing.assert_allclose(g.axis_xy, AXIS, atol=0.005)
    np.testing.assert_allclose(g.cap_center, [*AXIS, CAP_Z], atol=0.005)
    assert g.info["axis_method"] == "pivot"
    assert g.info["pivot_vs_pinch_xy_mm"] < 5.0
    assert g.info["left_pad_table_margin_mm"] > -2.0


def test_radius_conversions_from_the_model():
    """The jaw circle shrinks as the left hand closes; the bottle at grasp is in the plausible
    range; the right pad gap closes to 0 at the rest (full) close."""
    radii = [bottle.jaw_circle("l", (q, 0.0))[0] for q in (0.2, 0.5, 0.8)]
    assert radii[0] > radii[1] > radii[2]
    assert 0.02 < bottle.jaw_circle("l", LEFT_GRASP_Q)[0] < 0.06
    assert bottle.pad_gap("r", REST_Q) < 0.001
    assert bottle.pad_gap("r", (1.2, 0.0)) > bottle.pad_gap("r", RIGHT_TWIST_Q) > 0.0
    # mirror hands: same conversions
    assert abs(bottle.pad_gap("l", RIGHT_TWIST_Q) - bottle.pad_gap("r", RIGHT_TWIST_Q)) < 0.001
    assert abs(bottle.jaw_circle("r", LEFT_GRASP_Q)[0] - bottle.jaw_circle("l", LEFT_GRASP_Q)[0]) < 0.001


def test_small_twist_falls_back_to_the_pinch_point():
    df, _ = synthetic_episode(twist_deg=15.0, n_twist=8)        # ~1 rad/s, but a 15 deg span
    g = bottle.estimate_bottle(df)
    assert g.info["axis_method"] == "pinch"
    np.testing.assert_allclose(g.axis_xy, AXIS, atol=0.005)


@pytest.mark.parametrize("case", ["cap_below_left_grasp", "too_tall", "no_twist", "left_pads_in_table"])
def test_implausible_raises(case):
    if case == "cap_below_left_grasp":
        df, _ = synthetic_episode(cap_z=TABLE_Z + LEFT_GC_ABOVE_TABLE - 0.01)
    elif case == "too_tall":
        df, _ = synthetic_episode(cap_z=TABLE_Z + 0.60)
    elif case == "no_twist":
        df, _ = synthetic_episode(right_twist_q=(0.9, 0.0))     # the fingers never close
    else:                                                      # the left rest is 5 cm too high
        df, _ = synthetic_episode()
        df.loc[:29, "left_gc_z"] += 0.05
        df.loc[:29, "right_gc_z"] += 0.05
    with pytest.raises(ValueError):
        bottle.estimate_bottle(df)


# --- the scene -----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    df, poses = synthetic_episode()
    g = bottle.estimate_bottle(df)
    out = tmp_path_factory.mktemp("bottle")
    xml = bottle.build_bimanual_bottle_scene(g, out, cap_frictionloss=CAP_FRICTIONLOSS,
                                             cap_damping=CAP_DAMPING, pad_friction=PAD_FRICTION)
    return g, poses, xml


def test_scene_compiles(scene):
    g, _, xml = scene
    m = mujoco.MjModel.from_xml_path(str(xml))
    for side in ("r", "l"):
        N = names.for_side(side)
        for jn in (N.freejoint, N.proximal, N.distal):
            m.joint(jn)
        for s in (N.gripper_center, N.finger_tip, N.thumb_tip):
            m.site(s)
        assert m.body(N.mocap_body).mocapid[0] >= 0
        m.actuator(N.proximal)
    j = m.joint("cap_hinge")
    assert j.type[0] == mujoco.mjtJoint.mjJNT_HINGE
    assert m.jnt_bodyid[j.id] == m.body("cap").id and m.body_parentid[m.body("cap").id] == m.body("bottle").id
    np.testing.assert_allclose(m.jnt_axis[j.id], [0, 0, 1])
    assert m.joint("bottle_freejoint").type[0] == mujoco.mjtJoint.mjJNT_FREE
    assert m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
    assert m.opt.impratio >= 10 and m.opt.noslip_iterations >= 3
    assert m.geom_condim[m.geom("cap").id] == 6
    pads = bottle.pad_geom_ids(m)
    assert len(pads) > 0 and all(m.geom_condim[i] == 6 for i in pads)
    np.testing.assert_allclose(m.geom_friction[pads[0]], PAD_FRICTION)
    np.testing.assert_allclose(m.dof_frictionloss[m.jnt_dofadr[j.id]], CAP_FRICTIONLOSS)
    # the bottle stands on the table plane, the cap on the bottle, at the estimate
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    cap_c = d.xpos[m.body("cap").id]
    np.testing.assert_allclose(cap_c, g.cap_center, atol=1e-6)
    bottom = d.xpos[m.body("bottle").id][2] - g.height / 2
    assert abs(bottom - g.table_z) < 1e-6
    # no template leftovers (M5)
    for name in ("red_cube", "table"):
        with pytest.raises(KeyError):
            m.body(name)


def _T(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


class Rig:
    """The compiled scene with both hands placed at gc poses (mocap AND freejoint)."""

    def __init__(self, xml):
        self.m = mujoco.MjModel.from_xml_path(str(xml))
        self.d = mujoco.MjData(self.m)
        self.T_root_gc = {}
        mujoco.mj_forward(self.m, self.d)
        for side in ("r", "l"):
            N = names.for_side(side)
            b, s = self.m.body(N.root_body).id, self.m.site(N.gripper_center).id
            T_root = _T(self.d.xmat[b].reshape(3, 3), self.d.xpos[b])
            T_site = _T(self.d.site_xmat[s].reshape(3, 3), self.d.site_xpos[s])
            self.T_root_gc[side] = np.linalg.inv(T_root) @ T_site

    def place(self, side, R_gc, p_gc, q_real, move_joint=True):
        from grabette_simgen.writer import real_grip_to_sim
        N = names.for_side(side)
        T_root = _T(R_gc, p_gc) @ np.linalg.inv(self.T_root_gc[side])
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, T_root[:3, :3].ravel())
        mid = self.m.body(N.mocap_body).mocapid[0]
        self.d.mocap_pos[mid], self.d.mocap_quat[mid] = T_root[:3, 3], q
        if move_joint:
            a = self.m.joint(N.freejoint).qposadr[0]
            self.d.qpos[a:a + 3], self.d.qpos[a + 3:a + 7] = T_root[:3, 3], q
            qs = real_grip_to_sim(np.asarray([q_real], float))[0]
            self.d.qpos[self.m.joint(N.proximal).qposadr[0]] = qs[0]
            self.d.qpos[self.m.joint(N.distal).qposadr[0]] = qs[1]

    def command(self, side, q_real):
        from grabette_simgen.writer import real_grip_to_sim
        N = names.for_side(side)
        qs = real_grip_to_sim(np.asarray([q_real], float))[0]
        self.d.ctrl[self.m.actuator(N.proximal).id] = qs[0]
        self.d.ctrl[self.m.actuator(N.distal).id] = qs[1]

    def run(self, seconds):
        mujoco.mj_step(self.m, self.d, nstep=int(round(seconds / self.m.opt.timestep)))


def test_cap_still_without_contact(scene):
    _, _, xml = scene
    r = Rig(xml)
    r.place("r", np.eye(3), [0.0, -0.6, 0.3], (0, 0))
    r.place("l", np.eye(3), [0.0, 0.6, 0.3], (0, 0))
    mujoco.mj_forward(r.m, r.d)
    r.run(2.0)
    assert abs(bottle.cap_angle_deg(r.m, r.d)) < 1.0
    assert not PREDICATES["cap_angle"](r.m, r.d, None)


def _twist(scene, fingers_closed):
    """Left holds the bottle at the estimated grasp; right at the twist start pose, its fingers
    closed on the cap (or fully open); its mocap turns TWIST_DEG about the bottle axis in 2 s."""
    g, poses, xml = scene
    r = Rig(xml)
    R_l, p_l = poses["left"]
    r.place("l", R_l, p_l, LEFT_GRASP_Q)
    r.command("l", (LEFT_GRASP_Q[0] + 0.2, LEFT_GRASP_Q[1] + 0.2))       # squeeze (torque-capped)
    R0, p0 = poses["right"]
    q_r = RIGHT_TWIST_Q if fingers_closed else (0.0, 0.0)
    r.place("r", R0, p0, q_r)
    r.command("r", (1.56, 0.1) if fingers_closed else (0.0, 0.0))
    mujoco.mj_forward(r.m, r.d)
    r.run(0.5)                                                          # settle the grasps
    c = np.array([*g.axis_xy, g.cap_center[2]])
    steps = 60
    for k in range(1, steps + 1):
        a = TWIST_DEG * k / steps
        r.place("r", Rz(a) @ R0, c + Rz(a) @ (p0 - c), None, move_joint=False)
        r.run(2.0 / steps)
    r.run(0.3)
    return r


def test_scripted_twist_turns_the_cap(scene):
    r = _twist(scene, fingers_closed=True)
    ang = bottle.cap_angle_deg(r.m, r.d)
    assert abs(ang) >= 90.0, ang
    assert PREDICATES["cap_angle"](r.m, r.d, None)
    assert not PREDICATES["cap_angle"](r.m, r.d, None, min_deg=170.0)


def test_twist_with_open_fingers_does_not_turn_the_cap(scene):
    r = _twist(scene, fingers_closed=False)
    assert abs(bottle.cap_angle_deg(r.m, r.d)) < 5.0

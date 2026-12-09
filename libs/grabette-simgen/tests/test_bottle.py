"""Bottle M1 Task 2: bottle + hinged cap geometry from a fused episode, the bimanual scene, and
the cap_angle predicate.

Every episode here is SYNTHETIC: built from a known geometry through the Grabette models, so the
estimator must give that geometry back. The physics tests drive the scene the way the bimanual
replay will: the left hand holds the bottle at its estimated grasp, the right hand pinches the
cap and its mocap turns about the bottle axis.
"""
import dataclasses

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
LEFT_GC_ABOVE_TABLE = 0.09           # the left links (81 mm below gc) clear the table
LEFT_YAW_DEG = -50.0
# Right hand at the twist start, oriented like the day-1 twists: world up expressed in its gc
# frame ~ (-0.6, -0.6, 0.5) (gc z ~60 deg from vertical, the hand above-beside the cap).
_UP_IN_GC = np.array([-0.6, -0.6, 0.5]) / np.linalg.norm([-0.6, -0.6, 0.5])
R_RIGHT0 = Rotation.align_vectors([[0.0, 0.0, 1.0]], [_UP_IN_GC])[0].as_matrix()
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
                      right_twist_q=RIGHT_TWIST_Q, noise_m=0.0, seed=0, right_offset=(0, 0, 0),
                      right_drift=(0, 0, 0), pivot_offset=(0, 0, 0), left_gc_above_table=None,
                      pull_off=False):
    """A fused episode of the known geometry: both hands stand at rest, the left grasps the
    bottle (jaw circle centred on the axis), the right approaches open, closes on the cap
    (tip-pinch point on the axis, at cap_z) and turns `twist_deg` about the vertical axis, then
    holds. Fusion errors: `right_offset` shifts the right hand's whole path after its rest (a
    cross-hand offset); `right_drift` translates it linearly by that much over the twist;
    `pivot_offset` makes it turn rigidly about a vertical line that far from the pinch point.
    `left_gc_above_table` (default LEFT_GC_ABOVE_TABLE) sets the left grasp height. `pull_off`
    appends, after the hold, a pull-off: the right hand keeps turning (+120 deg about the
    vertical) while it tilts 30 deg about a horizontal axis and rises 80 mm over 50 frames, fingers
    still closed (it passes the twist rule, as the day-1 pull-offs do; longer, so it moves medians).
    Returns (DataFrame, dict of the hands' poses used)."""
    rng = np.random.default_rng(seed)
    n_rest, n_move, n_hold = 30, 30, 20
    n = n_rest + n_move + n_twist + n_hold
    c = np.array([*axis, cap_z])

    # left: rest standing (gc z up), then to the grasp, then holds
    l_rest = np.array([0.05, 0.0, table_z + bottle.rest_height("l", REST_Q)])
    R_l = Rz(LEFT_YAW_DEG)
    r_jaw, jaw_c = bottle.jaw_circle("l", LEFT_GRASP_Q)
    above = LEFT_GC_ABOVE_TABLE if left_gc_above_table is None else left_gc_above_table
    l_grasp = np.array([*axis, table_z + above]) - R_l @ np.array([*jaw_c, 0.0])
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
    c_rot = c + np.asarray(pivot_offset, float)          # the vertical line the hand turns about
    tw_P = np.stack([c_rot + Rz(a) @ (p0 - c_rot) for a in th]) + _interp((0, 0, 0), right_drift, n_twist)
    key = Rotation.from_matrix(np.stack([np.eye(3), R_RIGHT0]))
    from scipy.spatial.transform import Slerp
    app_R = Slerp([0, 1], key)(np.linspace(0, 1, n_move)).as_matrix()
    rP = np.vstack([np.tile(r_rest, (n_rest, 1)), _interp(r_rest, p0, n_move), tw_P,
                    np.tile(tw_P[-1], (n_hold, 1))])
    rP[n_rest:] += np.asarray(right_offset, float)
    rR = np.concatenate([np.tile(np.eye(3), (n_rest, 1, 1)), app_R, tw_R, np.tile(tw_R[-1], (n_hold, 1, 1))])
    rq = np.vstack([np.tile(REST_Q, (n_rest, 1)), np.tile((0.9, 0.0), (n_move, 1)),
                    np.tile(right_twist_q, (n_twist + n_hold, 1))])

    if pull_off:                                         # appended after the hold
        n_pull = 50                                      # longer than the twist: shifts the medians
        s_ = np.linspace(0.0, 1.0, n_pull + 1)[1:]
        R_end = tw_R[-1]
        pR = np.stack([Rz(120.0 * x) @ Rotation.from_euler("x", 30.0 * x, degrees=True).as_matrix() @ R_end
                       for x in s_])
        pP = np.stack([c + Rz(120.0 * x) @ Rotation.from_euler("x", 30.0 * x, degrees=True).as_matrix()
                       @ (rP[-1] - c) + [0.0, 0.0, 0.08 * x] for x in s_])
        rP, rR = np.vstack([rP, pP]), np.concatenate([rR, pR])
        rq = np.vstack([rq, np.tile(right_twist_q, (n_pull, 1))])
        lP, lR, lq = (np.vstack([lP, np.tile(lP[-1], (n_pull, 1))]),
                      np.concatenate([lR, np.tile(lR[-1], (n_pull, 1, 1))]), np.vstack([lq, np.tile(lq[-1], (n_pull, 1))]))
        n += n_pull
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
    # cap height: the right pads' vertical span below the pinch point (about z: any twist angle)
    pads = bottle._pad_low("r", RIGHT_TWIST_Q) - bottle.pinch_point("r", RIGHT_TWIST_Q)
    cap_h = 2 * -(R_RIGHT0 @ pads.T)[2].min() + bottle.CAP_HEIGHT_MARGIN
    assert 0.025 < cap_h < 0.045
    want = {"table_z": TABLE_Z, "height": CAP_Z - cap_h / 2 - TABLE_Z, "cap_height": cap_h,
            "radius": bottle.jaw_circle("l", LEFT_GRASP_Q)[0],
            "cap_radius": bottle.pad_gap("r", RIGHT_TWIST_Q) / 2}
    for k, v in want.items():
        assert abs(getattr(g, k) - v) < 0.005, (k, getattr(g, k), v)
    np.testing.assert_allclose(g.axis_xy, AXIS, atol=0.005)
    np.testing.assert_allclose(g.cap_center, [*AXIS, CAP_Z], atol=0.005)
    assert g.info["axis_method"] == "left_jaw" and g.info["right_axis_method"] == "pivot"
    assert g.info["pivot_vs_pinch_xy_mm"] < 5.0 and g.info["left_jaw_vs_right_axis_mm"] < 5.0
    assert g.info["left_pad_table_margin_mm"] > -2.0
    assert g.open_sign == 1
    assert set(g.info["flags"]) == {"cap_radius"}          # the model's 4.9 mm cap (I3, ruled)
    assert g.info["table_z_correction_mm"] == 0.0           # the left links clear the rest table
    # the contact-check poses, one per twist frame: the left as recorded (jaw centre on the axis
    # here, up to the noise), the right anchored (its tip-pinch point at the cap centre)
    n = len(g.left_grasp_gc)
    assert n == g.info["twist_frames"] and g.right_twist_gc.shape == (n, 4, 4) and g.left_grasp_q.shape == (n, 2)
    jc = bottle.jaw_circle("l", LEFT_GRASP_Q)[1]
    np.testing.assert_allclose((g.left_grasp_gc[n // 2] @ [*jc, 0, 1])[:2], g.axis_xy, atol=0.003)
    pin = bottle.pinch_point("r", np.median(g.right_twist_q, axis=0))
    for T in g.right_twist_gc:
        np.testing.assert_allclose((T @ [*pin, 1])[:3], g.cap_center, atol=1e-9)


def test_pull_off_does_not_change_the_geometry():
    """The pull-off after the twist (it passes the twist rule too) must not enter the estimate: the
    geometry is the same with and without it (final fix wave, I1: on day 1 it had inflated the cap
    height by 8-19 mm and wrongly rejected an episode)."""
    df0, _ = synthetic_episode()
    df1, _ = synthetic_episode(pull_off=True)
    assert len(bottle.twist_frames(df1)) > len(bottle.twist_frames(df0))     # the rule sees it
    np.testing.assert_array_equal(bottle.twist_run(df1), bottle.twist_frames(df0))
    g0, g1 = bottle.estimate_bottle(df0), bottle.estimate_bottle(df1)
    for k in ("table_z", "radius", "height", "cap_radius", "cap_height", "open_sign"):
        assert getattr(g1, k) == pytest.approx(getattr(g0, k), abs=1e-9), k
    np.testing.assert_allclose(g1.cap_center, g0.cap_center, atol=1e-9)
    np.testing.assert_allclose(g1.axis_xy, g0.axis_xy, atol=1e-9)
    np.testing.assert_allclose(g1.right_twist_gc, g0.right_twist_gc, atol=1e-9)


def test_table_lowered_under_the_left_links():
    """The left grasp 15 mm lower than the rest table allows (its links, 81 mm below gc, in the
    table): table_z drops to the left hand's lowest collision point, the correction is recorded
    and flagged, and the bottle lengthens by it; the build check then finds no table contact."""
    df0, _ = synthetic_episode()
    g0 = bottle.estimate_bottle(df0)
    df, _ = synthetic_episode(left_gc_above_table=LEFT_GC_ABOVE_TABLE - 0.015)
    g = bottle.estimate_bottle(df)
    corr = g.info["table_z_correction_mm"]
    assert corr > bottle.TABLE_CORRECTION_FLAG * 1e3 and "table_correction" in g.info["flags"]
    assert abs((g0.table_z - g.table_z) * 1e3 - corr) < 0.01
    assert abs((g.height - g0.height) * 1e3 - corr) < 0.01


def test_cross_hand_offset_keeps_the_left_axis_and_flags_it():
    """The right path 30 mm off the left jaw (inter-hand fusion error): the axis stays the left
    jaw's, the offset is flagged (not raised), and the anchored right pose is on the cap."""
    df, _ = synthetic_episode(right_offset=(0.03, 0.0, 0.0))
    g = bottle.estimate_bottle(df)
    np.testing.assert_allclose(g.axis_xy, AXIS, atol=0.002)
    assert abs(g.info["left_jaw_vs_right_axis_mm"] - 30.0) < 3.0
    assert "cross_hand" in g.info["flags"]
    np.testing.assert_allclose(g.cap_center, [*AXIS, CAP_Z], atol=0.002)


def test_bad_pivot_falls_back_to_the_pinch_point():
    """The right hand turns 120 deg RIGIDLY about a vertical line 40 mm from its pinch point: a
    clean pivot fit (span >= 60 deg, ~0 residual, well conditioned) that is NOT the cap. Only the
    pivot-vs-pinch gate catches it: the right estimate must fall back to the pinch point (this
    fails if that gate is removed), and the axis stays the left jaw's."""
    df, _ = synthetic_episode(pivot_offset=(0.04, 0.0, 0.0))
    g = bottle.estimate_bottle(df)
    gates = g.info["pivot_gates"]
    assert gates["span"] and gates["residual"] and gates["cond"], g.info
    assert not gates["pivot_vs_pinch"] and g.info["pivot_vs_pinch_xy_mm"] > bottle.PIVOT_PINCH_MAX * 1e3
    assert g.info["right_axis_method"] == "pinch"
    np.testing.assert_allclose(g.info["right_axis_xy"], g.info["pinch_xy"])
    np.testing.assert_allclose(g.info["pivot_xy"], AXIS + [0.04, 0.0], atol=0.002)   # the fit is right
    np.testing.assert_allclose(g.axis_xy, AXIS, atol=0.002)


def test_translating_hand_keeps_the_left_axis():
    """The right hand also translates 40 mm during the twist: the axis stays the left jaw's."""
    df, _ = synthetic_episode(right_drift=(0.04, 0.0, 0.0))
    g = bottle.estimate_bottle(df)
    np.testing.assert_allclose(g.axis_xy, AXIS, atol=0.002)
    assert "pivot_cond" in g.info


def test_open_sign_from_the_twist_direction():
    df, _ = synthetic_episode(twist_deg=-TWIST_DEG)
    assert bottle.estimate_bottle(df).open_sign == -1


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
    assert g.info["right_axis_method"] == "pinch" and not g.info["pivot_gates"]["span"]
    np.testing.assert_allclose(g.info["right_axis_xy"], AXIS, atol=0.005)


@pytest.mark.parametrize("case", ["cap_below_left_grasp", "too_tall", "no_twist", "left_pads_in_table"])
def test_implausible_raises(case):
    if case == "cap_below_left_grasp":
        df, _ = synthetic_episode(cap_z=TABLE_Z + LEFT_GC_ABOVE_TABLE - 0.01)
    elif case == "too_tall":
        df, _ = synthetic_episode(cap_z=TABLE_Z + 0.60)
    elif case == "no_twist":
        df, _ = synthetic_episode(right_twist_q=(0.9, 0.0))     # the fingers never close
    else:                                                      # the rests are 9 cm too high
        df, _ = synthetic_episode()
        df.loc[:29, "left_gc_z"] += 0.09
        df.loc[:29, "right_gc_z"] += 0.09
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
    np.testing.assert_allclose(m.jnt_axis[j.id], [0, 0, g.open_sign])
    assert m.narena >= bottle.ARENA_BYTES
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


def test_grasp_poses_touch_without_penetration(scene):
    """MuJoCo's own collision as the conversions' oracle: at the estimate's contact-check poses
    (every twist frame) the left pads touch the bottle and the right pads the cap, none deeper
    than CONTACT_PENETRATION_MAX (6 mm), and no hand geom touches the table; the build wrote the
    check next to the scene."""
    g, _, xml = scene
    m = mujoco.MjModel.from_xml_path(str(xml))
    c = bottle.grasp_contacts(m, g)
    for key in ("left_pads_vs_bottle", "right_pads_vs_cap"):
        assert c[key]["touch"] == 1.0, (key, c)
        assert c[key]["max"] <= bottle.CONTACT_PENETRATION_MAX, (key, c)
    assert c["hand_vs_objects"]["max"] <= bottle.CONTACT_PENETRATION_MAX
    assert c["hand_vs_table"]["max"] == 0.0
    import json
    written = json.loads((xml.parent / bottle.CHECK_FILE).read_text())
    assert written["flags"] == {} and set(bottle.CONTACT_PAIRS) <= set(written)


def test_broken_geometry_raises_at_build(tmp_path):
    """The left hand held 40 mm off the bottle axis (the review's C1 failure): a clear
    ValueError, not an arena overflow / crash."""
    df, _ = synthetic_episode()
    g = bottle.estimate_bottle(df)
    bad = dataclasses.replace(g, axis_xy=g.axis_xy + [0.04, 0.0],
                              cap_center=g.cap_center + [0.04, 0.0, 0.0])
    with pytest.raises(ValueError, match="sinks .* into the bottle or cap"):
        bottle.build_bimanual_bottle_scene(bad, tmp_path, cap_frictionloss=CAP_FRICTIONLOSS,
                                           cap_damping=CAP_DAMPING, pad_friction=PAD_FRICTION)


def test_table_through_the_hand_raises_at_build(tmp_path):
    """A table 20 mm too high (through the left links at the grasp): a clear ValueError."""
    df, _ = synthetic_episode()
    g = bottle.estimate_bottle(df)
    bad = dataclasses.replace(g, table_z=g.table_z + 0.02, height=g.height - 0.02)
    with pytest.raises(ValueError, match="sinks .* into the table"):
        bottle.build_bimanual_bottle_scene(bad, tmp_path, cap_frictionloss=CAP_FRICTIONLOSS,
                                           cap_damping=CAP_DAMPING, pad_friction=PAD_FRICTION)


class Sim:
    """The compiled scene, hands placed with bottle.place_hand, fingers commanded in real angles."""

    def __init__(self, xml):
        self.m = mujoco.MjModel.from_xml_path(str(xml))
        self.d = mujoco.MjData(self.m)

    def command(self, side, q_real):
        from grabette_simgen.writer import real_grip_to_sim
        N = names.for_side(side)
        qs = real_grip_to_sim(np.asarray([q_real], float))[0]
        self.d.ctrl[self.m.actuator(N.proximal).id] = qs[0]
        self.d.ctrl[self.m.actuator(N.distal).id] = qs[1]

    def run(self, seconds):
        mujoco.mj_step(self.m, self.d, nstep=int(round(seconds / self.m.opt.timestep)))


def _Tm(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def test_cap_still_without_contact(scene):
    _, _, xml = scene
    s = Sim(xml)
    bottle.place_hand(s.m, s.d, "r", _Tm(np.eye(3), [0.0, -0.6, 0.3]), (0, 0))
    bottle.place_hand(s.m, s.d, "l", _Tm(np.eye(3), [0.0, 0.6, 0.3]), (0, 0))
    mujoco.mj_forward(s.m, s.d)
    s.run(2.0)
    assert abs(bottle.cap_angle_deg(s.m, s.d)) < 1.0
    assert not PREDICATES["cap_angle"](s.m, s.d, None)


def _twist(scene, fingers_closed, deg=TWIST_DEG):
    """Left holds the bottle at the estimated grasp; right at the twist start pose, its fingers
    closed on the cap (or fully open); its mocap turns `deg` about the bottle axis in 2 s."""
    g, poses, xml = scene
    s = Sim(xml)
    R_l, p_l = poses["left"]
    bottle.place_hand(s.m, s.d, "l", _Tm(R_l, p_l), LEFT_GRASP_Q)
    s.command("l", (LEFT_GRASP_Q[0] + 0.2, LEFT_GRASP_Q[1] + 0.2))       # squeeze (torque-capped)
    R0, p0 = poses["right"]
    bottle.place_hand(s.m, s.d, "r", _Tm(R0, p0), RIGHT_TWIST_Q if fingers_closed else (0.0, 0.0))
    s.command("r", (1.56, 0.1) if fingers_closed else (0.0, 0.0))
    mujoco.mj_forward(s.m, s.d)
    s.run(0.5)                                                          # settle the grasps
    c = np.array([*g.axis_xy, g.cap_center[2]])
    steps = 60
    for k in range(1, steps + 1):
        a = deg * k / steps
        bottle.place_hand(s.m, s.d, "r", _Tm(Rz(a) @ R0, c + Rz(a) @ (p0 - c)), joint=False)
        s.run(2.0 / steps)
    s.run(0.3)
    return s


def test_scripted_twist_turns_the_cap(scene):
    s = _twist(scene, fingers_closed=True)
    ang = bottle.cap_angle_deg(s.m, s.d)
    assert ang >= 90.0, ang                       # the demo's direction (open_sign +1) is positive
    assert PREDICATES["cap_angle"](s.m, s.d, None)
    assert not PREDICATES["cap_angle"](s.m, s.d, None, min_deg=170.0)


def test_tightening_twist_does_not_count(scene):
    s = _twist(scene, fingers_closed=True, deg=-TWIST_DEG)
    ang = bottle.cap_angle_deg(s.m, s.d)
    assert ang <= -90.0, ang                      # turned, but the closing way
    assert not PREDICATES["cap_angle"](s.m, s.d, None)


def test_twist_with_open_fingers_does_not_turn_the_cap(scene):
    s = _twist(scene, fingers_closed=False)
    assert abs(bottle.cap_angle_deg(s.m, s.d)) < 5.0


@pytest.fixture(scope="module")
def scene_cw(tmp_path_factory):
    """A demo that opens CLOCKWISE (its twist turns -120 deg about +z): open_sign = -1."""
    df, poses = synthetic_episode(twist_deg=-TWIST_DEG)
    g = bottle.estimate_bottle(df)
    xml = bottle.build_bimanual_bottle_scene(g, tmp_path_factory.mktemp("bottle_cw"),
                                             cap_frictionloss=CAP_FRICTIONLOSS, cap_damping=CAP_DAMPING,
                                             pad_friction=PAD_FRICTION)
    return g, poses, xml


def test_open_sign_minus_one_scene(scene_cw):
    """open_sign -1: the hinge axis is -z, so the demo-direction (clockwise) twist reads POSITIVE
    and counts; the counter-clockwise one reads negative and does not."""
    g, _, xml = scene_cw
    assert g.open_sign == -1
    m = mujoco.MjModel.from_xml_path(str(xml))
    np.testing.assert_allclose(m.jnt_axis[m.joint("cap_hinge").id], [0, 0, -1])
    s = _twist(scene_cw, fingers_closed=True, deg=-TWIST_DEG)
    assert bottle.cap_angle_deg(s.m, s.d) >= 90.0
    assert PREDICATES["cap_angle"](s.m, s.d, None)
    s = _twist(scene_cw, fingers_closed=True, deg=TWIST_DEG)
    assert bottle.cap_angle_deg(s.m, s.d) <= -90.0
    assert not PREDICATES["cap_angle"](s.m, s.d, None)


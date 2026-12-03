"""Placo kinematics must see the wrist roll (SIM-1), the way the real arm does.

Since the 2026-12-03 export, `r_wrist_roll` is a single joint (r_link5 ->
r_link6) that carries the wrist pitch and the gripper/camera chain; the old
mimic joint and its side branch are gone. These tests check placo FK/IK
against MuJoCo directly (robot.xml, no server modules), on the control frame's
SITE (`r_dcam_left`): the control offset P is a constant on top of it.
    uv run pytest robots/openarm/openarm_gripette_simu/tests/test_kinematics_wrist_roll.py
"""
import mujoco
import numpy as np
import pytest
from openarm_gripette_model import OPENARM_LEFT_XML, OPENARM_RIGHT_XML, names

from openarm_gripette_simu.kinematics import (
    ARM_JOINT_NAMES,
    CONTROL_FRAME,
    WRIST_ROLL,
    ROLL_IK_LIMIT,
    Kinematics,
)

ROLL_IDX = ARM_JOINT_NAMES.index(WRIST_ROLL)


def _rot_err_deg(A: np.ndarray, B: np.ndarray) -> float:
    """Geodesic angle between two rotation matrices, in degrees."""
    c = (np.trace(A @ B.T) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


@pytest.fixture(scope="module")
def kin():
    return Kinematics()


@pytest.fixture(scope="module")
def mj():
    model = mujoco.MjModel.from_xml_path(str(OPENARM_RIGHT_XML))
    return model, mujoco.MjData(model)


def _joint_ranges(model):
    """(lo, hi) arrays of the 7 arm joints' MuJoCo ranges."""
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINT_NAMES]
    rng = np.array([model.jnt_range[i] for i in ids])
    return rng[:, 0], rng[:, 1]


def _random_configs(model, n, seed, shrink=0.9):
    """n random arm configs inside the (shrunk) joint limits, roll always != 0."""
    lo, hi = _joint_ranges(model)
    mid, half = (lo + hi) / 2.0, shrink * (hi - lo) / 2.0
    rng = np.random.default_rng(seed)
    qs = rng.uniform(mid - half, mid + half, size=(n, 7))
    # Keep the roll clearly away from 0 so a roll-blind FK can't pass.
    small = np.abs(qs[:, ROLL_IDX]) < 0.2
    qs[small, ROLL_IDX] = np.sign(qs[small, ROLL_IDX] + 1e-9) * 0.4
    return qs


def _mujoco_site_pose(model, data, q, site, joints=ARM_JOINT_NAMES):
    """World pose of a MuJoCo site for arm config q."""
    data.qpos[:] = 0.0
    for name, val in zip(joints, q):
        data.joint(name).qpos[0] = val
    mujoco.mj_kinematics(model, data)
    T = np.eye(4)
    T[:3, :3] = data.site(site).xmat.reshape(3, 3)
    T[:3, 3] = data.site(site).xpos
    return T


def _placo_site_pose(kin, q):
    """Placo pose of the control frame's SITE (r_dcam_left), without the
    control offset P that Kinematics.forward(frame=CONTROL_FRAME) applies."""
    kin.forward(q, frame=CONTROL_FRAME)
    return kin.robot.get_T_world_frame(CONTROL_FRAME).copy()


def test_fk_matches_mujoco(kin, mj):
    model, data = mj
    for q in _random_configs(model, 20, seed=0):
        T_placo = _placo_site_pose(kin, q)
        T_mj = _mujoco_site_pose(model, data, q, CONTROL_FRAME)
        pos_err = np.linalg.norm(T_placo[:3, 3] - T_mj[:3, 3])
        rot_err = _rot_err_deg(T_placo[:3, :3], T_mj[:3, :3])
        assert pos_err < 0.5e-3, f"q={q}: pos err {pos_err * 1e3:.2f} mm"
        assert rot_err < 0.1, f"q={q}: rot err {rot_err:.3f} deg"


def test_fk_depends_on_wrist_roll(kin):
    q = np.array([0.3, 0.1, 0.0, 1.2, 0.0, 0.0, 0.3])
    T0 = kin.forward(q, frame=CONTROL_FRAME)
    q[ROLL_IDX] = 0.5
    T1 = kin.forward(q, frame=CONTROL_FRAME)
    # A 0.5 rad roll moves the control frame ~2 cm and rotates it by ~0.5 rad.
    assert np.linalg.norm(T1[:3, 3] - T0[:3, 3]) > 5e-3
    assert _rot_err_deg(T1[:3, :3], T0[:3, :3]) > 20.0


def test_ik_round_trip_with_roll(kin, mj):
    # Target AND result are judged in MuJoCo (the ground truth), so a roll-blind
    # placo model can't pass by being self-consistent. Placo targets the site
    # through the camera frame (the site is rigid w.r.t. it).
    model, data = mj
    cam = names.camera_frame("r")
    rng = np.random.default_rng(1)
    for q_star in _random_configs(model, 10, seed=2, shrink=0.7):
        T_star = _mujoco_site_pose(model, data, q_star, cam)
        seed = q_star + rng.uniform(-0.1, 0.1, 7)
        seed[ROLL_IDX] = 0.0   # roll must actually be solved for, not inherited
        q = kin.inverse(T_star, current_joint_positions=seed, frame=cam)
        assert q.shape == (7,)
        T = _mujoco_site_pose(model, data, q, cam)
        pos_err = np.linalg.norm(T[:3, 3] - T_star[:3, 3])
        rot_err = _rot_err_deg(T[:3, :3], T_star[:3, :3])
        assert pos_err < 1e-3, f"q*={q_star}: pos err {pos_err * 1e3:.2f} mm"
        assert rot_err < 0.5, f"q*={q_star}: rot err {rot_err:.3f} deg"


def test_ik_roll_stays_inside_driver_limit(kin):
    """The real driver clips joint_6 to +/-40 deg. A target that needs MORE roll
    than that must not make IK command past ROLL_IK_LIMIT (it uses the other
    joints instead)."""
    assert np.degrees(ROLL_IK_LIMIT) <= 40.0
    q_star = np.array([0.3, 0.1, 0.0, 1.2, 0.0, 0.0, 0.3])
    q_star[ROLL_IDX] = 0.78            # URDF-legal, beyond the driver range
    T_star = kin.forward(q_star, frame=CONTROL_FRAME)
    q = kin.inverse(T_star, current_joint_positions=q_star, frame=CONTROL_FRAME)
    assert abs(q[ROLL_IDX]) <= ROLL_IK_LIMIT + 1e-6, np.degrees(q[ROLL_IDX])


def _roll_axis_in_frame(T0, T1):
    """Unit rotation axis of T0 -> T1, in T0's own frame."""
    R = T0[:3, :3].T @ T1[:3, :3]
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return axis / np.linalg.norm(axis)


@pytest.mark.parametrize("source", ["placo", "mujoco"])
def test_wrist_roll_matches_real_arm(kin, mj, source):
    """+r_wrist_roll must turn the control frame the way +joint_6 turns the
    REAL right arm.

    Checked on the real arm 2026-11-05 (.claude/roll_sign_check.py): the
    export of that time had the roll reversed and the repo model was hand-
    edited (78d0ac2, roll + mimic axes flipped). The 2026-12-03 export has the
    same direction natively (this test, unchanged, passes on it). Convention:
    the real motors are the reference and the model follows. At home, +roll
    rotates the control frame (r_dcam_left, the Orbbec left eye, and P on it)
    about its own -y axis."""
    model, data = mj
    home = np.array([0.0, 0.0, 0.0, 1.57, 0.0, 0.0, 0.0])
    rolled = home.copy()
    rolled[ROLL_IDX] = 0.1
    if source == "placo":
        T0, T1 = (kin.forward(q, frame=CONTROL_FRAME) for q in (home, rolled))
    else:
        T0, T1 = (_mujoco_site_pose(model, data, q, CONTROL_FRAME) for q in (home, rolled))
    axis = _roll_axis_in_frame(T0, T1)
    assert axis[1] < -0.95, f"+roll rotates the control frame about {axis.round(2)} (expected ~[0, -1, 0])"


# The LEFT model's joint convention, measured on the 2026-12-03 export (model
# vs model ONLY): the left arm at q_l = LEFT_MIRROR_SIGNS * q_r is the mirror
# image (y -> -y) of the right arm at q_r. Every joint but the elbow is
# negated. NOT CHECKED ON THE REAL LEFT ARM YET: the real-arm direction test
# above exists for the right arm only; do the same check (roll_sign_check)
# on the real left arm before trusting this sign for hardware.
LEFT_MIRROR_SIGNS = np.array([-1, -1, -1, 1, -1, -1, -1])
MIRROR = np.diag([1.0, -1.0, 1.0])


def _site_positions(xml, side, q):
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    out = {}
    for f in names.frames(side):
        T = _mujoco_site_pose(model, data, q, f, joints=names.arm_joints(side))
        out[f[2:]] = T[:3, 3]
    return out


def test_left_model_mirrors_the_right_model():
    """Model-vs-model: every Gripette frame of the left arm at the mirrored
    joint vector sits at the mirror image of the right arm's (export
    asymmetry < 1 mm, measured 0.56 mm on the finger tip)."""
    rng = np.random.default_rng(3)
    for _ in range(5):
        q = rng.uniform(-0.5, 0.5, 7)
        q[3] = abs(q[3]) + 0.3          # elbow range is [0, 2.44] on both sides
        r = _site_positions(OPENARM_RIGHT_XML, "r", q)
        lft = _site_positions(OPENARM_LEFT_XML, "l", LEFT_MIRROR_SIGNS * q)
        for k in r:
            err = np.linalg.norm(MIRROR @ r[k] - lft[k])
            assert err < 1e-3, f"{k}: {err * 1e3:.2f} mm from the mirror image"


def test_left_wrist_roll_mirrors_the_right_model():
    """Model-vs-model (the real left arm is NOT checked yet): +l_wrist_roll
    is the mirror image of -r_wrist_roll, i.e. in the world both turn the
    Orbbec left eye about the same vertical axis at home, opposite sense of
    the mirror. Pins the left roll's sign so a re-export that flips it fails."""
    home = np.array([0.0, 0.0, 0.0, 1.57, 0.0, 0.0, 0.0])
    axes = {}
    for xml, side in ((OPENARM_RIGHT_XML, "r"), (OPENARM_LEFT_XML, "l")):
        model = mujoco.MjModel.from_xml_path(str(xml))
        data = mujoco.MjData(model)
        rolled = home.copy()
        rolled[ROLL_IDX] = 0.1
        T0, T1 = (_mujoco_site_pose(model, data, q, names.control_frame(side),
                                    joints=names.arm_joints(side)) for q in (home, rolled))
        R = T1[:3, :3] @ T0[:3, :3].T              # world-frame rotation
        a = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        axes[side] = a / np.linalg.norm(a)
    # Mirror (y -> -y) of a rotation about axis a by +t is a rotation about
    # det(M) M a = -M a by +t, i.e. about M a by -t: +l_roll == mirror(-r_roll).
    assert np.dot(axes["l"], MIRROR @ axes["r"]) > 0.99, axes

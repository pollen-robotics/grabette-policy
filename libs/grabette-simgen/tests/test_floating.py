from pathlib import Path

import mujoco
import numpy as np
import pytest

import grabette_simgen
from grabette_simgen import names  # noqa: E402
from grabette_simgen.embodiments import get_embodiment
from grabette_simgen.frames import grasp_point_in_root
from grabette_simgen.predicates import grasped, lifted
from grabette_simgen.sampling import SceneSample
from grabette_simgen.scene import build_scene
from grabette_simgen.skills import Plan, Waypoint
from grabette_simgen.spec import load_task

RED_CUBE = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"
CUBE_XY = (0.20, 0.0)
CUBE_HALF = 0.0125

# Gripper pointing down: the floating scene's default grabette_root orientation
# (quat 0 1 0 0 = 180 deg about x), expressed in L (L is world-aligned).
R_DOWN = np.diag([1.0, -1.0, -1.0])


def _T(R, p):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def _build(start_T_L):
    emb = get_embodiment("floating")
    scene = SceneSample(poses={"cube": (*CUBE_XY, 0.0), "tray": (0.20, 0.30, 0.0)},
                        start_T_L=start_T_L, table_h0=float(start_T_L[2, 3]))
    model, idx = build_scene(load_task(RED_CUBE), emb, scene, None)
    sim = emb.make_sim(model)
    emb.reset(sim, scene)
    return emb, sim, idx


def test_floating_follows_plan():
    T0 = _T(R_DOWN, [0.10, 0.0, 0.20])
    T1 = _T(R_DOWN, [0.20, 0.0, 0.20])
    emb, sim, _ = _build(T0)
    rec = emb.execute(sim, Plan([Waypoint(0.0, T0, "open"), Waypoint(2.0, T1, "open")]),
                      render=False)
    assert len(rec.T_L_root) == 61                     # 2 s at 30 fps, both ends included
    np.testing.assert_allclose(rec.T_L_root[0], T0, atol=1e-6)
    assert np.linalg.norm(rec.T_L_root[-1][:3, 3] - T1[:3, 3]) < 0.005
    # world and L records agree through T_world_L
    T_wL = emb.T_world_L(None)
    np.testing.assert_allclose(rec.T_world_root, T_wL @ rec.T_L_root, atol=1e-9)
    assert rec.arm_q is None and rec.images == []


def test_grasp_point_matches_site():
    """frames.grasp_point_in_root == gripper_center site pose relative to grabette_root."""
    emb, sim, _ = _build(_T(R_DOWN, [0.1, 0.05, 0.25]))
    m, d = sim.model, sim.data
    mujoco.mj_forward(m, d)
    b, s = m.body("grabette_root").id, m.site(names.GRIPPER_CENTER).id
    T_w_root = _T(d.xmat[b].reshape(3, 3), d.xpos[b])
    T_w_site = _T(d.site_xmat[s].reshape(3, 3), d.site_xpos[s])
    np.testing.assert_allclose(np.linalg.inv(T_w_root) @ T_w_site, grasp_point_in_root(),
                               atol=1e-6)


def test_floating_grasp_lifts_cube():
    """Default-style pick of the 25 mm cube (ramped, torque-capped close), then a 0.10 m lift.

    The grasp geometry is the demo medoid fingertip pinch (Task 8b); see skills.py.
    """
    from grabette_simgen.skills import SceneState, default_style, pick
    start = _T(R_DOWN, [0.10, 0.0, 0.20])
    state = SceneState(poses={"cube": (*CUBE_XY, 0.0), "tray": (0.20, 0.30, 0.0)},
                       objects=dict(load_task(RED_CUBE).objects), T_L=start)
    wps = pick(state, "cube", default_style())
    at = wps[-1].T_L
    up = at.copy()
    up[2, 3] += 0.10
    plan = Plan([Waypoint(0.0, start, "open"), *wps,
                 Waypoint(wps[-1].t + 1.0, up, "hold"), Waypoint(wps[-1].t + 1.3, up, "hold")])
    emb, sim, idx = _build(start)
    rec = emb.execute(sim, plan, render=False)
    mujoco.mj_forward(sim.model, sim.data)
    assert grasped(sim.model, sim.data, idx, "cube")
    assert lifted(sim.model, sim.data, idx, "cube")
    # gripper qpos recorded raw: proximal closes negative, distal positive
    assert rec.grip_q.shape == (len(rec.T_L_root), 2)
    assert rec.grip_q[-1, 0] < -0.05 and rec.grip_q[-1, 1] > 0.05


def test_record_shapes():
    T0 = _T(R_DOWN, [0.10, 0.0, 0.20])
    T1 = _T(R_DOWN, [0.12, 0.0, 0.20])
    emb, sim, _ = _build(T0)
    rec = emb.execute(sim, Plan([Waypoint(0.0, T0, "open"), Waypoint(0.1, T1, "close")]),
                      render=True)
    n = len(rec.T_world_root)
    assert n == 4
    assert rec.T_L_root.shape == (n, 4, 4) and rec.grip_q.shape == (n, 2)
    assert len(rec.images) == n
    for img in rec.images:
        assert img.shape == (720, 960, 3) and img.dtype == np.uint8
    assert rec.fps == 30


def test_plan_sample_interpolates():
    from scipy.spatial.transform import Rotation
    R1 = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    plan = Plan([Waypoint(0.0, _T(np.eye(3), [0, 0, 0]), "open"),
                 Waypoint(2.0, _T(R1, [1, 0, 0]), "close")])
    T, g = plan.sample(1.0)
    np.testing.assert_allclose(T[:3, 3], [0.5, 0, 0])
    np.testing.assert_allclose(Rotation.from_matrix(T[:3, :3]).as_euler("xyz", degrees=True),
                               [0, 0, 45], atol=1e-9)
    assert g == "open"                                 # step function
    assert plan.sample(2.0)[1] == "close" and plan.sample(5.0)[1] == "close"
    np.testing.assert_allclose(plan.sample(-1.0)[0], np.eye(4))


def test_grip_torque_capped():
    """edit_spec caps both finger actuators at GRIP_TORQUE_CAP (scene XML untouched)."""
    from grabette_simgen.embodiments.floating import GRIP_TORQUE_CAP
    _, sim, _ = _build(_T(R_DOWN, [0.1, 0.0, 0.2]))
    m = sim.model
    for name in (names.PROXIMAL, names.DISTAL):
        a = m.actuator(name).id
        assert m.actuator_forcelimited[a]
        cap = GRIP_TORQUE_CAP[name]
        np.testing.assert_allclose(m.actuator_forcerange[a], [-cap, cap])


def test_close_is_ramped():
    """A "close" command reaches the closed limit only after CLOSE_RAMP_S (free air)."""
    from grabette_simgen.embodiments.floating import CLOSE_RAMP_S
    T0 = _T(R_DOWN, [0.10, 0.0, 0.25])
    emb, sim, _ = _build(T0)
    ctrl = []
    plan = Plan([Waypoint(0.0, T0, "open"), Waypoint(0.1, T0, "close"),
                 Waypoint(0.2, T0, "hold"), Waypoint(1.0, T0, "hold")])
    emb.execute(sim, plan, lambda k, s: ctrl.append(s.data.ctrl.copy()), render=False)
    ctrl = np.array(ctrl)
    closed = np.array([-np.pi / 2, np.pi / 2])
    k0 = 3                                            # first frame at t >= 0.1
    k_half = k0 + round(CLOSE_RAMP_S / 2 * 30)
    np.testing.assert_allclose(ctrl[k0], [0, 0], atol=1e-9)
    np.testing.assert_allclose(ctrl[k_half], closed / 2, atol=0.1)   # mid-ramp, "hold" keeps ramping
    np.testing.assert_allclose(ctrl[-1], closed, atol=1e-9)


def test_close_targets_waypoint_q():
    """A "close" waypoint with close_q_real ramps to that target (real -> sim), not the limits."""
    T0 = _T(R_DOWN, [0.10, 0.0, 0.25])
    emb, sim, _ = _build(T0)
    ctrl = []
    q_real = np.array([0.9, 0.7])
    plan = Plan([Waypoint(0.0, T0, "open"), Waypoint(0.1, T0, "close", close_q_real=q_real),
                 Waypoint(1.0, T0, "hold")])
    emb.execute(sim, plan, lambda k, s: ctrl.append(s.data.ctrl.copy()), render=False)
    np.testing.assert_allclose(ctrl[-1], [-0.9, 0.7], atol=1e-9)


def test_track_mode_follows_traj():
    """Free fingers (no object) follow a commanded grip_traj_real (the default style's,
    after a settle-long move from open as `pick` plans it) within 0.05 rad, with the
    embodiment's global lead TRACK_LEAD_S; "hold" afterwards keeps the last command."""
    from grabette_simgen.embodiments.floating import FPS
    from grabette_simgen.skills import default_style
    from grabette_simgen.writer import sim_grip_to_real
    T0 = _T(R_DOWN, [0.10, 0.0, 0.25])
    emb, sim, _ = _build(T0)
    traj = np.asarray(default_style().grip_traj_real)
    t0 = 0.4 - traj[0, 0]                              # plan time of the demo contact frame
    plan = Plan([Waypoint(0.0, T0, "track", q_real=np.zeros(2)),
                 *[Waypoint(t0 + t, T0, "track", q_real=np.array(q)) for t, *q in traj],
                 Waypoint(t0 + traj[-1, 0] + 0.5, T0, "hold")])
    q, ctrl = [], []
    emb.execute(sim, plan, lambda k, s: (q.append(sim_grip_to_real(s.get_joint_positions()[None])[0]),
                                         ctrl.append(s.data.ctrl.copy())), render=False)
    q = np.asarray(q)
    t = np.arange(len(q)) / FPS
    on = (t >= t0 + traj[0, 0]) & (t <= t0 + traj[-1, 0])
    want = np.stack([np.interp(t[on], t0 + traj[:, 0], traj[:, j]) for j in (1, 2)], axis=1)
    err = np.abs(q[on] - want).max()
    assert err < 0.05, f"max tracking error {err:.3f} rad"
    np.testing.assert_allclose(ctrl[-1], sim_grip_to_real(traj[-1:, 1:])[0], atol=1e-9)


@pytest.mark.parametrize("name", ["grabette_root"])
def test_floating_index_has_gripper(name):
    _, sim, idx = _build(_T(R_DOWN, [0.1, 0.0, 0.2]))
    assert sim.model.body(name).id in idx.gripper_bodies
    assert idx.finger_tip_geoms is not None
    assert "table" not in [sim.model.body(i).name for i in range(sim.model.nbody)]

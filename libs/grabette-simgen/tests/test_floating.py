from pathlib import Path

import mujoco
import numpy as np
import pytest

import grabette_simgen
from grabette_simgen.embodiments import get_embodiment
from grabette_simgen.frames import grasp_point_in_oak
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
    assert len(rec.T_L_oak) == 61                     # 2 s at 30 fps, both ends included
    np.testing.assert_allclose(rec.T_L_oak[0], T0, atol=1e-6)
    assert np.linalg.norm(rec.T_L_oak[-1][:3, 3] - T1[:3, 3]) < 0.005
    # world and L records agree through T_world_L
    T_wL = emb.T_world_L(None)
    np.testing.assert_allclose(rec.T_world_oak, T_wL @ rec.T_L_oak, atol=1e-9)
    assert rec.arm_q is None and rec.images == []


def test_grasp_point_matches_site():
    """frames.grasp_point_in_oak == gripper_center site pose relative to grabette_root."""
    emb, sim, _ = _build(_T(R_DOWN, [0.1, 0.05, 0.25]))
    m, d = sim.model, sim.data
    mujoco.mj_forward(m, d)
    b, s = m.body("grabette_root").id, m.site("gripper_center").id
    T_w_root = _T(d.xmat[b].reshape(3, 3), d.xpos[b])
    T_w_site = _T(d.site_xmat[s].reshape(3, 3), d.site_xpos[s])
    np.testing.assert_allclose(np.linalg.inv(T_w_root) @ T_w_site, grasp_point_in_oak(),
                               atol=1e-6)


def test_floating_grasp_lifts_cube():
    """Hand-written diagonal scoop grasp of the 25 mm cube.

    Deviations from the literal brief (see task-5 report): a straight-down grasp
    cannot work (the open finger tip reaches 6 cm below gripper_center, i.e.
    into the table) and gripper_center sits ON the thumb's inner face, so the
    cube centre is put 15 mm from it toward the finger (cube resting on the
    thumb). The gripper is tilted 70 deg off vertical, finger side down, and
    approaches along its finger axis, as collect_grasp_dataset.py does.
    """
    from scipy.spatial.transform import Rotation
    R = R_DOWN @ Rotation.from_euler("y", -70, degrees=True).as_matrix()
    grasp_in_oak = grasp_point_in_oak()[:3, 3] + [0.015, 0.0, 0.0]
    cube_c = np.array([*CUBE_XY, CUBE_HALF])

    at = _T(R, cube_c - R @ grasp_in_oak)
    pre = at.copy()
    pre[:3, 3] -= 0.06 * R[:, 2]            # 6 cm back along the finger axis
    above = pre.copy()
    above[2, 3] = at[2, 3] + 0.15           # start 0.15 m above the grasp pose
    up = at.copy()
    up[2, 3] += 0.10
    plan = Plan([
        Waypoint(0.0, above, "open"),
        Waypoint(1.0, pre, "open"),         # descend to the pre-grasp
        Waypoint(1.8, at, "open"),          # push in along the finger axis
        Waypoint(2.0, at, "close"),         # settle, then close
        Waypoint(2.5, at, "hold"),          # hold 0.5 s
        Waypoint(3.5, up, "hold"),          # lift 0.10 m
        Waypoint(3.8, up, "hold"),
    ])
    emb, sim, idx = _build(above)
    rec = emb.execute(sim, plan, render=False)
    mujoco.mj_forward(sim.model, sim.data)
    assert grasped(sim.model, sim.data, idx, "cube")
    assert lifted(sim.model, sim.data, idx, "cube")
    # gripper qpos recorded raw: proximal closes negative, distal positive
    assert rec.grip_q.shape == (len(rec.T_L_oak), 2)
    assert rec.grip_q[-1, 0] < -0.05 and rec.grip_q[-1, 1] > 0.05


def test_record_shapes():
    T0 = _T(R_DOWN, [0.10, 0.0, 0.20])
    T1 = _T(R_DOWN, [0.12, 0.0, 0.20])
    emb, sim, _ = _build(T0)
    rec = emb.execute(sim, Plan([Waypoint(0.0, T0, "open"), Waypoint(0.1, T1, "close")]),
                      render=True)
    n = len(rec.T_world_oak)
    assert n == 4
    assert rec.T_L_oak.shape == (n, 4, 4) and rec.grip_q.shape == (n, 2)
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


def test_simulation_from_model_matches_path_sim():
    """ModelSimulation mirrors Simulation.__init__ (guards against drift)."""
    from gripette_sim.simulation import Simulation

    from grabette_simgen.embodiments.base import ModelSimulation
    emb = get_embodiment("floating")
    ref = Simulation(emb.base_scene, arm_joint_names=[])
    sim = ModelSimulation(ref.model, arm_joint_names=[])
    assert set(vars(sim)) == set(vars(ref))
    assert sim.actuator_names == ref.actuator_names


@pytest.mark.parametrize("name", ["grabette_root"])
def test_floating_index_has_gripper(name):
    _, sim, idx = _build(_T(R_DOWN, [0.1, 0.0, 0.2]))
    assert sim.model.body(name).id in idx.gripper_bodies
    assert idx.finger_tip_geoms is not None
    assert "table" not in [sim.model.body(i).name for i in range(sim.model.nbody)]

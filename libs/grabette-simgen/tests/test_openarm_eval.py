"""OpenArm + Gripette eval (Task 19): frames, placement, same scene, IK path, failure
classification, CLI."""
import functools
from pathlib import Path

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import grabette_simgen
from grabette_simgen import simeval
from grabette_simgen.embodiments import get_embodiment
from openarm_gripette_model import names as arm_names

from grabette_simgen import names as sg_names
from grabette_simgen.embodiments.openarm import ArmPlacement
from grabette_simgen.frames import _T_pose_root, pose_from_root, pose_to_T
from grabette_simgen.grounding import load_grounding
from grabette_simgen.runner import sample_episode
from grabette_simgen.simeval_openarm import OpenArmEvalEnv, body_delta, delta_request, summary_extra
from grabette_simgen.spec import load_task

RED_CUBE = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"
PILOT_GP = Path("/home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/sim_data/pilot_v12_500_graspproj_chunkrel")
F = np.diag([1.0, -1.0, -1.0])
ROBOT_ROOT = arm_names.BASE_LINK
# The arm's gripper in P BEFORE #42 (032dd50: oak_l site . X, the task grounding's rig), from the
# S1 before-snapshot (scripts/model_update/before/geom.npz "arm/<frame>"): (t mm, rotvec deg).
BEFORE_ARM_IN_P = {
    sg_names.CAMERA_SITE: ([9.1884, -34.475, 10.7794], [-18.8352, 0.4347, 0.9656]),
    sg_names.GRIPPER_CENTER: ([11.8986, 57.7366, 71.7617], [71.0614, -69.2856, 68.9307]),
    sg_names.THUMB_TIP: ([-41.6164, 56.4769, 93.878], [0.7537, 46.3955, 1.2908]),
    # arm vs arm at q = 0 (the 4 deg distal-mount change of N2 is in the distal body's frame; its
    # tip in link7 at q = 0 moved 0.0016 mm: S1 gate)
    sg_names.FINGER_TIP: ([106.3505, 58.0341, 132.0276], [1.4033, -36.2671, 0.4665]),
}


@functools.lru_cache(maxsize=1)
def _ctx():
    spec = load_task(RED_CUBE)
    g = load_grounding(RED_CUBE, spec)
    # the nominal placement "t23" (the per-episode default is tested in test_arm_reach.py)
    return spec, g, get_embodiment("openarm", rig=g.rig, placement="t23"), get_embodiment("floating", rig=g.rig)


def _T(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def _rot_deg(A, B):
    return float(np.degrees(Rotation.from_matrix(A.T @ B).magnitude()))


def test_pose_frame_on_the_arm():
    """#42 S1: the arm's control frame IS the dataset pose frame P (no simgen-side transform).
    The arm's gripper seen from its control frame (`control_in_world`: r_dcam_left . the
    kinematics' offset) is the floating Grabette's seen from P: camera, gripper_center,
    thumb_tip within 0.05 mm / 0.01 deg (the Grabette / Gripette CAD agree to 0.03 mm, the
    Orbbec eye-height difference). finger_tip is not compared: the arm's distal part changed in
    the 2026-12-03 Gripette export (4 deg distal mount, N2), the Grabette's did not. And placo's
    control frame (kinematics.forward) = MuJoCo's control_in_world."""
    from grabette_simgen import names
    from grabette_simgen.embodiments.openarm import _arm_tools, control_in_world
    _, g, arm, _ = _ctx()
    assert not hasattr(arm, "X")                                    # no second offset anywhere
    kin, m, _ = _arm_tools()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    site = lambda n: _T(d.site_xmat[m.site(n).id].reshape(3, 3), d.site_xpos[m.site(n).id])  # noqa: E731
    T_wC = control_in_world(m, d)
    fm = mujoco.MjModel.from_xml_path(str(g.rig.scene_xml))
    fd = mujoco.MjData(fm)
    mujoco.mj_forward(fm, fd)
    root = fm.body(names.ROOT_BODY).id
    T_wP = _T(fd.xmat[root].reshape(3, 3), fd.xpos[root]) @ np.linalg.inv(_T_pose_root(*g.rig.pose_correction))
    fsite = lambda n: _T(fd.site_xmat[fm.site(n).id].reshape(3, 3), fd.site_xpos[fm.site(n).id])  # noqa: E731
    c = fm.camera(names.WRIST_CAMERA).id
    pairs = {"camera": (site(names.CAMERA_SITE), _T(fd.cam_xmat[c].reshape(3, 3) @ F, fd.cam_xpos[c]))}
    for n in (names.GRIPPER_CENTER, names.THUMB_TIP):
        pairs[n] = (site(n), fsite(n))
    for n, (Ta, Tf) in pairs.items():
        A, B = np.linalg.inv(T_wC) @ Ta, np.linalg.inv(T_wP) @ Tf
        assert np.linalg.norm(A[:3, 3] - B[:3, 3]) < 5e-5, n
        assert _rot_deg(A[:3, :3], B[:3, :3]) < 0.01, n
    # placo vs MuJoCo on the control frame, at q = 0 and one bent pose (base frame = world here)
    for q in (np.zeros(7), np.array([0.3, 0.2, -0.4, 1.2, 0.5, -0.3, 0.6])):
        from openarm_gripette_simu.kinematics import ARM_JOINT_NAMES
        for n, v in zip(ARM_JOINT_NAMES, q):
            d.qpos[m.joint(n).qposadr[0]] = v
        mujoco.mj_kinematics(m, d)
        base = m.body(ROBOT_ROOT).id
        T_BC = np.linalg.inv(_T(d.xmat[base].reshape(3, 3), d.xpos[base])) @ control_in_world(m, d)
        Tk = kin.forward(q)
        assert np.linalg.norm(Tk[:3, 3] - T_BC[:3, 3]) < 2e-5 and _rot_deg(Tk[:3, :3], T_BC[:3, :3]) < 0.01


def test_control_frame_option(caplog):
    """#42 S1 ruling: --control-frame "control"; the pre-#42 values are deprecated aliases with a
    warning (they drive the same frame now); anything else is refused."""
    from grabette_simgen.simeval_openarm import resolve_control_frame
    assert resolve_control_frame("control") == "control" and not caplog.records
    for old in ("oak_l", "pose"):
        assert resolve_control_frame(old) == "control"
    assert sum("deprecated" in r.getMessage() for r in caplog.records) == 2
    with pytest.raises(ValueError):
        resolve_control_frame("camera")


def test_dataset_pose_lands_where_it_did():
    """#42 S1 gate: a dataset pose of P puts the arm's wrist camera, gripper_center, thumb_tip and
    finger_tip at the same physical place as before the model update (032dd50: oak_l site . X,
    X found by matching the wrist cameras), pinned here from the S1 before-snapshot
    (scripts/model_update/before/geom.npz "arm/*", poses in P): within 0.05 mm / 0.01 deg.
    The pins are in the P of then (the 2026-11-28 hand-eye, OLD_P below); since the default P
    (2026-12-11; zero offset, the IR-left centre, since 2026-12-12) they are re-expressed in
    today's P: the physical places did not move, the frame they are read in did."""
    from grabette_simgen.embodiments.openarm import _arm_tools, control_in_world
    from openarm_gripette_model.control_frame import offset_matrix
    _, m, _ = _arm_tools()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    T_Pw = np.linalg.inv(control_in_world(m, d))
    # the 2026-11-28 hand-eye P in the 2026-12-10 r_dcam_left (as test_model_update), and today's P there
    OLD_P = _T(Rotation.from_rotvec(np.radians([-1.164, -0.593, -0.872])).as_matrix(),
               np.array([0.451, -3.579, -8.450]) * 1e-3)
    T_newP_oldP = np.linalg.inv(np.array(offset_matrix("r"))) @ OLD_P
    for n, (t_mm, rv_deg) in BEFORE_ARM_IN_P.items():
        s = m.site(n).id
        A = T_Pw @ _T(d.site_xmat[s].reshape(3, 3), d.site_xpos[s])
        B = T_newP_oldP @ _T(Rotation.from_rotvec(np.radians(rv_deg)).as_matrix(), np.array(t_mm) * 1e-3)
        assert np.linalg.norm(A[:3, 3] - B[:3, 3]) * 1e3 < 0.05, n
        assert _rot_deg(A[:3, :3], B[:3, :3]) < 0.01, n


def test_placement_round_trip():
    """dataset pose -> robot control frame -> dataset pose: the start pose of P, through the
    placement and the IK start joints, comes back within IK precision; the base is upright,
    the table at table_z below it."""
    spec, g, arm, _ = _ctx()
    from grabette_simgen.embodiments.openarm import TABLE_TOP_Z, _arm_tools
    kin, _, _ = _arm_tools()
    table_z = arm.table_z
    for seed in (simeval.EVAL_SEED0, simeval.EVAL_SEED0 + 1, 7):
        scene, _, _ = sample_episode(spec, g, seed, arm.rig)
        pl = arm.place(scene)
        assert pl.feasible
        T_wP_start = arm.T_world_L(scene) @ pose_from_root(scene.start_T_L, *arm.rig.pose_correction)
        T_wP = pl.T_world_base @ kin.forward(pl.q0)          # control frame = P
        assert np.linalg.norm(T_wP[:3, 3] - T_wP_start[:3, 3]) < 1e-3
        assert _rot_deg(T_wP[:3, :3], T_wP_start[:3, :3]) < 0.5
        np.testing.assert_allclose(pl.T_world_base[:3, 2], [0, 0, 1], atol=1e-9)
        assert pl.T_world_base[2, 3] == pytest.approx(TABLE_TOP_Z - table_z, abs=1e-9)


def test_named_placements():
    """Task 23: the default nominal placement is "t23"; "t19" keeps the previous one (table 0.34 m
    below the shoulder pitch axis, anchor (0.1375, -0.2) m, 15 deg); the base sits at the
    placement's table depth below the table top; unknown names are rejected."""
    from grabette_simgen.embodiments.openarm import (DEFAULT_PLACEMENT, PLACEMENTS, TABLE_TOP_Z,
                                                     OpenArmEmbodiment, _arm_tools)
    spec, g, arm, _ = _ctx()
    assert DEFAULT_PLACEMENT == "per_episode" and arm.placement_name == "t23"      # Task 24 default
    assert PLACEMENTS["t19"] == (0.34, 0.1375, -0.2, 15.0)
    assert set(PLACEMENTS) == {"t23", "t23_table034", "t19"} and PLACEMENTS["t23_table034"][0] == 0.34
    old = OpenArmEmbodiment(g.rig, placement="t19")
    assert old.nominal().table_z == pytest.approx(_arm_tools()[2] - 0.34)
    assert (old.nominal().x, old.nominal().y, old.nominal().psi_deg) == (0.1375, -0.2, 15.0)
    tb, x, y, psi = PLACEMENTS["t23"]
    n = arm.nominal()
    assert (n.x, n.y, n.psi_deg) == (x, y, psi) and n.table_z == pytest.approx(_arm_tools()[2] - tb)
    scene, _, _ = sample_episode(spec, g, simeval.EVAL_SEED0, arm.rig)
    for e in (arm, old):
        pl = e.place(scene)
        assert pl.feasible
        assert pl.T_world_base[2, 3] == pytest.approx(TABLE_TOP_Z - e.table_z, abs=1e-9)
    with pytest.raises(ValueError):
        OpenArmEmbodiment(g.rig, placement="nope")


def test_same_scene_as_floating():
    """A seed builds the floating eval's scene (objects, lights) and the wrist camera sits at
    the same pose relative to the pose frame (incl. the seed's mount jitter / rotation)."""
    spec, g, arm, flt = _ctx()
    c = simeval.Contract(None, None)
    seed = simeval.EVAL_SEED0
    ea, ef = OpenArmEvalEnv(spec, arm, g, c, render=False), simeval.SimEvalEnv(spec, flt, g, c, render=False)
    ea.reset(seed)
    ef.reset(seed)
    ma, mf = ea.sim.model, ef.sim.model
    for b in ("cube", "tray"):
        np.testing.assert_allclose(ma.body(b).pos, mf.body(b).pos, atol=1e-12)
        np.testing.assert_allclose(ma.body(b).quat, mf.body(b).quat, atol=1e-12)
    la = {ma.light(i).name: ma.light_pos[i] for i in range(ma.nlight) if ma.light(i).name}
    lf = {mf.light(i).name: mf.light_pos[i] for i in range(mf.nlight) if mf.light(i).name}
    rig = [k for k in lf if k not in ("main_light",) and mf.light_active[mf.light(k).id]]   # the light rig
    assert rig and set(rig) <= set(la)
    for k in rig:
        np.testing.assert_allclose(la[k], lf[k], atol=1e-12)

    def cam_in_P(env, T_wP):
        d, cid = env.sim.data, env.sim.model.camera(sg_names.WRIST_CAMERA).id
        return np.linalg.inv(T_wP) @ _T(d.cam_xmat[cid].reshape(3, 3), d.cam_xpos[cid])
    A = cam_in_P(ea, ea._T_world_control())
    B = cam_in_P(ef, simeval.pose_from_root(ef._T_world_root(), ef.off, ef.rv))
    # #42 S1: the arm's P is the kinematics' (control_frame.py, rounded to 0.001 mm / deg), the
    # floating one the rig correction's: 0.0005 mm / 0.0006 deg apart (was 1e-6 / 1e-5 when X was
    # fitted by matching these cameras). Since P = the IR-left centre (2026-12-12) each P is its
    # own model's eye: 0.028 mm apart, the CAD eye-height gap Grabette vs Gripette, previously
    # absorbed by the shared 2026-11-28 hand-eye; hence 5e-5 m (was 5e-6).
    assert np.linalg.norm(A[:3, 3] - B[:3, 3]) < 5e-5 and _rot_deg(A[:3, :3], B[:3, :3]) < 0.001
    # the start: the arm's anchor within 1 mm / 1 deg of the floating one (both settle)
    T = np.linalg.inv(ef.T_wP0) @ ea.T_wP0
    assert np.linalg.norm(T[:3, 3]) < 1e-3 and _rot_deg(np.eye(3), T[:3, :3]) < 1.0
    ea.close()
    ef.close()


def test_body_delta_is_chunk_relative_deltas():
    """The client's delta = grabette_chunkrel.ChunkRelativeDeltas within a chunk (the reference
    cancels), and its 6D form decodes to the same rotation on the server side."""
    from grabette_chunkrel.chunk_relative import ChunkRelativeDeltas, from_chunk_relative
    from gripette_core.rotation import rotation_6d_to_matrix
    rng = np.random.default_rng(1)
    rel = np.zeros((6, 8))
    rel[:, :3] = np.cumsum(rng.normal(scale=0.01, size=(6, 3)), axis=0)
    rel[:, 3:6] = np.cumsum(rng.normal(scale=0.05, size=(6, 3)), axis=0)
    ref = np.concatenate([rng.normal(scale=0.1, size=3), Rotation.random(random_state=rng).as_rotvec()])
    ab = from_chunk_relative(rel, ref)
    crd = ChunkRelativeDeltas()
    prev = ref
    for i in range(len(rel)):
        dp, dr6, _ = crd.step(rel[i])
        dT = body_delta(prev, ab[i, :6])
        prev = ab[i, :6]
        np.testing.assert_allclose(dT[:3, 3], dp, atol=1e-6)
        req = delta_request(dT)
        np.testing.assert_allclose(req.dr6d, dr6, atol=1e-6)
        np.testing.assert_allclose(rotation_6d_to_matrix(np.array(req.dr6d)), dT[:3, :3], atol=1e-6)


class _KinematicArm:
    """ArmInterface whose joints are exactly the last command (no physics)."""

    def __init__(self, q):
        self.q = np.array(q, float)

    def get_positions(self):
        return self.q.copy()

    def send_command_rad(self, q):
        self.q = np.array(q, float)

    def set_torque(self, enable):
        pass


@pytest.mark.skipif(not PILOT_GP.is_dir(), reason="pilot conversion absent")
@pytest.mark.parametrize("control_frame", ["control", "oak_l", "pose"])
def test_ik_path_on_recorded_poses(control_frame):
    """A recorded episode's actions through the real server (gripette_core ArmServicer, the
    real IK settings) on a kinematic arm: the integrator target, mapped back to the dataset
    frame, is the recorded pose (re-anchored) within 1 mm / 0.2 deg (dataset pose -> control
    frame -> dataset pose). The control frame IS P since #42: the deltas go through unchanged,
    and the deprecated pre-#42 values ("oak_l", "pose") drive that same frame."""
    from gripette_core.arm_service import ArmServicer
    from gripette_core.rotation import rotation_6d_to_matrix
    spec, g, arm, _ = _ctx()
    seeds, acts = simeval.dataset_episodes(PILOT_GP)
    scene, _, _ = sample_episode(spec, g, seeds[0], arm.rig)
    pl = arm.place(scene)
    env = OpenArmEvalEnv(spec, arm, g, simeval.dataset_contract(PILOT_GP), render=False,
                         control_frame=control_frame)
    fake = _KinematicArm(pl.q0)
    srv = ArmServicer(fake, env._kin, pl.q0, 0.0, max_target_lead_mm=80.0)
    srv.stop()
    srv._latest_target_joints = pl.q0.copy()
    srv._sync_target_from_robot()
    T0 = _T(rotation_6d_to_matrix(srv._target_r6d), srv._target_pos)
    A = acts[0][:120, :6]
    T_A0i = np.linalg.inv(pose_to_T(A[0, :3], A[0, 3:]))
    for k in range(1, len(A)):
        dP = body_delta(A[k - 1], A[k])
        dC = dP
        assert srv.SendCartesianDelta(delta_request(dC), None).success
        fake.q = srv._latest_target_joints.copy()
        T = _T(rotation_6d_to_matrix(srv._target_r6d), srv._target_pos)
        rel = T_A0i @ pose_to_T(A[k, :3], A[k, 3:])
        want = T0 @ rel
        assert np.linalg.norm(T[:3, 3] - want[:3, 3]) < 1e-3, k
        assert _rot_deg(T[:3, :3], want[:3, :3]) < 0.2, k


def test_failure_classification(monkeypatch):
    """arm_frozen (the server's IK-jump latch) ends the episode; an infeasible start is
    excluded and listed; the summary splits failures into kinematic / physics by arm flags."""
    spec, g, arm, _ = _ctx()
    env = OpenArmEvalEnv(spec, arm, g, simeval.Contract(None, None), render=False)
    env.reset(simeval.EVAL_SEED0)
    from gripette_core.proto import arm_pb2
    monkeypatch.setattr(env.srv, "SendCartesianDelta",
                        lambda req, ctx: arm_pb2.ArmCommandResponse(success=False, error="motion frozen (latch)"))
    _, done, info = env.step(np.concatenate([env.cmd_pose, [0.0, 0.0]]))
    assert done and info["reason"] == "arm_frozen" and "frozen" in env.arm_flags()
    env.close()

    class Agent:
        n_inferences = 0

        def reset(self, seed):
            pass
    monkeypatch.setattr(arm, "place", lambda scene, T=None: ArmPlacement(None, None, None, None, {"pos": 3}))
    res, _ = simeval.run_episode(env, Agent(), simeval.EVAL_SEED0)
    assert res["reason"] == "start_infeasible" and res["arm"]["placement"]["reasons"] == {"pos": 3}

    def r(seed, ok, flags, reason=None, corrected=False):
        return {"seed": seed, "success": ok, "reason": reason, "time_s": 5.0, "wall_s": 1.0,
                "table_contact": {"frames": 0, "max_depth_mm": 0.0, "first_s": None},
                "track_pos_mm": {"p50": 1, "p95": 2, "max": 3}, "track_rot_deg": {"p50": 1, "p95": 2, "max": 3},
                "arm": {"control_frame": "control", "flags": flags,
                        "placement": {"feasible": reason != "start_infeasible", "corrected": corrected},
                        "ctrl_track_pos_mm": {"p50": 1, "p95": 2}, "ctrl_track_rot_deg": {"p50": 1, "p95": 2},
                        "cmd_divergence": {"max_mm": 0.0}, "pedestal_min_clearance_mm": 20.0}}
    results = [r(1, True, ["driver_clip"]), r(2, False, ["unreachable"], "timeout:not_lifted:cube"),
               r(3, False, ["ik_limit"], "timeout:not_lifted:cube", corrected=True),
               r(4, False, ["frozen"], "arm_frozen"), r(5, False, [], "start_infeasible")]
    s = simeval.summarize(results)
    assert s["episodes"] == 4 and s["infeasible_start_seeds"] == [5]
    a = summary_extra(results)["arm"]
    assert a["failure_class"] == {"kinematic": 2, "physics": 1}      # ik_limit alone: informational
    assert a["flags_failed_episodes"] == {"unreachable": 1, "ik_limit": 1, "frozen": 1}
    assert a["flags_all_episodes"] == {"driver_clip": 1, "unreachable": 1, "ik_limit": 1, "frozen": 1}
    assert a["corrected_seeds"] == [3] and a["placed_seeds"] == 4 and a["infeasible_start_seeds"] == [5]


def test_collision_gate_in_eval(monkeypatch):
    """Task 25: the gate runs on the measured joints each frame. A near miss (closer than the
    margin) is recorded and does not end the episode; a self / body interpenetration ends it as
    `arm_collision` (a kinematic failure)."""
    from openarm_gripette_simu.collision_gate import Gap
    spec, g, arm, _ = _ctx()
    env = OpenArmEvalEnv(spec, arm, g, simeval.Contract(None, None), render=False)
    env.reset(simeval.EVAL_SEED0)
    assert env._gate.table_z == pytest.approx(arm.table_z)
    hold = np.concatenate([env.cmd_pose, [0.0, 0.0]])
    _, done, info = env.step(hold)
    assert not done and info["reason"] is None
    near = {"self": Gap(0.004, "self", (arm_names.link("r", "link5"), arm_names.link("r", "link7"))), "table": Gap(0.008, "table", ("x", "y"))}
    monkeypatch.setattr(env._gate, "gaps", lambda q, f: near)
    _, done, info = env.step(hold)
    st = env.stats()["arm"]["gate"]
    assert not done and info["reason"] is None and "gate" in env.arm_flags()
    assert st["violation_frames"] == {"self": 1, "table": 1} and st["min_gap_mm"] == pytest.approx(4.0)
    assert st["collision"] is None
    monkeypatch.setattr(env._gate, "gaps", lambda q, f: {"body": Gap(-0.002, "body", (arm_names.BASE_LINK, arm_names.link("r", "link2")))})
    _, done, info = env.step(hold)              # the hulls overlap but the meshes do not: no collision
    assert not done and info["reason"] is None and env.stats()["arm"]["gate"]["collision"] is None
    monkeypatch.setattr(env._gate, "mesh_distance", lambda pair: 0.0)
    _, done, info = env.step(hold)
    assert done and info["reason"] == "arm_collision" and "arm_collision" in env.arm_flags()
    assert env.stats()["arm"]["gate"]["collision"]["pair"] == [arm_names.BASE_LINK, arm_names.link("r", "link2")]
    env.close()


def test_eval_server_gate_limits_and_interp(monkeypatch):
    """The eval's server is the real one: the collision gate on its IK solutions (no table: the real
    server does not know its height; the per-frame check still reports the table; a refusal is counted as rejects["gate"], the episode goes on, the arm holds),
    IK limited to the driver's limits exactly as the demos' placement search (arm_reach), and the
    interpolator recorded in the episode stats and the summary."""
    from grabette_simgen.arm_reach import driver_kinematics_kw
    spec, g, arm, _ = _ctx()
    env = OpenArmEvalEnv(spec, arm, g, simeval.Contract(None, None), render=False, interp_mode="ff2")
    assert env._kin.spec.joint_limits == driver_kinematics_kw()["joint_limits"]
    env.reset(simeval.EVAL_SEED0)
    assert env.srv._joint_gate is not None and env._srv_gate.table_z is None
    assert env._gate.table_z == pytest.approx(arm.table_z)
    assert env._srv_gate.margin == env._gate.margin
    assert env.srv._joint_gate(env.srv._latest_target_joints) is None      # the start pose is clear
    hold = np.concatenate([env.cmd_pose, [0.0, 0.0]])
    q_held = env.srv._latest_target_joints.copy()
    monkeypatch.setattr(env.srv, "_joint_gate", lambda q, held: "body collision 3.0 mm < 10 mm: base_link / r_link7")
    _, done, info = env.step(hold)
    assert not done and info["reason"] is None
    np.testing.assert_array_equal(env.srv._latest_target_joints, q_held)
    st = env.stats()["arm"]
    assert st["rejects"]["gate"] == 1 and "rejected" in st["flags"]
    assert st["interp_mode"] == "ff2"
    assert summary_extra([{**env.stats(), "seed": 1, "success": False, "reason": "timeout:x"}])["arm"]["interp_mode"] == "ff2"
    # refused without a break for 1 s of sim time: the server latches, the episode ends "arm_blocked"
    # (not the IK-jump "arm_frozen")
    assert env.srv._gate_latch_s == 1.0
    for k in range(60):
        _, done, info = env.step(hold)
        if done:
            break
    assert done and info["reason"] == "arm_blocked" and not env.frozen
    assert 29 <= k + 1 <= 32                                 # ~1 s at 30 fps after the first refusal
    st = env.stats()["arm"]
    assert st["blocked"] and "blocked" in st["flags"] and not st["frozen"]
    env.close()


@pytest.mark.skipif(not PILOT_GP.is_dir(), reason="pilot conversion absent")
def test_cli_eval_openarm(tmp_path):
    """`simgen eval --embodiment openarm` runs a replay through the arm env and writes the arm
    summary; the default embodiment stays floating."""
    import json

    from click.testing import CliRunner

    from grabette_simgen.cli import main
    h = CliRunner().invoke(main, ["eval", "--help"])
    assert "openarm" in h.output and "[default: floating]" in h.output and "--placement" in h.output
    flat = " ".join(h.output.split())
    assert "[per_episode|t23|t23_table034|t19]" in flat and "[default: per_episode]" in flat
    out = tmp_path / "ev"
    r = CliRunner().invoke(main, ["eval", str(RED_CUBE), "--replay", str(PILOT_GP), "--episodes", "1",
                                  "--embodiment", "openarm", "--out", str(out)])
    assert r.exit_code == 0, r.output
    s = json.loads((out / "summary.json").read_text())
    assert s["episodes"] == 1 and s["arm"]["control_frame"] == "control" and s["arm"]["placed_seeds"] == 1
    assert s["arm"]["nominal_placement"] == "per_episode"
    ep = json.loads(next((out / "episodes").glob("*.json")).read_text())
    assert {"rejects", "cmd_divergence", "ctrl_track_pos_mm", "flags"} <= set(ep["arm"])

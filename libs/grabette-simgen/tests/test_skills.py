from pathlib import Path

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import grabette_simgen
from grabette_simgen.rig import default_rig
from grabette_simgen.grounding import Grounding
from grabette_simgen.registry import SKILLS
from grabette_simgen.skills import (REACH_KNOTS, TABLE_CLEARANCE, Plan, SceneState, Waypoint, _seg_time,
                                    default_style, pick, place)
from grabette_simgen.spec import load_task
from grabette_simgen.writer import sim_grip_to_real

RED_CUBE = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"
CUBE_HALF = 0.0125
CLEAN = Path("/home/steve/grabette-work/put_red_cube_green_box/pipeline/clean")   # as test_replay
# pick waypoints (Task 10e): the reach's REACH_KNOTS - 1 knots, the last one the pre-grasp,
# then the grasp
IPRE, IGRASP = REACH_KNOTS - 2, REACH_KNOTS - 1


def _state(cube=(0.20, 0.05, 0.3), tray=(0.25, 0.22, -0.2)):
    spec = load_task(RED_CUBE)
    start = np.eye(4)
    start[2, 3] = 0.25
    return SceneState(poses={"cube": cube, "tray": tray}, objects=dict(spec.objects),
                      T_L=start, t=0.0)


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _heading(T):
    """Yaw of the gripper's approach axis (root z) projected on the table."""
    z = T[:3, 2]
    return np.arctan2(z[1], z[0])


def _obj_yaw(T, style):
    """Object-frame yaw the grasp at T was built in: its heading minus the style's own
    heading in the object frame (not 0 since the object yaw is the measured cube yaw,
    Task 10a-fix, rather than the grasp heading)."""
    return _heading(T) - _heading(np.asarray(style.grasp_T_obj))


def _T_L_obj(x, y, yaw):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = _rz(yaw), [x, y, CUBE_HALF]
    return T


def test_skills_registered():
    assert SKILLS["pick"] is pick and SKILLS["place"] is place


def _under_root(m, b, root):
    while b > 0 and b != root:
        b = int(m.body_parentid[b])
    return b == root


def _lowest_pad_z(T, q_sim, scene_xml=None):
    """Lowest z in L of ALL the gripper's mesh geoms (visual included), root at T."""
    m = mujoco.MjModel.from_xml_path(str(scene_xml or default_rig().scene_xml))
    d = mujoco.MjData(m)
    d.qpos[m.joint("proximal").qposadr[0]], d.qpos[m.joint("distal").qposadr[0]] = q_sim
    mujoco.mj_kinematics(m, d)
    root = m.body("grabette_root").id
    T_w_root = np.eye(4)
    T_w_root[:3, :3], T_w_root[:3, 3] = d.xmat[root].reshape(3, 3), d.xpos[root]
    zs = []
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or not _under_root(m, m.geom_bodyid[g], root):
            continue
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        vw = d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T
        vL = (T @ np.linalg.inv(T_w_root) @ np.c_[vw, np.ones(len(vw))].T)[:3].T
        zs.append(vL[:, 2].min())
    return min(zs)


def _check_grasp_pose(T, expected, style, scene_xml=None):
    """T == expected (x, y, rotation), z the same or raised exactly enough to keep every
    gripper mesh vertex TABLE_CLEARANCE above the table (never lower). Returns the raise (m)."""
    np.testing.assert_allclose(T[:3, :3], expected[:3, :3], atol=1e-6)
    np.testing.assert_allclose(T[:2, 3], expected[:2, 3], atol=1e-6)
    dz = T[2, 3] - expected[2, 3]
    assert dz >= -1e-9
    if dz > 1e-6:
        q_sim = sim_grip_to_real(np.asarray(style.grasp_q_real)[None])[0]
        low = min(_lowest_pad_z(T, [0.0, 0.0], scene_xml), _lowest_pad_z(T, q_sim, scene_xml))
        assert abs(low - TABLE_CLEARANCE) < 1e-4
    return dz


@pytest.mark.parametrize("yaw", [0.0, 0.3, -0.7, 1.4, 3.0])
def test_pick_uses_grasp_T_obj(yaw):
    """Last pick waypoint: root = T_L_obj(psi) @ grasp_T_obj, psi = the cube yaw modulo
    its 90 deg symmetry closest to the style demo's object yaw; only raised, if at all,
    to keep the gripper above the table. The fingers follow grip_traj_real ("track")."""
    state = _state(cube=(0.20, 0.05, yaw))
    style = default_style()
    wps = pick(state, "cube", style)
    assert wps[0].t > state.t and all(a.t < b.t for a, b in zip(wps, wps[1:]))
    last = wps[-1].T_L
    psi = _obj_yaw(last, style)
    k = (psi - yaw) / (np.pi / 2)
    assert abs(k - round(k)) < 1e-6
    assert abs(psi - style.obj_yaw_demo) <= np.pi / 4 + 1e-9
    _check_grasp_pose(last, _T_L_obj(0.20, 0.05, psi) @ style.grasp_T_obj, style)
    # track waypoints: open (0) on arrival, then the demo angles at their demo times,
    # all at the grasp pose
    track = [w for w in wps if w.grip == "track"]
    traj = np.asarray(style.grip_traj_real)
    assert len(track) == len(traj) + 1 and not any(w.grip == "close" for w in wps)
    np.testing.assert_allclose(track[0].q_real, [0.0, 0.0])
    np.testing.assert_allclose([w.q_real for w in track[1:]], traj[:, 1:])
    np.testing.assert_allclose(np.diff([w.t for w in track[1:]]), np.diff(traj[:, 0]), atol=1e-9)
    assert track[1].t - track[0].t == pytest.approx(style.settle_s)
    for w in track:
        np.testing.assert_allclose(w.T_L, last, atol=1e-12)


def test_grasp_heading_snap_follows_demo():
    """The cube's 90 deg symmetry is resolved toward the demo's object yaw, not toward 0:
    demo yaw -40 deg, cube at +40 deg -> object frame at -50 deg (the old rule took +40,
    turning the grasp 90 deg away from the demo heading)."""
    style = default_style()
    style.obj_yaw_demo = np.radians(-40.0)
    wps = pick(_state(cube=(0.20, 0.05, np.radians(40.0))), "cube", style)
    psi = _obj_yaw(wps[-1].T_L, style)
    assert np.degrees(psi) == pytest.approx(-50.0, abs=1e-6)


def test_grasp_pose_reproduces_demo():
    """10 grounded episodes: the skill's grasp pose with the episode's own style and scene
    is the real root pose at its finger contact frame (grounding.root_poses_L) within 1 mm / 0.5
    deg, except for the table-clearance raise (z only, exactly to TABLE_CLEARANCE)."""
    from grabette_simgen.grounding import load_grounding, root_poses_L
    from grabette_simgen.replay import _clean, evenly_spaced, scene_from_episode
    from grabette_simgen.sampling import episode_style
    if not CLEAN.is_dir():
        pytest.skip("red-cube clean data absent")
    spec = load_task(RED_CUBE)
    g = load_grounding(RED_CUBE, spec, pool=False)
    actions, _ = _clean(CLEAN)
    rig = g.rig
    raised = 0
    for i in evenly_spaced(len(g.episodes), 10):
        e = g.episodes[i]
        T_real = root_poses_L(actions[e["episode"]], np.asarray(e["start_T_L"]),
                              *rig.pose_correction)[e["grip_contact_frame"]]
        scene = scene_from_episode(spec, e, rig)
        state = SceneState(poses=dict(scene.poses), objects=dict(spec.objects),
                           T_L=scene.start_T_L, scene_xml=rig.scene_xml)
        T = pick(state, "cube", episode_style(e))[-1].T_L
        ang = np.degrees(np.linalg.norm(Rotation.from_matrix(T[:3, :3].T @ T_real[:3, :3]).as_rotvec()))
        assert ang < 0.5, f"episode {e['episode']}: {ang:.3f} deg"
        assert np.linalg.norm(T[:2, 3] - T_real[:2, 3]) < 1e-3, f"episode {e['episode']}"
        dz = T[2, 3] - T_real[2, 3]
        if abs(dz) >= 1e-3:                       # only the clearance raise may move it
            _check_grasp_pose(T, T_real, episode_style(e), rig.scene_xml)
            raised += 1
    assert raised < 10                            # most demo grasps are reproduced as is


def test_pick_approaches_along_approach_dir():
    """The pre-grasp sits pregrasp_dist back along the (re-yawed) approach direction."""
    yaw = 0.4
    state = _state(cube=(0.20, 0.05, yaw))
    style = default_style()
    wps = pick(state, "cube", style)
    psi = _obj_yaw(wps[-1].T_L, style)
    a = _rz(psi) @ np.asarray(style.approach_dir_L)
    d = wps[IGRASP].T_L[:3, 3] - wps[IPRE].T_L[:3, 3]
    np.testing.assert_allclose(d, style.pregrasp_dist * a / np.linalg.norm(a), atol=1e-9)


def test_phase_timing_slows_moves_only():
    """approach_s stretches the pick approach to the demo duration; never speeds it up."""
    state = _state()
    nominal = pick(state, "cube", default_style())
    t_arrive = nominal[IGRASP].t
    slow = default_style()
    slow.approach_s = t_arrive + 2.0
    wps = pick(state, "cube", slow)
    assert wps[IGRASP].t == pytest.approx(t_arrive + 2.0)
    assert wps[IPRE].t / wps[IGRASP].t == pytest.approx(nominal[IPRE].t / t_arrive)   # uniform
    np.testing.assert_allclose(wps[-1].t - wps[IGRASP].t, nominal[-1].t - t_arrive)  # pauses kept
    fast = default_style()
    fast.approach_s = 0.1
    assert [w.t for w in pick(state, "cube", fast)] == [w.t for w in nominal]


def test_pick_reach_follows_profiles():
    """The reach knots follow (reach_trans, reach_rot): knot k at tau_k x the reach
    duration, position lerp(start, pre-grasp, p_k), rotation slerp(start, pre-grasp, r_k);
    the reach still ends at the pre-grasp, then the push in to the grasp."""
    state = _state()
    start = state.T_L.copy()
    start[:3, :3] = Rotation.from_euler("xyz", [170, 10, -30], degrees=True).as_matrix()
    state.T_L = start
    style = default_style()
    tau = np.linspace(0.0, 1.0, REACH_KNOTS)
    style.reach_rot = np.minimum(1.0, tau / 0.3)               # turn early
    style.reach_trans = tau ** 2                               # translate late
    wps = pick(state, "cube", style)
    linear = pick(state, "cube", default_style())
    T_pre, T_grasp = linear[IPRE].T_L, linear[IGRASP].T_L        # same poses, linear reach
    np.testing.assert_allclose(wps[IPRE].T_L, T_pre, atol=1e-12)
    np.testing.assert_allclose(wps[IGRASP].T_L, T_grasp, atol=1e-12)
    assert wps[IGRASP].grip == "track" and all(w.grip == "open" for w in wps[:IGRASP])
    dur = _seg_time(start, T_pre, style)
    ang0 = np.linalg.norm(Rotation.from_matrix(start[:3, :3].T @ T_pre[:3, :3]).as_rotvec())
    for k in range(1, REACH_KNOTS):
        w = wps[k - 1]
        assert w.t == pytest.approx(tau[k] * dur)
        p = (w.T_L[:3, 3] - start[:3, 3]) @ (T_pre[:3, 3] - start[:3, 3]) / np.sum(
            (T_pre[:3, 3] - start[:3, 3]) ** 2)
        assert p == pytest.approx(style.reach_trans[k], abs=1e-9)
        r = np.linalg.norm(Rotation.from_matrix(start[:3, :3].T @ w.T_L[:3, :3]).as_rotvec()) / ang0
        assert r == pytest.approx(style.reach_rot[k], abs=1e-9)
    # with linear profiles the knots lie on the single-segment lerp + slerp
    for w in linear[:IPRE]:
        T, _ = Plan([Waypoint(0.0, start, "open"), linear[IPRE]]).sample(w.t)
        np.testing.assert_allclose(w.T_L, T, atol=1e-9)


def test_pick_reach_demo_timing():
    """Demo reach timing (Task 10e fix 1): the start pose is held reach_idle_s, the knots
    run over reach_motion_s, the push takes push_s; approach_s is not used; then settle_s
    and the track window as before."""
    state = _state()
    linear = pick(state, "cube", default_style())
    motion = linear[IPRE].t + 0.5                              # slower than the segment time
    style = default_style()
    style.reach_idle_s, style.reach_motion_s, style.push_s = 0.7, motion, 0.9
    style.approach_s = 50.0                                    # ignored with demo timing
    wps = pick(state, "cube", style)
    assert len(wps) == len(linear) + 1
    np.testing.assert_allclose(wps[0].T_L, state.T_L, atol=1e-12)            # the wait
    assert wps[0].t == pytest.approx(0.7) and wps[0].grip == "open"
    tau = np.linspace(0.0, 1.0, REACH_KNOTS)
    for k in range(1, REACH_KNOTS):
        assert wps[k].t == pytest.approx(0.7 + motion * tau[k])
    np.testing.assert_allclose(wps[IPRE + 1].T_L, linear[IPRE].T_L, atol=1e-12)   # pre-grasp
    np.testing.assert_allclose(wps[IGRASP + 1].T_L, linear[IGRASP].T_L, atol=1e-12)  # grasp
    assert wps[IGRASP + 1].t == pytest.approx(0.7 + motion + 0.9)
    # settle + track unchanged relative to the grasp arrival
    np.testing.assert_allclose(np.subtract([w.t for w in wps[IGRASP + 1:]], wps[IGRASP + 1].t),
                               np.subtract([w.t for w in linear[IGRASP:]], linear[IGRASP].t), atol=1e-9)


def test_pick_reach_motion_floored_at_segment_time():
    """A demo motion time far too short for this scene's start -> pre-grasp distance and
    angle (style and scene drawn independently) is slowed to the segment time."""
    state = _state()
    linear = pick(state, "cube", default_style())
    rule = linear[IPRE].t - state.t                            # start -> pre-grasp segment time
    style = default_style()
    style.reach_idle_s, style.reach_motion_s, style.push_s = 0.3, 0.05, 0.0
    wps = pick(state, "cube", style)
    assert rule > 10 * 0.05
    tau = np.linspace(0.0, 1.0, REACH_KNOTS)
    for k in range(1, REACH_KNOTS):
        assert wps[k].t == pytest.approx(0.3 + rule * tau[k])


def test_pick_push_floored_at_segment_time():
    """A demo push faster than the segment-time rule (speed, MIN_SEGMENT_S) is slowed to it."""
    state = _state()
    linear = pick(state, "cube", default_style())
    rule = linear[IGRASP].t - linear[IPRE].t                   # the push segment time
    style = default_style()
    style.reach_idle_s, style.reach_motion_s, style.push_s = 0.0, 1.0, 0.01
    wps = pick(state, "cube", style)
    assert wps[IGRASP].t - wps[IPRE].t == pytest.approx(rule)
    assert rule >= 0.2                                         # MIN_SEGMENT_S at least


def test_pick_reach_knots_clear_the_table():
    """A reach that translates before it turns (as episode 24's demo) would carry the
    unturned open gripper into the table: those knots are raised (z only) to
    TABLE_CLEARANCE, as the grasp is; the others are unchanged."""
    from scipy.spatial.transform import Slerp
    from grabette_simgen.skills import gripper_R, table_points_in_root
    state = _state()
    start = np.eye(4)
    start[:3, :3], start[2, 3] = gripper_R(np.pi, np.radians(150.0)), 0.2
    state.T_L = start
    style = default_style()
    tau = np.linspace(0.0, 1.0, REACH_KNOTS)
    style.reach_trans, style.reach_rot = np.minimum(1.0, tau / 0.3), tau ** 3
    wps = pick(state, "cube", style)
    P = table_points_in_root(0.0, 0.0, None)
    T_pre = wps[IPRE].T_L
    slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([start[:3, :3], T_pre[:3, :3]])))
    raised = 0
    for k in range(1, REACH_KNOTS - 1):
        R = slerp(style.reach_rot[k]).as_matrix()
        x = (1 - style.reach_trans[k]) * start[:3, 3] + style.reach_trans[k] * T_pre[:3, 3]
        low = float((x + P @ R.T)[:, 2].min())
        T = wps[k - 1].T_L
        np.testing.assert_allclose(T[:3, :3], R, atol=1e-9)
        np.testing.assert_allclose(T[:2, 3], x[:2], atol=1e-12)
        assert T[2, 3] - x[2] == pytest.approx(max(0.0, TABLE_CLEARANCE - low), abs=1e-12)
        assert float((T[:3, 3] + P @ R.T)[:, 2].min()) >= TABLE_CLEARANCE - 1e-9
        raised += low < TABLE_CLEARANCE
    assert raised > 0                                       # the case is exercised


def test_default_style_is_grounding_medoid():
    """default_style() == the medoid episode of the red-cube grounding (one real grasp)."""
    g = Grounding.from_json(RED_CUBE / "grounding.json")
    E = g.episodes
    X = np.array([[e["grasp_tilt_deg"], *e["grasp_q_real"]] for e in E])
    d = np.linalg.norm((X - np.median(X, axis=0)) / X.std(axis=0), axis=1)
    e = E[int(np.argmin(d))]
    style = default_style()
    yaw = e["object_pose_L"][2]
    np.testing.assert_allclose(style.grasp_T_obj, e["grasp_T_obj"], atol=1e-6)
    assert style.obj_yaw_demo == pytest.approx(yaw, abs=1e-9)
    np.testing.assert_allclose(style.grip_traj_real, e["grip_traj_real"], atol=1e-6)
    np.testing.assert_allclose(style.grasp_q_real, e["grasp_q_real"], atol=1e-6)
    np.testing.assert_allclose(style.approach_dir_L, _rz(-yaw) @ np.array(e["approach_dir_L"]),
                               atol=1e-6)
    assert abs(style.pregrasp_dist - e["pregrasp_dist"]) < 1e-6
    tilt = np.degrees(np.arccos(-style.grasp_T_obj[2, 2]))
    assert 45 < tilt < 62                          # demo p10-p90: 46.5-60.3 deg


def test_place_releases_above_target():
    """At the release waypoint the held cube sits over the tray centre, place_release_h above its floor."""
    state = _state()
    style = default_style()
    picked = pick(state, "cube", style)
    T_grasp = picked[-1].T_L
    state.T_L, state.t = T_grasp, picked[-1].t
    wps = place(state, "cube", "tray", style)
    assert wps[0].t > state.t and all(a.t < b.t for a, b in zip(wps, wps[1:]))
    release = next(w for w in wps if w.grip == "open")
    # the cube moves rigidly with the gripper (held pose unchanged)
    cube_pick = np.array([0.20, 0.05, CUBE_HALF])
    cube_now = cube_pick + (release.T_L[:3, 3] - T_grasp[:3, 3])
    np.testing.assert_allclose(release.T_L[:3, :3], T_grasp[:3, :3], atol=1e-9)
    tray = state.objects["tray"]
    np.testing.assert_allclose(cube_now[:2], [0.25, 0.22], atol=1e-3)
    assert abs(cube_now[2] - (tray.wall + CUBE_HALF + style.place_release_h)) < 1e-3
    # ends open, away from the cube
    assert wps[-1].grip in ("open", "hold")
    assert wps[-1].T_L[2, 3] > release.T_L[2, 3]

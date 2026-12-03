from pathlib import Path

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import grabette_simgen
from grabette_simgen import names  # noqa: E402
from grabette_simgen.rig import default_rig
from grabette_simgen.grounding import Grounding
from grabette_simgen.registry import SKILLS
from grabette_simgen.skills import (EASE_S, GRIP_HOLD_S, GRIP_SETTLE_S, OPEN_TO_ONSET_S,
                                    PRE_CLOSE_PAUSE_S, SAMPLE_DT, TABLE_CLEARANCE, DemoPath, Plan,
                                    SceneState, Waypoint, _eased, _interp, _minjerk, _seg_time,
                                    default_style, pick, place)
from grabette_simgen.spec import load_task
from grabette_simgen.writer import sim_grip_to_real

RED_CUBE = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"
CUBE_HALF = 0.0125
CLEAN = Path("/home/steve/grabette-work/put_red_cube_green_box/pipeline/clean")   # as test_replay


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
    d.qpos[m.joint(names.PROXIMAL).qposadr[0]], d.qpos[m.joint(names.DISTAL).qposadr[0]] = q_sim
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
    to keep the gripper above the table. The fingers close at rest ("track")."""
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
    # track waypoints (sequential close, see test_sequential_close_order): open (0), the
    # demo angles from its closing onset to contact, its squeeze; all at the grasp pose
    track = [w for w in wps if w.grip == "track"]
    traj = np.asarray(style.grip_traj_real)
    n_rows = int(np.sum((traj[:, 0] >= style.grip_onset_s - 1e-6) & (traj[:, 0] <= 1e-6)))
    assert len(track) == n_rows + 2 and not any(w.grip == "close" for w in wps)
    np.testing.assert_allclose(track[0].q_real, [0.0, 0.0])
    np.testing.assert_allclose(track[-1].q_real, traj[-1, 1:])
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


def _target_index(wps, T):
    """Index of the waypoint whose pose is exactly T (a fallback segment target)."""
    hits = [i for i, w in enumerate(wps) if np.allclose(w.T_L, T, atol=1e-12)]
    assert hits, "target pose not among the waypoints"
    return hits[0]


def test_pick_approaches_along_approach_dir():
    """Fallback reach (no demo path): the pre-grasp sits pregrasp_dist back along the
    (re-yawed) approach direction, a waypoint before the grasp."""
    yaw = 0.4
    state = _state(cube=(0.20, 0.05, yaw))
    style = default_style()
    wps = pick(state, "cube", style)
    T_grasp = wps[-1].T_L
    psi = _obj_yaw(T_grasp, style)
    a = _rz(psi) @ np.asarray(style.approach_dir_L)
    T_pre = T_grasp.copy()
    T_pre[:3, 3] -= style.pregrasp_dist * a / np.linalg.norm(a)
    assert _target_index(wps, T_pre) < _target_index(wps, T_grasp)


def test_fallback_moves_are_minimum_jerk():
    """Fallback moves: dense waypoints on the straight lerp + slerp, quintic minimum-jerk
    progress (rest at each target), each segment never faster than the segment-time rule,
    slowed to the approach_s budget."""
    state = _state()
    style = default_style()
    style.approach_s = 3.0
    wps = pick(state, "cube", style)
    T_grasp = wps[-1].T_L
    i_pre = _target_index(wps, _moved(T_grasp, -style.pregrasp_dist * _approach(T_grasp, style)))
    i_g = _target_index(wps, T_grasp)
    assert wps[i_g].t == pytest.approx(3.0)                          # stretched to the budget
    seg = [(Waypoint(0.0, state.T_L, "open"), wps[:i_pre + 1]), (wps[i_pre], wps[i_pre + 1:i_g + 1])]
    for w0, part in seg:
        T0, T1, t0, t1 = w0.T_L, part[-1].T_L, w0.t, part[-1].t
        assert t1 - t0 >= _seg_time(T0, T1, style) - 1e-9
        assert max(np.diff([t0] + [w.t for w in part])) <= SAMPLE_DT + 1e-9
        for w in part:
            s = _minjerk((w.t - t0) / (t1 - t0))
            np.testing.assert_allclose(w.T_L[:3, 3], (1 - s) * T0[:3, 3] + s * T1[:3, 3], atol=1e-9)


def _approach(T_grasp, style):
    a = _rz(_obj_yaw(T_grasp, style)) @ np.asarray(style.approach_dir_L)
    return a / np.linalg.norm(a)


def _moved(T, d):
    out = np.array(T, dtype=float)
    out[:3, 3] += d
    return out


# --- warping the style demo's path (Task 10f) ----------------------------------

CUBE, TRAY = (0.20, 0.05, -0.4), (0.25, 0.22, -0.2)


def _synthetic_demo(style, cube=CUBE, tray=TRAY):
    """A smooth fake demo in the scene (cube, tray) whose contact pose is the style's grasp
    there: 0.6 s idle, a curved reach to a pre-grasp, a push, a carry arc over the tray
    (turning 20 deg), a retreat up. 15 Hz samples; key frames on the grid."""
    state = _state(cube, tray)
    T_c = pick(state, "cube", style)[-1].T_L                      # the grasp = demo contact
    state.T_L = np.array(T_c)                                     # start: grasp orientation, 25 cm up
    state.T_L[:3, 3] = [0.0, 0.0, 0.25]
    T_pre = _moved(T_c, [-0.05, 0.0, 0.06])
    T_rel = np.array(T_c)
    T_rel[:3, :3] = _rz(np.radians(20.0)) @ T_c[:3, :3]
    T_rel[:3, 3] = [tray[0] - 0.03, tray[1] + 0.02, T_c[2, 3] + 0.09]   # cube well above the rim
    T_end = _moved(T_rel, [0.0, 0.0, 0.10])
    legs = [(state.T_L, state.T_L, 0.0, 0.6, 0.0), (state.T_L, T_pre, 0.6, 1.6, 0.04),
            (T_pre, T_c, 1.6, 2.0, 0.0), (T_c, T_rel, 2.0, 3.4, 0.08), (T_rel, T_end, 3.4, 4.4, 0.0)]
    from grabette_simgen.skills import _interp
    t = np.arange(0, 67) / 15.0
    T = []
    for ti in t:
        Ta, Tb, t0, t1, bump = next(l for l in legs if l[2] <= ti + 1e-9 <= l[3] + 1e-9)
        s = float(_minjerk((ti - t0) / (t1 - t0)))
        P = _interp(Ta, Tb, s)
        P[2, 3] += bump * np.sin(np.pi * s)                       # curved path
        T.append(P)
    return DemoPath(t=t, T=np.array(T), t_onset=0.6, t_pregrasp=1.6, t_contact=2.0, t_release=3.4,
                    tray_pose=tray)


def _plan(style, cube=CUBE, tray=TRAY, start=None):
    """(pick waypoints, place waypoints) chained from the scene's start pose."""
    state = _state(cube, tray)
    if start is None and style.demo is not None:
        start = style.demo.T[0]                     # the demo's own start
    if start is not None:
        state.T_L = start
    picked = pick(state, "cube", style)
    state.T_L, state.t = picked[-1].T_L, picked[-1].t
    return picked, place(state, "cube", "tray", style)


@pytest.fixture
def no_ease(monkeypatch):
    """The warped phases at their Task 10f timing (one waypoint per demo sample): the Task
    10g ease (`_eased`) is disabled, to check the warp itself."""
    import grabette_simgen.skills as sk
    monkeypatch.setattr(sk, "_eased", lambda T0, d, off, W, ease_in, ease_out: (off, W))


def _pose_err(A, B):
    """(position error (m), rotation error (deg)) between two poses."""
    ang = np.degrees(np.linalg.norm(Rotation.from_matrix(A[:3, :3].T @ B[:3, :3]).as_rotvec()))
    return float(np.linalg.norm(A[:3, 3] - B[:3, 3])), float(ang)


def test_identity_warp_reproduces_demo(no_ease):
    """Sim scene == demo scene: every reach / carry / retreat waypoint is the demo sample
    (1 mm / 0.5 deg), at the demo's own times within each part (scale 1 here)."""
    style = default_style()
    style.demo = D = _synthetic_demo(style)
    picked, placed = _plan(style)
    ic, ir = D.index(D.t_contact), D.index(D.t_release)
    reach = picked[:ic]
    assert len(reach) == ic
    for k, w in enumerate(reach, start=1):
        p, a = _pose_err(w.T_L, D.T[k])
        assert p < 1e-3 and a < 0.5, (k, p, a)
        assert w.t == pytest.approx(D.t[k])
    carry, retreat = placed[:ir - ic], placed[ir - ic + 2:]
    for k, w in enumerate(carry, start=ic + 1):
        p, a = _pose_err(w.T_L, D.T[k])
        assert p < 1e-3 and a < 0.5, (k, p, a)
        assert w.t - picked[-1].t == pytest.approx(D.t[k] - D.t[ic])
    assert len(retreat) == len(D.t) - ir - 1
    for k, w in enumerate(retreat, start=ir + 1):
        p, a = _pose_err(w.T_L, D.T[k])
        assert p < 1e-3 and a < 0.5, (k, p, a)


def test_identity_warp_real_demos():
    """10 real demos in their own grounded scene (replay.scene_from_episode): the warped
    reach is the demo path at its samples, xy within 1 mm and rotation within 0.5 deg;
    z within 1 mm except the grasp's table-clearance raise dz (Task 10c), which lifts the
    anchored path by dz and fades out toward the start: demo z - 1 mm <= z <= demo z + dz
    + 1 mm (exact, 1 mm, when the grasp is not raised)."""
    from grabette_simgen.grounding import load_grounding
    from grabette_simgen.replay import evenly_spaced, scene_from_episode
    from grabette_simgen.sampling import episode_style
    from grabette_simgen.skills import _grasp, _reach_warp
    from grabette_simgen.style_pool import demo_paths
    if not CLEAN.is_dir():
        pytest.skip("red-cube clean data absent")
    spec = load_task(RED_CUBE)
    g = load_grounding(RED_CUBE, spec, pool=False)
    paths = demo_paths(g, CLEAN)
    for i in evenly_spaced(len(g.episodes), 10):
        e = g.episodes[i]
        style = episode_style(e, path=paths[e["episode"]])
        D = style.demo
        scene = scene_from_episode(spec, e, g.rig)
        state = SceneState(poses=dict(scene.poses), objects=dict(spec.objects),
                           T_L=scene.start_T_L, scene_xml=g.rig.scene_xml)
        T_grasp = _grasp(state, "cube", style)[0]
        out, info = _reach_warp(state, style, T_grasp)
        assert out is not None, (e["episode"], info)
        dz = T_grasp[2, 3] - D.T[D.index(D.t_contact)][2, 3]           # the grasp raise
        assert dz > -1e-3
        for k, T in enumerate(out[1], start=1):
            assert np.linalg.norm(T[:2, 3] - D.T[k][:2, 3]) < 1e-3, (e["episode"], k)
            assert _pose_err(T, D.T[k])[1] < 0.5, (e["episode"], k)
            assert -1e-3 <= T[2, 3] - D.T[k][2, 3] <= max(dz, 0.0) + 1e-3, (e["episode"], k)


def test_warp_endpoints_and_weights(no_ease):
    """Another scene (cube, tray and start moved): the reach ends exactly at the sim grasp
    and is the anchored demo path (no correction) from the pre-grasp on; the carry starts
    at the grasp, ends at the mapped demo release pose (no correction there), the retreat
    is that mapped path, rigid."""
    from grabette_simgen.localize import tray_period
    from grabette_simgen.skills import _tray_map
    style = default_style()
    style.demo = D = _synthetic_demo(style)
    cube, tray = (0.23, 0.02, -0.25), (0.30, 0.25, 0.1)
    start = _moved(D.T[0], [0.03, -0.02, 0.02])
    picked, placed = _plan(style, cube, tray, start)
    ic, ip, ir = D.index(D.t_contact), D.index(D.t_pregrasp), D.index(D.t_release)
    T_grasp = picked[-1].T_L
    assert np.allclose(picked[ic - 1].T_L, T_grasp, atol=1e-12)    # reach end = grasp
    anchored = T_grasp @ np.linalg.inv(D.T[ic]) @ D.T
    for k in range(ip, ic + 1):                                    # weight 0 from the pre-grasp
        np.testing.assert_allclose(picked[k - 1].T_L, anchored[k], atol=1e-9)
    M = _tray_map(tray, D.tray_pose, tray_period(_state().objects["tray"]))
    mapped = M @ D.T
    release = placed[ir - ic - 1].T_L
    np.testing.assert_allclose(release[:3, :3], mapped[ir][:3, :3], atol=1e-9)
    np.testing.assert_allclose(release[:2, 3], mapped[ir][:2, 3], atol=1e-9)
    dz = release[2, 3] - mapped[ir][2, 3]                          # only the release raise
    assert dz >= -1e-12
    for k, w in enumerate(placed[ir - ic + 2:], start=ir + 1):     # rigid retreat
        np.testing.assert_allclose(w.T_L[:3, :3], mapped[k][:3, :3], atol=1e-9)
        np.testing.assert_allclose(w.T_L[:3, 3], mapped[k][:3, 3] + [0, 0, dz], atol=1e-9)


def test_warp_release_raised_to_rule():
    """A demo releasing the cube lower than the z_release rule: the warped release pose
    is raised so the held cube centre is exactly at it."""
    from grabette_simgen.skills import _carry_warp
    style = default_style()
    style.demo = D = _synthetic_demo(style)
    ic, ir = D.index(D.t_contact), D.index(D.t_release)
    D.T[ir:, 2, 3] -= 0.07                                          # release (and retreat) lower
    state = _state(CUBE, TRAY)
    state.T_L = D.T[0]
    state.T_L = pick(state, "cube", style)[-1].T_L
    tspec = state.objects["tray"]
    z_rule = tspec.wall + CUBE_HALF + style.place_release_h
    out, info = _carry_warp(state, "cube", "tray", style, z_rule)
    assert out is not None and info["release_raise_m"] > 0
    T_rel = out[0][1][-1]
    c_root = np.linalg.inv(state.T_L) @ _T_L_obj(CUBE[0], CUBE[1], CUBE[2])
    assert (T_rel @ c_root)[2, 3] == pytest.approx(z_rule, abs=1e-9)


def test_fallback_on_large_correction_and_no_vision():
    """A start far off the demo's (correction > WARP_MAX_TRANS_FRAC of the chord) -> the
    reach falls back; a demo without a vision tray pose -> carry (and retreat) fall back."""
    from grabette_simgen.skills import WARP_MAX_TRANS_FRAC, _carry_warp, _grasp, _reach_warp
    style = default_style()
    style.demo = D = _synthetic_demo(style)
    state = _state(CUBE, TRAY)
    state.T_L = D.T[0]
    T_grasp = _grasp(state, "cube", style)[0]
    assert _reach_warp(state, style, T_grasp)[1]["reason"] is None
    far = _moved(D.T[0], [-0.35, -0.4, 0.1])
    state.T_L = far
    out, info = _reach_warp(state, style, T_grasp)
    assert out is None and info["reason"] == "correction" and info["trans_frac"] > WARP_MAX_TRANS_FRAC
    wps = pick(state, "cube", style)                                 # fallback: segment targets
    _target_index(wps, _moved(T_grasp, -style.pregrasp_dist * _approach(T_grasp, style)))
    D.tray_pose = None
    state.T_L = T_grasp
    assert _carry_warp(state, "cube", "tray", style, 0.06) == (None, {"reason": "no_vision"})
    placed = place(state, "cube", "tray", style)                     # today's release pose
    release = next(w for w in placed if w.grip == "open")
    cube_now = np.array(CUBE[:2]) + release.T_L[:2, 3] - T_grasp[:2, 3]
    np.testing.assert_allclose(cube_now, TRAY[:2], atol=1e-3)


def test_fallback_on_clearance():
    """A demo reach dipping well below the table (more than WARP_MAX_RAISE of raise) falls
    back; small dips are raised (z only) to TABLE_CLEARANCE."""
    from grabette_simgen.skills import WARP_MAX_RAISE, _grasp, _reach_warp
    style = default_style()
    style.demo = D = _synthetic_demo(style)
    state = _state(CUBE, TRAY)
    state.T_L = D.T[0]
    T_grasp = _grasp(state, "cube", style)[0]
    ip = D.index(D.t_pregrasp)
    D.T[ip - 6:ip - 3, 2, 3] -= 0.30                                 # mid-reach, into the table
    out, info = _reach_warp(state, style, T_grasp)
    assert out is None and info["reason"] == "clearance" and info["clearance_raise_m"] > WARP_MAX_RAISE


def test_carry_starts_at_liftoff(no_ease):
    """Fix round 1: the warped carry starts at the demo's lift-off, not its contact: its
    waypoints are the (here unchanged: same scene) demo samples after t_liftoff, and its
    start correction is the sim grasp vs the demo lift-off pose."""
    from grabette_simgen.skills import _carry_warp
    style = default_style()
    style.demo = D = _synthetic_demo(style)
    ic, ir = D.index(D.t_contact), D.index(D.t_release)
    il = ic + 3
    D.T[ic + 1:il + 1, :2, 3] += np.linspace(0.002, 0.006, il - ic)[:, None]   # on-table drift
    D.t_liftoff = float(D.t[il])
    assert D.t_carry == D.t_liftoff
    picked, placed = _plan(style)
    carry = placed[:ir - il]
    assert len(carry) == ir - il
    np.testing.assert_allclose(carry[-1].T_L, D.T[ir], atol=1e-9)                 # release
    state = _state(CUBE, TRAY)
    state.T_L = picked[-1].T_L
    _, info = _carry_warp(state, "cube", "tray", style, 0.0)
    dp = np.linalg.norm(D.T[il][:3, 3] - picked[-1].T_L[:3, 3])
    chord = np.linalg.norm(D.T[ir][:3, 3] - picked[-1].T_L[:3, 3])
    assert info["trans_frac"] == pytest.approx(dp / chord)
    assert carry[0].t - picked[-1].t == pytest.approx((D.t[il + 1] - D.t[il]), rel=0.5)


# --- easing the warped phases' ends (Task 10g) ---------------------------------

V, OMEGA, RATE = 0.2, np.radians(30.0), 1.25       # m/s, rad/s (demo); plan / demo time


def _const_phase(demo_s):
    """A constant-speed demo phase (V along x, OMEGA about z) at 15 Hz over demo_s, timed at
    RATE x the demo time: (T0, demo times d, offsets, poses after T0)."""
    d = np.r_[np.arange(0.0, demo_s - 1e-9, 1 / 15), demo_s] + 1.0      # demo times from 1 s
    T = np.tile(np.eye(4), (len(d), 1, 1))
    T[:, 0, 3] = V * (d - d[0])
    T[:, :3, :3] = Rotation.from_euler("z", OMEGA * (d - d[0])[:, None]).as_matrix()
    return T[0], d, RATE * (d[1:] - d[0]), T[1:]


def _speeds(T0, off, W):
    """Per segment (linear m/s, angular deg/s) of the phase [T0, *W] at [0, *off]."""
    P, t = np.concatenate([T0[None], W]), np.r_[0.0, off]
    dt = np.diff(t)
    lin = np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1) / dt
    ang = np.array([_pose_err(a, b)[1] for a, b in zip(P[:-1], P[1:])]) / dt
    return lin, ang


def _on_path(T0, off, W, Ts):
    """Each pose of Ts lies on the phase's lerp + slerp path (its x gives its parameter)."""
    P, u = np.concatenate([T0[None], W]), np.r_[0.0, off]
    for T in Ts:
        x = T[0, 3] / V * RATE                       # old phase time of that position
        i = min(int(np.searchsorted(u, x, side="right")) - 1, len(u) - 2)
        np.testing.assert_allclose(T, _interp(P[i], P[i + 1], (x - u[i]) / (u[i + 1] - u[i])), atol=1e-9)


def test_ease_constant_speed_phase():
    """Both ends eased: speed < 1 mm/s and < 0.1 deg/s at each boundary; velocity continuous
    where the windows meet the demo timing; same path (every old sample kept exactly, every
    new pose on the path); the duration grows by exactly EASE_S x RATE per eased end (the
    bound: each window lasts twice its old time)."""
    T0, d, off, W = _const_phase(1.0)
    t, P = _eased(T0, d, off, W, True, True)
    assert np.all(np.diff(t) > 0) and np.diff(t).max() <= SAMPLE_DT * RATE + 1e-9
    lin, ang = _speeds(T0, t, P)
    for k in (0, -1):                                # at the boundaries
        assert lin[k] < 1e-3 and ang[k] < 0.1, (k, lin[k], ang[k])
    assert t[-1] == pytest.approx(off[-1] + 2 * EASE_S * RATE)
    for T in W:                                      # old samples kept, exactly
        assert min(np.abs(P - T).max(axis=(1, 2))) < 1e-12
    _on_path(T0, off, W, P)
    # C1 at the windows' inner ends (2 x EASE_S x RATE in, and as far from the end): the
    # plan speed (Plan.sample, 1 ms) just inside matches the old speed V / RATE just outside
    plan = Plan([Waypoint(0.0, T0, "hold")] + [Waypoint(float(a), T, "hold") for a, T in zip(t, P)])
    for te in (2 * EASE_S * RATE, t[-1] - 2 * EASE_S * RATE):
        v = [np.linalg.norm(plan.sample(a + 1e-3)[0][:3, 3] - plan.sample(a)[0][:3, 3]) / 1e-3
             for a in (te - 2e-3, te + 1e-3)]
        np.testing.assert_allclose(v, V / RATE, rtol=0.02)
    # the speed rises monotonically through the start window (smoothstep, no overshoot)
    n_in = int(np.searchsorted(t, 2 * EASE_S * RATE))
    assert np.all(np.diff(lin[:n_in]) > -1e-9) and lin[:n_in].max() <= V / RATE * (1 + 1e-6)


def test_ease_one_end_and_short_phase():
    """Only the start eased: the end keeps its old speed and the duration grows by EASE_S x
    RATE. A phase shorter than 2 x EASE_S of demo time: both windows shrink to half of it,
    the boundaries are still at rest and the poses on the path."""
    T0, d, off, W = _const_phase(1.0)
    t, P = _eased(T0, d, off, W, True, False)
    lin, _ = _speeds(T0, t, P)
    assert lin[0] < 1e-3 and lin[-1] == pytest.approx(V / RATE)
    assert t[-1] == pytest.approx(off[-1] + EASE_S * RATE)
    T0, d, off, W = _const_phase(0.3)
    t, P = _eased(T0, d, off, W, True, True)
    assert t[-1] == pytest.approx(off[-1] + 2 * 0.15 * RATE)       # windows 0.15 s each
    lin, ang = _speeds(T0, t, P)
    assert lin[0] < 1e-3 and lin[-1] < 1e-3 and max(ang[0], ang[-1]) < 0.1
    np.testing.assert_allclose(P[-1], W[-1], atol=1e-12)
    _on_path(T0, off, W, P)


def test_warped_plan_starts_and_stops_at_rest():
    """Synthetic demo through pick + place: the plan (Plan.sample, 5 ms) is at rest (< 1 mm/s)
    at the reach end, the carry start and end, the retreat start and end; the reach start
    keeps the demo's first step (not eased); the warped poses stay on the warp's path."""
    style = default_style()
    style.demo = D = _synthetic_demo(style)
    picked, placed = _plan(style)
    plan = Plan([Waypoint(0.0, D.T[0], "open"), *picked, *placed])
    i_tr = next(i for i, w in enumerate(picked) if w.grip == "track")
    i_open = next(i for i, w in enumerate(placed) if w.grip == "open")
    t_reach_end, t_carry0 = picked[i_tr - 1].t, picked[-1].t
    t_rel = placed[i_open - 1].t                     # the carry's last waypoint
    t_ret0, t_end = placed[i_open + 1].t, placed[-1].t

    def speed(t0, t1):
        return np.linalg.norm(plan.sample(t1)[0][:3, 3] - plan.sample(t0)[0][:3, 3]) / (t1 - t0)

    for t0 in (t_carry0, t_ret0):                    # starts from rest
        assert speed(t0, t0 + 0.005) < 1e-3, t0
    for t1 in (t_reach_end, t_rel, t_end):           # stops at rest
        assert speed(t1 - 0.005, t1) < 1e-3, t1
    assert picked[0].t == pytest.approx(D.t[1])      # reach start: the demo's first step
    assert len(placed) > len(D.t) - D.index(D.t_contact) + 2   # dense windows added


def test_sequential_close_order():
    """The hand rests at the grasp pose (fingers open) for PRE_CLOSE_PAUSE_S, then closes
    ("track": 0 -> the demo onset angles over OPEN_TO_ONSET_S, the demo's ramp to contact,
    its squeeze GRIP_SETTLE_S later) with the hand still, holds it GRIP_HOLD_S; the carry
    starts only after."""
    style = default_style()
    style.demo = _synthetic_demo(style)
    picked, placed = _plan(style)
    track = [w for w in picked if w.grip == "track"]
    i_arr = picked.index(track[0]) - 1
    arrive = picked[i_arr]
    T_grasp = picked[-1].T_L
    np.testing.assert_allclose(arrive.T_L, T_grasp, atol=1e-12)
    assert arrive.grip == "open"
    assert track[0].t - arrive.t == pytest.approx(PRE_CLOSE_PAUSE_S)
    np.testing.assert_allclose(track[0].q_real, [0.0, 0.0])
    traj = np.asarray(style.grip_traj_real)
    rows = traj[(traj[:, 0] >= style.grip_onset_s - 1e-6) & (traj[:, 0] <= 1e-6)]
    np.testing.assert_allclose([w.q_real for w in track[1:-1]], rows[:, 1:])
    assert track[1].t - track[0].t == pytest.approx(OPEN_TO_ONSET_S)
    np.testing.assert_allclose(np.diff([w.t for w in track[1:-1]]), np.diff(rows[:, 0]), atol=1e-9)
    assert track[-1].t - track[-2].t == pytest.approx(GRIP_SETTLE_S)
    np.testing.assert_allclose(track[-1].q_real, traj[-1, 1:])
    for w in picked[i_arr:]:
        np.testing.assert_allclose(w.T_L, T_grasp, atol=1e-12)        # hand still
    plan = Plan([Waypoint(0.0, _state().T_L, "open"), *picked, *placed])
    assert picked[-1].t - track[-1].t == pytest.approx(GRIP_HOLD_S) and picked[-1].grip == "hold"
    for t in np.arange(arrive.t, picked[-1].t, 0.01):
        np.testing.assert_allclose(plan.sample(t)[0], T_grasp, atol=1e-12)
    assert placed[0].t > picked[-1].t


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
    assert style.grip_onset_s == pytest.approx((e["grip_onset_frame"] - e["grip_contact_frame"]) / 30, abs=1e-6)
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


def test_warp_time_scale_follows_rotation():
    """Task 11a fix round 1: a warped part that turns more than its demo (in total or at a
    single sample) on the same path length is slowed down accordingly (bounded), so the hand
    never turns faster than the demo did."""
    from grabette_simgen.skills import WARP_TIME_SCALE, _scaled_dur

    def path(total_deg, n=16, peak_at=None):
        T = np.tile(np.eye(4), (n, 1, 1))
        T[:, 0, 3] = np.linspace(0.0, 0.3, n)
        steps = np.full(n - 1, total_deg / (n - 1))
        if peak_at is not None:                 # same total, one sample turns 3x as fast
            steps[:] = (total_deg - 3 * total_deg / (n - 1)) / (n - 2)
            steps[peak_at] = 3 * total_deg / (n - 1)
        ang = np.radians(np.r_[0.0, np.cumsum(steps)])
        T[:, :3, :3] = Rotation.from_rotvec(np.c_[np.zeros(n), np.zeros(n), ang]).as_matrix()
        return T
    demo = path(30.0)
    assert _scaled_dur(path(30.0), demo, 1.0, 0.0) == pytest.approx(1.0)
    assert _scaled_dur(path(36.0), demo, 1.0, 0.0) == pytest.approx(1.2)          # total rotation
    assert _scaled_dur(path(30.0, peak_at=5), demo, 1.0, 0.0) > 1.4                # local peak
    assert _scaled_dur(path(90.0), demo, 1.0, 0.0) == pytest.approx(WARP_TIME_SCALE[1])


# --- approach roll straightening (Task 20) ---------------------------------------

def test_approach_roll_definition():
    """gripper_R (jaw axis horizontal) has roll 0; rolling it about its own z by a gives a."""
    from grabette_simgen.skills import approach_roll, gripper_R
    for heading, tilt in [(0.0, 0.9), (1.2, 0.6), (-2.5, 1.1)]:
        R = gripper_R(heading, tilt)
        assert abs(approach_roll(R)) < 1e-9
        for a in (-0.7, 0.3, 1.5):
            assert approach_roll(R @ _rz(a)) == pytest.approx(a, abs=1e-9)


def test_straightened_grasp_keeps_pitch_heading_and_object(monkeypatch):
    """approach_roll_deg: the grasp is the demo grasp rolled about its approach axis (root z)
    through the cube centre: roll = the target, z (pitch, heading) and the cube centre in the
    root frame unchanged (table-clearance raise disabled here; it only adds a z shift)."""
    import grabette_simgen.skills as sk
    from grabette_simgen.skills import _grasp_straight, approach_roll
    monkeypatch.setattr(sk, "TABLE_CLEARANCE", -1.0)
    style = default_style()
    for cube in [(0.20, 0.05, -0.4), (0.25, -0.05, 0.6)]:
        state = _state(cube)
        T0, c, _, th0 = _grasp_straight(state, "cube", style)
        assert th0 == 0.0
        for target in (0.0, -10.0):
            T, _, _, th = _grasp_straight(state, "cube", style, target)
            assert np.degrees(approach_roll(T[:3, :3])) == pytest.approx(target, abs=1e-6)
            assert np.degrees(th) == pytest.approx(target - np.degrees(approach_roll(T0[:3, :3])), abs=1e-6)
            np.testing.assert_allclose(T[:3, 2], T0[:3, 2], atol=1e-9)
            np.testing.assert_allclose(np.linalg.inv(T) @ np.r_[c, 1.0], np.linalg.inv(T0) @ np.r_[c, 1.0],
                                       atol=1e-9)


def test_straightened_warp(no_ease):
    """With approach_roll_deg 0 on pick and place: the reach is the demo's until its motion
    onset, ends exactly at the straightened grasp and is the anchored demo path rolled by the
    full correction from the pre-grasp on (same z axes); the carry starts at the grasp and the
    release pose has roll 0; the retreat keeps the release's correction (rigid, same z axes as
    the unstraightened retreat)."""
    from grabette_simgen.skills import _body_roll, _grasp_straight, approach_roll
    style = default_style()
    style.demo = D = _synthetic_demo(style)
    cube, tray = (0.23, 0.02, -0.25), (0.30, 0.25, 0.1)
    start = _moved(D.T[0], [0.03, -0.02, 0.02])
    base_p, base_c = _plan(style, cube, tray, start)
    state = _state(cube, tray)
    state.T_L = start
    picked = pick(state, "cube", style, approach_roll_deg=0.0)
    T_g, c, _, th = _grasp_straight(state, "cube", style, 0.0)
    assert abs(np.degrees(th)) > 5                                   # the demo grasp is rolled
    ic, ip, i0, ir = D.index(D.t_contact), D.index(D.t_pregrasp), D.index(D.t_onset), D.index(D.t_release)
    for k in range(1, i0 + 1):                                       # untouched until the onset
        np.testing.assert_allclose(picked[k - 1].T_L, base_p[k - 1].T_L, atol=1e-9)
    np.testing.assert_allclose(picked[ic - 1].T_L, T_g, atol=1e-9)    # ends at the straight grasp
    o = (np.linalg.inv(T_g) @ np.r_[c, 1.0])[:3]
    anchored = _body_roll(T_g, o, -th) @ np.linalg.inv(D.T[ic]) @ D.T
    for k in range(ip, ic + 1):                                      # full roll from the pre-grasp
        np.testing.assert_allclose(picked[k - 1].T_L, _body_roll(anchored[k], o, th), atol=1e-9)
        np.testing.assert_allclose(picked[k - 1].T_L[:3, 2], base_p[k - 1].T_L[:3, 2], atol=1e-6)
    state.T_L, state.t = picked[-1].T_L, picked[-1].t
    placed = place(state, "cube", "tray", style, approach_roll_deg=0.0)
    release = placed[ir - ic - 1].T_L
    assert placed[ir - ic].grip == "open"
    assert abs(np.degrees(approach_roll(release[:3, :3]))) < 1e-6
    retreat, retreat0 = placed[ir - ic + 2:], base_c[ir - ic + 2:]
    assert len(retreat) == len(retreat0)
    for w, w0 in zip(retreat, retreat0):
        np.testing.assert_allclose(w.T_L[:3, 2], w0.T_L[:3, 2], atol=1e-6)


def test_no_roll_param_is_unchanged():
    """approach_roll_deg None (absent from task.yaml) = the pre-Task-20 plan, exactly."""
    style = default_style()
    style.demo = _synthetic_demo(style)
    state = _state(CUBE, TRAY)
    state.T_L = style.demo.T[0]
    a, b = pick(state, "cube", style), pick(state, "cube", style, approach_roll_deg=None)
    assert all(np.array_equal(x.T_L, y.T_L) and x.t == y.t for x, y in zip(a, b))


# --- approach roll cap (Task 22) ---------------------------------------------------

def test_roll_target_cap():
    """The cap keeps |roll| <= cap (None: no correction) and brings larger rolls back to
    sign(roll) x cap; a constant target and a cap together are refused."""
    from grabette_simgen.skills import _roll_target
    assert _roll_target(np.radians(-25.0), None, 30.0) is None
    assert _roll_target(np.radians(29.9), None, 30.0) is None
    assert np.degrees(_roll_target(np.radians(-36.0), None, 30.0)) == pytest.approx(-30.0)
    assert np.degrees(_roll_target(np.radians(55.0), None, 30.0)) == pytest.approx(30.0)
    assert np.degrees(_roll_target(np.radians(-36.0), -10.0, None)) == pytest.approx(-10.0)
    assert _roll_target(np.radians(-36.0), None, None) is None
    with pytest.raises(ValueError):
        _roll_target(0.0, -10.0, 30.0)


def _capped_plan(style, cap):
    """(pick, place) waypoints from the synthetic demo's start, with approach_roll_cap_deg = cap."""
    state = _state(CUBE, TRAY)
    state.T_L = style.demo.T[0]
    picked = pick(state, "cube", style, approach_roll_cap_deg=cap)
    state.T_L, state.t = picked[-1].T_L, picked[-1].t
    return picked, place(state, "cube", "tray", style, approach_roll_cap_deg=cap)


def test_roll_cap_within_is_unchanged():
    """A cap above the demo's grasp and release rolls changes nothing: the plan is the
    unstraightened one, bit for bit."""
    from grabette_simgen.skills import approach_roll
    style = default_style()
    style.demo = _synthetic_demo(style)
    base_p, base_c = _plan(style)
    roll = abs(np.degrees(approach_roll(base_p[-1].T_L[:3, :3])))
    rel = abs(np.degrees(approach_roll(next(w for w in base_c if w.grip == "open").T_L[:3, :3])))
    p, c = _capped_plan(style, max(roll, rel) + 1.0)
    for a, b in ((base_p, p), (base_c, c)):
        assert len(a) == len(b)
        assert all(np.array_equal(x.T_L, y.T_L) and x.t == y.t and x.grip == y.grip for x, y in zip(a, b))


def test_roll_cap_beyond(no_ease):
    """A cap below the demo rolls: the grasp and the release are rolled to sign(roll) x cap
    about their approach axes (z axes kept), the reach is untouched until the motion onset,
    the retreat keeps the release's correction (its z axes are the unstraightened ones)."""
    from grabette_simgen.skills import _grasp_straight, approach_roll
    style = default_style()
    style.demo = D = _synthetic_demo(style)
    base_p, base_c = _plan(style)
    r_grasp = np.degrees(approach_roll(base_p[-1].T_L[:3, :3]))
    assert abs(r_grasp) > 15                           # the default style's grasp is rolled
    cap = abs(r_grasp) - 10.0
    p, c = _capped_plan(style, cap)
    state = _state(CUBE, TRAY)
    T_g, _, _, th = _grasp_straight(state, "cube", style, roll_cap_deg=cap)
    assert np.degrees(th) == pytest.approx(np.sign(r_grasp) * cap - r_grasp, abs=1e-6)
    np.testing.assert_allclose(p[-1].T_L, T_g, atol=1e-9)
    assert np.degrees(approach_roll(p[-1].T_L[:3, :3])) == pytest.approx(np.sign(r_grasp) * cap, abs=1e-6)
    np.testing.assert_allclose(p[-1].T_L[:3, 2], base_p[-1].T_L[:3, 2], atol=1e-9)
    i0 = D.index(D.t_onset)
    for k in range(1, i0 + 1):
        np.testing.assert_allclose(p[k - 1].T_L, base_p[k - 1].T_L, atol=1e-9)
    ic, ir = D.index(D.t_contact), D.index(D.t_release)
    release = c[ir - ic - 1].T_L
    assert c[ir - ic].grip == "open"
    r_rel = np.degrees(approach_roll(base_c[ir - ic - 1].T_L[:3, :3]))
    assert abs(r_rel) > cap
    assert np.degrees(approach_roll(release[:3, :3])) == pytest.approx(np.sign(r_rel) * cap, abs=1e-6)
    retreat, retreat0 = c[ir - ic + 2:], base_c[ir - ic + 2:]
    assert len(retreat) == len(retreat0)
    for w, w0 in zip(retreat, retreat0):
        np.testing.assert_allclose(w.T_L[:3, 2], w0.T_L[:3, 2], atol=1e-6)


def test_roll_cap_place_starts_from_the_pick(no_ease):
    """Review round 1: place reads the roll correction from the held pose, so an uncapped pick
    followed by a capped place starts its carry without a roll jump and still releases at the
    cap."""
    from grabette_simgen.skills import approach_roll
    style = default_style()
    style.demo = D = _synthetic_demo(style)
    base_p, base_c = _plan(style)
    cap = abs(np.degrees(approach_roll(base_p[-1].T_L[:3, :3]))) - 10.0
    state = _state(CUBE, TRAY)
    state.T_L, state.t = base_p[-1].T_L, base_p[-1].t                # uncapped grasp held
    c = place(state, "cube", "tray", style, approach_roll_cap_deg=cap)
    R0, R1 = base_c[0].T_L[:3, :3], c[0].T_L[:3, :3]
    assert np.degrees(Rotation.from_matrix(R0.T @ R1).magnitude()) < 1.0
    ic, ir = D.index(D.t_contact), D.index(D.t_release)
    r_rel = np.degrees(approach_roll(base_c[ir - ic - 1].T_L[:3, :3]))
    assert np.degrees(approach_roll(c[ir - ic - 1].T_L[:3, :3])) == pytest.approx(np.sign(r_rel) * cap, abs=1e-6)


def test_red_cube_task_caps_roll_at_30():
    """Task 22 ruling: the red-cube task's pick and place cap the approach roll at 30 deg."""
    spec = load_task(RED_CUBE)
    params = {name: p for call in spec.solver for name, p in call.items()}
    assert params["pick"]["approach_roll_cap_deg"] == 30
    assert params["place"]["approach_roll_cap_deg"] == 30

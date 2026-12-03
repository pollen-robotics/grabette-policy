from pathlib import Path

import numpy as np
import pytest

from grabette_simgen.frames import fingertip_point_in_root
from grabette_simgen.grounding import (
    Events,
    Grounding,
    Rejection,
    detect_events,
    extract_grounding,
    fingertip_crosscheck,
    grounding_path,
)

FPS = 30
DATA = Path("/home/steve/grabette-work/put_red_cube_green_box")
CLEAN, ORIG = DATA / "pipeline" / "clean", DATA / "raw"
RAW_REPO = "glannuzel/put-red-cube-in-green-box-raw"


def _step(n_s=7.0, high=((2.0, 5.0),), lo=0.0, hi=1.2):
    t = np.arange(int(n_s * FPS)) / FPS
    x = np.full_like(t, lo)
    for a, b in high:
        x[(t >= a) & (t < b)] = hi
    return x


# --- events ------------------------------------------------------------------

def test_events_simple():
    ev = detect_events(_step(), FPS)
    assert isinstance(ev, Events)
    assert abs(ev.grasp - 2 * FPS) <= 1
    assert abs(ev.release - 5 * FPS) <= 1


def test_events_regrasp():
    ev = detect_events(_step(high=((1.0, 2.0), (3.0, 4.0))), FPS)
    assert isinstance(ev, Events)
    assert abs(ev.grasp - 1 * FPS) <= 1          # first grasp
    assert abs(ev.release - 4 * FPS) <= 1        # last release


def test_events_no_grasp():
    assert detect_events(np.full(200, 0.3), FPS) == Rejection("no_grasp")


def test_events_debounce_ignores_blips():
    x = _step()
    x[30:32] = 1.2                               # 2-frame blip before the real grasp
    ev = detect_events(x, FPS)
    assert abs(ev.grasp - 2 * FPS) <= 1


def test_events_no_release():
    assert detect_events(_step(high=((2.0, 99.0),)), FPS) == Rejection("no_release")


def test_release_before_grasp():
    # starts closed, opens (a downward crossing), then closes for good
    x = _step(high=((0.0, 1.0), (3.0, 99.0)))
    x[:30] = 1.5                                 # the initial closed state is not a grasp
    assert detect_events(x, FPS) == Rejection("release_before_grasp")


def test_events_lost_tracking():
    lost = np.zeros(7 * FPS)
    lost[5 * FPS + 10] = 1                       # 0.33 s after the release
    assert detect_events(_step(), FPS, is_lost=lost) == Rejection("lost_tracking")
    lost[:] = 0
    lost[5 * FPS + 20] = 1                       # 0.67 s after: fine
    assert isinstance(detect_events(_step(), FPS, is_lost=lost), Events)


def test_closing_onset_and_grip_traj():
    """Onset = last pre-grasp frame within 5% of the range above the pre-grasp min;
    contact = first frame from the grasp within 5% of the range of the hold angle;
    grip_traj_real covers [onset - 0.2 s, contact + 0.6 s], times relative to the contact."""
    from grabette_simgen.grounding import closing_onset, contact_frame, grip_traj
    t = np.arange(7 * FPS) / FPS
    prox = np.clip(0.5 + (t - 2.0) * 1.0, 0.5, 1.0)      # open 0.5 until 2 s, closed 1.0 at 2.5 s
    prox[:10] = 1.2                                       # starts half closed (as real demos)
    prox[5 * FPS:] = 0.5                                  # release at 5 s
    g = int(detect_events(prox, FPS).grasp)
    k = closing_onset(prox, g)
    assert prox[k] <= 0.5 + 0.05 * 0.7 < prox[k + 1] and k < g
    kc = contact_frame(prox, g, int(detect_events(prox, FPS).release), 1.0)
    assert prox[kc] >= 1.0 - 0.05 * 0.7 > prox[kc - 1] and kc > g    # 0.965 reached at 2.47 s
    q = np.c_[prox, 0.5 * prox]
    rows = np.asarray(grip_traj(q, k, kc, FPS))
    assert rows[0, 0] == pytest.approx((k - 6 - kc) / FPS) and rows[-1, 0] == pytest.approx(0.6)
    np.testing.assert_allclose(rows[:, 1:], q[k - 6:kc + 19])
    # the hand already lifting (> 5 mm above its low point) when the angle gets there:
    # the frame of the low point instead
    z = np.where(t < 2.3, 0.1 - 0.1 * (t - 2.0), 0.07 + 0.2 * (t - 2.3))   # low at 2.3 s
    rel = int(detect_events(prox, FPS).release)
    assert contact_frame(prox, g, rel, 1.0, z) == g + int(np.argmin(z[g:kc + 1]))
    assert contact_frame(prox, g, rel, 1.0, np.zeros_like(t)) == kc         # flat hand: unchanged
    # never within reach of the hold angle: the largest proximal after the grasp
    assert contact_frame(prox, g, int(detect_events(prox, FPS).release), 5.0) == int(np.argmax(prox[g:])) + g


# --- grasp point ---------------------------------------------------------------

def test_fingertip_point_in_root():
    from grabette_simgen.rig import SCENES
    T_open = fingertip_point_in_root(0.0, 0.0)     # default rig: root = the r_dcam_right eye
    np.testing.assert_allclose(T_open[:3, :3], np.eye(3), atol=1e-12)
    # values from FK of the floating scenes (midpoint of thumb_tip and finger_tip)
    np.testing.assert_allclose(T_open[:3, 3], [0.0505, 0.0555, 0.0989], atol=1e-3)
    T_oak = fingertip_point_in_root(0.0, 0.0, SCENES["oak_l"])
    np.testing.assert_allclose(T_oak[:3, 3], [0.0200, 0.0530, 0.1007], atol=1e-3)
    # same physical point; oak_l -> the dcam_left rig's root = (-30.5, -2.45, +1.79) mm, no rotation
    np.testing.assert_allclose((T_oak - T_open)[:3, 3], [-0.0305, -0.00245, 0.00179], atol=1e-4)
    T_closed = fingertip_point_in_root(-0.9, 0.6)   # SIM angles (proximal closes negative)
    assert T_closed[0, 3] < T_open[0, 3] - 0.03    # the finger closes toward the thumb (-x)


def test_fingertip_crosscheck_gripette_model():
    # grabette_grasp.xml vs openarm_gripette_model, at real (proximal, distal) angles
    assert fingertip_crosscheck([(0.0, 0.0), (0.95, 0.6), (1.5, 1.2)]) < 0.005


# --- grounding file ----------------------------------------------------------

def test_grounding_path_relative_to_task_dir(tmp_path):
    from grabette_simgen.spec import load_task
    task_dir = Path(__file__).resolve().parents[1] / "grabette_simgen" / "tasks" / "red_cube_green_tray"
    spec = load_task(task_dir)
    assert grounding_path(task_dir, spec) == task_dir / "grounding.json"
    assert grounding_path(task_dir / "task.yaml", spec) == task_dir / "grounding.json"


def _fake_dataset(n_ep=3):
    """Synthetic clean episodes: camera 0.2 m above the table, looking 45 deg down;
    it moves forward 0.1 m, grasps, moves left 0.2 m, releases."""
    eps = []
    for _ in range(n_ep):
        n = 7 * FPS
        a = np.zeros((n, 8))
        a[:, 3:6] = [-1.209, 1.209, -1.209]
        a[:, 6] = _step()
        a[:, 7] = 0.5 * _step()
        eps.append(a)
    return eps


def test_grounding_roundtrip_and_synthetic(tmp_path, monkeypatch):
    import grabette_simgen.grounding as g
    eps = _fake_dataset()
    lost = [np.zeros((len(a), 1)) for a in eps]
    lost[2][2 * FPS] = 1                          # third episode: lost at the grasp
    monkeypatch.setattr(g, "_read_clean", lambda root: (eps, lost, FPS))
    c = np.cos(np.pi / 4)
    planes = {i: (np.array([0.0, -c, -c]), 0.2) for i in range(3)}
    gr = extract_grounding(tmp_path, None, tmp_path, planes=planes)
    assert len(gr.episodes) == 2
    assert gr.excluded == [{"episode": 2, "orig_episode": None, "reason": "lost_tracking"}]
    e = gr.episodes[0]
    assert e["table_h0"] == pytest.approx(0.2)
    np.testing.assert_allclose(np.asarray(e["start_T_L"])[:3, 3], [0, 0, 0.2], atol=1e-9)
    # static camera: tilt = 45 deg, object = target
    assert e["grasp_tilt_deg"] == pytest.approx(45.0, abs=1e-6)
    np.testing.assert_allclose(e["object_pose_L"], e["target_pose_L"], atol=1e-9)
    np.testing.assert_allclose(e["grasp_q_real"], [1.2, 0.6], atol=1e-9)
    gr.to_json(tmp_path / "grounding.json")
    gr2 = Grounding.from_json(tmp_path / "grounding.json")
    assert gr2.episodes == gr.episodes and gr2.excluded == gr.excluded
    assert "kept 2/3" in gr.summary()


def _red_cube_spec(detect: bool):
    from grabette_simgen.spec import load_task
    spec = load_task(Path(__file__).resolve().parents[1] / "grabette_simgen" / "tasks"
                     / "red_cube_green_tray")
    # detect is on in the shipped task.yaml (since Task 10a-fix); set it explicitly here
    from grabette_simgen.spec import DetectSpec
    spec.objects["cube"] = spec.objects["cube"].model_copy(
        update={"detect": DetectSpec(method="color") if detect else None})
    # the tray's vision pose (Task 10d) needs real videos: off in these synthetic tests
    spec.objects["tray"] = spec.objects["tray"].model_copy(update={"detect": None})
    return spec


def _synthetic(tmp_path, monkeypatch, spec, detections=None):
    import grabette_simgen.grounding as g
    eps = _fake_dataset(2)
    monkeypatch.setattr(g, "_read_clean", lambda root: (eps, [np.zeros((len(a), 1)) for a in eps], FPS))
    if detections is not None:
        monkeypatch.setattr(g, "vision_detections", lambda *a, **k: detections)
    c = np.cos(np.pi / 4)
    planes = {i: (np.array([0.0, -c, -c]), 0.2) for i in range(2)}
    return extract_grounding(tmp_path, None, tmp_path, planes=planes, spec=spec)


def _check_grasp_T_obj(e, size_z):
    """grasp_T_obj = root at the grasp in the object frame (box centre, object yaw)."""
    x, y, yaw = e["object_pose_L"]
    T_L_obj = np.eye(4)
    T_L_obj[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
    T_L_obj[:3, 3] = [x, y, size_z / 2]
    T_L_g = T_L_obj @ np.asarray(e["grasp_T_obj"])
    np.testing.assert_allclose(T_L_g[:3, :3], e["grasp_R_L"], atol=1e-9)


def test_grounding_without_detect_uses_fingertip(tmp_path, monkeypatch):
    gr = _synthetic(tmp_path, monkeypatch, _red_cube_spec(detect=False))
    for e in gr.episodes:
        assert e["object_pose_source"] == "fingertip"
        assert e["object_pose_L"] == e["object_pose_fingertip_L"]
        assert e["object_spread_xy"] is None
        _check_grasp_T_obj(e, 0.025)


def test_grounding_vision_pose_and_fallback(tmp_path, monkeypatch):
    """Episode 0: 4 consistent detections -> vision (median, spread); episode 1: only
    2 detections (< 3) -> fingertip fallback."""
    det = {0: [(0.20, 0.01, 0.10), (0.21, 0.01, 0.12), (0.20, 0.02, -1.45), (0.20, 0.01, 0.11)],
           1: [(0.3, 0.0, 0.0), (0.3, 0.0, 0.0)]}
    gr = _synthetic(tmp_path, monkeypatch, _red_cube_spec(detect=True), det)
    e0, e1 = gr.episodes
    assert e0["object_pose_source"] == "vision" and e1["object_pose_source"] == "fingertip"
    x, y, yaw = e0["object_pose_L"]
    assert (x, y) == pytest.approx((0.20, 0.01))
    # yaw: circular median mod 90 deg (-1.45 rad == 0.1208 rad mod pi/2)
    assert yaw == pytest.approx(0.11, abs=0.01)
    assert e0["object_detect_n"] == 4 and 0 < e0["object_spread_xy"] < 0.01
    for e in gr.episodes:
        _check_grasp_T_obj(e, 0.025)
    assert "vision 1/2" in gr.summary()


def test_vision_pairs_cam0_frames_with_time_shifted_poses(tmp_path, monkeypatch):
    """cam0 frame k was captured at t_k + rig.cam0_time_offset_s on the pose clock
    (Task 10a-fix2), so the localizer gets the pose interpolated at k + dt * fps."""
    import dataclasses

    import grabette_simgen.grounding as g
    from grabette_simgen.frames import interp_poses
    from grabette_simgen.rig import default_rig
    eps = _fake_dataset(1)
    eps[0][:, 0] = np.linspace(0.0, 0.3, len(eps[0]))             # pose frame moves along x
    monkeypatch.setattr(g, "_read_clean", lambda root: (eps, [np.zeros((len(eps[0]), 1))], FPS))
    seen = {}

    def fake_detections(clean_root, jobs, rgba, size, workers=1, rig=None):
        seen["jobs"] = jobs
        return {}
    monkeypatch.setattr(g, "vision_detections", fake_detections)
    from grabette_simgen.rig import Rig
    devs = []                                     # Task 10a-mount: the episode device's cam0 mount
    monkeypatch.setattr(Rig, "cam0_mount", lambda self, dev: devs.append(dev) or (1.0, 2.0, 3.0))
    rig = dataclasses.replace(default_rig(), cam0_time_offset_s=0.05, pose_origin_offset_m=(0.01, -0.02, 0.0),
                              pose_origin_rotvec_deg=(1.0, 0.5, -0.5))
    c = np.cos(np.pi / 4)
    gr = extract_grounding(tmp_path, None, tmp_path, planes={0: (np.array([0.0, -c, -c]), 0.2)},
                           spec=_red_cube_spec(detect=True), rig=rig)
    e = gr.episodes[0]
    T_L = g.root_poses_L(eps[0], np.asarray(e["start_T_L"]), rig.pose_origin_offset_m,
                         rig.pose_origin_rotvec_deg)
    (ep, lo, hi, T, mount), = seen["jobs"]
    assert mount == (1.0, 2.0, 3.0) and devs == [e["device_id"]]
    assert hi - lo > 10
    for k in range(lo, hi + 1):
        np.testing.assert_allclose(T[k], interp_poses(T_L, np.array([k + 0.05 * FPS]))[0], atol=1e-12)
    assert abs(T[lo][0, 3] - T_L[lo][0, 3]) > 1e-3                 # really shifted (1.5 frames)
    assert gr.meta["rig"]["cam0_time_offset_s"] == 0.05


def test_fps_override_is_the_time_base(tmp_path, monkeypatch):
    """Task 11b: `fps` (the true rate of a mislabelled export) replaces the labelled one for
    the times, windows and cam0 pairing, and is recorded with the label."""
    import dataclasses

    import grabette_simgen.grounding as g
    from grabette_simgen.frames import interp_poses
    from grabette_simgen.rig import default_rig
    eps = _fake_dataset(1)
    eps[0][:, 0] = np.linspace(0.0, 0.3, len(eps[0]))
    monkeypatch.setattr(g, "_read_clean", lambda root: (eps, [np.zeros((len(eps[0]), 1))], FPS))
    seen = {}
    monkeypatch.setattr(g, "vision_detections", lambda clean_root, jobs, *a, **k: seen.setdefault("jobs", jobs) and {})
    rig = dataclasses.replace(default_rig(), cam0_time_offset_s=0.05)
    c = np.cos(np.pi / 4)
    kw = dict(planes={0: (np.array([0.0, -c, -c]), 0.2)}, spec=_red_cube_spec(detect=True), rig=rig)
    lab = extract_grounding(tmp_path, None, tmp_path, **kw)
    seen.clear()
    true = extract_grounding(tmp_path, None, tmp_path, fps=FPS / 2, **kw)
    assert lab.meta["fps"] == FPS and "fps_labelled" not in lab.meta
    assert true.meta["fps"] == FPS / 2 and true.meta["fps_labelled"] == FPS
    e0, e1 = lab.episodes[0], true.episodes[0]
    assert e0["grasp_frame"] == e1["grasp_frame"]                     # frames: same events
    assert e1["t_grasp_s"] == pytest.approx(2 * e0["t_grasp_s"])      # seconds: the true rate
    (_, lo, hi, T, _), = seen["jobs"]
    T_L = g.root_poses_L(eps[0], np.asarray(e1["start_T_L"]), rig.pose_origin_offset_m, rig.pose_origin_rotvec_deg)
    np.testing.assert_allclose(T[lo], interp_poses(T_L, np.array([lo + 0.05 * FPS / 2]))[0], atol=1e-12)


@pytest.mark.parametrize("n_kept, code", [(4, 0), (3, 1)])
def test_cli_ground_exit_code(tmp_path, monkeypatch, n_kept, code):
    from click.testing import CliRunner

    import grabette_simgen.grounding as g
    from grabette_simgen.cli import main
    gr = Grounding(episodes=[], excluded=[{"episode": 0, "orig_episode": 0, "reason": "no_grasp"}])
    monkeypatch.setattr(g, "extract_grounding", lambda *a, **k: gr)
    monkeypatch.setattr(Grounding, "kept_fraction", property(lambda self: n_kept / 5))
    out = tmp_path / "grounding.json"
    res = CliRunner().invoke(main, ["ground", str(tmp_path), "--raw-repo", "x/y",
                                    "--orig-root", str(tmp_path), "--out", str(out)])
    assert res.exit_code == code, res.output
    assert out.is_file()


def test_extract_needs_planes_without_raw_repo(tmp_path):
    with pytest.raises(ValueError):
        extract_grounding(tmp_path, None, tmp_path)


# --- real data ---------------------------------------------------------------

@pytest.fixture(scope="module")
def real_grounding():
    if not (CLEAN.is_dir() and ORIG.is_dir()):
        pytest.skip("red-cube data absent")
    return extract_grounding(CLEAN, RAW_REPO, CLEAN.parent, orig_root=ORIG)


def test_real_grasp_height(real_grounding):
    """With the measured rig correction (hand-eye dR, t; Task 10a-fix2), the fingertip
    midpoint at the grasp sits at the cube centre height: p50 of (grasp_point_z - 12.5
    mm, the red cube's half height) in [-8, +5] mm (without any offset ~ +14.5)."""
    h = np.array([e["grasp_point_z"] for e in real_grounding.episodes]) - 0.0125
    assert -0.008 <= np.median(h) <= 0.005, np.median(h)
    devs = {e["device_id"] for e in real_grounding.episodes}
    assert devs == {"grabette-35ed8c08", "grabette-14aafbf5"}
    # one rig-wide correction and cam0 time offset, stored in the grounding's rig meta
    from grabette_simgen.rig import rig_correction
    c, r = rig_correction("dcam_left"), real_grounding.meta["rig"]
    assert r["pose_origin_offset_m"] == list(c["pose_origin_offset_m"])
    assert r["pose_origin_rotvec_deg"] == list(c["pose_origin_rotvec_deg"])
    assert r["cam0_time_offset_s"] == c["cam0_time_offset_s"]
    assert all("pose_origin_offset_m" not in e for e in real_grounding.episodes)


def test_real_grounding(real_grounding):
    gr = real_grounding
    total = len(gr.episodes) + len(gr.excluded)
    assert total == 177
    assert len(gr.episodes) >= 0.8 * total, gr.summary()
    assert 0.10 <= np.median([e["table_h0"] for e in gr.episodes]) <= 0.40
    d = [np.hypot(*(np.subtract(e["object_pose_L"][:2], e["target_pose_L"][:2])))
         for e in gr.episodes]
    assert 0.15 <= np.median(d) <= 0.45

"""Tray (place target) localization and release onset (Task 10d)."""
import dataclasses
import functools
import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402

import grabette_simgen  # noqa: E402
from grabette_simgen.localize import (  # noqa: E402
    combine,
    combine_tray,
    localize_tray,
    tray_period,
    segment_tray,
    wrist_camera_in_root,
)

RED_CUBE = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"


def _wrap180(a: float) -> float:
    return (a + math.pi / 2) % math.pi - math.pi / 2


def _wrap(a: float, period: float) -> float:
    return (a + period / 2) % period - period / 2


def _rect_tray(spec):
    """The task tray made 30 mm longer along x (a rectangle: yaw mod 180 deg)."""
    t = spec.objects["tray"]
    return t.model_copy(update={"top": [t.top[0] + 0.03, t.top[1]], "base": [t.base[0] + 0.03, t.base[1]]})


def _look_at(target, dist, elev_deg, azim_deg, aim_off=(0.0, 0.0)) -> np.ndarray:
    """Optical frame (x right, y down, z forward) in L, `dist` from `target` at the given
    elevation / azimuth, aimed at target + aim_off (m, L xy)."""
    e, a = math.radians(elev_deg), math.radians(azim_deg)
    p = np.asarray(target) + dist * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    z = np.asarray(target) + [aim_off[0], aim_off[1], 0.0] - p
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.c_[x, np.cross(z, x), z]
    T[:3, 3] = p
    return T


# (tray pose in L, camera distance, elevation, azimuth, aim offset): full views, and
# views with the tray partly hidden by the gripper or cut by the frame border
CASES = [((0.30, 0.25, 0.3), 0.40, 45, 200, (0.0, 0.0)),
         ((0.30, 0.25, 0.3), 0.30, 55, 250, (0.0, 0.0)),
         ((0.20, 0.30, -1.2), 0.45, 40, 180, (0.0, 0.0)),
         ((0.25, 0.20, 1.0), 0.35, 50, 220, (0.10, 0.0)),       # off-centre
         ((0.25, 0.20, 1.0), 0.25, 60, 200, (0.0, 0.08)),       # partly behind the gripper
         ((0.35, 0.10, 0.0), 0.22, 65, 180, (0.05, 0.05)),      # partly behind the gripper
         ((0.30, 0.30, 0.6), 0.30, 50, 200, (0.0, -0.17))]      # cut by the frame border


@functools.lru_cache(maxsize=None)
def _render(i: int, rect: bool = False):
    """(spec, true tray pose, image, camera in L) of CASES[i] (floating embodiment, no
    randomization, the cube in the tray); rect: the rectangular variant `_rect_tray`."""
    from grabette_simgen.embodiments import get_embodiment
    from grabette_simgen.sampling import SceneSample
    from grabette_simgen.scene import build_scene
    from grabette_simgen.spec import load_task
    spec = load_task(RED_CUBE)
    if rect:
        spec.objects["tray"] = _rect_tray(spec)
    emb = get_embodiment("floating")
    pose, d, el, az, off = CASES[i]
    scene = SceneSample(poses={"cube": (pose[0], pose[1], 0.2), "tray": pose}, table_h0=0.2)
    T_cam = _look_at([pose[0], pose[1], 0.0], d, el, az, off)
    T_root = T_cam @ np.linalg.inv(wrist_camera_in_root())
    model, _ = build_scene(spec, emb, scene, None)
    sim = emb.make_sim(model)
    emb.reset(sim, dataclasses.replace(scene, start_T_L=T_root))
    return spec, pose, sim.render_camera(out_size=(960, 720)), T_cam


def test_localize_tray_sim_ground_truth():
    """Known tray poses, rendered wrist views (incl. partial views): every accepted fit
    within 3 mm / 2 deg (yaw modulo the tray's symmetry), and all full / off-centre
    views accepted. The task tray (square, yaw mod 90 deg) and a rectangular variant
    (mod 180 deg)."""
    rows = []
    for i in range(len(CASES)):
        spec, pose, img, T_cam = _render(i, rect=i % 2 == 1)
        tspec = spec.objects["tray"]                      # the rendered one (rect variant included)
        per = tray_period(tspec)
        tray, known = segment_tray(img, tspec.rgba, [spec.objects["cube"].rgba])
        r = localize_tray(tray, known, T_cam, tspec)
        if r is None:
            rows.append((i, None))
            continue
        assert -per / 2 <= r[2] < per / 2
        exy = math.hypot(r[0] - pose[0], r[1] - pose[1])
        eyaw = abs(math.degrees(_wrap(r[2] - pose[2], per)))
        rows.append((i, round(exy * 1e3, 2), round(eyaw, 2), round(r[3], 2)))
        assert exy <= 0.003 and eyaw <= 2.0, rows
    print("\ncase, xy err (mm), yaw err (deg), visible:", *rows, sep="\n  ")
    assert all(r[1] is not None for r in rows[:4]), rows


def test_combine_yaw_mod_180():
    """Yaws around +-90 deg (the same rectangle) combine to ~90 deg, not to 0."""
    d = [(0.1, 0.2, math.radians(a)) for a in (88.0, 89.0, -89.0, -88.5, 89.5)]
    c = combine(d, period=math.pi)
    assert abs(_wrap180(c["yaw"] - math.pi / 2)) < math.radians(1.0)
    assert c["spread_yaw_deg"] < 2.0                          # std of 88..91.5 deg: 1.3
    assert -math.pi / 2 <= c["yaw"] < math.pi / 2
    # the cube's default (mod 90) is unchanged: 44 and -44 deg are 2 deg apart
    c4 = combine([(0, 0, math.radians(a)) for a in (44.0, -44.0, 45.0)])
    assert abs(math.degrees(c4["yaw"])) > 43.0


def test_tray_fallback_when_not_seen():
    """Not seen, too few frames or too spread: release-point fallback, recorded."""
    from grabette_simgen.grounding import _set_target_pose
    from grabette_simgen.spec import load_task
    tspec = load_task(RED_CUBE).objects["tray"]
    for dets in ([], [(0.3, 0.3, 0.1, 1, 0.1, 0)] * 2,
                 [(0.3, 0.3, 0.1), (0.4, 0.3, 0.1), (0.3, 0.4, 0.1), (0.35, 0.2, 0.1)]):
        e = {"target_pose_L": [0.2, 0.25, 1.0]}
        _set_target_pose(e, dets, tspec)
        assert e["target_pose_source"] == "release_point"
        assert e["target_pose_L"] == [0.2, 0.25, 1.0] == e["target_pose_release_L"]
    e = {"target_pose_L": [0.2, 0.25, 1.0]}
    _set_target_pose(e, [(0.30, 0.31, 0.1), (0.301, 0.309, 0.11), (0.299, 0.311, 0.09)], tspec)
    assert e["target_pose_source"] == "vision" and e["target_detect_n"] == 3
    np.testing.assert_allclose(e["target_pose_L"], [0.30, 0.31, 0.1], atol=2e-3)
    assert e["target_pose_release_L"] == [0.2, 0.25, 1.0]
    assert e["target_yaw_flip_frac"] is None                  # square tray: no flips to count
    assert combine_tray([], tspec) is None


def test_tray_period_from_aspect():
    """The yaw symmetry follows the tray's aspect: square -> 90 deg, rectangle -> 180."""
    from grabette_simgen.spec import load_task
    spec = load_task(RED_CUBE)
    assert tray_period(spec.objects["tray"]) == math.pi / 2          # the estimated square tray
    assert tray_period(_rect_tray(spec)) == math.pi
    # combine_tray wraps with it: 44 and -44 deg are the same square, 88 deg apart for a rectangle
    d = [(0.3, 0.3, math.radians(a)) for a in (44.0, -44.0, 45.0, -45.0)]
    assert combine_tray(d, spec.objects["tray"])["spread_yaw_deg"] < 2.0
    assert combine_tray(d, _rect_tray(spec)) is None


def test_release_onset():
    """Episode-35-like trace: held 1.2, opens to 0.75 at 4 s (cube dropped), rests there,
    crosses the 35% threshold at 5.5 s: the release is the opening (~4 s)."""
    from grabette_simgen.grounding import detect_events, release_onset
    fps = 30
    t = np.arange(int(7 * fps)) / fps
    x = np.where(t < 1.0, 0.36, 1.2)
    x = np.where(t >= 4.0, 0.75, x)
    x = np.where(t >= 5.5, 0.5, x)
    ev = detect_events(x, fps)
    assert abs(ev.release - 5.5 * fps) <= 1
    k = release_onset(x, ev.grasp + 5, ev.release)
    assert abs(k - (4.0 * fps - 1)) <= 1
    # a clean open: onset = the last held frame before the drop
    y = np.where((t >= 1.0) & (t < 5.0), 1.2, 0.3)
    ev = detect_events(y, fps)
    assert abs(release_onset(y, ev.grasp, ev.release) - ev.release) <= 1


def test_grounding_tray_pose_wiring(tmp_path, monkeypatch):
    """extract_grounding with a tray `detect:`: localization window around the release
    onset, target_pose_L = the combined tray pose, the release point kept; an episode
    without detections falls back to the release point."""
    import grabette_simgen.grounding as g
    from grabette_simgen.spec import DetectSpec, load_task
    fps = 30
    t = np.arange(7 * fps) / fps
    eps = []
    for _ in range(2):
        a = np.zeros((len(t), 8))
        a[:, 3:6] = [-1.209, 1.209, -1.209]
        a[:, 6] = np.where((t >= 2.0) & (t < 5.0), 1.2, 0.0)
        eps.append(a)
    monkeypatch.setattr(g, "_read_clean", lambda root: (eps, [np.zeros((len(a), 1)) for a in eps], fps))
    seen = {}

    def fake_tray(root, jobs, tspec, cube_rgba=None, workers=1, rig=None):
        seen["jobs"], seen["cube"] = jobs, cube_rgba
        return {0: [(0.30, 0.31, 0.1, 1.0, 0.1, k) for k in range(5)]}
    monkeypatch.setattr(g, "tray_detections", fake_tray)
    spec = load_task(RED_CUBE)
    spec.objects["cube"] = spec.objects["cube"].model_copy(update={"detect": None})
    spec.objects["tray"] = spec.objects["tray"].model_copy(update={"detect": DetectSpec(method="color")})
    c = np.cos(np.pi / 4)
    gr = g.extract_grounding(tmp_path, None, tmp_path, planes={i: (np.array([0.0, -c, -c]), 0.2) for i in range(2)},
                             spec=spec)
    e0, e1 = gr.episodes
    r = e0["release_frame"]
    assert e0["release_cross_frame"] >= r
    assert [j[1:3] for j in seen["jobs"]] == [g.tray_window(r, len(t), fps)] * 2
    assert seen["cube"] == list(spec.objects["cube"].rgba)
    assert e0["target_pose_source"] == "vision"
    np.testing.assert_allclose(e0["target_pose_L"], [0.30, 0.31, 0.1], atol=1e-9)
    assert e1["target_pose_source"] == "release_point"
    assert e1["target_pose_L"] == e1["target_pose_release_L"]
    assert gr.meta["target"] == "tray"
    assert "target pose: vision 1/2" in gr.summary()


def test_shipped_grounding_tray_consistent():
    """The shipped red-cube grounding: tray vision for >= 90% of the episodes, and the
    release point (hold point at the release onset) inside the vision tray's inner rim in
    >= 95% of them (Task 10d: 152/153; ep 18 releases with a ~0.03 rad proximal opening,
    below the onset rule's 10%, so its onset is ~0.6 s late)."""
    import json
    from grabette_simgen.spec import load_task
    E = json.loads((RED_CUBE / "grounding.json").read_text())["episodes"]
    t = load_task(RED_CUBE).objects["tray"]
    hx, hy = (t.top[0] - t.wall) / 2, (t.top[1] - t.wall) / 2
    vis = [e for e in E if e["target_pose_source"] == "vision"]
    assert len(vis) >= 0.9 * len(E)
    inside = 0
    for e in vis:
        x, y, yaw = e["target_pose_L"]
        dx, dy = e["target_pose_release_L"][0] - x, e["target_pose_release_L"][1] - y
        c, s = math.cos(yaw), math.sin(yaw)
        inside += abs(c * dx + s * dy) <= hx and abs(-s * dx + c * dy) <= hy
    assert inside >= 0.95 * len(vis), (inside, len(vis))

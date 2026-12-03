"""Vision-based object localization (Task 10b): camera model, sim ground truth, real data."""
import dataclasses
import functools
import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import grabette_simgen  # noqa: E402
from grabette_simgen.localize import (  # noqa: E402
    localize_box,
    localize_episode,
    project,
    segment,
    wrist_camera_in_root,
)

RED_CUBE = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"
DATA = Path("/home/steve/grabette-work/put_red_cube_green_box")
CLEAN, ORIG = DATA / "pipeline" / "clean", DATA / "raw"
RAW_REPO = "glannuzel/put-red-cube-in-green-box-raw"
FPS = 30


def _wrap90(a: float) -> float:
    """Angle (rad) modulo 90 deg, in [-45, 45) deg."""
    q = math.pi / 2
    return (a + q / 2) % q - q / 2


@functools.lru_cache(maxsize=None)
def _sim_views(seed: int):
    """Grounded scene of `seed` (no randomization: no distractors, plain textures),
    rendered from the start pose and 5 pre-grasp poses of the grounded pick skill,
    sampled over [grasp - 2.0 s, grasp - 0.3 s] (the real localization window).
    Returns (cube spec, cube (x, y, yaw) in L, frames {k: img}, T_L_root (6,4,4))."""
    from grabette_simgen.embodiments import get_embodiment
    from grabette_simgen.grounding import load_grounding
    from grabette_simgen.randomize import sample_randomization
    from grabette_simgen.runner import plan_episode, rig_mounts
    from grabette_simgen.sampling import sample_scene, sample_style
    from grabette_simgen.scene import build_scene
    from grabette_simgen.spec import load_task

    spec = load_task(RED_CUBE)
    g = load_grounding(RED_CUBE, spec, pool=False)
    emb = get_embodiment("floating")
    rng = np.random.default_rng(seed)                       # same draws as runner.run_episode
    scene = sample_scene(spec, g, rng)
    sample_randomization(spec.environment.randomize, scene, spec, rng, rig_mounts(emb.rig), g.realism)
    style = sample_style(g, rng)
    plan = plan_episode(spec, scene, style)
    # arrival at the grasp pose = the first "track" waypoint (Task 10c; was the one before "close")
    t_grasp = next(w.t for w in plan.waypoints if w.grip == "track")
    ts = np.linspace(max(0.0, t_grasp - 2.0), t_grasp - 0.3, 5)
    poses = [np.asarray(scene.start_T_L, dtype=float)] + [plan.sample(t)[0] for t in ts]

    model, _ = build_scene(spec, emb, scene, None)
    sim = emb.make_sim(model)
    frames = {}
    for k, T in enumerate(poses):
        emb.reset(sim, dataclasses.replace(scene, start_T_L=T))   # gripper at T, fingers open
        frames[k] = sim.render_camera(out_size=(960, 720))
    return spec.objects["cube"], scene.poses["cube"], frames, np.stack(poses)


def _cube_corners_L(pose, size) -> np.ndarray:
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    out = []
    for dx in (-0.5, 0.5):
        for dy in (-0.5, 0.5):
            for z in (0.0, size[2]):
                out.append([x + c * dx * size[0] - s * dy * size[1],
                            y + s * dx * size[0] + c * dy * size[1], z])
    return np.array(out)


@pytest.mark.needs_library
def test_camera_extrinsics_roundtrip():
    """The module's camera (extrinsics from grabette_grasp.xml + scaled KB8) puts the
    sim cube where the sim renderer draws it: projected-silhouette centroid vs
    rendered-mask centroid within 3 px, and the projected cube centre on the mask."""
    cube, pose, frames, T = _sim_views(0)
    k = len(frames) - 1                                      # closest pre-grasp view
    T_L_cam = T[k] @ wrist_camera_in_root()
    mask = segment(frames[k], cube.rgba, reject_occluded=False)
    assert mask.sum() > 200

    def to_cam(P):
        P = np.c_[P, np.ones(len(P))] @ np.linalg.inv(T_L_cam).T
        return P[:, :3]

    uv = project(to_cam(_cube_corners_L(pose, cube.size)))
    proj = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(proj, cv2.convexHull(np.round(uv).astype(np.int32)), 1)
    c_mask = np.argwhere(mask).mean(axis=0)[::-1]
    c_proj = np.argwhere(proj).mean(axis=0)[::-1]
    assert np.linalg.norm(c_mask - c_proj) <= 3.0, (c_mask, c_proj)
    centre = project(to_cam(np.array([[pose[0], pose[1], cube.size[2] / 2]])))[0]
    assert mask[int(round(centre[1])), int(round(centre[0]))]


@pytest.mark.needs_library
def test_localize_sim_ground_truth():
    """20 grounded sim scenes: xy error <= 5 mm and yaw error <= 8 deg (mod 90) on >= 18."""
    ok, rows = 0, []
    for seed in range(20):
        cube, pose, frames, T = _sim_views(seed)
        r = localize_episode(frames, T, cube, 0, len(frames) - 1)
        if r is None:
            rows.append((seed, None))
            continue
        x, y, yaw, n = r
        exy = math.hypot(x - pose[0], y - pose[1])
        eyaw = abs(math.degrees(_wrap90(yaw - pose[2])))
        rows.append((seed, round(exy * 1e3, 2), round(eyaw, 2), n))
        ok += exy <= 0.005 and eyaw <= 8.0
    print("\nseed, xy err (mm), yaw err (deg), n_used:", *rows, sep="\n  ")
    assert ok >= 18, rows


@pytest.mark.needs_library
def test_localize_rejects_wrong_size():
    """A cube blob scaled x2 (about its centroid) is not the spec cube: None."""
    cube, pose, frames, T = _sim_views(0)
    k = len(frames) - 1
    T_L_cam = T[k] @ wrist_camera_in_root()
    mask = segment(frames[k], cube.rgba)
    assert localize_box(mask, T_L_cam, cube.size) is not None
    cy, cx = np.argwhere(mask).mean(axis=0)
    A = np.array([[2.0, 0.0, -cx], [0.0, 2.0, -cy]])        # x2 about the centroid
    big = cv2.warpAffine(mask.astype(np.uint8), A, mask.shape[::-1], flags=cv2.INTER_NEAREST) > 0
    assert big.sum() > 3 * mask.sum()
    assert localize_box(big, T_L_cam, cube.size) is None


@pytest.mark.skipif(not (CLEAN.is_dir() and ORIG.is_dir()), reason="red-cube data absent")
# Task 10a-fix2: with the measured hand-eye rig correction (dR, t) and the cam0 time
# offset, the median vision spread is 7.7 mm (> 5; 10a-fix's per-device t-only data fit:
# 3.7 mm) and |vision - fingertip| p50 20.8 mm. The hand-eye was measured on another
# device (grabette-6867809a); see the task-10a-fix2 report (residual check). Not loosened.
# Task 10a-mount (per-unit cam0 mounts): spread p50 5.4 mm, |vision - fingertip| p50 10.1 mm.
@pytest.mark.xfail(strict=True, reason="vision spread p50 5.4 mm > 5 mm (hand-eye rig correction "
                                       "+ cam0 mounts; task-10a-mount report)")
def test_real_vision_grounding():
    """Real red-cube demos: >= 80% vision poses, median spread <= 5 mm; the
    vision - fingertip xy offset is reported (sanity bound only)."""
    from grabette_simgen.grounding import extract_grounding
    from grabette_simgen.spec import DetectSpec, load_task
    spec = load_task(RED_CUBE)
    assert spec.objects["cube"].detect == DetectSpec(method="color")      # on in task.yaml (10a-fix)
    gr = extract_grounding(CLEAN, RAW_REPO, CLEAN.parent, orig_root=ORIG, spec=spec, workers=4)
    E = gr.episodes
    vis = [e for e in E if e["object_pose_source"] == "vision"]
    print("\n" + gr.summary())
    assert len(vis) >= 0.8 * len(E), f"vision {len(vis)}/{len(E)}"
    assert np.median([e["object_spread_xy"] for e in vis]) <= 0.005
    off = [math.dist(e["object_pose_L"][:2], e["object_pose_fingertip_L"][:2]) for e in vis]
    print(f"vision - fingertip xy offset (mm): p50 {np.median(off) * 1e3:.1f}  "
          f"p90 {np.percentile(off, 90) * 1e3:.1f}")
    assert 0.0 < np.median(off) < 0.040
    for e in E:                                              # object frame: box centre, vision yaw
        T = np.asarray(e["grasp_T_obj"])
        assert T.shape == (4, 4) and np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-6)

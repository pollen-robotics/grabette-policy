"""Build stage (realism_build.py) on a synthetic fixture: frames rendered analytically from a
known tablecloth seen by the rig's KB8 camera in three episodes whose L frames differ by
small planar moves. The fusion is deterministic and finds the table edge."""
import math

import cv2
import numpy as np
import pytest

from grabette_simgen import realism_build as B
from grabette_simgen.rig import default_rig

TEX_RES = 0.001                                  # synthetic world texture, m/px
TX0, TX1, TY0, TY1 = -0.30, 0.70, -0.25, 0.55    # the cloth (table) in the world; floor outside
EDGE_Y = TY0                                     # the -y table edge the fixture must find
CAM = default_rig().camera(B.IMG_W, B.IMG_H)
# episode L frames in the world: (yaw deg, tx, ty)
EPISODES = {0: (0.0, 0.0, 0.0), 1: (2.0, 0.02, -0.01), 2: (-1.5, -0.015, 0.02)}


def _texture() -> np.ndarray:
    """Bright periodic tiles (a lattice for the hole fill) + unique blobs (SIFT features)."""
    rng = np.random.default_rng(0)
    tile = (rng.uniform(170, 235, (60, 60, 3))).astype(np.uint8)
    tile = cv2.GaussianBlur(tile, (0, 0), 3)
    cv2.circle(tile, (30, 30), 12, (230, 190, 175), -1)
    h, w = round((TY1 - TY0) / TEX_RES), round((TX1 - TX0) / TEX_RES)
    tex = np.tile(tile, (h // 60 + 1, w // 60 + 1, 1))[:h, :w].copy()
    for _ in range(900):
        c = tuple(int(v) for v in rng.uniform(150, 245, 3))
        cv2.circle(tex, (int(rng.integers(w)), int(rng.integers(h))), int(rng.integers(3, 9)), c, -1)
    return tex


def _pose(x, y, yaw, tilt=math.radians(50), z=0.30) -> np.ndarray:
    """Optical frame looking forward along yaw, pitched `tilt` down, at (x, y, z)."""
    fwd = np.array([math.cos(tilt) * math.cos(yaw), math.cos(tilt) * math.sin(yaw), -math.sin(tilt)])
    right = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
    T = np.eye(4)
    T[:3, :3] = np.stack([right, np.cross(fwd, right), fwd], axis=1)
    T[:3, 3] = (x, y, z)
    return T


def _planar(yaw_deg, tx, ty) -> np.ndarray:
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    T = np.eye(4)
    T[:2, :2], T[:2, 3] = [[c, -s], [s, c]], (tx, ty)
    return T


def _render(tex: np.ndarray, T_world_cam: np.ndarray) -> np.ndarray:
    v, u = np.mgrid[0:B.IMG_H, 0:B.IMG_W]
    d = CAM.rays(np.c_[u.ravel(), v.ravel()]) @ T_world_cam[:3, :3].T
    o = T_world_cam[:3, 3]
    t = np.where(d[:, 2] < -1e-6, -o[2] / np.minimum(d[:, 2], -1e-6), np.inf)
    hit = o[:2] + t[:, None] * d[:, :2]
    mx = ((hit[:, 0] - TX0) / TEX_RES - 0.5).reshape(B.IMG_H, B.IMG_W).astype(np.float32)
    my = ((TY1 - hit[:, 1]) / TEX_RES - 0.5).reshape(B.IMG_H, B.IMG_W).astype(np.float32)
    floor = np.isfinite(t) & (t < 3)
    img = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(120, 112, 100))
    img[~floor.reshape(B.IMG_H, B.IMG_W)] = (60, 60, 70)
    return img


@pytest.fixture(scope="module")
def collected():
    return _collect(1.0)


@pytest.fixture(scope="module")
def collected_dark():
    """A darker session (Task 11a fix round 1: session 2's cloth fell under the absolute
    V_CLOTH): the same cloth at 0.82 x the brightness, the same floor."""
    return _collect(0.82)


def _collect(gain: float):
    tex = np.clip(_texture().astype(float) * gain, 0, 255).astype(np.uint8)
    mask = np.zeros((B.IMG_H, B.IMG_W), bool)
    mask[int(B.GRIPPER_BAND * B.IMG_H):] = True
    eps, object_xy = {}, {}
    for ep, (yaw, tx, ty) in EPISODES.items():
        T_wL = _planar(yaw, tx, ty)
        poses = {}
        for k in range(24):                      # a sweep over the table, in the episode's L
            a = k / 23
            poses[k] = _pose(0.05 + 0.25 * a, -0.10 + 0.25 * math.sin(3 * a), math.radians(-40 + 80 * a))
        frames = {k: _render(tex, T_wL @ T) for k, T in poses.items()}
        eps[ep] = B.collect_episode(frames, poses, CAM, mask)
        object_xy[ep] = [(0.25, 0.0), (0.30, 0.15)]
    return eps, object_xy


def test_fuse_deterministic_and_finds_edge(collected):
    _check_fusion(*collected)


def test_darker_session_edges(collected_dark):
    """A darker session: the cloth threshold follows its own cloth (below V_CLOTH), the -y
    edge is still found where it is, and no side is estimated anywhere else."""
    a = _check_fusion(*collected_dark)
    assert a["stats"]["v_cloth_threshold"] < B.V_CLOTH


def _check_fusion(eps, object_xy) -> dict:
    fallback = (-0.15, 0.65, -0.6, 0.6)
    footprints = [[0.2, 0.3, -0.05, 0.05]]
    a = B.fuse_session(eps, object_xy, fallback, footprints)
    b = B.fuse_session(eps, object_xy, fallback, footprints)
    assert a["rect"] == b["rect"] and a["rect_source"] == b["rect_source"]
    assert np.array_equal(a["table"], b["table"]) and np.array_equal(a["pano"], b["pano"])
    assert a["registration"] == b["registration"]
    assert a["stats"]["episodes_registered"] == len(EPISODES)
    # the -y edge is seen (floor beyond it); every side estimated from the frames lies near
    # the true edge in the reference L (small yaws: ~ the world edge, shifted)
    ref = a["stats"]["reference_episode"]
    yaw, tx, ty = EPISODES[ref]
    assert a["rect_source"]["y0"] == "demos"
    true = [TX0 - tx, TX1 - tx, TY0 - ty, TY1 - ty]
    for i, side in enumerate(("x0", "x1", "y0", "y1")):
        if a["rect_source"][side] == "demos":
            assert abs(a["rect"][i] - true[i]) < 0.03, (side, a["rect"], a["rect_source"])
        else:                                       # unobserved: the task.yaml fallback
            assert a["rect_source"][side] == "task.yaml" and abs(a["rect"][i] - fallback[i]) < B.RES
    rows, cols = B.rect_window(a["rect"])
    assert a["table"].shape == (rows.stop - rows.start, cols.stop - cols.start, 3)
    return a


def test_rect_keeps_object_footprints():
    cloth = np.zeros((B.MH, B.MW), bool)
    seen = np.ones((B.MH, B.MW), bool)
    c0, r0 = B._cell(-0.1, 0.3)
    c1, r1 = B._cell(0.5, -0.1)
    cloth[r0:r1, c0:c1] = True                     # cloth seen with floor beyond every side
    rect, src = B.estimate_table_rect(cloth, seen, (-0.15, 0.65, -0.6, 0.6), [[0.0, 0.1, -0.2, -0.15]])
    assert src["x0"] == "demos" and src["x1"] == "demos" and src["y1"] == "demos"
    assert src["y0"] == "demos+poses"              # the footprint at y -0.2 is kept on the table
    assert rect[2] <= -0.2 - B.POSE_MARGIN + B.RES
    assert abs(rect[0] - (-0.1)) < 2 * B.RES and abs(rect[1] - 0.5) < 2 * B.RES


# --- generic objects, gates, single-episode sets, session split (grab_coke_can, 2026-12-03) ---

def test_footprint_corners_any_primitive():
    """A cylinder's rims, a sphere's box; a mesh has no extent in the spec."""
    from grabette_simgen.spec import CylinderSpec, MeshSpec, SphereSpec
    cyl = B._footprint_corners(CylinderSpec(shape="cylinder", radius=0.033, height=0.115, rgba=[1, 0, 0, 1]),
                               (0.3, -0.1, 0.0))
    assert np.allclose(cyl[:, :2].min(0), [0.267, -0.133], atol=1e-3)
    assert np.allclose(cyl[:, :2].max(0), [0.333, -0.067], atol=1e-3)
    assert set(np.round(cyl[:, 2], 4)) == {0.0, 0.115}
    sph = B._footprint_corners(SphereSpec(shape="sphere", radius=0.02, rgba=[1, 0, 0, 1]), (0.0, 0.0, 0.0))
    assert np.isclose(sph[:, 2].max(), 0.04) and np.isclose(np.abs(sph[:, :2]).max(), 0.02)
    with pytest.raises(TypeError):
        B._footprint_corners(MeshSpec(shape="mesh", source="file", path="x.obj", rgba=[1, 0, 0, 1]), (0, 0, 0))


def test_object_phases_pick_and_place():
    """Picked object at its object pose before the grasp, at the target pose after the release;
    the target throughout; the in-hand frames dropped."""
    from pathlib import Path

    import grabette_simgen
    from grabette_simgen.spec import load_task
    spec = load_task(Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray")
    e = {"object_pose_L": [0.3, 0.0, 0.0], "target_pose_L": [0.3, 0.2, 0.0], "grasp_frame": 40, "release_frame": 90}
    ph = B.object_phases(spec, spec.objects, e)
    assert ph["drop"] == (40, 90)
    assert len(ph["before"]) == 2 and len(ph["after"]) == 2
    centre = lambda c: c[:, :2].mean(0)                       # noqa: E731
    assert any(np.allclose(centre(c), [0.3, 0.0], atol=1e-6) for c in ph["before"])
    assert not any(np.allclose(centre(c), [0.3, 0.0], atol=1e-6) for c in ph["after"])


def test_collect_object_mask_excludes_cells():
    """A frame fully covered by the object mask contributes no table cell."""
    tex = _texture()
    mask = np.zeros((B.IMG_H, B.IMG_W), bool)
    poses = {k: _pose(0.05 + 0.05 * k, 0.0, 0.0) for k in range(0, 9, 3)}
    frames = {k: _render(tex, T) for k, T in poses.items()}
    seen = B.collect_episode(frames, poses, CAM, mask)["count"].sum()
    hidden = B.collect_episode(frames, poses, CAM, mask, object_mask=lambda k: np.ones_like(mask))["count"].sum()
    assert seen > 0 and hidden == 0


def test_fuse_single_episode(collected):
    eps, object_xy = collected
    f = B.fuse_session(eps, object_xy, (-0.15, 0.65, -0.6, 0.6), [[0.2, 0.3, -0.05, 0.05]], single=True)
    st = f["stats"]
    assert st["mode"] == "single_episode" and st["episodes_registered"] == 1
    assert list(f["registration"]) == [str(st["reference_episode"])]


def test_set_problems():
    ok = {"mode": "registered", "episodes_registered": 8, "episodes_collected": 32, "pano_coverage_solid_angle": 0.47}
    assert B.set_problems(ok) == []
    coke = {**ok, "episodes_registered": 1, "episodes_collected": 67, "pano_coverage_solid_angle": 0.0}
    assert len(B.set_problems(coke)) == 2
    assert len(B.set_problems({**coke, "mode": "single_episode"})) == 1          # the panorama only
    assert B.set_problems({**coke, "mode": "single_episode", "pano_coverage_solid_angle": 0.3}) == []


def test_split_by_time():
    t = {3: 5000.0, 1: 0.0, 2: 100.0, 4: 5100.0, 5: 700.0}
    assert B.split_by_time(t, 600.0) == [[1, 2, 5], [3, 4]]
    assert B.split_by_time(t, 10_000.0) == [[1, 2, 5, 3, 4]]


def test_reference_prefers_bright_room():
    tab = {1: np.ones(9, bool), 2: np.ones(5, bool), 3: np.ones(7, bool)}
    assert B._reference(tab) == 1
    assert B._reference(tab, dark={1}) == 3
    assert B._reference(tab, dark={1, 2, 3}) == 1                   # all dark: the most table
    split = {1: (B.ROOM_DARK_BAND - 1, B.ROOM_DARK_HOUSING + 1), 2: (150.0, 150.0)}
    assert B.dark_episodes(split) == {1}

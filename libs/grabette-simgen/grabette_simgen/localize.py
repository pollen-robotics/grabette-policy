"""Vision-based object localization in the real wrist images (grounding, Task 10b).

The object pose of a demo is measured in the wrist-camera frames shortly before
the grasp, instead of being taken as the fingertip midpoint at the grasp (which
sits ~2 cm off, see the task-10 report).

Camera model
------------
* Intrinsics: the real RPi camera's KannalaBrandt8 calibration
  (`gripette_sim.camera`, 1296x972), scaled to the 960x720 dataset frames. The
  sim renders at 1296x972 and downsizes with cv2.resize (pixel-centre aligned),
  so u' = (u + 0.5) * s - 0.5: fx, fy scale by s, cx, cy as (c + 0.5) * s - 0.5.
* Extrinsics: `gripette_cam` of grabette_grasp.xml relative to `grabette_root`
  (== oak_l). MuJoCo cameras look along -z with +y up; the optical frame
  (OpenCV: x right, y down, z forward) is that frame rotated 180 deg about x,
  undoing the correction gen_grabette_grasp.py applied to the model's site.

Pose from a mask (`localize_box`)
---------------------------------
The silhouette of a box of height h resting on the table is lifted onto two
planes of L: z = h (its top face) and z = 0 (its footprint). On the plane
z = h the lifted silhouette is the top face PLUS the visible side faces smeared
toward the camera; on z = 0 it is the footprint plus the top face smeared away
from it. Their intersection is the footprint (up to a sliver at the lateral
corners). Using the top plane alone (the brief's step 1) overestimates the box
by up to its height times tan(view angle), ~25 mm at 45 deg: the far edge is
right, the near edge is not. `cv2.minAreaRect` of the intersection gives the
centre (x, y) and yaw (mod 90 deg).
"""
import functools
import glob
import json
import math
from pathlib import Path

import cv2
import mujoco
import numpy as np
from gripette_sim.camera import (
    CAMERA_CX, CAMERA_CY, CAMERA_FX, CAMERA_FY, CAMERA_HEIGHT, CAMERA_K1, CAMERA_K2, CAMERA_K3,
    CAMERA_K4, CAMERA_WIDTH, _kb8_inverse_theta,
)

IMG_W, IMG_H = 960, 720                     # dataset frames (and sim renders)
_S = IMG_W / CAMERA_WIDTH                   # 0.7407 (4:3 kept: IMG_H / CAMERA_HEIGHT too)
FX, FY = CAMERA_FX * _S, CAMERA_FY * _S
CX, CY = (CAMERA_CX + 0.5) * _S - 0.5, (CAMERA_CY + 0.5) * _S - 0.5
_K = (CAMERA_K1, CAMERA_K2, CAMERA_K3, CAMERA_K4)

# HSV colour threshold (OpenCV: H in [0, 180), S, V in [0, 255]) around the hue
# of the spec object's rgba. Red cube: spec hue 2, real cube hue ~175-180 (and
# 0-6), S 140-255, V 90-150 (task-10b report). HUE_TOL stays below the sim
# table's orange; S_MIN rejects the pastel pinks of the real tablecloth.
HUE_TOL = 8
S_MIN = 120
V_MIN = 50
MIN_BLOB_PX = 80             # smaller blobs are noise / a far, unmeasurable object
SIZE_TOL = 0.30              # fitted rectangle sides within +-30% of the spec size
MIN_DETECTIONS = 3           # localize_episode: fewer valid frames -> None
OCCLUSION_MARGIN_PX = 4      # gripper-occlusion region dilation (real vs sim mesh)
# Finger angles (SIM convention) whose renders make up the occlusion region:
# open, and slightly closed. The window ends 0.3 s before the grasp event
# (proximal threshold crossing, ~0.4 rad real), where the fingers are still
# near open; sweeping further (e.g. -0.6) would blank the region in front of
# the fingers, exactly where the object is just before the grasp.
OCCLUSION_PROXIMAL = (0.0, -0.15)
OCCLUSION_DISTAL = (0.0, 0.2)


# --- camera --------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def wrist_camera_in_oak() -> np.ndarray:
    """(4,4) optical frame (x right, y down, z forward) of the wrist camera in the
    oak_l (`grabette_root`) frame, from grabette_grasp.xml's `gripette_cam`."""
    from .frames import _grasp_model
    m, _ = _grasp_model()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)                  # the camera is rigid on grip_r: joints irrelevant
    root = m.body("grabette_root").id
    R_root = d.xmat[root].reshape(3, 3)
    cam = m.camera("gripette_cam").id
    T = np.eye(4)
    T[:3, :3] = R_root.T @ d.cam_xmat[cam].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = R_root.T @ (d.cam_xpos[cam] - d.xpos[root])
    return T


def project(P_cam) -> np.ndarray:
    """(N,3) points in the optical frame -> (N,2) pixels (u, v) of a 960x720 frame (KB8)."""
    P = np.asarray(P_cam, dtype=float).reshape(-1, 3)
    r = np.hypot(P[:, 0], P[:, 1])
    th = np.arctan2(r, P[:, 2])
    t2 = th * th
    thd = th * (1 + _K[0] * t2 + _K[1] * t2**2 + _K[2] * t2**3 + _K[3] * t2**4)
    s = np.where(r > 1e-12, thd / np.maximum(r, 1e-12), 0.0)
    return np.c_[FX * s * P[:, 0] + CX, FY * s * P[:, 1] + CY]


def pixel_rays(uv) -> np.ndarray:
    """(N,2) pixels of a 960x720 frame -> (N,3) unit rays in the optical frame (KB8)."""
    uv = np.asarray(uv, dtype=float).reshape(-1, 2)
    mx, my = (uv[:, 0] - CX) / FX, (uv[:, 1] - CY) / FY
    rd = np.hypot(mx, my)
    th = np.zeros_like(rd)
    nz = rd > 1e-12
    th[nz] = _kb8_inverse_theta(rd[nz], *_K)
    s = np.where(nz, np.sin(th) / np.where(nz, rd, 1.0), 0.0)
    return np.c_[s * mx, s * my, np.cos(th)]


# --- segmentation --------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def gripper_occlusion_mask() -> np.ndarray:
    """(720, 960) bool: where the Gripette itself appears in the wrist image.

    Segmentation renders of grabette_grasp.xml from `gripette_cam`, gripper
    geoms only (nothing else in the scene counts), remapped through the KB8
    model, united over OCCLUSION_PROXIMAL x OCCLUSION_DISTAL and dilated by
    OCCLUSION_MARGIN_PX. Needs an OpenGL context (MUJOCO_GL=egl headless)."""
    from .frames import _grasp_model
    m, _ = _grasp_model()
    d = mujoco.MjData(m)
    root = m.body("grabette_root").id
    in_gripper = np.zeros(m.ngeom, bool)
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        while b > 0 and b != root:
            b = int(m.body_parentid[b])
        in_gripper[g] = b == root
    W, H = CAMERA_WIDTH, CAMERA_HEIGHT
    cam = m.camera("gripette_cam").id
    f = (H / 2) / math.tan(math.radians(m.cam_fovy[cam]) / 2)     # MuJoCo pinhole render
    v, u = np.mgrid[0:IMG_H, 0:IMG_W]
    ray = pixel_rays(np.c_[u.ravel(), v.ravel()])
    ok = ray[:, 2] > 1e-6
    z = np.where(ok, ray[:, 2], 1.0)
    map_x = np.where(ok, f * ray[:, 0] / z + W / 2, -1).reshape(IMG_H, IMG_W).astype(np.float32)
    map_y = np.where(ok, f * ray[:, 1] / z + H / 2, -1).reshape(IMG_H, IMG_W).astype(np.float32)
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0
    out = np.zeros((IMG_H, IMG_W), bool)
    with mujoco.Renderer(m, height=H, width=W) as r:
        r.enable_segmentation_rendering()
        for qp in OCCLUSION_PROXIMAL:
            for qd in OCCLUSION_DISTAL:
                d.qpos[:] = m.qpos0
                d.qpos[m.joint("proximal").qposadr[0]] = qp
                d.qpos[m.joint("distal").qposadr[0]] = qd
                mujoco.mj_forward(m, d)
                r.update_scene(d, camera=cam, scene_option=opt)
                seg = r.render()
                geom = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
                hit = np.zeros(geom.shape, np.uint8)
                hit[geom >= 0] = in_gripper[geom[geom >= 0]]
                out |= cv2.remap(hit, map_x, map_y, cv2.INTER_NEAREST, borderValue=0) > 0
    k = 2 * OCCLUSION_MARGIN_PX + 1
    return cv2.dilate(out.astype(np.uint8), np.ones((k, k), np.uint8)) > 0


def segment(img_rgb, rgba, reject_occluded: bool = True) -> np.ndarray:
    """(H, W) bool mask of the object of colour `rgba` in an RGB uint8 frame.

    HSV threshold (HUE_TOL, S_MIN, V_MIN) -> small morphological open / close
    (speckle, specular glints) -> largest connected component, holes filled.
    Empty if that blob touches the gripper-occlusion region (partly hidden by
    the fingers: its outline is not the object's) or the image border."""
    hsv = cv2.cvtColor(np.ascontiguousarray(img_rgb, dtype=np.uint8), cv2.COLOR_RGB2HSV)
    ref = np.clip(np.round(np.asarray(rgba[:3], dtype=float) * 255), 0, 255).astype(np.uint8)
    h0 = int(cv2.cvtColor(ref.reshape(1, 1, 3), cv2.COLOR_RGB2HSV)[0, 0, 0])
    dh = np.abs(hsv[..., 0].astype(int) - h0)
    dh = np.minimum(dh, 180 - dh)                            # hue is circular
    m = ((dh <= HUE_TOL) & (hsv[..., 1] >= S_MIN) & (hsv[..., 2] >= V_MIN)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    out = np.zeros(m.shape, np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return out.astype(bool)
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    cs, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cs, -1, 1, thickness=cv2.FILLED)   # fill holes (glare)
    blob = out.astype(bool)
    x, y, w, h = cv2.boundingRect(out)
    if x == 0 or y == 0 or x + w >= out.shape[1] or y + h >= out.shape[0]:
        return np.zeros_like(blob)
    if reject_occluded and (blob & gripper_occlusion_mask()).any():
        return np.zeros_like(blob)
    return blob


# --- pose ----------------------------------------------------------------------

def _wrap90(a):
    """Angle(s) (rad) modulo 90 deg, in [-45, 45) deg."""
    q = math.pi / 2
    return (np.asarray(a) + q / 2) % q - q / 2


def _on_plane(o, rays_L, z: float) -> np.ndarray | None:
    """xy (N,2) where the rays from `o` cross the plane z; None if any misses it."""
    t = (z - o[2]) / np.where(np.abs(rays_L[:, 2]) > 1e-9, rays_L[:, 2], np.nan)
    if not np.all(t > 0):
        return None
    return o[:2] + t[:, None] * rays_L[:, :2]


def localize_box(mask, T_L_cam, size) -> tuple[float, float, float] | None:
    """(x, y, yaw) in L of a box of full edge lengths `size` resting on the table
    (z = 0) from its silhouette `mask`, seen by a camera at T_L_cam (optical frame
    in L). yaw is modulo 90 deg, in [-45, 45). None if the blob is too small, the
    outline does not meet both planes in front of the camera, or the fitted
    rectangle's sides are not within SIZE_TOL of the spec size. See module doc."""
    mask = np.asarray(mask, dtype=np.uint8)
    if int(mask.sum()) < MIN_BLOB_PX:
        return None
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    uv = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(float)
    T = np.asarray(T_L_cam, dtype=float)
    rays = pixel_rays(uv) @ T[:3, :3].T
    o = T[:3, 3]
    polys = []
    for z in (float(size[2]), 0.0):
        xy = _on_plane(o, rays, z)
        if xy is None:
            return None
        polys.append(cv2.convexHull((xy * 1e3).astype(np.float32)))      # mm
    area, inter = cv2.intersectConvexConvex(*polys)
    if inter is None or area <= 0:
        return None
    (cx, cy), (w, h), ang = cv2.minAreaRect(inter.reshape(-1, 2))
    want = sorted((size[0] * 1e3, size[1] * 1e3))
    if any(abs(g - s) > SIZE_TOL * s for g, s in zip(sorted((w, h)), want)):
        return None
    return cx * 1e-3, cy * 1e-3, float(_wrap90(math.radians(ang)))


def detect_frames(frames, T_L_oak_seq, spec_obj, k_lo: int, k_hi: int) -> list[tuple[float, float, float]]:
    """Valid `localize_box` results over frames k_lo..k_hi (inclusive).
    frames[k] / T_L_oak_seq[k]: image and oak_l pose in L of frame k (a list over
    the episode or a dict over the window; missing frames are skipped)."""
    T_oc = wrist_camera_in_oak()
    out = []
    for k in range(int(k_lo), int(k_hi) + 1):
        img = frames.get(k) if isinstance(frames, dict) else (frames[k] if k < len(frames) else None)
        if img is None:
            continue
        r = localize_box(segment(img, spec_obj.rgba), np.asarray(T_L_oak_seq[k]) @ T_oc, spec_obj.size)
        if r is not None:
            out.append(r)
    return out


def combine(dets) -> dict | None:
    """Per-axis median of per-frame detections (circular median for yaw mod 90 deg)
    and their spread; None below MIN_DETECTIONS. Returns {x, y, yaw, n,
    spread_xy (m, sqrt(var x + var y)), spread_yaw_deg}."""
    if len(dets) < MIN_DETECTIONS:
        return None
    D = np.asarray(dets, dtype=float)
    a4 = 4 * D[:, 2]                                        # mod 90 deg -> full circle
    ref = math.atan2(np.sin(a4).mean(), np.cos(a4).mean())
    da = (a4 - ref + math.pi) % (2 * math.pi) - math.pi
    return {"x": float(np.median(D[:, 0])), "y": float(np.median(D[:, 1])),
            "yaw": float(_wrap90((ref + np.median(da)) / 4)), "n": len(D),
            "spread_xy": float(math.sqrt(D[:, 0].var() + D[:, 1].var())),
            "spread_yaw_deg": float(math.degrees(da.std() / 4))}


def localize_episode(frames, T_L_oak_seq, spec_obj, k_lo: int, k_hi: int):
    """(x, y, yaw, n_used) of the object over frames k_lo..k_hi (see detect_frames,
    combine), or None with fewer than MIN_DETECTIONS valid frames."""
    c = combine(detect_frames(frames, T_L_oak_seq, spec_obj, k_lo, k_hi))
    return None if c is None else (c["x"], c["y"], c["yaw"], c["n"])


# --- real frames -----------------------------------------------------------------

VIDEO_KEY = "observation.images.cam0"


@functools.lru_cache(maxsize=4)
def _episode_video_index(clean_root: str) -> dict[int, tuple[str, float]]:
    """{episode: (video file, from_timestamp)} from the clean dataset's meta/episodes."""
    import pandas as pd
    root = Path(clean_root)
    info = json.loads((root / "meta" / "info.json").read_text())
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(root / "meta" / "episodes" / "*" / "*.parquet")))])
    p = f"videos/{VIDEO_KEY}/"
    out = {}
    for _, r in df.iterrows():
        rel = info["video_path"].format(video_key=VIDEO_KEY, chunk_index=int(r[p + "chunk_index"]),
                                        file_index=int(r[p + "file_index"]))
        out[int(r["episode_index"])] = (str(root / rel), float(r[p + "from_timestamp"]))
    return out


def decode_frames(clean_root: Path, episode: int, k_lo: int, k_hi: int) -> dict[int, np.ndarray]:
    """{k: RGB uint8 frame} of clean episode `episode` for k in k_lo..k_hi (PyAV)."""
    import av
    path, t0 = _episode_video_index(str(Path(clean_root).resolve()))[int(episode)]
    fps = json.loads((Path(clean_root) / "meta" / "info.json").read_text())["fps"]
    out = {}
    with av.open(path) as c:
        s = c.streams.video[0]
        c.seek(int(max(0.0, t0 + k_lo / fps - 1.0) / s.time_base), stream=s)   # keyframe before
        for f in c.decode(s):
            k = round((float(f.pts * s.time_base) - t0) * fps)
            if k > k_hi:
                break
            if k >= k_lo:
                out[k] = f.to_ndarray(format="rgb24")
    return out

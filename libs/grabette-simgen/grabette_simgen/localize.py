"""Vision-based object localization in the real wrist images (grounding, Task 10b).

The object pose of a demo is measured in the wrist-camera frames shortly before
the grasp, instead of being taken as the fingertip midpoint at the grasp (which
sits ~2 cm off, see the task-10 report).

Camera model
------------
* Intrinsics: the rig's RPi KannalaBrandt8 calibration (`rig.Rig.intrinsics`,
  1296x972; the sim renders through the same one), scaled to the 960x720
  dataset frames. The sim renders at 1296x972 and downsizes with cv2.resize
  (pixel-centre aligned), so u' = (u + 0.5) * s - 0.5 (`Rig.camera`).
* Extrinsics: `gripette_cam` of the rig's floating scene relative to
  `grabette_root` (== the rig's pose frame, dcam_left / oak_l). MuJoCo cameras
  look along -z with +y up; the optical frame (OpenCV: x right, y down, z
  forward) is that frame rotated 180 deg about x, undoing the correction the
  scene generator applied to the model's `camera` site. The recording unit's
  measured cam0 mount (`mount_deg`, a rotvec in degrees from
  `Rig.cam0_mount(device_id)`; (0, 0, 0) = nominal) rotates that optical frame:
  R_root_cam = R_root_cam_nominal @ Rot(mount) (`frames.apply_cam0_mount`).
`rig` arguments default to `rig.default_rig()`.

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

from . import names
from .rig import Rig, default_rig

IMG_W, IMG_H = 960, 720                     # dataset frames (and sim renders)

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

# Tray (Task 10d). The real tray is a dark saturated green: hue 60-81 (spec hue 64),
# S 90-255, V 20-115 (p5-p95 over 6 real frames), the tablecloth pastel (S < 80).
TRAY_HUE_TOL = 20
TRAY_S_MIN = 80
TRAY_V_MIN = 20
TRAY_PART_FRAC = 0.2         # tray blob = components of >= this x the largest one's area
TRAY_EXCLUDE_DILATE_PX = 6   # carried-cube region dilation (unknown, not "no tray")
TRAY_ROI_MARGIN_PX = 120     # fit compared within the blob's box + this margin
TRAY_MIN_VISIBLE = 0.5       # per frame: fraction of the fitted silhouette in frame and known
TRAY_MAX_MISFIT = 0.2        # per frame: disagreeing pixels / visible silhouette area
# per episode (combine_tray): ROBUST frame spread (1.4826 MAD, x and y) above which the tray
# counts as poorly observed. The frames of an episode spread by ~1-3 cm (pose / camera
# noise of far views), the median over ~27 frames is good to ~spread / sqrt(n). Red-cube
# data (task-10d report): the release point falls inside the vision tray's inner rim in
# 160/161 episodes whatever the spread (0-15 mm: 75/75, 15-25: 63/64, 25-35: 20/20); a
# 15 mm cap would have sent 88 good episodes to the release-point fallback.
TRAY_MAX_SPREAD_XY = 0.035
TRAY_MAX_SPREAD_YAW_DEG = 5.0  # (std) -> release-point fallback
SQUARE_TOL = 0.001           # tray_period: rim and base sides equal to this -> yaw mod 90 deg
# finger sweep of the tray's occlusion region (SIM convention): around the release
# the fingers hold the cube (real proximal ~0.9 rad, distal 0-0.8), so the whole range
TRAY_OCCLUSION_PROXIMAL = (0.0, -0.4, -0.8, -1.2)
TRAY_OCCLUSION_DISTAL = (0.0, 0.4, 0.8)


# --- camera --------------------------------------------------------------------

def _rig(rig: Rig | None) -> Rig:
    return default_rig() if rig is None else rig


def wrist_camera_in_root(scene_xml: Path | None = None, mount_deg=(0.0, 0.0, 0.0)) -> np.ndarray:
    """(4,4) optical frame (x right, y down, z forward) of the wrist camera in the
    root (pose) frame (`grabette_root`), from the floating scene's `gripette_cam`
    (None = the default rig's scene), rotated by the cam0 mount `mount_deg`."""
    from .frames import mount_rotation
    T = _nominal_camera_in_root(None if scene_xml is None else Path(scene_xml)).copy()
    T[:3, :3] = T[:3, :3] @ mount_rotation(mount_deg)
    return T


@functools.lru_cache(maxsize=4)
def _nominal_camera_in_root(scene_xml: Path | None) -> np.ndarray:
    from .frames import _grasp_model
    m, _ = _grasp_model(scene_xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)                  # the camera is rigid on grip_r: joints irrelevant
    root = m.body(names.ROOT_BODY).id
    R_root = d.xmat[root].reshape(3, 3)
    cam = m.camera(names.WRIST_CAMERA).id
    T = np.eye(4)
    T[:3, :3] = R_root.T @ d.cam_xmat[cam].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = R_root.T @ (d.cam_xpos[cam] - d.xpos[root])
    return T


def project(P_cam, rig: Rig | None = None) -> np.ndarray:
    """(N,3) points in the optical frame -> (N,2) pixels (u, v) of a 960x720 frame (KB8)."""
    return _rig(rig).camera(IMG_W, IMG_H).project(P_cam)


def pixel_rays(uv, rig: Rig | None = None) -> np.ndarray:
    """(N,2) pixels of a 960x720 frame -> (N,3) unit rays in the optical frame (KB8)."""
    return _rig(rig).camera(IMG_W, IMG_H).rays(uv)


# --- segmentation --------------------------------------------------------------

def gripper_occlusion_mask(rig: Rig | None = None, mount_deg=(0.0, 0.0, 0.0),
                           proximal=OCCLUSION_PROXIMAL, distal=OCCLUSION_DISTAL) -> np.ndarray:
    """(720, 960) bool: where the Gripette itself appears in the wrist image.

    Segmentation renders of the rig's floating scene from `gripette_cam` (rotated
    by the cam0 mount `mount_deg`), gripper geoms only (nothing else in the scene
    counts), remapped through the rig's KB8 model, united over the finger angles
    `proximal` x `distal` (SIM convention; default OCCLUSION_PROXIMAL x
    OCCLUSION_DISTAL) and dilated by OCCLUSION_MARGIN_PX. Needs an OpenGL context
    (MUJOCO_GL=egl headless)."""
    return _occlusion_mask(_rig(rig), tuple(float(v) for v in mount_deg),
                           tuple(float(v) for v in proximal), tuple(float(v) for v in distal))


@functools.lru_cache(maxsize=8)
def _occlusion_mask(rig: Rig, mount_deg: tuple, proximal: tuple = OCCLUSION_PROXIMAL,
                    distal: tuple = OCCLUSION_DISTAL) -> np.ndarray:
    from .frames import apply_cam0_mount
    m = mujoco.MjModel.from_xml_path(str(rig.scene_xml))      # own copy: the mount edits it
    apply_cam0_mount(m, mount_deg)
    d = mujoco.MjData(m)
    root = m.body(names.ROOT_BODY).id
    in_gripper = np.zeros(m.ngeom, bool)
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        while b > 0 and b != root:
            b = int(m.body_parentid[b])
        in_gripper[g] = b == root
    W, H = rig.intrinsics["width"], rig.intrinsics["height"]
    cam = m.camera(names.WRIST_CAMERA).id
    f = (H / 2) / math.tan(math.radians(m.cam_fovy[cam]) / 2)     # MuJoCo pinhole render
    v, u = np.mgrid[0:IMG_H, 0:IMG_W]
    ray = pixel_rays(np.c_[u.ravel(), v.ravel()], rig)
    ok = ray[:, 2] > 1e-6
    z = np.where(ok, ray[:, 2], 1.0)
    map_x = np.where(ok, f * ray[:, 0] / z + W / 2, -1).reshape(IMG_H, IMG_W).astype(np.float32)
    map_y = np.where(ok, f * ray[:, 1] / z + H / 2, -1).reshape(IMG_H, IMG_W).astype(np.float32)
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0
    out = np.zeros((IMG_H, IMG_W), bool)
    with mujoco.Renderer(m, height=H, width=W) as r:
        r.enable_segmentation_rendering()
        for qp in proximal:
            for qd in distal:
                d.qpos[:] = m.qpos0
                d.qpos[m.joint(names.PROXIMAL).qposadr[0]] = qp
                d.qpos[m.joint(names.DISTAL).qposadr[0]] = qd
                mujoco.mj_forward(m, d)
                r.update_scene(d, camera=cam, scene_option=opt)
                seg = r.render()
                geom = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
                hit = np.zeros(geom.shape, np.uint8)
                hit[geom >= 0] = in_gripper[geom[geom >= 0]]
                out |= cv2.remap(hit, map_x, map_y, cv2.INTER_NEAREST, borderValue=0) > 0
    k = 2 * OCCLUSION_MARGIN_PX + 1
    return cv2.dilate(out.astype(np.uint8), np.ones((k, k), np.uint8)) > 0


def segment(img_rgb, rgba, reject_occluded: bool = True, rig: Rig | None = None,
            mount_deg=(0.0, 0.0, 0.0)) -> np.ndarray:
    """(H, W) bool mask of the object of colour `rgba` in an RGB uint8 frame.

    HSV threshold (HUE_TOL, S_MIN, V_MIN) -> small morphological open / close
    (speckle, specular glints) -> largest connected component, holes filled.
    Empty if that blob touches the gripper-occlusion region (partly hidden by
    the fingers: its outline is not the object's; camera with the cam0 mount
    `mount_deg`) or the image border."""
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
    if reject_occluded and (blob & gripper_occlusion_mask(rig, mount_deg)).any():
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


def localize_box(mask, T_L_cam, size, rig: Rig | None = None) -> tuple[float, float, float] | None:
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
    rays = pixel_rays(uv, rig) @ T[:3, :3].T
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


def detect_frames(frames, T_L_root_seq, spec_obj, k_lo: int, k_hi: int,
                  rig: Rig | None = None, mount_deg=(0.0, 0.0, 0.0)) -> list[tuple[float, float, float]]:
    """Valid `localize_box` results over frames k_lo..k_hi (inclusive).
    frames[k] / T_L_root_seq[k]: image and root (pose-frame) pose in L of frame k
    (a list over the episode or a dict over the window; missing frames are skipped).
    mount_deg: the recording unit's cam0 mount (`Rig.cam0_mount`)."""
    rig = _rig(rig)
    T_oc = wrist_camera_in_root(Path(rig.scene_xml), mount_deg)
    out = []
    for k in range(int(k_lo), int(k_hi) + 1):
        img = frames.get(k) if isinstance(frames, dict) else (frames[k] if k < len(frames) else None)
        if img is None:
            continue
        r = localize_box(segment(img, spec_obj.rgba, rig=rig, mount_deg=mount_deg),
                         np.asarray(T_L_root_seq[k]) @ T_oc,
                         spec_obj.size, rig)
        if r is not None:
            out.append(r)
    return out


def combine(dets, period: float = math.pi / 2) -> dict | None:
    """Per-axis median of per-frame detections (x, y, yaw, ...) (circular median for
    yaw modulo `period`: 90 deg for a square box, 180 deg for a rectangle) and their
    spread; None below MIN_DETECTIONS. Returns {x, y, yaw (in [-period/2, period/2)),
    n, spread_xy (m, sqrt(var x + var y)), spread_xy_robust (m, the same with 1.4826 x the
    median absolute deviation per axis), spread_yaw_deg}."""
    if len(dets) < MIN_DETECTIONS:
        return None
    D = np.asarray([d[:3] for d in dets], dtype=float)
    m = 2 * math.pi / period
    a = m * D[:, 2]                                         # mod period -> full circle
    ref = math.atan2(np.sin(a).mean(), np.cos(a).mean())
    da = (a - ref + math.pi) % (2 * math.pi) - math.pi
    yaw = (ref + np.median(da)) / m
    return {"x": float(np.median(D[:, 0])), "y": float(np.median(D[:, 1])),
            "yaw": float((yaw + period / 2) % period - period / 2), "n": len(D),
            "spread_xy": float(math.sqrt(D[:, 0].var() + D[:, 1].var())),
            "spread_xy_robust": float(1.4826 * math.hypot(*np.median(np.abs(D[:, :2] - np.median(D[:, :2], axis=0)),
                                                                     axis=0))),
            "spread_yaw_deg": float(math.degrees(da.std() / m))}


def localize_episode(frames, T_L_root_seq, spec_obj, k_lo: int, k_hi: int, rig: Rig | None = None,
                     mount_deg=(0.0, 0.0, 0.0)):
    """(x, y, yaw, n_used) of the object over frames k_lo..k_hi (see detect_frames,
    combine), or None with fewer than MIN_DETECTIONS valid frames."""
    c = combine(detect_frames(frames, T_L_root_seq, spec_obj, k_lo, k_hi, rig, mount_deg))
    return None if c is None else (c["x"], c["y"], c["yaw"], c["n"])


# --- tray (place target, Task 10d) ------------------------------------------------

def _hue_mask(hsv, rgba, hue_tol: int, s_min: int, v_min: int) -> np.ndarray:
    """uint8 mask of the pixels within hue_tol of the hue of `rgba`, S >= s_min, V >= v_min."""
    ref = np.clip(np.round(np.asarray(rgba[:3], dtype=float) * 255), 0, 255).astype(np.uint8)
    h0 = int(cv2.cvtColor(ref.reshape(1, 1, 3), cv2.COLOR_RGB2HSV)[0, 0, 0])
    dh = np.abs(hsv[..., 0].astype(int) - h0)
    dh = np.minimum(dh, 180 - dh)                            # hue is circular
    return ((dh <= hue_tol) & (hsv[..., 1] >= s_min) & (hsv[..., 2] >= v_min)).astype(np.uint8)


def tray_corners(spec_tray) -> np.ndarray:
    """(8,3) outer corners of the splayed tray in its body frame (origin = footprint
    centre on the table, see shapes.py): the rim (`top` + the wall thickness) at
    z = `height`, the base (`base` + the wall thickness) at z = 0. The tray is the
    convex frustum on these corners (to < 0.3 mm: the wall boxes' tilt is ignored)."""
    out = []
    for (sx, sy), z in ((spec_tray.top, spec_tray.height), (spec_tray.base, 0.0)):
        hx, hy = (sx + spec_tray.wall) / 2, (sy + spec_tray.wall) / 2
        out += [[-hx, -hy, z], [hx, -hy, z], [hx, hy, z], [-hx, hy, z]]
    return np.array(out)


# faces of the frustum (indices into tray_corners): rim, base, 4 walls
_TRAY_FACES = ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
_EDGE_SAMPLES = 12               # points per face edge (fisheye: straight edges image as curves)
_SUBPX = 3                       # cv2.fillPoly fractional bits (1/8 px)


def _tray_face_polys(pose, T_L_cam, corners, rig) -> list[np.ndarray] | None:
    """Image polygons ((N,2) px) of the frustum faces at tray pose (x, y, yaw) in L,
    seen by a camera at T_L_cam; None if a corner is not in front of the camera."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    P = corners @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]) + [x, y, 0.0]
    T_cl = np.linalg.inv(T_L_cam)
    t = np.linspace(0.0, 1.0, _EDGE_SAMPLES, endpoint=False)[:, None]
    polys = []
    for f in _TRAY_FACES:
        Q = P[list(f)]
        pts = np.concatenate([Q[i] + t * (Q[(i + 1) % 4] - Q[i]) for i in range(4)])
        pc = pts @ T_cl[:3, :3].T + T_cl[:3, 3]
        if (pc[:, 2] <= 1e-3).any():
            return None
        polys.append(project(pc, rig))
    return polys


def tray_silhouette(pose, T_L_cam, spec_tray, rig: Rig | None = None, shape=(IMG_H, IMG_W),
                    offset=(0, 0)) -> np.ndarray | None:
    """uint8 (H, W) mask of the tray at `pose` (x, y, yaw in L) in a wrist image whose
    pixel (0, 0) is image pixel `offset` (u, v): the union of its faces (the
    silhouette of a convex body). None if the tray is not entirely in front of the camera."""
    polys = _tray_face_polys(pose, T_L_cam, tray_corners(spec_tray), _rig(rig))
    if polys is None:
        return None
    out = np.zeros(shape, np.uint8)
    o = np.asarray(offset, dtype=float)
    for p in polys:                              # one call per face: overlaps stay filled
        cv2.fillPoly(out, [np.round((p - o) * (1 << _SUBPX)).astype(np.int32)], 1,
                     lineType=cv2.LINE_8, shift=_SUBPX)
    return out


def segment_tray(img_rgb, rgba, exclude_rgba=(), rig: Rig | None = None,
                 mount_deg=(0.0, 0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
    """(tray, known): bool (H, W) masks of the tray of colour `rgba` in an RGB frame,
    and of the pixels where its absence can be trusted.

    tray: HSV threshold (TRAY_HUE_TOL, TRAY_S_MIN, TRAY_V_MIN; the real tray is a dark,
    saturated green, V p50 ~50) -> open / close -> the connected components of at
    least TRAY_PART_FRAC of the largest one (the gripper can cut the tray in two),
    holes filled (the cube, the shadowed floor). Unknown (not `known`): the gripper
    (`gripper_occlusion_mask` over the full finger sweep TRAY_OCCLUSION_*, with the
    cam0 mount `mount_deg`: the fingers are closed on the carried object), the
    objects of colour `exclude_rgba` (the carried cube, dilated), and dark pixels
    (V < TRAY_V_MIN: the tray's own shadowed parts, the fisheye's dark corners)."""
    hsv = cv2.cvtColor(np.ascontiguousarray(img_rgb, dtype=np.uint8), cv2.COLOR_RGB2HSV)
    m = _hue_mask(hsv, rgba, TRAY_HUE_TOL, TRAY_S_MIN, TRAY_V_MIN)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    tray = np.zeros(m.shape, np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n >= 2:
        area = stats[1:, cv2.CC_STAT_AREA]
        keep = 1 + np.nonzero(area >= max(MIN_BLOB_PX, TRAY_PART_FRAC * area.max()))[0]
        cs, _ = cv2.findContours(np.isin(lab, keep).astype(np.uint8), cv2.RETR_EXTERNAL,
                                 cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(tray, cs, -1, 1, thickness=cv2.FILLED)
    tray = tray.astype(bool)
    unknown = gripper_occlusion_mask(rig, mount_deg, TRAY_OCCLUSION_PROXIMAL, TRAY_OCCLUSION_DISTAL).copy()
    k = np.ones((2 * TRAY_EXCLUDE_DILATE_PX + 1,) * 2, np.uint8)
    for c in exclude_rgba:
        unknown |= cv2.dilate(_hue_mask(hsv, c, HUE_TOL, S_MIN, V_MIN), k) > 0
    unknown |= (hsv[..., 2] < TRAY_V_MIN) & ~tray
    return tray, ~unknown


def localize_tray(tray, known, T_L_cam, spec_tray, rig: Rig | None = None, init=None):
    """Fit the tray's known-size frustum to one view: (x, y, yaw, visible, misfit) in L
    (yaw modulo `tray_period`: 180 deg, or 90 deg for a square tray), or None.

    Model-based silhouette fit, robust to partial views: the predicted silhouette
    (`tray_silhouette`) is compared with the segmented one only where the image is
    `known` (not the gripper, the carried cube, dark pixels) and inside the frame, so
    a rim cut by the image border or hidden by the fingers costs nothing; the cost is
    the number of disagreeing pixels (Nelder-Mead over x, y, yaw from two initial
    yaws 90 deg apart; `init` (x, y, yaw), e.g. the previous frame's fit, is tried too).
    visible: fraction of the predicted silhouette that is inside the frame and known;
    misfit: disagreeing pixels / that visible area. None if the blob is too small,
    visible < TRAY_MIN_VISIBLE or misfit > TRAY_MAX_MISFIT."""
    from scipy.optimize import minimize
    rig = _rig(rig)
    tray = np.asarray(tray, dtype=bool)
    if int(tray.sum()) < MIN_BLOB_PX:
        return None
    T = np.asarray(T_L_cam, dtype=float)
    # initial guess: the blob lifted onto the plane half-way up the tray
    cs, _ = cv2.findContours(tray.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    uv = np.concatenate([c.reshape(-1, 2) for c in cs]).astype(float)
    xy = _on_plane(T[:3, 3], pixel_rays(uv, rig) @ T[:3, :3].T, spec_tray.height / 2)
    if xy is None:
        return None
    (cx, cy), _, ang = cv2.minAreaRect((xy * 1e3).astype(np.float32))
    starts = [(cx * 1e-3, cy * 1e-3, math.radians(ang + d)) for d in (0.0, 90.0)]
    if init is not None:
        starts.append(tuple(init))
    # compare inside a region of interest around the blob (margin: the fit moves the
    # silhouette by far less), the rest of the frame being empty of tray in both
    x0, y0, w, h = cv2.boundingRect(tray.astype(np.uint8))
    mg = TRAY_ROI_MARGIN_PX
    u0, v0 = max(0, x0 - mg), max(0, y0 - mg)
    u1, v1 = min(IMG_W, x0 + w + mg), min(IMG_H, y0 + h + mg)
    obs, ok = tray[v0:v1, u0:u1], np.asarray(known, dtype=bool)[v0:v1, u0:u1]
    obs_known = obs & ok

    def cost(p):
        sil = tray_silhouette((p[0], p[1], p[2]), T, spec_tray, rig, obs.shape, (u0, v0))
        if sil is None:
            return float(obs.size)
        return float(np.count_nonzero((sil.astype(bool) & ok) ^ obs_known))

    best = None
    for s in starts:
        r = minimize(cost, np.asarray(s, dtype=float), method="Nelder-Mead",
                     options={"initial_simplex": np.asarray(s) + np.array(
                         [[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0, 0, math.radians(5)]]),
                         "xatol": 2e-4, "fatol": 0.5, "maxiter": 400})
        if best is None or r.fun < best.fun:
            best = r
    x, y, yaw = (float(v) for v in best.x)
    # visible fraction / misfit: full predicted silhouette on a padded canvas
    pad = IMG_W
    full = tray_silhouette((x, y, yaw), T, spec_tray, rig, (IMG_H + 2 * pad, IMG_W + 2 * pad), (-pad, -pad))
    if full is None:
        return None
    total = int(full.sum())
    in_img = full[pad:pad + IMG_H, pad:pad + IMG_W].astype(bool)
    vis = int(np.count_nonzero(in_img & np.asarray(known, dtype=bool)))
    visible = vis / max(total, 1)
    misfit = best.fun / max(vis, 1)
    if visible < TRAY_MIN_VISIBLE or misfit > TRAY_MAX_MISFIT:
        return None
    per = tray_period(spec_tray)
    return x, y, float((yaw + per / 2) % per - per / 2), visible, misfit


def detect_tray_frames(frames, T_L_root_seq, spec_tray, k_lo: int, k_hi: int, exclude_rgba=(),
                       rig: Rig | None = None, mount_deg=(0.0, 0.0, 0.0)) -> list[tuple]:
    """Valid `localize_tray` results (x, y, yaw, visible, misfit, k) over frames
    k_lo..k_hi (inclusive), as detect_frames; each fit starts also from the previous
    valid one. exclude_rgba: colours of objects that may hide the tray (the carried cube)."""
    rig = _rig(rig)
    T_oc = wrist_camera_in_root(Path(rig.scene_xml), mount_deg)
    out, prev = [], None
    for k in range(int(k_lo), int(k_hi) + 1):
        img = frames.get(k) if isinstance(frames, dict) else (frames[k] if k < len(frames) else None)
        if img is None:
            continue
        tray, known = segment_tray(img, spec_tray.rgba, exclude_rgba, rig, mount_deg)
        r = localize_tray(tray, known, np.asarray(T_L_root_seq[k]) @ T_oc, spec_tray, rig,
                          None if prev is None else prev[:3])
        if r is not None:
            out.append((*r, k))
            prev = r
    return out


def tray_period(spec_tray) -> float:
    """Yaw symmetry of the tray (rad): 90 deg when its rim and base are square (to
    SQUARE_TOL), else 180 deg (a rectangle)."""
    sq = all(abs(a - b) <= SQUARE_TOL for a, b in (spec_tray.top, spec_tray.base))
    return math.pi / 2 if sq else math.pi


def combine_tray(dets, spec_tray) -> dict | None:
    """`combine` of tray detections (yaw modulo `tray_period`), or None when poorly
    observed: fewer than MIN_DETECTIONS frames, or a robust xy frame spread above
    TRAY_MAX_SPREAD_XY / a yaw spread above TRAY_MAX_SPREAD_YAW_DEG."""
    c = combine(dets, period=tray_period(spec_tray))
    if c is None or c["spread_xy_robust"] > TRAY_MAX_SPREAD_XY or c["spread_yaw_deg"] > TRAY_MAX_SPREAD_YAW_DEG:
        return None
    return c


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

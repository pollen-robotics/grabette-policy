"""Grounding extractor: real Grabette demos -> `grounding.json` (design doc 5.3).

The poses of a dataset are in its rig's pose frame (`rig.rig_for_dataset`, from
the raw recordings' metadata: dcam_left for the Orbbec Gemini 305, oak_l for the
OAK-D), recorded in `meta["rig"]` with the RPi intrinsics; "root" below is that
frame (= the floating scene's `grabette_root`), corrected by the rig's measured
pose-origin correction (`Rig.pose_correction`, `frames.root_from_pose`). Each
episode records its recording `device_id`.

Per clean episode, in the level start frame L (`frames.level_frame_from`: z = table
normal, origin = table point below the frame-0 root, table top at z = 0):
* the frame-0 table plane (depth fit in the depth camera's frame = the root,
  cached `*_planes.json`) -> L and `table_h0`;
* grasp / release events on the real proximal channel (0 = open, + = closing);
* the grasp point = fingertip midpoint (`frames.fingertip_point_in_root`) at the
  grasp-frame finger angles, rigidly attached to the root. Object pose = that
  point at the grasp, target pose = the same (hand-fixed) point at the release;
  yaw = heading of the root's optical axis projected on the table;
* with a task spec whose grounded object (placement `from_grounding:
  object_pose`) has a `detect:` block, the object pose is measured in the wrist
  images of [grasp - VISION_FROM_S, grasp - VISION_TO_S] instead (localize.py;
  yaw mod 90 deg; image k paired with the pose at k + rig.cam0_time_offset_s *
  fps, `cam0_poses`; camera with the episode device's cam0 mount,
  `Rig.cam0_mount`), falling back to the fingertip estimate when fewer than
  localize.MIN_DETECTIONS frames give a detection. `object_pose_source`, the
  fingertip estimate, the detection spread and `grasp_T_obj` (root at the finger
  contact frame `grip_contact_frame` in the object frame: box centre, object yaw)
  are recorded;
* release (Task 10d) = the release onset, when the fingers start opening
  (`release_onset`), not the THR_FRAC crossing (`release_cross_frame`), which can
  come seconds later with the fingers resting half open after the drop;
* with a spec whose grounded target (placement `from_grounding: target_pose`) is
  a tray with a `detect:` block, its pose is localized in the wrist images of
  [release - TRAY_FROM_S, release + TRAY_TO_S] (localize.detect_tray_frames, yaw
  mod localize.tray_period: 90 deg for a square tray, 180 deg for a rectangle; same
  cam0 pairing and mount as the object), falling back to the
  release point when poorly observed (localize.combine_tray);
  `target_pose_source`, the release point `target_pose_release_L`, the detection
  count / spread and `target_yaw_flip_frac` are recorded;
* grasp-style and motion-style samples (see `_episode`), incl. the real finger
  angles around the grasp (`grip_traj_real`, from the closing onset, times relative
  to the contact frame; Task 10c).

Clean-data poses: `action` rows are `T_anchor . T0^-1 . T_t` with action[0] ==
T_anchor exactly, and action[t] is the pose AT frame t (the gripper part of
action[t] equals observation.state[t]). `retarget.relative_poses(action)` thus
gives T0^-1 . T_t in the frame-0 root frame, as convert_to_jointspace.py does.
"""
import functools
import hashlib
import importlib.util
import json
import logging
import math
import warnings
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import openarm_gripette_simu
from openarm_gripette_simu.retarget import relative_poses
from scipy.spatial.transform import Rotation

from . import names
from .frames import fingertip_point_in_root, interp_poses, level_frame_from, pose_from_root, root_from_pose
from .rig import Rig, default_rig, episode_devices, rig_for_dataset, rig_from_meta

logger = logging.getLogger(__name__)

THR_FRAC = 0.35          # event threshold: min + THR_FRAC * (max - min) of the episode's proximal
DEBOUNCE_S = 0.15        # a crossing counts if the signal stays on its new side this long
LOST_WINDOW_S = 0.5      # reject if is_lost within +- this of an event
HOLD_MARGIN_S = 0.2      # hold window = [grasp + margin, release - margin]
APPROACH_S = 0.3         # approach direction: grasp-point motion over this time before the grasp
PREGRASP_S = 0.5         # pre-grasp distance: grasp point at grasp - this, to the object
LIFT_XY = 0.03           # lift height: z gain when the grasp point first moves this far sideways
CROSSCHECK_TOL = 0.005   # fingertip midpoint: floating scene vs openarm_gripette_model
MIN_KEPT = 0.8           # `simgen ground` fails below this kept fraction
VISION_FROM_S = 2.0      # object localization window: [grasp - 2.0 s, grasp - 0.3 s]
VISION_TO_S = 0.3        # (fingers still open, object not yet moved by them)
ONSET_FRAC = 0.05        # closing onset: last pre-grasp frame within this x range of the pre-grasp min
GRIP_PRE_S = 0.2         # grip_traj_real window: [onset - 0.2 s, grasp + 0.6 s]
GRIP_POST_S = 0.6
CONTACT_RISE = 0.005    # contact frame: no later than the hand rising this far above its low point
RELEASE_FRAC = 0.10     # release onset: last carry frame within this x range of the carry max (Task 10d)
TRAY_FROM_S = 1.0       # tray localization window: [release - 1.0 s, release + 1.5 s] (Task 10d)
TRAY_TO_S = 1.5


@dataclass(frozen=True)
class Events:
    """Frame indices of the grasp and the release, and the threshold used."""
    grasp: int
    release: int
    thr: float


@dataclass(frozen=True)
class Rejection:
    reason: str


def detect_events(proximal, fps: int, thr_frac: float = THR_FRAC, debounce_s: float = DEBOUNCE_S,
                  is_lost=None) -> Events | Rejection:
    """Grasp = first sustained upward threshold crossing of `proximal`; release = last
    sustained downward crossing after it. Starting above the threshold is not a grasp.

    Rejections: no_grasp, no_release (no downward crossing at all),
    release_before_grasp (downward crossings only before the grasp), lost_tracking
    (`is_lost` set within LOST_WINDOW_S of either event).
    """
    x = np.asarray(proximal, dtype=float).ravel()
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-6:
        return Rejection("no_grasp")
    thr = lo + thr_frac * (hi - lo)
    above = x >= thr
    deb = max(1, math.ceil(debounce_s * fps - 1e-9))

    def crossings(state: bool) -> list[int]:
        """Frames k entering `state` (above or below) and staying there for `deb` frames."""
        return [k for k in range(1, len(x))
                if above[k] == state and above[k - 1] != state and np.all(above[k:k + deb] == state)]

    ups, downs = crossings(True), crossings(False)
    if not ups:
        return Rejection("no_grasp")
    g = ups[0]
    after = [k for k in downs if k > g]
    if not after:
        return Rejection("release_before_grasp" if downs else "no_release")
    r = after[-1]
    if is_lost is not None:
        lost = np.asarray(is_lost, dtype=float).ravel() > 0
        w = round(LOST_WINDOW_S * fps)
        if any(lost[max(0, e - w):e + w + 1].any() for e in (g, r)):
            return Rejection("lost_tracking")
    return Events(g, r, thr)


# --- dataset I/O (reused from convert_to_jointspace.py) ----------------------

@functools.lru_cache(maxsize=1)
def _cvt():
    """examples/convert_to_jointspace.py (not a package; module level = imports + defs only)."""
    path = (Path(openarm_gripette_simu.__file__).resolve().parent.parent
            / "examples" / "convert_to_jointspace.py")
    spec = importlib.util.spec_from_file_location("_simgen_convert_to_jointspace", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _read_clean(root: Path) -> tuple[list[np.ndarray], list[np.ndarray], int]:
    """(per-episode action (N, 8), per-episode is_lost (N, 1), fps)."""
    fps = int(json.loads((Path(root) / "meta" / "info.json").read_text())["fps"])
    return _cvt().read_episodes(root, "action"), _cvt().read_episodes(root, "is_lost"), fps


def frame0_planes(raw_repo: str | None, episode_ids, cache_dir: Path) -> dict[int, tuple[np.ndarray, float]]:
    """Frame-0 table plane (n, h0) per ORIGINAL (raw) episode index, in the frame-0 depth
    camera (= pose, root) frame.

    Reuses every `*planes*.json` in `cache_dir` written by convert_to_jointspace's
    `table_planes` ({orig index: {dir, n, h0, inliers}}); the missing ones are fitted
    from the hub depth by that same function, cached in `cache_dir/simgen_planes.json`.
    """
    cache_dir = Path(cache_dir)
    planes: dict[int, dict] = {}
    for f in sorted(cache_dir.glob("*planes*.json")):
        try:
            d = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        for k, v in d.items() if isinstance(d, dict) else ():
            if not (isinstance(v, dict) and {"n", "h0"} <= v.keys()):
                continue
            old = planes.setdefault(int(k), v)
            if old.get("dir") != v.get("dir"):
                raise ValueError(f"{f}: episode {k} maps to raw dir {v.get('dir')}, "
                                 f"another cache says {old.get('dir')}")
    missing = [int(i) for i in episode_ids if int(i) not in planes]
    if missing:
        if raw_repo is None:
            raise ValueError(f"no cached plane for raw episodes {missing} and no raw repo")
        logger.info(f"fitting {len(missing)} frame-0 table planes from {raw_repo}")
        planes.update(_cvt().table_planes(missing, raw_repo, cache_dir / "simgen_planes.json"))
    return {int(i): (np.asarray(planes[int(i)]["n"], dtype=float), float(planes[int(i)]["h0"]))
            for i in episode_ids}


# --- per-episode quantities --------------------------------------------------

def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o


def root_poses_L(a: np.ndarray, start_T_L: np.ndarray, t_off, rotvec_deg) -> np.ndarray:
    """(N,4,4) scene-root pose in L per frame of a clean episode's `action` rows `a`.
    The rows are poses of the dataset pose frame P: T_L_P(t) = T_L_P(0) . T0^-1 . T_t
    (the inverse of the clean re-anchoring), then root = P corrected by the rig's
    pose-origin correction (t_off, rotvec_deg; `frames.root_from_pose`). start_T_L:
    the frame-0 ROOT pose in L (the episode's `start_T_L`; T_L_P(0) =
    inv(level_frame_from(n, h0)))."""
    t_rel, R_rel = relative_poses(a)
    T_rel = np.tile(np.eye(4), (len(a), 1, 1))
    T_rel[:, :3, :3], T_rel[:, :3, 3] = R_rel, t_rel
    return root_from_pose(pose_from_root(start_T_L, t_off, rotvec_deg) @ T_rel, t_off, rotvec_deg)


def cam0_poses(T_L: np.ndarray, ks, dt: float, fps: int) -> dict[int, np.ndarray]:
    """{k: root pose in L when cam0 frame k was captured}: cam0 frame k is at t_k + dt
    on the pose clock (`Rig.cam0_time_offset_s`), so the pose is interpolated at the
    fractional frame k + dt * fps (`frames.interp_poses`, clamped to the episode)."""
    ks = list(ks)
    return dict(zip(ks, interp_poses(T_L, np.asarray(ks, dtype=float) + dt * fps)))


def closing_onset(proximal, g: int) -> int:
    """Closing onset: the last frame before grasp frame g where the proximal angle is
    within ONSET_FRAC of the episode's proximal range above its pre-grasp minimum.
    (A fraction of the range, as THR_FRAC: real "open" sits anywhere in 0.07-0.7 rad.)"""
    x = np.asarray(proximal, dtype=float).ravel()
    pre = x[:g]
    near = np.nonzero(pre <= pre.min() + ONSET_FRAC * (x.max() - x.min()))[0]
    return int(near[-1])


def contact_frame(proximal, g: int, r: int, q_hold: float, z=None) -> int:
    """Finger contact (Task 10c fix 2): the first frame in [g, r) where the proximal
    angle comes within ONSET_FRAC of the episode's proximal range of its hold angle
    `q_hold` (grasp_q_real[0], the hold-window median): the finger has closed onto the
    object. The grasp frame g (THR_FRAC crossing) is ~0.28 s earlier (p50 9 frames),
    jaw still ~64 mm open and the hand still moving in. If the hold angle is never
    approached, the frame of the largest proximal in [g, r).
    z (optional, the root height per frame): the hand cannot lift the object before
    holding it, so if at that frame the hand is more than CONTACT_RISE above its lowest
    point since g (the fingers kept tightening during the lift: 4/163 red-cube demos),
    the frame of that lowest point is taken instead."""
    x = np.asarray(proximal, dtype=float).ravel()
    seg = x[g:r]
    near = np.nonzero(seg >= q_hold - ONSET_FRAC * (x.max() - x.min()))[0]
    k = g + int(near[0] if len(near) else np.argmax(seg))
    if z is not None:
        lo = g + int(np.argmin(np.asarray(z)[g:k + 1]))
        if z[k] - z[lo] > CONTACT_RISE:
            k = lo
    return k


def release_onset(proximal, kc: int, r: int) -> int:
    """Release (Task 10d): the moment the fingers start opening, the last frame in
    [kc, r] where the proximal angle is within RELEASE_FRAC of the episode's proximal
    range of its maximum over [kc, r] (the hold before the release). The event
    detector's release r (the THR_FRAC downward crossing) can be much later: the
    cube drops as soon as the fingers part (episode 35: opening at ~f125, cube in the
    tray at f149, 35% crossing at f179, the fingers resting half open in between)."""
    x = np.asarray(proximal, dtype=float).ravel()
    seg = x[kc:r + 1]
    near = np.nonzero(seg >= seg.max() - RELEASE_FRAC * (x.max() - x.min()))[0]
    return kc + int(near[-1])


def grip_traj(q_real: np.ndarray, onset: int, ref: int, fps: int) -> list[list[float]]:
    """Rows (t - t_ref (s), proximal, distal) of the real finger angles over
    [onset - GRIP_PRE_S, ref + GRIP_POST_S] (clamped to the episode); ref = the frame
    the skill's grasp pose is taken at (the contact frame)."""
    k0 = max(0, onset - round(GRIP_PRE_S * fps))
    k1 = min(len(q_real) - 1, ref + round(GRIP_POST_S * fps))
    return [[(k - ref) / fps, float(q_real[k, 0]), float(q_real[k, 1])] for k in range(k0, k1 + 1)]


def _episode(a: np.ndarray, ev: Events, n, h0: float, fps: int, scene_xml=None,
             corr=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))) -> dict:
    """Everything one kept episode contributes, in L (lengths m, angles deg, times s).
    scene_xml: the rig's floating scene (gripper geometry; None = default rig);
    corr: the rig's pose-origin correction (t_off, rotvec_deg). The table plane
    (n, h0) is in the frame-0 pose frame P (depth camera), so L is P's level frame."""
    from .writer import real_grip_to_sim
    start = root_from_pose(np.linalg.inv(level_frame_from(n, h0)), *corr)
    T_L = root_poses_L(a, start, *corr)                             # root in L, per frame
    g, r_cross = ev.grasp, ev.release
    F = fingertip_point_in_root(*real_grip_to_sim(a[g:g + 1, 6:8])[0], scene_xml)
    P = (T_L @ F)[:, :3, 3]                                         # hand-fixed grasp point in L

    def pose_xy_yaw(k):
        z = T_L[k, :3, 2]                                           # optical axis
        return [float(P[k, 0]), float(P[k, 1]), math.atan2(z[1], z[0])]

    def back(s):
        return max(0, g - round(s * fps))

    # hold window and contact frame on the event detector's release crossing (as before
    # Task 10d: the grasp-side fields are unchanged); everything after the grasp on the
    # release onset r (the fingers start opening, `release_onset`)
    m = round(HOLD_MARGIN_S * fps)
    lo, hi = (g + m, r_cross - m) if r_cross - m > g + m else (g, r_cross)
    q_hold = np.median(a[lo:hi + 1, 6:8], axis=0)
    onset, kc = closing_onset(a[:, 6], g), contact_frame(a[:, 6], g, r_cross, float(q_hold[0]), T_L[:, 2, 3])
    r = release_onset(a[:, 6], kc, r_cross)
    approach = P[g] - P[back(APPROACH_S)]
    na = float(np.linalg.norm(approach))
    side = np.linalg.norm(P[g + 1:r + 1, :2] - P[g, :2], axis=1)
    k_lift = g + 1 + int(np.argmax(side > LIFT_XY)) if (side > LIFT_XY).any() else None
    z_lift = P[k_lift, 2] if k_lift is not None else P[g:r + 1, 2].max()
    R_g = T_L[g, :3, :3]
    return _jsonable({
        "start_T_L": T_L[0],
        "table_h0": float(h0),
        "object_pose_L": pose_xy_yaw(g),
        "target_pose_L": pose_xy_yaw(r),           # the release point; the tray pose with a detect: spec
        "grasp_frame": g,
        "release_frame": r,
        "release_cross_frame": r_cross,             # the THR_FRAC downward crossing (pre-10d release)
        "grasp_R_L": R_g,
        # angle between the optical axis and straight down (-n = -z in L)
        "grasp_tilt_deg": math.degrees(math.acos(float(np.clip(-R_g[2, 2], -1.0, 1.0)))),
        "grasp_q_real": q_hold,
        "grip_onset_frame": onset,
        "grip_contact_frame": kc,                 # grasp_T_obj's frame; grip_traj_real's time origin
        "t_contact_s": kc / fps,
        "grip_traj_real": grip_traj(a[:, 6:8], onset, kc, fps),
        "approach_dir_L": approach / na if na > 1e-6 else np.zeros(3),   # zero = no motion
        "pregrasp_dist": float(np.linalg.norm(P[back(PREGRASP_S)] - P[g])),
        "lift_h": float(z_lift - P[g, 2]),
        "transit_h": float(P[g:r + 1, 2].max()),
        "grasp_point_z": float(P[g, 2]),
        "release_point_z": float(P[r, 2]),
        "t_grasp_s": g / fps,
        "t_carry_s": (r - g) / fps,
        "t_retreat_s": (len(a) - 1 - r) / fps,
    })


def grounded_object(spec):
    """(name, ObjectSpec) of the spec object placed at the grounded `object_pose`,
    or (None, None). More than one is not supported (one object pose per episode)."""
    if spec is None:
        return None, None
    names = [n for n, p in spec.placement.items() if p.from_grounding == "object_pose"]
    if len(names) > 1:
        raise ValueError(f"grounding: several objects placed at the grounded object_pose: {names}")
    if not names:
        return None, None
    ospec = spec.objects[names[0]]
    if ospec.detect is not None and ospec.shape != "box":
        raise NotImplementedError(f"detect: only boxes are localized, '{names[0]}' is a {ospec.shape}")
    return names[0], ospec


def vision_window(g: int, fps: int) -> tuple[int, int]:
    """(k_lo, k_hi) frames of the object localization window before grasp frame g."""
    return max(0, g - round(VISION_FROM_S * fps)), g - round(VISION_TO_S * fps)


def _detect_job(args) -> tuple[int, list]:
    """(clean root, episode, k_lo, k_hi, {k: T_L_root}, cam0 mount, rgba, size, rig) ->
    (episode, detections)."""
    from types import SimpleNamespace

    from .localize import decode_frames, detect_frames
    root, ep, k_lo, k_hi, T, mount, rgba, size, rig = args
    frames = decode_frames(Path(root), ep, k_lo, k_hi)
    return ep, detect_frames(frames, T, SimpleNamespace(rgba=rgba, size=size), k_lo, k_hi, rig, mount)


def vision_detections(clean_root: Path, jobs, rgba, size, workers: int = 1,
                      rig: Rig | None = None) -> dict[int, list]:
    """{episode: per-frame (x, y, yaw) detections}; jobs = [(episode, k_lo, k_hi,
    {k: T_L_root}, cam0 mount rotvec deg of the episode's unit)]. Decodes only each
    window; `workers` > 1 = process pool. rig: camera intrinsics / extrinsics (None =
    default rig)."""
    args = [(str(clean_root), ep, lo, hi, T, tuple(mount), list(rgba), list(size), rig)
            for ep, lo, hi, T, mount in jobs]
    if workers <= 1:
        from .pool import limit_process
        limit_process(1)                       # serial: same caps as a worker
        return dict(map(_detect_job, args))
    from .pool import single_thread_pool
    with single_thread_pool(workers) as pool:
        return dict(pool.map(_detect_job, args, chunksize=1))


def _set_object_pose(e: dict, T_grasp: np.ndarray, det: dict | None, half_h: float) -> None:
    """Vision (det, see localize.combine) or fingertip object pose, its provenance,
    and grasp_T_obj (root at the contact frame in the object frame: centre, yaw)."""
    e["object_pose_fingertip_L"] = list(e["object_pose_L"])
    if det is not None:
        e["object_pose_L"] = [det["x"], det["y"], det["yaw"]]
    e["object_pose_source"] = "fingertip" if det is None else "vision"
    e["object_detect_n"] = None if det is None else det["n"]
    e["object_spread_xy"] = None if det is None else det["spread_xy"]
    e["object_spread_yaw_deg"] = None if det is None else det["spread_yaw_deg"]
    x, y, yaw = e["object_pose_L"]
    T_L_obj = np.eye(4)
    T_L_obj[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
    T_L_obj[:3, 3] = [x, y, half_h]
    e["grasp_T_obj"] = _jsonable(np.linalg.inv(T_L_obj) @ T_grasp)


def grounded_target(spec):
    """(name, TraySpec) of the spec object placed at the grounded `target_pose` if it
    has a `detect:` block (localized in the wrist images, Task 10d), else (None, None)."""
    if spec is None:
        return None, None
    names = [n for n, p in spec.placement.items() if p.from_grounding == "target_pose"]
    if len(names) > 1:
        raise ValueError(f"grounding: several objects placed at the grounded target_pose: {names}")
    if not names or spec.objects[names[0]].detect is None:
        return None, None
    tspec = spec.objects[names[0]]
    if tspec.shape != "tray":
        raise NotImplementedError(f"detect: only trays are localized as targets, '{names[0]}' is a {tspec.shape}")
    return names[0], tspec


def tray_window(r: int, n: int, fps: int) -> tuple[int, int]:
    """(k_lo, k_hi) frames of the tray localization window around release frame r
    (episode of n frames): close views as the cube is brought in (mostly hidden by
    the gripper) and the full views of the retreat."""
    return max(0, r - round(TRAY_FROM_S * fps)), min(n - 1, r + round(TRAY_TO_S * fps))


def _tray_job(args) -> tuple[int, list]:
    """(clean root, episode, k_lo, k_hi, {k: T_L_root}, cam0 mount, tray spec, cube rgba,
    rig) -> (episode, tray detections)."""
    from .localize import decode_frames, detect_tray_frames
    root, ep, k_lo, k_hi, T, mount, tspec, cube_rgba, rig = args
    frames = decode_frames(Path(root), ep, k_lo, k_hi)
    excl = [] if cube_rgba is None else [cube_rgba]
    return ep, detect_tray_frames(frames, T, tspec, k_lo, k_hi, excl, rig, mount)


def tray_detections(clean_root: Path, jobs, tspec, cube_rgba=None, workers: int = 1,
                    rig: Rig | None = None) -> dict[int, list]:
    """{episode: per-frame tray detections (x, y, yaw, visible, misfit, k)}, jobs as
    `vision_detections`; cube_rgba: the carried object's colour (unknown pixels)."""
    args = [(str(clean_root), ep, lo, hi, T, tuple(mount), tspec, cube_rgba, rig)
            for ep, lo, hi, T, mount in jobs]
    if workers <= 1:
        from .pool import limit_process
        limit_process(1)                       # serial: same caps as a worker
        return dict(map(_tray_job, args))
    from .pool import single_thread_pool
    with single_thread_pool(workers) as pool:
        return dict(pool.map(_tray_job, args, chunksize=1))


def _set_target_pose(e: dict, dets: list, tspec) -> None:
    """Tray pose from its detections (localize.combine_tray), else the release point;
    the release point is kept as `target_pose_release_L`, with provenance and spread."""
    from .localize import combine, combine_tray, tray_period
    e["target_pose_release_L"] = list(e["target_pose_L"])
    c = combine_tray(dets, tspec)
    per = tray_period(tspec)
    raw = combine(dets, period=per)                         # spread reported even when rejected
    if c is not None:
        e["target_pose_L"] = [c["x"], c["y"], c["yaw"]]
    e["target_pose_source"] = "release_point" if c is None else "vision"
    e["target_detect_n"] = len(dets)
    e["target_spread_xy"] = None if raw is None else raw["spread_xy"]
    e["target_spread_xy_robust"] = None if raw is None else raw["spread_xy_robust"]
    # the vision pose even when rejected (thresholds can be revisited without decoding)
    e["target_pose_vision_L"] = None if raw is None else [raw["x"], raw["y"], raw["yaw"]]
    e["target_spread_yaw_deg"] = None if raw is None else raw["spread_yaw_deg"]
    # yaw ambiguity of a rectangular tray: share of the frames whose yaw is closer to the
    # combined yaw + 90 deg than to the combined yaw (mod 180); none for a square tray
    e["target_yaw_flip_frac"] = None if raw is None or per < math.pi else float(np.mean(
        [abs((d[2] - raw["yaw"] + math.pi / 2) % math.pi - math.pi / 2) > math.pi / 4 for d in dets]))


def _mid_in_thumb(m, d, q_real_or_sim) -> np.ndarray:
    """Fingertip midpoint in the thumb-tip site frame (rigid on the grip body in every model; the
    floating scene and the OpenArm model share the registry names, grabette_simgen.names)."""
    import mujoco
    d.qpos[:] = m.qpos0
    d.qpos[m.joint(names.PROXIMAL).qposadr[0]], d.qpos[m.joint(names.DISTAL).qposadr[0]] = q_real_or_sim
    mujoco.mj_kinematics(m, d)
    th = d.site(names.THUMB_TIP)
    mid = 0.5 * (th.xpos + d.site(names.FINGER_TIP).xpos)
    return th.xmat.reshape(3, 3).T @ (mid - th.xpos)


def fingertip_crosscheck(q_real_pairs, scene_xml=None) -> float:
    """Max distance (m) between the fingertip midpoint from the floating scene
    (`scene_xml`, None = default rig's; SIM angles) and from the Gripette of
    openarm_gripette_model (REAL angles: that model's joints use the real
    convention), at the given REAL (proximal, distal) angles. Compared in the
    `thumb_tip` frame, common to both models whatever their root / pose frame:
    this checks the finger kinematics, not the pose frame."""
    import mujoco
    from openarm_gripette_model import OPENARM_RIGHT_XML

    from .frames import _grasp_model
    from .writer import real_grip_to_sim
    m = mujoco.MjModel.from_xml_path(str(OPENARM_RIGHT_XML))
    d = mujoco.MjData(m)
    ms, _ = _grasp_model(None if scene_xml is None else Path(scene_xml))
    ds = mujoco.MjData(ms)
    worst = 0.0
    for q in q_real_pairs:
        ref = _mid_in_thumb(m, d, q)
        sim = _mid_in_thumb(ms, ds, real_grip_to_sim(np.asarray([q], dtype=float))[0])
        worst = max(worst, float(np.linalg.norm(ref - sim)))
    return worst


# --- grounding -----------------------------------------------------------------

@dataclass
class Grounding:
    """Kept episodes (JSON-ready dicts, see `_episode`, plus `episode` / `orig_episode`
    indices), excluded episodes with their reasons, and provenance.

    style_pool: positions in `episodes` that `sampling.sample_style` may draw
    from (None = all); set by `load_grounding` from a STYLE_POOL file, not saved
    by `to_json`. demo_paths: {episode id: {"t", "pose", "t_onset", ...}}, the
    pool styles' own hand paths (Task 10f, style_pool.demo_paths), from the same file.
    realism: the from_demos look catalog (realism.load_catalog) of the realism assets next
    to the grounding file, set by `load_grounding` for a spec that uses it."""
    episodes: list[dict]
    excluded: list[dict]
    meta: dict = field(default_factory=dict)
    style_pool: list[int] | None = None
    demo_paths: dict[int, dict] | None = None
    realism: dict | None = None

    @property
    def rig(self) -> Rig:
        """The recording rig (meta["rig"]; a grounding without one predates rigs: oak_l)."""
        return rig_from_meta(self.meta.get("rig"))

    def to_json(self, path: Path) -> None:
        Path(path).write_text(json.dumps(
            {"meta": self.meta, "episodes": self.episodes, "excluded": self.excluded}, indent=1) + "\n")

    @classmethod
    def from_json(cls, path: Path) -> "Grounding":
        d = json.loads(Path(path).read_text())
        return cls(episodes=d["episodes"], excluded=d["excluded"], meta=d.get("meta", {}))

    @property
    def kept_fraction(self) -> float:
        total = len(self.episodes) + len(self.excluded)
        return len(self.episodes) / total if total else 0.0

    def summary(self) -> str:
        total = len(self.episodes) + len(self.excluded)
        lines = [f"kept {len(self.episodes)}/{total} ({self.kept_fraction:.0%})"]
        for reason, c in Counter(e["reason"] for e in self.excluded).most_common():
            lines.append(f"  excluded {c:4d}  {reason}")
        xc = self.meta.get("fingertip_crosscheck_m")
        if xc is not None:
            flag = "OK" if xc <= CROSSCHECK_TOL else "!!! WARNING: MODELS DISAGREE, operator must decide"
            lines.append(f"fingertip midpoint vs openarm_gripette_model: {xc * 1000:.2f} mm ({flag})")
        if not self.episodes:
            return "\n".join(lines)
        E = self.episodes
        vis = [e for e in E if e.get("object_pose_source") == "vision"]
        if any("object_pose_source" in e for e in E):
            lines.append(f"object pose: vision {len(vis)}/{len(E)}, fingertip fallback {len(E) - len(vis)}")
        if vis:
            sp = np.percentile([e["object_spread_xy"] * 1e3 for e in vis], [50, 90])
            sy = np.percentile([e["object_spread_yaw_deg"] for e in vis], [50, 90])
            off = np.percentile([math.dist(e["object_pose_L"][:2], e["object_pose_fingertip_L"][:2]) * 1e3
                                 for e in vis], [50, 90])
            lines.append(f"  vision spread xy (mm): p50 {sp[0]:.1f}  p90 {sp[1]:.1f};  "
                         f"yaw (deg): p50 {sy[0]:.1f}  p90 {sy[1]:.1f}")
            lines.append(f"  |vision - fingertip| xy (mm): p50 {off[0]:.1f}  p90 {off[1]:.1f}")
        tvis = [e for e in E if e.get("target_pose_source") == "vision"]
        if any("target_pose_source" in e for e in E):
            lines.append(f"target pose: vision {len(tvis)}/{len(E)}, release-point fallback {len(E) - len(tvis)}")
        if tvis:
            sp = np.percentile([e["target_spread_xy_robust"] * 1e3 for e in tvis], [50, 90])
            sy = np.percentile([e["target_spread_yaw_deg"] for e in tvis], [50, 90])
            off = np.percentile([math.dist(e["target_pose_L"][:2], e["target_pose_release_L"][:2]) * 1e3
                                 for e in tvis], [50, 90])
            lines.append(f"  tray robust spread xy (mm): p50 {sp[0]:.1f}  p90 {sp[1]:.1f};  "
                         f"yaw (deg): p50 {sy[0]:.1f}  p90 {sy[1]:.1f}")
            lines.append(f"  |tray - release point| xy (mm): p50 {off[0]:.1f}  p90 {off[1]:.1f}")
        col = {
            "table_h0 (m)": [e["table_h0"] for e in E],
            "start tilt (deg)": [math.degrees(math.acos(-e["start_T_L"][2][2])) for e in E],
            "object x (m)": [e["object_pose_L"][0] for e in E],
            "object y (m)": [e["object_pose_L"][1] for e in E],
            "object yaw (deg)": [math.degrees(e["object_pose_L"][2]) for e in E],
            "target x (m)": [e["target_pose_L"][0] for e in E],
            "target y (m)": [e["target_pose_L"][1] for e in E],
            "object->target dist (m)": [math.dist(e["object_pose_L"][:2], e["target_pose_L"][:2])
                                        for e in E],
            "grasp tilt (deg)": [e["grasp_tilt_deg"] for e in E],
            "grasp proximal (rad, real)": [e["grasp_q_real"][0] for e in E],
            "grasp distal (rad, real)": [e["grasp_q_real"][1] for e in E],
            "approach elevation (deg below horiz.)": [
                math.degrees(math.asin(-e["approach_dir_L"][2])) for e in E
                if any(e["approach_dir_L"])],
            "pregrasp dist (m)": [e["pregrasp_dist"] for e in E],
            "grasp point z (m)": [e["grasp_point_z"] for e in E],
            "release point z (m)": [e["release_point_z"] for e in E],
            "lift h (m)": [e["lift_h"] for e in E],
            "transit h (m)": [e["transit_h"] for e in E],
            "t grasp (s)": [e["t_grasp_s"] for e in E],
            "t carry (s)": [e["t_carry_s"] for e in E],
            "t retreat (s)": [e["t_retreat_s"] for e in E],
        }
        w = max(map(len, col))
        lines.append(f"{'':{w}}  {'p10':>8} {'p50':>8} {'p90':>8}")
        for name, v in col.items():
            if v:
                p = np.percentile(v, [10, 50, 90])
                lines.append(f"{name:{w}}  {p[0]:8.3f} {p[1]:8.3f} {p[2]:8.3f}")
        return "\n".join(lines)


def extract_grounding(clean_root: Path, raw_repo: str | None, cache_dir: Path,
                      planes: dict | None = None, orig_root: Path | None = None,
                      thr_frac: float = THR_FRAC, debounce_s: float = DEBOUNCE_S,
                      spec=None, workers: int = 1, rig: Rig | None = None,
                      fps: float | None = None) -> Grounding:
    """Grounding of a clean-stage dataset.

    fps: the dataset's true frame rate, overriding its labelled one (meta/info.json) for every
        seconds <-> frames conversion (events, windows, times, cam0 pairing); recorded as meta
        "fps" (the labelled one as "fps_labelled"). Video seeking keeps the labelled rate
        (localize.decode_frames: frame index = pts x labelled fps). Task 11b: the blue-box
        export is labelled 50 fps, its frames come at ~28 fps (one per depth frame).

    rig: the recording rig (pose frame, intrinsics); None = resolved from `raw_repo`
        (`rig.rig_for_dataset`), else `rig.default_rig()`. Stored in meta["rig"].
    planes: {clean episode index: (n, h0)} in the frame-0 root frame; required when
        `raw_repo` is None. Otherwise they come from `frame0_planes` (cached files in
        `cache_dir`, else the hub depth), which needs `orig_root` (the pre-cleaning
        dataset, original episode order == raw repo dirs) for the clean -> raw mapping.
    spec: optional task spec. Its grounded object (see `grounded_object`) gets
        `grasp_T_obj` and the object-pose provenance fields; with a `detect:` block
        its pose is localized in the wrist images (`workers` processes).
    """
    if planes is None and raw_repo is None:
        raise ValueError("extract_grounding: give `planes` when raw_repo is None")
    if planes is None and orig_root is None:
        raise ValueError("extract_grounding: `orig_root` is needed to map clean -> raw episodes")
    if rig is None:
        rig = default_rig() if raw_repo is None else rig_for_dataset(raw_repo)
    scene_xml = rig.scene_xml
    actions, lost, fps_labelled = _read_clean(clean_root)
    fps = fps_labelled if fps is None else fps
    orig_map = None
    if planes is None:
        orig_map = _cvt().match_episodes(actions, _cvt().read_episodes(orig_root, "action"))
        by_orig = frame0_planes(raw_repo, orig_map, cache_dir)
        planes = {i: by_orig[o] for i, o in enumerate(orig_map)}
    # recording device per episode (raw dir = orig episode): selects the unit's cam0 mount
    # for vision (Rig.cam0_mount); the pose-origin correction is rig-wide, whatever the device
    devices = episode_devices(raw_repo) if raw_repo is not None and orig_map is not None else None
    corr = rig.pose_correction
    episodes, excluded = [], []
    for i, a in enumerate(actions):
        ids = {"episode": i, "orig_episode": None if orig_map is None else int(orig_map[i])}
        ev = detect_events(a[:, 6], fps, thr_frac, debounce_s, is_lost=lost[i])
        if isinstance(ev, Rejection):
            excluded.append({**ids, "reason": ev.reason})
            continue
        n, h0 = planes[i]
        dev = None if devices is None else devices[orig_map[i]]
        episodes.append({**ids, "device_id": dev, **_episode(a, ev, n, h0, fps, scene_xml, corr)})

    obj_name, ospec = grounded_object(spec)
    if ospec is not None:
        from .skills import _half_height
        T_eps = {e["episode"]: root_poses_L(actions[e["episode"]], np.asarray(e["start_T_L"]), *corr)
                 for e in episodes}
        dets = {}
        if ospec.detect is not None:
            jobs = []
            for e in episodes:
                lo, hi = vision_window(e["grasp_frame"], fps)
                # cam0 image k <-> the root pose when it was captured (rig cam0 time offset),
                # seen through the recording unit's measured cam0 mount
                jobs.append((e["episode"], lo, hi,
                             cam0_poses(T_eps[e["episode"]], range(lo, hi + 1), rig.cam0_time_offset_s, fps),
                             rig.cam0_mount(e["device_id"])))
            dets = vision_detections(clean_root, jobs, ospec.rgba, ospec.size, workers, rig)
        from .localize import combine
        for e in episodes:
            # the hand pose when the fingers close on the object (contact frame, Task 10c fix 2)
            _set_object_pose(e, T_eps[e["episode"]][e["grip_contact_frame"]],
                             combine(dets.get(e["episode"], [])), _half_height(ospec))

    tgt_name, tspec = grounded_target(spec)
    if tspec is not None:
        jobs = []
        for e in episodes:
            a = actions[e["episode"]]
            lo, hi = tray_window(e["release_frame"], len(a), fps)
            T_ep = root_poses_L(a, np.asarray(e["start_T_L"]), *corr)
            jobs.append((e["episode"], lo, hi, cam0_poses(T_ep, range(lo, hi + 1), rig.cam0_time_offset_s, fps),
                         rig.cam0_mount(e["device_id"])))
        tdets = tray_detections(clean_root, jobs, tspec, None if ospec is None else list(ospec.rgba),
                                workers, rig)
        for e in episodes:
            _set_target_pose(e, tdets.get(e["episode"], []), tspec)

    qs = [(0.0, 0.0)] + ([tuple(np.median([e["grasp_q_real"] for e in episodes], axis=0))]
                         if episodes else [])
    xc = fingertip_crosscheck(qs, scene_xml)
    if xc > CROSSCHECK_TOL:
        warnings.warn(f"fingertip midpoint: floating scene and openarm_gripette_model differ "
                      f"by {xc * 1000:.1f} mm (> {CROSSCHECK_TOL * 1000:.0f} mm); the operator decides",
                      stacklevel=2)
    meta = _jsonable({
        "clean_root": str(clean_root), "raw_repo": raw_repo,
        "orig_root": None if orig_root is None else str(orig_root), "fps": fps,
        **({} if fps == fps_labelled else {"fps_labelled": fps_labelled}),
        "thr_frac": thr_frac, "debounce_s": debounce_s,
        "grasp_point": "fingertip midpoint (thumb_tip, finger_tip) at the grasp-frame angles",
        "frame": f"L: z = table normal, origin = table point below the frame-0 {rig.pose_frame}",
        "rig": rig.to_meta(),                       # incl. the pose correction and cam0 dt
        "fingertip_crosscheck_m": xc,
        "object": obj_name,
        # the task objects (shape, size, colour) the poses were localized with (Task 11b: a
        # session grounded with another tray colour / size, read by realism_build)
        "task_objects": None if spec is None else {n: o.model_dump(mode="json") for n, o in spec.objects.items()},
        "object_pose": (None if ospec is None else
                        f"{'vision (localize.py), fingertip fallback' if ospec.detect else 'fingertip'}; "
                        f"window [grasp - {VISION_FROM_S} s, grasp - {VISION_TO_S} s]"),
        "release": f"release onset (fingers start opening, RELEASE_FRAC {RELEASE_FRAC}); "
                   f"release_cross_frame = the {thr_frac} threshold crossing",
        "target": tgt_name,
        "target_pose": (None if tspec is None else
                        f"tray vision (localize.py), release-point fallback; "
                        f"window [release - {TRAY_FROM_S} s, release + {TRAY_TO_S} s]"),
    })
    return Grounding(episodes=episodes, excluded=excluded, meta=meta)


def grounding_path(task: Path, spec) -> Path | None:
    """The spec's `grounding` file, resolved against the task directory (task dir or task.yaml)."""
    if spec.grounding is None:
        return None
    task = Path(task)
    task_dir = task if task.is_dir() else task.parent
    return spec.grounding if spec.grounding.is_absolute() else task_dir / spec.grounding


# Optional whitelist next to the grounding file: {"provenance": {...}, "episodes":
# [episode ids]}, the real styles that succeed in sim (some fail there, e.g.
# flatter grasps the table clearance lifts above the cube). Written by
# `simgen style-pool` (style_pool.py), see its provenance.
STYLE_POOL = "style_pool.json"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_grounding(task: Path, spec, pool: bool = True) -> Grounding | None:
    """The spec's grounding (see `grounding_path`), or None if the spec has none.

    With `pool`, a STYLE_POOL file in the same directory sets `style_pool`. It
    must have been computed on this very grounding file (sha256 recorded in its
    provenance; ValueError otherwise). A different spec hash only warns: the
    sweep depends on the spec (scene, solver) but not every edit invalidates it.
    Either way, rerun `simgen style-pool` after changing the grounding, the
    scene, the skills or the embodiment.
    """
    path = grounding_path(task, spec)
    if path is None:
        return None
    g = Grounding.from_json(path)
    if spec.environment.randomize.textures.table == "from_demos":
        from .realism import INDEX, load_catalog, realism_dir
        root = realism_dir(path)
        if not (root / INDEX).exists():
            raise FileNotFoundError(f"textures.table: from_demos but no {root / INDEX}; run "
                                    f"`simgen realism build`")
        g.realism = load_catalog(str(root))
        mix = spec.environment.randomize.look_mix or {}
        if any(src.library for src in mix.values()):
            # the CC0 library, checked complete before any episode (generate / solve / pool
            # start here): a partial one would change the seeds' looks (texture_library)
            from .texture_library import library_dir, load_library
            load_library(str(library_dir()))
    pool_file = path.parent / STYLE_POOL
    if pool and pool_file.exists():
        d = json.loads(pool_file.read_text())
        prov = d["provenance"]
        if prov.get("grounding_sha256") != file_sha256(path):
            raise ValueError(f"{pool_file} was computed on another {path.name} (sha256 mismatch); "
                             f"rerun `simgen style-pool`")
        if prov.get("spec_hash") != spec.spec_hash():
            warnings.warn(f"{pool_file} was computed for spec hash {prov.get('spec_hash')}, "
                          f"the spec is now {spec.spec_hash()}; consider rerunning "
                          f"`simgen style-pool`", stacklevel=2)
        ids = set(d["episodes"])
        g.style_pool = [i for i, e in enumerate(g.episodes) if e["episode"] in ids]
        if len(g.style_pool) != len(ids):
            raise ValueError(f"{pool_file}: episode ids not in {path.name}: "
                             f"{sorted(ids - {e['episode'] for e in g.episodes})}")
        # the styles' own hand paths (Task 10f; absent = minimum-jerk fallback motion)
        g.demo_paths = {int(k): v for k, v in d.get("demo_paths", {}).items()}
        if ids and not g.demo_paths:               # a pre-Task-10f pool file: say so
            warnings.warn(f"{pool_file} has no demo paths: every style will use the "
                          f"minimum-jerk fallback motion; rerun `simgen style-pool`", stacklevel=2)
    return g

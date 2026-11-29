"""Estimate the real tray's shape from the wrist videos (Task 10d, `simgen tray-shape`).

The green tray of the red-cube dataset was never measured, so its splayed-wall
frustum (outer rim L x W at height H, outer base L x W on the table) is fitted
to the real views, jointly over many episodes:

* views: frames where the segmented tray (localize.segment_tray) is entirely in
  the image, away from the unknown region (gripper, cube, dark pixels) and at
  least MIN_AREA_PX large; at most MAX_VIEWS_PER_EP per episode, evenly spread;
* model: localize.tray_silhouette, compared with the segmentation as in
  localize.localize_tray (disagreeing pixels over the observed area = misfit);
* unknowns: the shape (shared by all views) and one tray pose (x, y, yaw) PER
  VIEW. A per-view pose absorbs the pose / camera errors of each frame (the
  per-frame tray position spreads ~1 cm along an episode, see the task-10d
  report); the shape is what all views have in common;
* robust loss: per view min(misfit, MISFIT_CAP), so a bad segmentation or a
  motion-blurred frame cannot dominate;
* profile fit: Nelder-Mead over the shape (rim L, rim W, base L, base W, H),
  every view's pose refitted at each candidate shape (alternating poses and shape
  stalls: poses tuned to one shape penalize any other), on the N_FIT_VIEWS
  largest-blob views (`select_views`: the close ones resolve the shape, the far
  ones mostly add segmentation-boundary noise), at most PER_EP_FIT per episode.

The wall thickness cannot be seen in the outer silhouette; the spec's wall
(`DEFAULT_WALL`) is subtracted from the outer sizes to give the spec's
centre-line `top` / `base`.
"""
import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.optimize import minimize

from . import localize as LZ

MIN_AREA_PX = 4000           # tray blob area of a usable view
MAX_VIEWS_PER_EP = 12
ROI_MARGIN_PX = 60
MISFIT_CAP = 0.4
N_FIT_VIEWS = 60           # views of a shape fit (select_views)
PER_EP_FIT = 3             # at most this many per episode
SHAPE_MAXITER = 160
DEFAULT_WALL = 0.003         # not observable in the silhouette (inner rim not resolved)


def shape_spec(d, wall: float = 0.0, rgba=(0.1, 0.7, 0.2, 1.0)) -> SimpleNamespace:
    """Tray spec-like object from the OUTER shape d = (rim L, rim W, base L, base W, H)
    (wall = 0: tray_corners then returns exactly these outer sizes)."""
    return SimpleNamespace(top=[d[0], d[1]], base=[d[2], d[3]], height=d[4], wall=wall, rgba=list(rgba))


def collect_views(clean_root: Path, e: dict, rig, tray_rgba, cube_rgba, fps: int, actions) -> list[dict]:
    """Usable views of grounding episode `e`: [{episode, k, T (camera in L), obs, known, off}]."""
    from .grounding import cam0_poses, root_poses_L
    a = actions[e["episode"]]
    T_L = root_poses_L(a, np.asarray(e["start_T_L"], dtype=float), *rig.pose_correction)
    ks = list(range(0, len(a), 2))
    Tk = cam0_poses(T_L, ks, rig.cam0_time_offset_s, fps)
    mount = rig.cam0_mount(e.get("device_id"))
    T_oc = LZ.wrist_camera_in_root(Path(rig.scene_xml), mount)
    frames = LZ.decode_frames(clean_root, e["episode"], 0, len(a) - 1)
    out = []
    for k in ks:
        if k not in frames:
            continue
        tray, known = LZ.segment_tray(frames[k], tray_rgba, [cube_rgba], rig, mount)
        if tray.sum() < MIN_AREA_PX:
            continue
        x0, y0, w, h = cv2.boundingRect(tray.astype(np.uint8))
        if x0 < 3 or y0 < 3 or x0 + w > LZ.IMG_W - 3 or y0 + h > LZ.IMG_H - 3:
            continue                                         # cut by the frame border
        ring = cv2.dilate(tray.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        if (ring & ~known).sum() > 0.01 * ring.sum():
            continue                                         # next to the gripper / cube / dark
        u0, v0 = max(0, x0 - ROI_MARGIN_PX), max(0, y0 - ROI_MARGIN_PX)
        u1, v1 = min(LZ.IMG_W, x0 + w + ROI_MARGIN_PX), min(LZ.IMG_H, y0 + h + ROI_MARGIN_PX)
        out.append({"episode": e["episode"], "device_id": e.get("device_id"), "k": k,
                    "T": Tk[k] @ T_oc, "obs": tray[v0:v1, u0:u1], "known": known[v0:v1, u0:u1],
                    "off": (u0, v0)})
    if len(out) > MAX_VIEWS_PER_EP:
        out = [out[i] for i in np.linspace(0, len(out) - 1, MAX_VIEWS_PER_EP).round().astype(int)]
    return out


def _collect_job(args):
    from .replay import _clean
    clean_root, e, rig, tray_rgba, cube_rgba = args
    actions, fps = _clean(Path(clean_root))
    return collect_views(Path(clean_root), e, rig, tray_rgba, cube_rgba, fps, actions)


def view_misfit(v: dict, pose, d, rig) -> float:
    """Disagreeing known pixels / observed known area of view v, tray `pose` and shape d."""
    sil = LZ.tray_silhouette(pose, v["T"], shape_spec(d), rig, v["obs"].shape, v["off"])
    ok = v["known"]
    obs = v["obs"] & ok
    if sil is None:
        return MISFIT_CAP * 10
    return float(np.count_nonzero((sil.astype(bool) & ok) ^ obs)) / max(int(obs.sum()), 1)


def fit_view_pose(v: dict, d, rig, starts) -> tuple[np.ndarray, float]:
    """Best (x, y, yaw) of view v for shape d from the given starts (Nelder-Mead)."""
    best = None
    for s in starts:
        s = np.asarray(s, dtype=float)
        r = minimize(lambda p: view_misfit(v, p, d, rig), s, method="Nelder-Mead",
                     options={"initial_simplex": s + np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0],
                                                               [0, 0, math.radians(8)]]),
                              "xatol": 1e-4, "fatol": 1e-4, "maxiter": 400})
        if best is None or r.fun < best.fun:
            best = r
    return best.x, float(best.fun)


def _init_pose(v: dict, d, rig) -> tuple[float, float, float]:
    """Initial pose: localize_tray (no acceptance thresholds) with the initial shape."""
    full = np.zeros((LZ.IMG_H, LZ.IMG_W), bool)
    kn = np.ones_like(full)
    u0, v0 = v["off"]
    h, w = v["obs"].shape
    full[v0:v0 + h, u0:u0 + w] = v["obs"]
    kn[v0:v0 + h, u0:u0 + w] = v["known"]
    vis, mis = LZ.TRAY_MIN_VISIBLE, LZ.TRAY_MAX_MISFIT
    LZ.TRAY_MIN_VISIBLE, LZ.TRAY_MAX_MISFIT = 0.0, math.inf
    try:
        r = LZ.localize_tray(full, kn, v["T"], shape_spec(d), rig)
    finally:
        LZ.TRAY_MIN_VISIBLE, LZ.TRAY_MAX_MISFIT = vis, mis
    return (0.25, 0.3, 0.0) if r is None else r[:3]


def select_views(views: list[dict], n: int = N_FIT_VIEWS, per_ep: int = PER_EP_FIT) -> list[dict]:
    """The `n` views with the largest tray blobs (most pixels per mm: the close views),
    at most `per_ep` per episode (spread over episodes and both units)."""
    out, count = [], {}
    for v in sorted(views, key=lambda v: -int(v["obs"].sum())):
        if count.get(v["episode"], 0) < per_ep:
            out.append(v)
            count[v["episode"]] = count.get(v["episode"], 0) + 1
        if len(out) == n:
            break
    return out


def fit_shape(views: list[dict], rig, d0, log=print) -> dict:
    """Joint fit (module doc): Nelder-Mead over the outer shape d = (rim L, rim W,
    base L, base W, H) of the profile cost sum_views min(min_pose misfit, MISFIT_CAP),
    each view's pose refitted at every shape (warm-started from its last fit; two yaws
    90 deg apart at the start and at the end). Returns {shape, poses, misfit (per
    view), cost}."""
    d = np.asarray(d0, dtype=float)
    poses = []
    for v in views:
        p = _init_pose(v, d, rig)
        poses.append(fit_view_pose(v, d, rig, [p, (p[0], p[1], p[2] + math.pi / 2)])[0])
    n_eval = [0]

    def cost(dd):
        if min(dd) <= 0.02:
            return math.inf
        tot = 0.0
        for i, v in enumerate(views):
            poses[i], m = fit_view_pose(v, dd, rig, [poses[i]])
            tot += min(m, MISFIT_CAP)
        n_eval[0] += 1
        if n_eval[0] % 20 == 0:
            log(f"  eval {n_eval[0]}: cost/view {tot / len(views):.4f}, shape mm {np.round(dd * 1e3, 1).tolist()}")
        return tot

    r = minimize(cost, d, method="Nelder-Mead",
                 options={"initial_simplex": d + np.vstack([np.zeros(5), np.diag([0.012] * 4 + [0.008])]),
                          "xatol": 5e-4, "fatol": 2e-4 * len(views), "maxiter": SHAPE_MAXITER})
    d = r.x
    if d[0] < d[1]:                              # canonical: rim L >= W (yaw + 90 deg)
        d = d[[1, 0, 3, 2, 4]]
        poses = [np.array([p[0], p[1], p[2] + math.pi / 2]) for p in poses]
    mis = []
    for i, v in enumerate(views):
        p = poses[i]
        poses[i], m = fit_view_pose(v, d, rig, [p, (p[0], p[1], p[2] + math.pi / 2)])
        mis.append(m)
    log(f"fit: {n_eval[0]} shape evaluations, cost/view {np.minimum(mis, MISFIT_CAP).mean():.4f}, "
        f"shape mm {np.round(d * 1e3, 1).tolist()}")
    return {"shape": d, "poses": poses, "misfit": mis, "cost": float(np.sum(np.minimum(mis, MISFIT_CAP)))}


def held_out_misfit(views: list[dict], rig, d) -> list[float]:
    """Per-view misfit of views NOT used in a fit, each pose refitted for shape d."""
    out = []
    for v in views:
        p = _init_pose(v, d, rig)
        out.append(fit_view_pose(v, d, rig, [p, (p[0], p[1], p[2] + math.pi / 2)])[1])
    return out


def estimate(task: Path, clean_root: Path, n_episodes: int = 40, d0=(0.147, 0.129, 0.123, 0.105, 0.041),
             log=print) -> dict:
    """`simgen tray-shape`: views of `n_episodes` evenly spaced kept grounding episodes
    (collected in this process: one decoder / renderer at a time), the joint fit on all
    of them, and its stability: the same fit per recording unit and per half of the
    episodes (alternate episodes), and the held-out misfit of each half's shape on the
    other half vs the spec shape's. d0: initial outer shape (the per-view free-size
    medians of the task-10d report). Returns a JSON-able dict."""
    from .grounding import load_grounding
    from .pool import limit_process
    from .replay import _clean, evenly_spaced
    from .spec import load_task
    limit_process(1)                             # serial job: worker caps (nice, 1 cv2 thread)
    spec = load_task(task)
    g = load_grounding(task, spec, pool=False)
    rig = g.rig
    tray_name = next(n for n, o in spec.objects.items() if o.shape == "tray")
    cube_name = next(n for n, o in spec.objects.items() if o.shape == "box" and n != tray_name)
    tspec = spec.objects[tray_name]
    actions, fps = _clean(Path(clean_root))
    E = [g.episodes[i] for i in evenly_spaced(len(g.episodes), n_episodes)]
    views = []
    for e in E:
        views += collect_views(Path(clean_root), e, rig, tspec.rgba, spec.objects[cube_name].rgba, fps, actions)
    eps = sorted({v["episode"] for v in views})
    log(f"{len(views)} views from {len(eps)}/{len(E)} episodes")
    subsets = {"all": views}
    for dev in sorted({v["device_id"] for v in views}):
        subsets[f"unit {dev}"] = [v for v in views if v["device_id"] == dev]
    for h in (0, 1):
        keep = set(eps[h::2])
        subsets[f"half {h}"] = [v for v in views if v["episode"] in keep]
    out = {"n_episodes": len(eps), "n_views": len(views), "fits": {}}
    for name, vs in subsets.items():
        log(f"--- {name}: {len(vs)} views")
        r = fit_shape(select_views(vs), rig, d0, log=log)
        out["fits"][name] = {"shape_outer_m": r["shape"].tolist(), "n_views": len(r["misfit"]),
                             "misfit_p50": float(np.median(r["misfit"])),
                             "misfit_p90": float(np.percentile(r["misfit"], 90))}
    spec_outer = [tspec.top[0] + tspec.wall, tspec.top[1] + tspec.wall,
                  tspec.base[0] + tspec.wall, tspec.base[1] + tspec.wall, tspec.height]
    for h in (0, 1):
        other = select_views(subsets[f"half {1 - h}"])
        fit_m = held_out_misfit(other, rig, out["fits"][f"half {h}"]["shape_outer_m"])
        spec_m = held_out_misfit(other, rig, spec_outer)
        out["fits"][f"half {h}"]["held_out_misfit_p50"] = float(np.median(fit_m))
        out["fits"][f"half {h}"]["held_out_spec_misfit_p50"] = float(np.median(spec_m))
        log(f"half {h} shape on half {1 - h}: misfit p50 {np.median(fit_m):.3f} (spec shape {np.median(spec_m):.3f})")
    S = np.array([f["shape_outer_m"] for k, f in out["fits"].items() if k != "all"])
    out["subset_range_mm"] = (np.ptp(S, axis=0) * 1e3).tolist()
    return out

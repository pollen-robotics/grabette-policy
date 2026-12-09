"""`simgen realism build`: the from_demos look's asset sets, from the real demos (Task 11a).

One asset set per recording session (a grounding file: the task's own, plus extra ones,
e.g. a second session grounded with `simgen ground`; or, with `split_gap_min`, each grounding
split at pauses in its raw capture times, `session_groups`). Per session:

1. Gripper masks per recording unit: pixels that never see the scene (static over sampled
   frames: gripper body, dark lens corners), the sim gripper occlusion over the full finger
   range (localize.gripper_occlusion_mask) and the bottom GRIPPER_BAND of the image.
2. Lens vignette: median grey vs KB8 off-axis angle of sampled real frames.
3. Per episode (every `stride`-th kept one; `collect_episode`):
   * table mosaic in the episode's L on a RES grid: every TABLE_STEP-th frame is
     forward-mapped onto the plane z = 0 through the SLAM camera pose and KB8; a sample
     counts if < THETA_MAX off-axis, < D_MAX away, < INC_MAX from the table normal, outside
     the gripper mask, the red / green blobs (cube, tray) and every task object's silhouette at
     its grounded pose (`object_phases`; the frames with the object in hand are dropped); the best view (score =
     dist^2 / height x a motion-blur penalty) wins per cell;
   * room panorama (equirect, camera rotation only): every PANO_STEP-th frame, per-pixel
     median.
4. `fuse_session`: SIFT + similarity RANSAC registration of the episode mosaics to a
   reference episode (the most table cells), retries against the composite, a dense ECC
   fallback; per-cell median then the sharpest sample near it; the tablecloth = bright cells
   (V >= min(V_CLOTH, the session's seed cloth V p10 - V_CLOTH_SEED_MARGIN)) connected to
   the hull of the object poses; the table extent (`estimate_table_rect`: an edge where the
   cloth ends and the plane beyond is SEEN, not cloth and clearly darker than the cloth,
   else the task.yaml fallback edge); holes inside it filled along the cloth's own
   tile lattice (autocorrelation peaks), then inpainting; the panorama = median of the
   episode panoramas rotated by the registration yaw, unseen directions filled by a
   push-pull blur. `single`: no registration, the episode with the most table cells alone.
   Gates (`set_problems`): >= MIN_REGISTERED episodes registered (not for `single`), panorama
   coverage >= MIN_PANO_COVERAGE; else ValueError, nothing written for the set.
5. Calibration renders (`calibrate`): the sim scene with this set's look (tone 1, the spec's
   object colours) at real demo moments (kinematic gripper at the real pose, objects at the
   grounded poses, both moved into the reference L by the registration) vs the real frames:
   tone = real / sim whole-image mean per channel; object colour = spec rgba x real / (tone
   x sim) median inside the object's projected silhouette; then a check render.

Outputs (realism.py layout): REALISM_DIR/index.json and REALISM_DIR/s<i>/{table.png,
panorama.jpg, look.json}. Deterministic: fixed frame choices and seeds, no timestamps;
index.json records the sha256 of every file written, each look.json the sha256 of its input
grounding (provenance). Needs
EGL (masks and calibration render), CPU work in WORKERS_DEFAULT processes.
"""
import functools
import hashlib
import json
import math
import os
import warnings
from dataclasses import replace
from pathlib import Path

import cv2
import mujoco
import numpy as np

from . import realism
from .rig import KB8Camera

# --- parameters (Task 11a prototype values) -------------------------------------------------
RES = realism.RES
GX0, GX1, GY0, GY1 = -0.40, 0.90, -0.80, 0.80     # mosaic grid in L (larger than any table)
MW, MH = round((GX1 - GX0) / RES), round((GY1 - GY0) / RES)   # columns +x, rows -y
IMG_W, IMG_H = 960, 720                            # clean dataset frames
THETA_MAX = math.radians(75)
D_MAX = 0.65
INC_MAX = math.radians(70)
TABLE_STEP, PANO_STEP = 3, 8
PW, PH = 1536, 768
PANO_THETA_MAX = math.radians(80)
GRIPPER_BAND = 0.80          # rows below this fraction of the height: the gripper shell
STATIC_STD = 22              # grey std below this over sampled frames: never sees the scene
V_TABLE = 110                # registration features: cells at least this bright
V_CLOTH = 165                # the cloth is bright (V 170-205), the floor band past the edge 130-160
V_CLOTH_SEED_MARGIN = 5      # per session: threshold = min(V_CLOTH, seed cloth V p10 - this)
EDGE_DARKER = 10             # an edge's plane beyond: median V < seed cloth V p10 - this
OBJ_MARGIN = 0.05            # object-pose hull grown by this (cloth seed)
EDGE_GAP = (3, 15)           # cells beyond a cloth edge checked (6-30 mm)
EDGE_BEYOND = 0.7            # ... seen and not cloth for this fraction: an edge there
EDGE_MIN_FRAC = 0.4          # sides with edge evidence on this fraction of their lines
POSE_MARGIN = 0.02           # the table extent keeps every object footprint + this
CALIB_EPISODES = 10
CALIB_STEP = 15              # calibration frames: also every this many frames of each episode
VIGNETTE_EPISODES, VIGNETTE_FRAMES = 30, 6
MASK_EPISODES, MASK_FRAMES = 40, 6
SEED = 0
# object masks (grab_coke_can, 2026-12-03): every task object's silhouette at its grounded pose,
# grown by this (pose error), whatever its shape or colour; frames with the object in hand dropped
OBJ_MASK_DILATE_PX = 61
# a set's gates (grab_coke_can, 2026-12-03: 1/67 registered, empty panorama, written anyway):
# at least MIN_REGISTERED episodes registered (red cube s3: 8/32) and a panorama covering at least
# MIN_PANO_COVERAGE of the sphere (s1-s3: 0.47-0.55); single-episode sets: the panorama only
MIN_REGISTERED = 5
MIN_PANO_COVERAGE = 0.25
# what a cached per-episode collection depends on (besides the grounding file)
COLLECT_PARAMS = {"v": 2, "grid": [GX0, GX1, GY0, GY1, RES], "theta_max": THETA_MAX, "d_max": D_MAX,
                  "inc_max": INC_MAX, "steps": [TABLE_STEP, PANO_STEP], "pano": [PW, PH, PANO_THETA_MAX],
                  "gripper": [GRIPPER_BAND, STATIC_STD, MASK_EPISODES, MASK_FRAMES, SEED],
                  "objects": OBJ_MASK_DILATE_PX}


def _finite_or_none(x) -> float | None:
    """JSON-safe: NaN / inf -> None (null)."""
    x = float(x)
    return x if math.isfinite(x) else None


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- per-episode collection (pure arrays) ---------------------------------------------------

# object colour classes (HSV, OpenCV units) excluded from the table mosaic: the red cube and
# green tray of Task 11a; blue for a session whose tray is blue (Task 11b, s3)
COLOUR_RULES = {
    "red": lambda h, s, v: ((h <= 10) | (h >= 168)) & (s >= 100) & (v >= 40),
    "green": lambda h, s, v: (h >= 45) & (h <= 95) & (s >= 70) & (v >= 15),
    "blue": lambda h, s, v: (h >= 95) & (h <= 130) & (s >= 70) & (v >= 15),
}
DEFAULT_COLOURS = ("green", "red")


def colour_class(rgba) -> str:
    """"red" / "green" / "blue": the dominant channel of an object's rgba."""
    return ("red", "green", "blue")[int(np.argmax(np.asarray(rgba[:3], float)))]


def colour_mask(img: np.ndarray, colours=DEFAULT_COLOURS) -> np.ndarray:
    """Pixels of the session's object colours (HSV, COLOUR_RULES), dilated: never part of
    the table."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
    m = np.zeros(h.shape, bool)
    for c in colours:
        m |= COLOUR_RULES[c](h, s, v)
    return cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0


def _theta(P: np.ndarray) -> np.ndarray:
    return np.arctan2(np.hypot(P[:, 0], P[:, 1]), P[:, 2])


def _pano_dirs() -> np.ndarray:
    az = (np.arange(PW) + 0.5) / PW * 2 * np.pi - np.pi
    el = np.pi / 2 - (np.arange(PH) + 0.5) / PH * np.pi
    A, E = np.meshgrid(az, el)
    return np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3).astype(np.float32)


def _nanmedian_rows(vals: np.ndarray, valid: np.ndarray, chunk: int = 64) -> np.ndarray:
    """Per-pixel median over the valid samples (N, H, W, 3) -> (H, W, 3) uint8 (0 if none)."""
    out = np.zeros(vals.shape[1:], np.uint8)
    for r in range(0, vals.shape[1], chunk):
        v = vals[:, r:r + chunk].astype(np.float32)
        v[~valid[:, r:r + chunk]] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out[r:r + chunk] = np.nan_to_num(np.nanmedian(v, axis=0), nan=0).round().astype(np.uint8)
    return out


def collect_episode(frames: dict[int, np.ndarray], poses: dict[int, np.ndarray], cam: KB8Camera,
                    gripper_mask: np.ndarray, colours=DEFAULT_COLOURS, object_mask=None) -> dict:
    """Table mosaic and room panorama of one episode (module doc, step 3).
    frames: {k: (IMG_H, IMG_W, 3) RGB}; poses: {k: (4,4) optical frame (x right, y down,
    z forward) in the episode's L}; cam: KB8 at IMG_W x IMG_H; colours: the session's object
    colour classes (`colour_mask`); object_mask: k -> (IMG_H, IMG_W) bool, the task objects'
    silhouettes in frame k (`object_phases`), or None; masked in the mosaic and the panorama. Returns {mosaic (MH, MW, 3),
    count (MH, MW) samples per cell, score (best-view score, inf = none), pano (PH, PW, 3),
    pcount}."""
    xs = GX0 + (np.arange(MW) + 0.5) * RES
    ys = GY1 - (np.arange(MH) + 0.5) * RES
    gv, gu = np.mgrid[8:IMG_H:16, 8:IMG_W:16]                   # coarse grid: footprint bbox
    guv = np.c_[gu.ravel(), gv.ravel()].astype(float)
    g_rays = cam.rays(guv)
    g_ok = ~gripper_mask[guv[:, 1].astype(int), guv[:, 0].astype(int)] & (_theta(g_rays) < THETA_MAX)
    ks = sorted(k for k in frames if k in poses)
    tk = ks[::TABLE_STEP]
    sharp = {k: cv2.Laplacian(cv2.cvtColor(frames[k][100:500, 200:760], cv2.COLOR_RGB2GRAY), cv2.CV_32F).var()
             for k in tk}
    s_ref = float(np.median(list(sharp.values())))
    best = np.full((MH, MW), np.inf, np.float32)
    mos = np.zeros((MH, MW, 3), np.uint8)
    cnt = np.zeros((MH, MW), np.uint16)
    for k in tk:
        R, o = poses[k][:3, :3], poses[k][:3, 3]
        if o[2] <= 0.02:
            continue
        rl = g_rays[g_ok] @ R.T
        down = rl[:, 2] < -1e-6
        t = -o[2] / rl[down, 2]
        hit = (o[:2] + t[:, None] * rl[down, :2])[t < D_MAX]
        if len(hit) < 10:
            continue
        ci = np.clip(((hit[:, 0] - GX0) / RES).astype(int), 0, MW - 1)
        ri = np.clip(((GY1 - hit[:, 1]) / RES).astype(int), 0, MH - 1)
        c0, c1 = max(ci.min() - 10, 0), min(ci.max() + 11, MW)
        r0, r1 = max(ri.min() - 10, 0), min(ri.max() + 11, MH)
        X, Y = np.meshgrid(xs[c0:c1], ys[r0:r1])
        P = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1)
        Pc = (P - o) @ R                                        # R^T (P - o)
        dist = np.linalg.norm(P - o, axis=1)
        ok = (Pc[:, 2] > 1e-6) & (_theta(Pc) < THETA_MAX) & (dist < D_MAX) & (o[2] / dist > math.cos(INC_MAX))
        uv = np.full((len(P), 2), -10.0)
        uv[ok] = cam.project(Pc[ok])
        mx, my = uv[:, 0].reshape(X.shape).astype(np.float32), uv[:, 1].reshape(X.shape).astype(np.float32)
        img = frames[k]
        excl = gripper_mask | colour_mask(img, colours)
        if object_mask is not None:
            excl = excl | object_mask(k)
        excl = excl.astype(np.uint8)
        samp = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        bad = cv2.remap(excl, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=1)
        v = ok.reshape(X.shape) & (bad == 0)
        score = (dist * dist / o[2]).reshape(X.shape) * math.sqrt(s_ref / max(sharp[k], 1e-6))
        score = np.where(v, score, np.inf).astype(np.float32)
        sub = best[r0:r1, c0:c1]
        better = score < sub
        sub[better] = score[better]
        mos[r0:r1, c0:c1][better] = samp[better]
        cnt[r0:r1, c0:c1] += v
    D = _pano_dirs()
    pk = ks[::PANO_STEP]
    pv = np.zeros((len(pk), PH, PW, 3), np.uint8)
    pval = np.zeros((len(pk), PH, PW), bool)
    for i, k in enumerate(pk):
        dc = D @ poses[k][:3, :3].astype(np.float32)
        sel = dc[:, 2] > math.cos(PANO_THETA_MAX)
        uv = np.full((len(D), 2), -10.0, np.float32)
        uv[sel] = cam.project(dc[sel]).astype(np.float32)
        mx, my = uv[:, 0].reshape(PH, PW), uv[:, 1].reshape(PH, PW)
        pv[i] = cv2.remap(frames[k], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        hide = gripper_mask if object_mask is None else gripper_mask | object_mask(k)   # no object in the room
        pval[i] = cv2.remap(hide.astype(np.uint8), mx, my, cv2.INTER_NEAREST,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=1) == 0
    return {"mosaic": mos, "count": cnt, "score": best, "pano": _nanmedian_rows(pv, pval),
            "pcount": pval.sum(axis=0).astype(np.uint16)}


# --- fusion (pure arrays) ---------------------------------------------------------------------

def px_to_L(c, r) -> np.ndarray:
    return np.c_[GX0 + (np.asarray(c) + 0.5) * RES, GY1 - (np.asarray(r) + 0.5) * RES]


_P_PX = np.array([[RES, 0, GX0 + 0.5 * RES], [0, -RES, GY1 - 0.5 * RES], [0, 0, 1.0]])   # pixel -> L


def table_like(m: np.ndarray, valid: np.ndarray) -> np.ndarray:
    return valid & (cv2.medianBlur(cv2.cvtColor(m, cv2.COLOR_RGB2HSV)[..., 2], 9) >= V_TABLE)


def _features(m, mask):
    sift = cv2.SIFT_create(nfeatures=6000)
    gry = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(cv2.cvtColor(m, cv2.COLOR_RGB2GRAY))
    kp, des = sift.detectAndCompute(gry, cv2.erode(mask.astype(np.uint8) * 255, np.ones((9, 9), np.uint8)))
    pts = np.array([k.pt for k in kp], float).reshape(-1, 2)
    return (px_to_L(pts[:, 0], pts[:, 1]) if len(pts) else pts), des


def register(fa, fb):
    """Rigid (R, t, n_inliers, median residual m) with L_b = R L_a + t, or None."""
    (pa, da), (pb, db) = fa, fb
    if da is None or db is None or len(pa) < 10 or len(pb) < 10:
        return None
    mt = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [m for m, n in (x for x in mt if len(x) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 15:
        return None
    A = pa[[m.queryIdx for m in good]].astype(np.float32)
    B = pb[[m.trainIdx for m in good]].astype(np.float32)
    cv2.setRNGSeed(SEED)                                        # RANSAC: deterministic
    H, inl = cv2.estimateAffinePartial2D(A, B, method=cv2.RANSAC, ransacReprojThreshold=0.008,
                                         maxIters=10000, confidence=0.999)
    if H is None:
        return None
    inl = inl.ravel().astype(bool)
    if inl.sum() < 25 or not 0.95 < math.hypot(H[0, 0], H[1, 0]) < 1.05:
        return None
    a, b = A[inl].astype(float), B[inl].astype(float)
    ca, cb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    R = (U @ Vt).T
    if np.linalg.det(R) < 0:
        return None
    t = cb - R @ ca
    return R, t, int(inl.sum()), float(np.median(np.linalg.norm(a @ R.T + t - b, axis=1)))


def warp_to_ref(img: np.ndarray, R: np.ndarray, t: np.ndarray, interp=cv2.INTER_LINEAR) -> np.ndarray:
    """An episode-grid image resampled into the reference grid (L_ref = R L_e + t)."""
    c, r = np.meshgrid(np.arange(MW), np.arange(MH))
    Le = (px_to_L(c.ravel(), r.ravel()) - t) @ R               # R^T (L_ref - t)
    mx = ((Le[:, 0] - GX0) / RES - 0.5).reshape(MH, MW).astype(np.float32)
    my = ((GY1 - Le[:, 1]) / RES - 0.5).reshape(MH, MW).astype(np.float32)
    return cv2.remap(img, mx, my, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _reference(tab: dict, dark=frozenset()) -> int:
    """The reference episode: the most table cells, among the bright-room episodes when there
    are any. The episodes that register are mostly lit like the reference (red cube s1 with the
    object masks: a dark-room reference registered 38 dark of 40, and the calibration then had
    no bright-room episode: tone +8 %, a darker panorama)."""
    cand = [k for k in sorted(tab) if k not in dark] or sorted(tab)
    return max(cand, key=lambda k: int(tab[k].sum()))


def _register_all(eps: dict, dark=frozenset()) -> tuple[int, dict, int]:
    """(reference episode, {ep: (R, t, inliers, residual)}, number registered by SIFT).
    dark: the dark-room episodes (never the reference unless all are)."""
    tab = {k: table_like(v["mosaic"], v["count"] >= 2) for k, v in eps.items()}
    ref = _reference(tab, dark)
    feats = {k: _features(eps[k]["mosaic"], tab[k]) for k in sorted(eps)}
    reg = {ref: (np.eye(2), np.zeros(2), -1, 0.0)}
    for k in sorted(eps):
        if k != ref and (r := register(feats[k], feats[ref])) is not None:
            reg[k] = r
    comp, cm = None, None
    for _ in range(2):                                          # retry against the composite
        comp, cm = np.zeros((MH, MW, 3), np.uint8), np.zeros((MH, MW), bool)
        for k in sorted(reg):
            R, t = reg[k][:2]
            w = warp_to_ref(eps[k]["mosaic"], R, t)
            wm = warp_to_ref(tab[k].astype(np.uint8), R, t, cv2.INTER_NEAREST) > 0
            comp[wm & ~cm] = w[wm & ~cm]
            cm |= wm
        fc = _features(comp, cm)
        for k in sorted(eps):
            if k not in reg and (r := register(feats[k], fc)) is not None:
                reg[k] = r
    n_sift = len(reg)
    # ECC fallback from the median transform (the L frames are close: the repetitive tiles
    # defeat the features, not the dense correlation); kept if correlated and near the start
    yaw0 = float(np.median([math.atan2(r[0][1, 0], r[0][0, 0]) for r in reg.values()]))
    t0 = np.median(np.array([r[1] for r in reg.values()]), axis=0)
    R0 = np.array([[math.cos(yaw0), -math.sin(yaw0)], [math.sin(yaw0), math.cos(yaw0)]])
    comp_g = cv2.GaussianBlur(cv2.cvtColor(comp, cv2.COLOR_RGB2GRAY), (0, 0), 2).astype(np.float32)
    T0 = np.eye(3)
    T0[:2, :2], T0[:2, 2] = R0, t0
    W0 = np.linalg.inv(_P_PX) @ np.linalg.inv(T0) @ _P_PX      # ref pixel -> episode pixel
    for k in sorted(eps):
        if k in reg:
            continue
        img = cv2.GaussianBlur(cv2.cvtColor(eps[k]["mosaic"], cv2.COLOR_RGB2GRAY), (0, 0), 2).astype(np.float32)
        mask = (cm & (warp_to_ref(tab[k].astype(np.uint8), R0, t0, cv2.INTER_NEAREST) > 0)).astype(np.uint8)
        try:
            cc, Wm = cv2.findTransformECC(comp_g, img, W0[:2].astype(np.float32), cv2.MOTION_EUCLIDEAN,
                                          (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-5), mask, 5)
        except cv2.error:
            continue
        T = _P_PX @ np.linalg.inv(np.vstack([Wm, [0, 0, 1]])) @ np.linalg.inv(_P_PX)
        R, t = T[:2, :2], T[:2, 2]
        dyaw = abs(math.degrees(math.atan2(R[1, 0], R[0, 0]) - yaw0))
        if cc > 0.6 and dyaw < 15 and np.linalg.norm(t - t0) < 0.15:
            reg[k] = (R, t, -int(round(100 * cc)), float("nan"))
    return ref, reg, n_sift


def lattice(img: np.ndarray, mask: np.ndarray):
    """Two shortest independent periods (px, (dy, dx)) of the cloth: masked autocorrelation
    peaks of the shading-free grey image."""
    gry = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gry = (gry - cv2.GaussianBlur(gry, (0, 0), 25)) * mask
    w = mask.astype(np.float32)
    Fg, Fw = np.fft.rfft2(gry, s=(2 * MH, 2 * MW)), np.fft.rfft2(w, s=(2 * MH, 2 * MW))
    nw = np.fft.irfft2(Fw * np.conj(Fw))
    ac = np.fft.fftshift(np.fft.irfft2(Fg * np.conj(Fg)) / np.maximum(nw, 1e3))
    ac = ac / ac[MH, MW]
    yy, xx = np.mgrid[0:2 * MH, 0:2 * MW]
    rr = np.hypot(yy - MH, xx - MW)
    loc = (ac == cv2.dilate(ac, np.ones((9, 9), np.uint8))) & (rr > 15) & (rr < 120)
    ys, xs = np.nonzero(loc)
    order = np.argsort(-ac[ys, xs], kind="stable")[:20]
    peaks = [(ys[i] - MH, xs[i] - MW) for i in order]
    peaks = [p for p in peaks if p[0] > 0 or (p[0] == 0 and p[1] > 0)]     # one of each +- pair
    a = peaks[0]
    b = next((p for p in peaks[1:] if abs(a[0] * p[1] - a[1] * p[0]) > 0.3 * math.hypot(*a) * math.hypot(*p)),
             None)
    if b is None:                       # no second, independent period: not a repeating cloth
        return None
    return np.array(a, float), np.array(b, float)


def lattice_fill(img: np.ndarray, known: np.ndarray, a: np.ndarray, b: np.ndarray, n: int = 14):
    """Unknown cells take the known cell i a + j b away (shortest shift first)."""
    out, kn = img.copy(), known.copy()
    shifts = sorted(((i, j) for i in range(-n, n + 1) for j in range(-n, n + 1) if (i, j) != (0, 0)),
                    key=lambda ij: (float(np.hypot(*(ij[0] * a + ij[1] * b))), ij))
    for i, j in shifts:
        if kn.all():
            break
        dy, dx = np.round(i * a + j * b).astype(int)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        sh = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_NEAREST)
        sk = cv2.warpAffine(known.astype(np.uint8), M, (img.shape[1], img.shape[0]), flags=cv2.INTER_NEAREST) > 0
        take = ~kn & sk
        out[take] = sh[take]
        kn |= take
    return out, kn


def push_pull(img: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Unknown pixels filled by a smooth extension of the known ones (image pyramid)."""
    levels = []
    a = img.astype(np.float32) * known[..., None]
    w = known.astype(np.float32)
    while min(a.shape[:2]) > 4:
        levels.append((a, w))
        a, w = cv2.pyrDown(a), cv2.pyrDown(w)
    est = a / np.maximum(w[..., None], 1e-6)
    if (w <= 1e-6).any():
        est[w <= 1e-6] = a.sum((0, 1)) / max(float(w.sum()), 1e-6)
    for a_l, w_l in reversed(levels):
        up = cv2.resize(est, (a_l.shape[1], a_l.shape[0]), interpolation=cv2.INTER_LINEAR)
        ww = np.clip(w_l, 0, 1)[..., None]
        est = np.where(ww > 0, a_l / np.maximum(w_l[..., None], 1e-6) * ww + up * (1 - ww), up)
    return np.where(known[..., None], img, np.clip(est, 0, 255).astype(np.uint8))


def _cell(x, y) -> tuple[int, int]:
    """(column, row) of the grid cell holding L point (x, y)."""
    return int(math.floor((x - GX0) / RES)), int(math.floor((GY1 - y) / RES))


def estimate_table_rect(cloth: np.ndarray, seen: np.ndarray, fallback, footprints,
                        v: np.ndarray | None = None, v_beyond_max: float | None = None) -> tuple[list, dict]:
    """Table extent [x0, x1, y0, y1] (L, m, on the grid) and the source of each edge.

    A side is estimated where the cloth stops and the plane beyond it (EDGE_GAP cells) is
    seen but is not cloth for >= EDGE_BEYOND of those cells (and, given the brightness `v`,
    its median brightness is below `v_beyond_max`: clearly darker than the cloth, not
    merely darker cloth), on >= EDGE_MIN_FRAC of the cloth's lines (columns for y edges,
    rows for x edges): the edge is the median of those lines' last cloth cell. Other sides
    keep the task.yaml `fallback` edge. Every object footprint (x0, x1, y0, y1 rectangles) +
    POSE_MARGIN is kept on the table (a side is moved out if needed: source "...+poses")."""
    names = ("x0", "x1", "y0", "y1")
    rect, src = dict(zip(names, map(float, fallback))), {n: "task.yaml" for n in names}
    g0, g1 = EDGE_GAP
    for side in names:
        # views of the grid (rows = lines across the side) where "beyond the side" is
        # +index along axis 1: columns run +x, rows run -y
        view = {"x1": lambda a: a, "x0": lambda a: a[:, ::-1],
                "y0": lambda a: a.T, "y1": lambda a: a.T[:, ::-1]}[side]
        c, s = view(cloth), view(seen)
        vb = None if v is None else view(v)
        lines = np.flatnonzero(c.any(axis=1))
        vals = []
        for i in lines:
            last = int(np.flatnonzero(c[i])[-1])
            beyond = slice(last + g0, last + g1 + 1)
            if last + g1 >= c.shape[1]:
                continue
            floor = s[i, beyond] & ~c[i, beyond]
            if floor.mean() < EDGE_BEYOND:
                continue
            if vb is not None and np.median(vb[i, beyond][floor]) >= v_beyond_max:
                continue
            vals.append(last)
        if len(lines) and len(vals) >= EDGE_MIN_FRAC * len(lines):
            e = int(np.median(vals))                           # index of the last cloth cell
            rect[side] = {"x1": GX0 + (e + 1) * RES, "x0": GX1 - (e + 1) * RES,
                          "y0": GY1 - (e + 1) * RES, "y1": GY0 + (e + 1) * RES}[side]
            src[side] = "demos"
    fp = np.asarray(footprints, float)
    need = {"x0": fp[:, 0].min() - POSE_MARGIN, "x1": fp[:, 1].max() + POSE_MARGIN,
            "y0": fp[:, 2].min() - POSE_MARGIN, "y1": fp[:, 3].max() + POSE_MARGIN}
    for side in names:
        lower = side.endswith("0")
        if (rect[side] > need[side]) if lower else (rect[side] < need[side]):
            rect[side], src[side] = need[side], src[side] + "+poses"
    # snap to the grid (the texture covers whole cells)
    c0, r0 = _cell(rect["x0"] + RES / 2, rect["y1"] - RES / 2)
    c1, r1 = _cell(rect["x1"] - RES / 2, rect["y0"] + RES / 2)
    snapped = [GX0 + c0 * RES, GX0 + (c1 + 1) * RES, GY1 - (r1 + 1) * RES, GY1 - r0 * RES]
    return [round(v, 6) for v in snapped], src


def rect_window(rect) -> tuple[slice, slice]:
    """(rows, cols) of the grid covering a snapped table rect."""
    x0, x1, y0, y1 = rect
    c0, c1 = round((x0 - GX0) / RES), round((x1 - GX0) / RES)
    r0, r1 = round((GY1 - y1) / RES), round((GY1 - y0) / RES)
    return slice(r0, r1), slice(c0, c1)


def fuse_session(eps: dict, object_xy: dict, fallback_rect, footprints, single: bool = False,
                 dark=frozenset()) -> dict:
    """Module doc, step 4. eps: {episode: collect_episode output}; object_xy: {episode:
    [(x, y) object / target positions in its L]} (cloth seed); fallback_rect: task.yaml's
    table [x0, x1, y0, y1]; footprints: object footprint rectangles that must stay on the
    table. single: no registration, the set is the episode with the most table cells alone
    (its own mosaic and panorama), when the episodes do not register (`set_problems`).
    dark: the dark-room episodes (`dark_episodes`), not chosen as the reference if others exist.
    Returns table texture, rect, panorama, registration and statistics."""
    if single:
        tab = {k: table_like(v["mosaic"], v["count"] >= 2) for k, v in eps.items()}
        ref = _reference(tab, dark)
        reg, n_sift = {ref: (np.eye(2), np.zeros(2), -1, 0.0)}, 1
    else:
        ref, reg, n_sift = _register_all(eps, dark)
    W, Wm, Ws = [], [], []
    for k in sorted(reg):
        R, t = reg[k][:2]
        W.append(warp_to_ref(eps[k]["mosaic"], R, t))
        Wm.append(warp_to_ref(table_like(eps[k]["mosaic"], eps[k]["count"] >= 2).astype(np.uint8), R, t,
                              cv2.INTER_NEAREST) > 0)
        s = eps[k]["score"].copy()
        s[~np.isfinite(s)] = 1e9
        Ws.append(warp_to_ref(s, R, t, cv2.INTER_NEAREST))
    W, Wm, Ws = np.stack(W), np.stack(Wm), np.stack(Ws)
    Wf = W.astype(np.float32)
    Wf[~Wm] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med = np.nanmedian(Wf, axis=0)
    ok = Wm & (np.abs(Wf - med[None]).mean(-1) < 35)
    bi = np.argmin(np.where(ok, Ws, np.inf), axis=0)
    fused = np.take_along_axis(W, bi[None, ..., None], 0)[0]
    # seen: >= 2 samples of a plane-like (V >= V_TABLE) cell agreeing with the median; a cloth
    # edge needs such cells beyond it (the floor band), not just the end of the observations
    seen = ok.any(0)
    # the cloth: bright cells connected to the hull of the (registered) object poses
    # (single: every episode's poses in its own L, as the footprints: the one episode's own are
    # masked, the object and the hand hide the cloth there)
    pts = (np.array([p for k in sorted(object_xy) for p in object_xy[k]], float) if single else
           np.array([reg[k][0] @ np.asarray(p, float) + reg[k][1] for k in sorted(reg) for p in object_xy.get(k, [])]))
    hull = np.zeros((MH, MW), np.uint8)
    cr = np.array([_cell(x, y) for x, y in pts], np.int32)
    cv2.fillPoly(hull, [cv2.convexHull(cr)], 1)
    k_obj = 2 * int(OBJ_MARGIN / RES) + 1
    seed = seen & (cv2.dilate(hull, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_obj, k_obj))) > 0)
    vv = cv2.medianBlur(cv2.cvtColor(fused, cv2.COLOR_RGB2HSV)[..., 2], 15)
    # per-session brightness (Task 11a fix round 1): a darker session's cloth falls under
    # the absolute V_CLOTH (session 2: seed cloth p10 159 vs 173), so the threshold follows
    # the seed cloth's 10th percentile, and an edge needs the plane beyond it clearly darker
    # than that cloth (EDGE_DARKER), else the side keeps task.yaml's edge
    v_seed_p10 = float(np.percentile(vv[seed], 10))
    v_cloth = min(V_CLOTH, v_seed_p10 - V_CLOTH_SEED_MARGIN)
    cand = cv2.morphologyEx((seen & (vv >= v_cloth)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((21, 21), np.uint8))
    _, labs = cv2.connectedComponents(cand | seed.astype(np.uint8))
    ids = sorted(set(np.unique(labs[seed]).tolist()) - {0})
    cloth = (np.isin(labs, ids) & seen & (cand > 0)) | seed
    rect, rect_src = estimate_table_rect(cloth, seen, fallback_rect, footprints, vv, v_seed_p10 - EDGE_DARKER)
    known = cv2.erode(cloth.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0   # drop the blurred rim
    fused = np.where(known[..., None], fused, 0).astype(np.uint8)
    lat = lattice(fused, known)
    if lat is not None:
        a, b = lat
        filled, kn2 = lattice_fill(fused, known, a, b)
        rest = ~kn2
        if rest.any():
            filled = cv2.inpaint(filled, rest.astype(np.uint8), 5, cv2.INPAINT_TELEA)
    else:
        # a surface without a repeat (Task 11b fix round 1: s3's marble): copying "periods"
        # would make visible bands, so holes take a smooth extension of the observed surface
        filled, kn2, rest = push_pull(fused, known), known, ~known
    win = rect_window(rect)
    # panorama: episode panoramas rotated by the registration yaw (az_ref = az_e + yaw)
    P, Pm = [], []
    for k in sorted(reg):
        sh = int(round(math.atan2(reg[k][0][1, 0], reg[k][0][0, 0]) / (2 * math.pi) * PW))
        P.append(np.roll(eps[k]["pano"], sh, axis=1))
        Pm.append(np.roll(eps[k]["pcount"] >= 2, sh, axis=1))
    pano_known = np.stack(Pm).sum(0) >= (1 if single else 2)       # each Pm: >= 2 frames already
    pano = push_pull(_nanmedian_rows(np.stack(P), np.stack(Pm)), pano_known)
    el = np.pi / 2 - (np.arange(PH) + 0.5) / PH * np.pi
    wgt = np.repeat(np.cos(el)[:, None], PW, 1)
    stats = {"mode": "single_episode" if single else "registered",
             "episodes_collected": len(eps), "episodes_registered": len(reg), "registered_sift": n_sift,
             "registered_ecc": len(reg) - n_sift, "reference_episode": int(ref),
             "reg_err_mm_p50": _finite_or_none(np.nanmedian([1e3 * r[3] for k, r in reg.items() if k != ref]
                                                            or [0.0])),
             "table_cloth_observed_frac": float(known[win].mean()),
             "table_lattice_fill_frac": float((kn2 & ~known)[win].mean()),
             "table_inpaint_frac": float(rest[win].mean()),
             "lattice_px": None if lat is None else [lat[0].tolist(), lat[1].tolist()],
             "v_cloth_threshold": round(v_cloth, 1), "v_edge_beyond_max": round(v_seed_p10 - EDGE_DARKER, 1),
             "v_cloth_seed_p10_50_90": np.percentile(vv[seed], [10, 50, 90]).round(1).tolist(),
             "v_seen_not_cloth_p10_50_90": (np.percentile(vv[seen & ~cloth], [10, 50, 90]).round(1).tolist()
                                            if (seen & ~cloth).any() else None),
             "pano_coverage_solid_angle": float((wgt * pano_known).sum() / wgt.sum())}
    registration = {str(k): {"A": np.c_[r[0], r[1]].round(6).tolist(),
                             "yaw": round(math.atan2(r[0][1, 0], r[0][0, 0]), 6), "inliers": r[2]}
                    for k, r in sorted(reg.items())}
    return {"table": np.ascontiguousarray(filled[win]), "rect": rect, "rect_source": rect_src,
            "pano": pano, "registration": registration, "stats": stats,
            "preview": {"fused": fused, "cloth": cloth, "seen": seen}}


def set_problems(stats: dict) -> list[str]:
    """Why a fused set is not a usable look (empty = usable): too few registered episodes
    (MIN_REGISTERED; not checked for a single-episode set), too little panorama
    (MIN_PANO_COVERAGE)."""
    out = []
    if stats["mode"] != "single_episode" and stats["episodes_registered"] < MIN_REGISTERED:
        out.append(f"{stats['episodes_registered']}/{stats['episodes_collected']} episodes registered "
                   f"(< {MIN_REGISTERED})")
    if stats["pano_coverage_solid_angle"] < MIN_PANO_COVERAGE:
        out.append(f"panorama covers {stats['pano_coverage_solid_angle']:.2f} of the sphere (< {MIN_PANO_COVERAGE})")
    return out


# --- real-data access -----------------------------------------------------------------------

class Session:
    """A grounding file's clean dataset, rig and per-episode camera poses."""

    def __init__(self, grounding_file: Path):
        from .grounding import Grounding
        from .replay import _clean
        self.path = Path(grounding_file)
        self.g = Grounding.from_json(self.path)
        self.rig = self.g.rig
        self.clean = Path(self.g.meta["clean_root"])
        self.actions, fps = _clean(self.clean)
        # the grounding's time base (`simgen ground --fps`, Task 11b) for the cam0 pairing;
        # frames are decoded with the labelled rate (localize.decode_frames)
        self.fps = self.g.meta.get("fps", fps)
        self.cam = self.rig.camera(IMG_W, IMG_H)
        self.by_id = {e["episode"]: e for e in self.g.episodes}
        # the objects the session was grounded with (grounding meta "task_objects", Task 11b:
        # e.g. a blue tray of another size); None = a grounding without it (the build task's)
        from pydantic import TypeAdapter

        from .spec import ObjectSpec
        objs = self.g.meta.get("task_objects")
        self.objects = None if objs is None else {n: TypeAdapter(ObjectSpec).validate_python(o)
                                                  for n, o in objs.items()}

    def root_poses(self, ep: int) -> np.ndarray:
        """(N, 4, 4) root pose in the episode's L per action frame."""
        from .grounding import root_poses_L
        e = self.by_id[ep]
        return root_poses_L(self.actions[ep], np.asarray(e["start_T_L"], float), *self.rig.pose_correction)

    def camera_in_root(self, ep: int) -> np.ndarray:
        from .localize import wrist_camera_in_root
        return wrist_camera_in_root(self.rig.scene_xml, self.rig.cam0_mount(self.by_id[ep].get("device_id")))

    def root_at(self, ep: int, ks) -> dict[int, np.ndarray]:
        """{k: root pose in L when cam0 frame k was captured} (rig cam0 time offset)."""
        from .grounding import cam0_poses
        return cam0_poses(self.root_poses(ep), ks, self.rig.cam0_time_offset_s, self.fps)

    def cam_poses(self, ep: int, ks) -> dict[int, np.ndarray]:
        T_rc = self.camera_in_root(ep)
        return {k: T @ T_rc for k, T in self.root_at(ep, ks).items()}

    def frames(self, ep: int, k_lo: int = 0, k_hi: int | None = None) -> dict[int, np.ndarray]:
        from .localize import decode_frames
        n = len(self.actions[ep])
        return decode_frames(self.clean, ep, k_lo, n - 1 if k_hi is None else k_hi)


_SESSIONS: dict[str, Session] = {}


def _session(path) -> Session:
    key = str(Path(path).resolve())
    if key not in _SESSIONS:
        _SESSIONS[key] = Session(Path(path))
    return _SESSIONS[key]


def object_phases(spec, objects: dict, e: dict) -> dict:
    """What masks the task objects in episode `e` (grounding dict): {"drop": (k0, k1) frames
    with the picked object in hand (k1 None = to the end), "before" / "after": [(8+, 3)
    corners] of the silhouettes before the grasp / after the release}. The picked object
    (placement `from_grounding: object_pose`) is at its object pose before the grasp and at
    the target pose after the release; the target object (`target_pose`) at the target pose
    throughout. objects: the session's object specs."""
    from .sampling import _POSE_KEY
    picked = [n for n, p in spec.placement.items() if p.from_grounding == "object_pose"]
    target = [n for n, p in spec.placement.items() if p.from_grounding == "target_pose"]
    tgt = [_footprint_corners(objects[n], e[_POSE_KEY["target_pose"]]) for n in target if n in objects]
    before = tgt + [_footprint_corners(objects[n], e[_POSE_KEY["object_pose"]]) for n in picked if n in objects]
    after = tgt + ([_footprint_corners(objects[n], e[_POSE_KEY["target_pose"]]) for n in picked if n in objects]
                   if target else [])
    return {"drop": (e["grasp_frame"], e.get("release_frame")), "before": before, "after": after}


def _object_mask(cam: KB8Camera, T_L_cam: np.ndarray, corners: list) -> np.ndarray:
    """(IMG_H, IMG_W) bool: the objects' silhouettes (`_silhouette`) grown by OBJ_MASK_DILATE_PX."""
    m = np.zeros((IMG_H, IMG_W), np.uint8)
    for c in corners:
        m |= _silhouette(cam, T_L_cam, c).astype(np.uint8)
    return cv2.dilate(m, np.ones((OBJ_MASK_DILATE_PX, OBJ_MASK_DILATE_PX), np.uint8)) > 0


def _collect_job(args) -> tuple[int, dict]:
    path, ep, mask, colours, phases = args
    s = _session(path)
    F = s.frames(ep)
    poses = s.cam_poses(ep, sorted(F))
    if phases is None:
        return ep, collect_episode(F, poses, s.cam, mask, colours)
    k0, k1 = phases["drop"]
    F = {k: f for k, f in F.items() if not (k0 <= k and (k1 is None or k <= k1))}
    poses = {k: T for k, T in poses.items() if k in F}

    def object_mask(k):
        return _object_mask(s.cam, poses[k], phases["before"] if k < k0 else phases["after"])
    return ep, collect_episode(F, poses, s.cam, mask, colours, object_mask)


def gripper_masks(s: Session) -> dict[str, np.ndarray]:
    """{device: (IMG_H, IMG_W) bool} where the wrist image never sees the scene (step 1)."""
    return {dev: m[0] for dev, m in _device_masks(s).items()}


def housing_masks(s: Session) -> dict[str, np.ndarray]:
    """{device: (IMG_H, IMG_W) bool} the static gripper housing (Task 11f): static in the real
    frames AND covered by the sim gripper (as Task 11d's outline), not the dark lens corners,
    eroded 9 px."""
    return {dev: m[1] for dev, m in _device_masks(s).items()}


@functools.lru_cache(maxsize=4)
def _device_masks_cached(path: str) -> dict:
    return _device_masks_uncached(_session(path))


def _device_masks(s: Session) -> dict:
    return _device_masks_cached(str(s.path.resolve()))


def _device_masks_uncached(s: Session) -> dict:
    """{device: (gripper mask, housing mask)} (gripper_masks, housing_masks)."""
    from .localize import TRAY_OCCLUSION_DISTAL, TRAY_OCCLUSION_PROXIMAL, gripper_occlusion_mask
    rng = np.random.default_rng(SEED)
    out = {}
    for dev in sorted({e.get("device_id") for e in s.g.episodes}, key=str):
        eps = [e["episode"] for e in s.g.episodes if e.get("device_id") == dev]
        eps = sorted(rng.choice(eps, size=min(MASK_EPISODES, len(eps)), replace=False).tolist())
        grey, resid = [], []
        for ep in eps:
            n = len(s.actions[ep])
            g_ep = []
            for k in sorted(rng.choice(n, size=min(MASK_FRAMES, n), replace=False).tolist()):
                f = s.frames(ep, k, k).get(k)
                if f is not None:
                    g_ep.append(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32))
            grey += g_ep
            if g_ep:      # within-episode change (the housing's level changes between rooms)
                resid += [g - np.mean(g_ep, axis=0) for g in g_ep]
        static = (np.stack(grey).std(axis=0) < STATIC_STD).astype(np.uint8)
        n_cc, lab, st, _ = cv2.connectedComponentsWithStats(static)
        big = np.isin(lab, [i for i in range(1, n_cc) if st[i, cv2.CC_STAT_AREA] > 3000])
        sim = gripper_occlusion_mask(s.rig, s.rig.cam0_mount(dev), TRAY_OCCLUSION_PROXIMAL, TRAY_OCCLUSION_DISTAL)
        band = np.zeros_like(sim)
        band[int(GRIPPER_BAND * IMG_H):] = True
        m = (big | sim | band).astype(np.uint8)
        # housing: static within the episodes (its level changes between bright and dark rooms),
        # covered by the sim gripper, not the black lens corners
        steady = np.sqrt(np.mean(np.square(resid), axis=0)) < STATIC_STD
        dark = np.stack(grey).mean(axis=0) < 40
        body = cv2.erode((steady & sim & ~dark).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        out[dev] = (cv2.dilate(m, np.ones((13, 13), np.uint8)) > 0, body)
    return out


def vignette_curve(s: Session, masks: dict) -> dict:
    """Median grey vs KB8 off-axis angle (1 deg bins) of sampled real frames, normalized by
    its value below 30 deg; beyond the last measured bin the last gain (step 2)."""
    v, u = np.mgrid[0:IMG_H, 0:IMG_W]
    th = np.degrees(np.arccos(np.clip(s.cam.rays(np.c_[u.ravel(), v.ravel()])[:, 2], -1, 1))).reshape(IMG_H, IMG_W)
    bins = np.arange(0, 96, 1.0)
    rng = np.random.default_rng(SEED + 1)
    acc = [[] for _ in bins]
    for e in s.g.episodes[::5][:VIGNETTE_EPISODES]:
        n = len(s.actions[e["episode"]])
        for k in sorted(rng.choice(n, size=min(VIGNETTE_FRAMES, n), replace=False).tolist()):
            f = s.frames(e["episode"], k, k).get(k)
            if f is None:
                continue
            gry = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32)
            free = ~masks[e.get("device_id")]
            for i, b in enumerate(bins):
                sel = (th >= b) & (th < b + 1) & free
                if sel.sum() > 50:
                    acc[i].append(float(np.median(gry[sel])))
    med = np.array([np.median(a) if a else np.nan for a in acc])
    gain = med / np.nanmedian(med[:30])
    last = int(np.nanmax(np.nonzero(np.isfinite(gain))[0]))
    gain[last + 1:] = gain[last]
    gain = np.clip(np.nan_to_num(gain, nan=1.0), 0, 1.2)
    return {"theta_deg": (bins + 0.5).tolist(), "gain": gain.round(4).tolist()}


# --- calibration render ------------------------------------------------------------------------

def _footprint_corners(ospec, pose) -> np.ndarray:
    """(N, 3) outer corners of an object at pose (x, y, yaw) in L: a box / tray's 8, a
    cylinder's two 16-gon rims (32), a sphere / capsule's bounding box (8, the capsule in any
    orientation). A mesh: TypeError (its extent is not in the spec)."""
    from .spec import BoxSpec, CapsuleSpec, CylinderSpec, SphereSpec, TraySpec
    x, y, yaw = pose
    if isinstance(ospec, CylinderSpec):
        a = np.linspace(0.0, 2 * math.pi, 16, endpoint=False)
        ring = np.c_[x + ospec.radius * np.cos(a), y + ospec.radius * np.sin(a)]
        return np.r_[np.c_[ring, np.zeros(16)], np.c_[ring, np.full(16, ospec.height)]]
    if isinstance(ospec, (SphereSpec, CapsuleSpec)):
        h = ospec.radius + (ospec.length / 2 if isinstance(ospec, CapsuleSpec) else 0.0)
        hx = hy = bx = by = h
        top_z = 2 * h
    elif isinstance(ospec, BoxSpec):
        (hx, hy, hz), (bx, by) = np.asarray(ospec.size) / 2, np.asarray(ospec.size[:2]) / 2
        top_z = 2 * hz
    elif isinstance(ospec, TraySpec):
        hx, hy = (np.asarray(ospec.top) + ospec.wall) / 2
        bx, by = (np.asarray(ospec.base) + ospec.wall) / 2
        top_z = ospec.height
    else:
        raise TypeError(type(ospec))
    c, s = math.cos(yaw), math.sin(yaw)
    pts = [(sx * bx, sy * by, 0.0) for sx in (-1, 1) for sy in (-1, 1)] + \
          [(sx * hx, sy * hy, top_z) for sx in (-1, 1) for sy in (-1, 1)]
    return np.array([[x + c * px - s * py, y + s * px + c * py, pz] for px, py, pz in pts])


def _silhouette(cam: KB8Camera, T_L_cam: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """(IMG_H, IMG_W) bool: convex hull of the corners' projections, eroded 3 px."""
    P = (corners - T_L_cam[:3, 3]) @ T_L_cam[:3, :3]
    m = np.zeros((IMG_H, IMG_W), np.uint8)
    if (P[:, 2] > 0.01).all():
        uv = np.round(cam.project(P)).astype(np.int32)
        cv2.fillPoly(m, [cv2.convexHull(uv)], 1)
    return cv2.erode(m, np.ones((7, 7), np.uint8)) > 0


_HUE = {"red": lambda h, s: ((h <= 12) | (h >= 165)) & (s >= 80), "green": lambda h, s: (h >= 35) & (h <= 95) & (s >= 50)}


def _hue_of(rgba) -> str:
    return "red" if rgba[0] > max(rgba[1], rgba[2]) else "green"


def _calib_setup(s: Session, spec, fused: dict, log):
    """Calibration episodes (registered, closest to the reference L first), the measured objects
    and the session's objects of another colour (masked, not measured)."""
    reg = fused["registration"]
    cand = sorted((k for k in map(int, reg) if k in s.by_id),
                  key=lambda k: (np.linalg.norm(np.asarray(reg[str(k)]["A"])[:, 2]) + abs(reg[str(k)]["yaw"]), k))
    eps = cand[:CALIB_EPISODES]
    objects = {n: o for n, o in spec.objects.items() if o.shape in ("box", "tray")}
    # an object of another colour in this session (Task 11b: s3's blue tray) is not measured
    # (no look colour: realism.sample_look borrows one) and is left out of the tone means
    # (its silhouettes, the session's and the task's shapes, are masked in both images)
    sess = spec.objects if s.objects is None else s.objects
    foreign = {n: sess[n] for n, o in objects.items()
               if n in sess and colour_class(sess[n].rgba) != colour_class(o.rgba)}
    objects = {n: o for n, o in objects.items() if n not in foreign}
    if foreign:
        log(f"  not measured (other colour in this session): {sorted(foreign)}")
    return eps, objects, foreign


def _render_pass(s: Session, spec, root: Path, name: str, fused: dict, masks: dict, eps, objects, foreign,
                 tone, rgba) -> tuple[list, list, dict, list]:
    """Sim renders of set `name` (its look.json rewritten with `tone`, `rgba`) at the calibration
    frames vs the real frames: whole-image means (real, sim), object medians, and per frame
    (episode, real, sim) mean grey of the room band ROOM_TOP (room_tone).
    The renders use the look's nominal light (LOOK_LIGHT, no light rig): the rig (Task 11e,
    randomize.sample_light_rig) normalizes the table top's light to it, so the tone measured
    here holds under the rig; the room band is the unlit skybox."""
    from .embodiments.floating import FloatingGripette
    from .randomize import RandomizationSample
    from .replay import scene_from_episode
    from .scene import build_scene
    from .writer import real_grip_to_sim
    emb = FloatingGripette(s.rig)
    reg = fused["registration"]
    look_json = root / name / "look.json"
    d = json.loads(look_json.read_text())
    d["tone"], d["object_rgba"] = [float(v) for v in tone], rgba
    look_json.write_text(json.dumps(d, indent=1) + "\n")
    realism.load_catalog.cache_clear()
    realism.camera_gain.cache_clear()
    look = {"root": str(root), "source": name, "set": name, "library": None, "table_rect": fused["rect"],
            "vignette_set": name, "tone": [float(v) for v in tone], "hide_floor": True,
            "object_rgba": rgba, "table_jitter": dict.fromkeys(realism.JITTER, 0.0),
            "sky_jitter": dict.fromkeys(realism.JITTER, 0.0)}
    real, sim, obj, tops = [], [], {n: {"real": [], "sim": []} for n in objects}, []
    for ep in eps:
        e = s.by_id[ep]
        A = np.asarray(reg[str(ep)]["A"])                    # L_e -> L_ref (planar)
        T_ref = np.eye(4)
        T_ref[:2, :2], T_ref[:2, 3] = A[:, :2], A[:, 2]
        dyaw = math.atan2(A[1, 0], A[0, 0])
        scene = scene_from_episode(spec, e, s.rig)
        scene = replace(scene, poses={n: (*(A[:, :2] @ np.asarray(p[:2]) + A[:, 2]), p[2] + dyaw)
                                      for n, p in scene.poses.items()})
        rand = RandomizationSample(light_intensity=1.0, light_dir=np.array([0.0, 0.0, -1.0]),
                                   table_texture=None, floor_texture=None, look=look)
        model, _ = build_scene(spec, emb, scene, rand)
        sim_ = emb.make_sim(model, look=look)
        n = len(s.actions[ep])
        g = int(e["grasp_frame"])
        # demo moments + every CALIB_STEP-th frame: the tone sees the whole episode's views
        # (Task 11b fix round 1: with the 4 moments only, s3 renders came out darker than the
        # real frames over whole episodes)
        moments = {2, max(0, g // 2), max(0, g - 20), min(n - 1, int(e["release_frame"]) + 10)}
        ks = sorted(moments | set(range(0, n, CALIB_STEP)))
        F = {k: s.frames(ep, k, k).get(k) for k in ks}
        roots = s.root_at(ep, ks)
        T_rc = s.camera_in_root(ep)
        mask = masks[e.get("device_id")]
        for k in ks:
            if F[k] is None:
                continue
            emb.reset(sim_, scene)
            Tw = emb.T_world_L(scene) @ T_ref @ roots[k]
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, np.ascontiguousarray(Tw[:3, :3]).ravel())
            m, d_ = sim_.model, sim_.data
            mid = int(m.body("grabette_mocap").mocapid[0])
            d_.mocap_pos[mid], d_.mocap_quat[mid] = Tw[:3, 3], q
            adr = m.joint("grabette_freejoint").qposadr[0]
            d_.qpos[adr:adr + 3], d_.qpos[adr + 3:adr + 7] = Tw[:3, 3], q
            sim_.reset_joints(real_grip_to_sim(s.actions[ep][k:k + 1, 6:8])[0])
            img = sim_.render_camera(out_size=(IMG_W, IMG_H))
            T_cam = T_ref @ roots[k] @ T_rc
            keep = np.ones((IMG_H, IMG_W), bool)
            for oname, fspec in foreign.items():
                for o in (fspec, spec.objects[oname]):
                    sil = _silhouette(s.cam, T_cam, _footprint_corners(o, scene.poses[oname]))
                    keep &= ~(cv2.dilate(sil.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
            real.append(F[k][keep].mean(0))
            sim.append(img[keep].mean(0))
            tops.append((ep, _room_grey(F[k]), _room_grey(img)))
            if k > g - 1 or k not in moments:              # objects: the demo moments before the grasp
                continue
            hsv = cv2.cvtColor(F[k], cv2.COLOR_RGB2HSV)
            for oname, ospec in objects.items():
                sil = _silhouette(s.cam, T_cam, _footprint_corners(ospec, scene.poses[oname]))
                sel = sil & ~mask & _HUE[_hue_of(ospec.rgba)](hsv[..., 0].astype(int), hsv[..., 1])
                if sel.sum() >= 50:
                    obj[oname]["real"].append(np.median(F[k][sel], axis=0))
                    obj[oname]["sim"].append(np.median(img[sel], axis=0))
        if sim_.full_frame is not None:
            sim_.full_frame.close()
    return real, sim, obj, tops


def calibrate(s: Session, spec, root: Path, name: str, fused: dict, masks: dict, log) -> dict:
    """Module doc, step 5: tone and object colours of set `name` (its look.json must exist with
    tone [1, 1, 1] and the spec's colours). Returns {"tone", "object_rgba", "check", "room_frames"}."""
    eps, objects, foreign = _calib_setup(s, spec, fused, log)
    base = {n: [float(v) for v in o.rgba] for n, o in objects.items()}
    real, sim, obj, _ = _render_pass(s, spec, root, name, fused, masks, eps, objects, foreign, [1.0, 1.0, 1.0], base)
    R, S = np.mean(real, axis=0), np.mean(sim, axis=0)
    tone = (R / S).round(4)
    rgba, colours = {}, {}
    for n, o in obj.items():
        if not o["real"]:
            rgba[n] = base[n]
            colours[n] = None
            continue
        r_med, s_med = np.median(o["real"], axis=0), np.median(o["sim"], axis=0)
        rgb = np.clip(np.asarray(base[n][:3]) * r_med / np.maximum(tone * s_med, 1.0), 0.0, 1.0)
        rgba[n] = [*rgb.round(4).tolist(), base[n][3]]
        colours[n] = {"frames": len(o["real"]), "real_median": r_med.round(1).tolist(),
                      "sim_median_spec_rgba": s_med.round(1).tolist()}
    log(f"  tone {tone.tolist()} (real mean {R.round(1).tolist()}, sim {S.round(1).tolist()}), rgba {rgba}")
    real2, sim2, obj2, tops = _render_pass(s, spec, root, name, fused, masks, eps, objects, foreign, tone, rgba)
    check = {"frames": len(real2), "episodes": eps, "real_mean": np.mean(real2, 0).round(2).tolist(),
             "sim_mean_before": S.round(2).tolist(), "sim_mean_after": np.mean(sim2, 0).round(2).tolist(),
             "objects": {n: dict(colours[n] or {}, sim_median_after=(np.median(o["sim"], 0).round(1).tolist()
                                                                     if o["sim"] else None))
                         for n, o in obj2.items()}}
    return {"tone": tone.tolist(), "object_rgba": rgba, "check": check, "room_frames": tops}


# --- room tone (Task 11f) --------------------------------------------------------------------------
# The room skybox (panorama.jpg, the per-direction median of the session's frames) is unlit; the
# real sessions mix a bright room with a dark one (room lights off, lamps near the table: the
# camera's auto-exposure then shows a darker room and a brighter gripper housing at the same
# table brightness; Task 11e review). Per set, look.json "room" (room_tone):
#   dark_share the share of the session's real dark-room episodes (room_tone: dark room band AND
#              bright housing); randomize.sample_light_rig draws the regime with this share
#   sky_gain   skybox gain to the real BRIGHT room: real / sim mean grey of the room band ROOM_TOP
#              over the calibration frames of bright-room episodes; with fewer than
#              ROOM_MIN_EPISODES of them, over all calibration frames x the session's bright / all
#              real band medians (when it has ROOM_MIN_EPISODES bright episodes)
#   dark_sky   the dark / bright real room band medians (dark / all when the session has fewer
#              than ROOM_MIN_EPISODES bright episodes); None when fewer dark ones
#              (realism.sample_look borrows another set's)
# realism.apply_to_model multiplies the skybox by sky_gain (x dark_sky in a dark-room episode).
ROOM_TOP = (slice(40, 160), slice(240, 720))   # rows / cols at IMG_W x IMG_H: the band above the table
# a dark-room episode: real room band median below ROOM_DARK_BAND and housing median (housing_masks,
# a mostly near-white region) above ROOM_DARK_HOUSING (s1: band 41-107 vs 112-171, housing p5 209 in
# the dark-band episodes; s3 housing <= 188, s2 >= 206; scratchpad t11f/split.json)
ROOM_DARK_BAND = 110.0
ROOM_DARK_HOUSING = 200.0
ROOM_EVERY = 30              # real frames per episode for the split: every this many
ROOM_MIN_EPISODES = 3


def _room_grey(img: np.ndarray) -> float:
    return float(cv2.cvtColor(np.ascontiguousarray(img[ROOM_TOP]), cv2.COLOR_RGB2GRAY).mean())


def room_split(s: Session, stride: int = 2) -> dict[int, tuple[float, float]]:
    """{episode: (room band, housing) median grey over every ROOM_EVERY-th real frame}, every
    `stride`-th grounding episode."""
    body = housing_masks(s)
    out = {}
    for e in s.g.episodes[::stride]:
        F = s.frames(e["episode"])
        m = body[e.get("device_id")]
        ks = sorted(F)[::ROOM_EVERY]
        out[e["episode"]] = (float(np.median([_room_grey(F[k]) for k in ks])),
                             float(np.median([cv2.cvtColor(F[k], cv2.COLOR_RGB2GRAY)[m].mean() for k in ks])))
    return out


def dark_episodes(split: dict[int, tuple[float, float]]) -> set[int]:
    """The dark-room episodes of a room_split (room_tone's rule)."""
    return {e for e, (band, house) in split.items() if band < ROOM_DARK_BAND and house > ROOM_DARK_HOUSING}


def room_tone(split: dict[int, tuple[float, float]], frames: list) -> dict:
    """look.json "room" of a set from its real split (room_split) and its calibration frames
    ((episode, real band grey, sim band grey) of calibrate / _render_pass). A dark-room episode:
    room band median < ROOM_DARK_BAND and housing median > ROOM_DARK_HOUSING (the two move in
    opposite directions with the room light: s1 correlation -0.73, task-11f report)."""
    eps = list(split)
    band = np.array([split[e][0] for e in eps])
    house = np.array([split[e][1] for e in eps])
    dark = (band < ROOM_DARK_BAND) & (house > ROOM_DARK_HOUSING)
    n_dark, n_bright = int(dark.sum()), int((~dark).sum())
    bright_eps = {e for e, d in zip(eps, dark) if not d}
    fb = [(r, s_) for ep, r, s_ in frames if ep in bright_eps]
    calib_bright = len({ep for ep, _, _ in frames if ep in bright_eps})
    if calib_bright >= ROOM_MIN_EPISODES:          # sim sky -> the real bright room, same frames
        gain = float(np.mean([r for r, _ in fb]) / np.mean([s_ for _, s_ in fb]))
    else:                                          # all calibration frames, then all -> bright room
        gain = float(np.mean([r for _, r, _ in frames]) / np.mean([s_ for _, _, s_ in frames]))
        if n_bright >= ROOM_MIN_EPISODES:
            gain *= float(np.median(band[~dark]) / np.median(band))
    if n_dark < ROOM_MIN_EPISODES:
        dark_sky = None
    elif n_bright < ROOM_MIN_EPISODES:
        dark_sky = round(float(np.median(band[dark]) / np.median(band)), 4)    # gain is the all-room one
    else:
        dark_sky = round(float(np.median(band[dark]) / np.median(band[~dark])), 4)

    def med(x):
        return round(float(np.median(x)), 1) if len(x) else None
    return {"sky_gain": round(gain, 4), "dark_share": round(float(dark.mean()), 4), "dark_sky": dark_sky,
            "real_band_median": {"all": med(band), "bright": med(band[~dark]), "dark": med(band[dark])},
            "real_housing_median": {"bright": med(house[~dark]), "dark": med(house[dark])},
            "episodes": len(eps), "calibration_bright_episodes": calib_bright,
            "dark_band": ROOM_DARK_BAND, "dark_housing": ROOM_DARK_HOUSING, "every": ROOM_EVERY}



def room(task: Path, log=print) -> dict:
    """`simgen realism room`: (re)compute the "room" block of every existing asset set of the task
    (room_split + one calibration render pass at the set's stored tone and colours; the tone,
    colours and other assets are unchanged). Returns {set: room}."""
    from .grounding import grounding_path
    from .spec import load_task
    spec = load_task(task)
    root = realism.realism_dir(grounding_path(task, spec))
    out = {}
    for name in json.loads((root / realism.INDEX).read_text())["sets"]:
        look_json = root / name / "look.json"
        look = json.loads(look_json.read_text())
        s = _session((root / look["provenance"]["grounding"]).resolve())
        masks = gripper_masks(s)
        fused = {"registration": look["registration"], "rect": look["table_rect"]}
        eps, objects, foreign = _calib_setup(s, spec, fused, log)
        *_, tops = _render_pass(s, spec, root, name, fused, masks, eps, objects, foreign, look["tone"],
                                look["object_rgba"])
        split = room_split(s, look["provenance"]["parameters"]["stride"])
        look = json.loads(look_json.read_text())           # as _render_pass rewrote it (same values)
        look["room"] = room_tone(split, tops)
        look_json.write_text(json.dumps(look, indent=1) + "\n")
        out[name] = look["room"]
        log(f"[{name}] room {look['room']}")
    _rehash(root)
    return out



def _rehash(root: Path) -> None:
    """index.json: the sha256 of every set file, as written by build."""
    idx = json.loads((root / realism.INDEX).read_text())
    idx["files"] = {f"{n}/{f}": file_sha256(root / n / f) for n in idx["sets"]
                    for f in ("table.png", "panorama.jpg", "look.json")}
    (root / realism.INDEX).write_text(json.dumps(idx, indent=1) + "\n")
    realism.load_catalog.cache_clear()
    realism.camera_gain.cache_clear()
    realism.set_images.cache_clear()
    realism.real_ranges.cache_clear()


# --- build ---------------------------------------------------------------------------------------

def _write_png(path: Path, rgb: np.ndarray) -> None:
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 9])


def _write_jpg(path: Path, rgb: np.ndarray) -> None:
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])


def split_by_time(times: dict[int, float], gap_s: float) -> list[list[int]]:
    """Episodes grouped by recording session: in capture-time order, a new group after a pause
    longer than gap_s. times: {episode: capture start (s)}."""
    groups, last = [], None
    for ep, t in sorted(times.items(), key=lambda kv: (kv[1], kv[0])):
        if last is None or t - last > gap_s:
            groups.append([])
        groups[-1].append(ep)
        last = t
    return groups


def session_groups(s: Session, gap_min: float) -> list[list[int]]:
    """The grounding's episodes split into recording sessions (`split_by_time`) by the capture
    start of their raw recordings (metadata.json `sync.capture_started_utc`, rig.episode_capture_times)."""
    from datetime import datetime

    from .rig import episode_capture_times
    raw = s.g.meta.get("raw_repo")
    if raw is None or any(e.get("orig_episode") is None for e in s.g.episodes):
        raise ValueError(f"{s.path}: session split needs the raw repo and each episode's orig_episode")
    starts = episode_capture_times(raw)
    times = {}
    for e in s.g.episodes:
        iso = starts[e["orig_episode"]]
        if iso is None:
            raise ValueError(f"{s.path}: episode {e['episode']}: no sync.capture_started_utc in its metadata")
        times[e["episode"]] = datetime.fromisoformat(iso).timestamp()
    return split_by_time(times, 60.0 * gap_min)


def _session_subset(s: Session, episodes: list[int]) -> Session:
    """The session restricted to `episodes` (one recording session of a split grounding)."""
    import copy
    keep = set(episodes)
    sub = copy.copy(s)
    sub.g = replace(s.g, episodes=[e for e in s.g.episodes if e["episode"] in keep])
    sub.by_id = {e["episode"]: e for e in sub.g.episodes}
    return sub


def build(task: Path, extra_groundings=(), stride: int = 2, workers: int = 1, preview_dir: Path | None = None,
          cache_dir: Path | None = None, single: bool = False, split_gap_min: float | None = None,
          log=print) -> dict:
    """Write the asset sets of the task's grounding + `extra_groundings` (sets s1, s2, ...) to
    REALISM_DIR next to the task's grounding file. Returns the index. cache_dir: keep / reuse
    the per-episode collections there (not assets: large, outside git). single: each set from
    its best episode alone (`fuse_session`). split_gap_min: split each grounding into recording
    sessions (`session_groups`, a pause longer than this many minutes), one set each.
    A set failing `set_problems` raises ValueError, before its files are written."""
    from .grounding import Grounding, grounding_path
    from .pool import limit_process, single_thread_pool
    from .sampling import _POSE_KEY
    from .scene import default_table_rect
    from .spec import load_task
    spec = load_task(task)
    gpath = grounding_path(task, spec)
    root = realism.realism_dir(gpath)
    root.mkdir(parents=True, exist_ok=True)
    task_g = Grounding.from_json(gpath)
    # every object footprint the scenes place (the task grounding's poses; sampling adds a
    # small jitter, POSE_MARGIN covers it)
    footprints = []
    for e in task_g.episodes:
        for name, p in spec.placement.items():
            if p.from_grounding is not None:
                c = _footprint_corners(spec.objects[name], e[_POSE_KEY[p.from_grounding]])
                footprints.append([c[:, 0].min(), c[:, 0].max(), c[:, 1].min(), c[:, 1].max()])
    units = []                                   # (grounding file, session, episodes of the set)
    for gfile in [gpath, *map(Path, extra_groundings)]:
        s_all = _session(gfile)
        groups = [None] if split_gap_min is None else session_groups(s_all, split_gap_min)
        if split_gap_min is not None:
            log(f"{gfile}: {len(groups)} recording session(s) of {[len(g) for g in groups]} episodes")
        units += [(gfile, s_all if g is None else _session_subset(s_all, g)) for g in groups]
    sets, files = [], {}
    for i, (gfile, s) in enumerate(units, start=1):
        name = f"s{i}"
        log(f"[{name}] {gfile} ({len(s.g.episodes)} episodes)")
        masks = gripper_masks(s)
        vig = vignette_curve(s, masks)
        eps = [e["episode"] for e in s.g.episodes][::stride]
        objs = spec.objects if s.objects is None else s.objects
        colours = tuple(sorted({colour_class(o.rgba) for o in objs.values() if o.shape in ("box", "tray")}))
        # per-episode collection (the slow part), optionally cached: keyed by the grounding file
        # and the collection parameters, so a re-build that only changes the fusion reuses it
        # (the masked object colours join the key when not the default red / green)
        cache = None
        if cache_dir is not None:
            kp = [file_sha256(gfile), COLLECT_PARAMS] + ([list(colours)] if colours != DEFAULT_COLOURS else [])
            key = hashlib.sha256(json.dumps(kp).encode()).hexdigest()[:16]
            cache = Path(cache_dir) / key
            cache.mkdir(parents=True, exist_ok=True)
        collected = {}
        for ep in eps:
            if cache is not None and (cache / f"ep_{ep:04d}.npz").exists():
                with np.load(cache / f"ep_{ep:04d}.npz") as z:
                    collected[ep] = {k: z[k] for k in z.files}
        jobs = [(str(gfile), ep, masks[s.by_id[ep].get("device_id")], colours, object_phases(spec, objs, s.by_id[ep]))
                for ep in eps if ep not in collected]
        if workers <= 1:
            limit_process(1)
            new = dict(map(_collect_job, jobs))
        else:
            with single_thread_pool(workers) as pool:
                new = dict(pool.map(_collect_job, jobs, chunksize=1))
        if cache is not None:
            for ep, c in new.items():
                np.savez_compressed(cache / f"ep_{ep:04d}.npz", **c)
        collected.update(new)
        log(f"  collected {len(collected)} episodes ({len(new)} new)")
        object_xy = {e["episode"]: [e["object_pose_L"][:2], e["target_pose_L"][:2]] for e in s.g.episodes}
        split = room_split(s, stride)              # bright / dark room: the reference is a bright one
        fused = fuse_session(collected, object_xy, default_table_rect(spec), footprints, single=single,
                             dark=dark_episodes(split))
        del collected
        problems = set_problems(fused["stats"])
        if problems:
            if preview_dir is not None:
                _preview(Path(preview_dir), name, fused)
            raise ValueError(
                f"[{name}] {gfile}: not a usable look ({'; '.join(problems)}); nothing written for it. "
                + ("Options: record a mapping episode of the scene, or draw library looks only."
                   if single else "Options: --single-episode (one episode's mosaic and panorama), record a "
                                  "mapping episode of the scene, or draw library looks only."))
        d = root / name
        d.mkdir(exist_ok=True)
        _write_png(d / "table.png", fused["table"])
        _write_jpg(d / "panorama.jpg", fused["pano"])
        look = {"table_rect": fused["rect"], "table_rect_source": fused["rect_source"], "res": RES,
                "real_episodes": len(s.g.episodes),       # the set's draw weight (realism.sample_look)
                "object_rgba": {}, "tone": [1.0, 1.0, 1.0], "vignette": vig, "registration": fused["registration"],
                "stats": fused["stats"],
                "provenance": {"grounding": os.path.relpath(Path(gfile).resolve(), root.resolve()),
                               "grounding_sha256": file_sha256(gfile),
                               "clean_root": str(s.clean), "raw_repo": s.g.meta.get("raw_repo"),
                               "episodes_collected": eps, "devices": sorted(masks, key=str),
                               "parameters": {"stride": stride, "table_step": TABLE_STEP, "pano_step": PANO_STEP,
                                              "single_episode": single, "session_split_gap_min": split_gap_min,
                                              "obj_mask_dilate_px": OBJ_MASK_DILATE_PX,
                                              "v_cloth": V_CLOTH, "v_cloth_seed_margin": V_CLOTH_SEED_MARGIN,
                                              "edge_darker": EDGE_DARKER, "edge_gap_cells": list(EDGE_GAP),
                                              "edge_beyond": EDGE_BEYOND, "edge_min_frac": EDGE_MIN_FRAC,
                                              "pose_margin_m": POSE_MARGIN}}}
        (d / "look.json").write_text(json.dumps(look, indent=1) + "\n")
        idx = {"version": realism.VERSION, "sets": [x["name"] for x in sets] + [name]}
        (root / realism.INDEX).write_text(json.dumps(idx, indent=1) + "\n")    # provisional
        log(f"  rect {fused['rect']} {fused['rect_source']}; {fused['stats']}")
        cal = calibrate(s, spec, root, name, fused, masks, log)
        look.update(tone=cal["tone"], object_rgba=cal["object_rgba"])
        look["stats"]["calibration"] = cal["check"]
        look["room"] = room_tone(split, cal["room_frames"])
        (d / "look.json").write_text(json.dumps(look, indent=1) + "\n")
        if preview_dir is not None:
            _preview(Path(preview_dir), name, fused)
        sets.append({"name": name})
        for f in ("table.png", "panorama.jpg", "look.json"):
            files[f"{name}/{f}"] = file_sha256(d / f)
    index = {"version": realism.VERSION, "sets": [x["name"] for x in sets], "files": files}
    (root / realism.INDEX).write_text(json.dumps(index, indent=1) + "\n")
    realism.load_catalog.cache_clear()
    realism.camera_gain.cache_clear()
    realism.set_images.cache_clear()
    return index


def _preview(out: Path, name: str, fused: dict) -> None:
    """Diagnostics (not assets): the fused cloth (grey = seen, not cloth) with the table rect."""
    out.mkdir(parents=True, exist_ok=True)
    img = fused["preview"]["fused"].copy()
    img[fused["preview"]["seen"] & ~fused["preview"]["cloth"]] = (90, 90, 90)
    rows, cols = rect_window(fused["rect"])
    cv2.rectangle(img, (cols.start, rows.start), (cols.stop - 1, rows.stop - 1), (255, 0, 0), 2)
    _write_png(out / f"{name}_table_rect.png", img)
    _write_png(out / f"{name}_table.png", fused["table"])
    _write_jpg(out / f"{name}_panorama.jpg", fused["pano"])

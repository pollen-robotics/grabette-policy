"""Bottle M1 (Task 2): a bottle + hinged cap scene with both floating Grabettes, its geometry
estimated from ONE fused two-hand episode (no hand-entered dimension), and the cap angle.

Input: a fused episode (sim_data/t35_bottle_fused/episode_*.parquet) as a DataFrame. Per hand h
in {left, right}: `h_gc_{x,y,z,qx,qy,qz,qw}` (the model's `<side>_gripper_center` site pose,
T_world<-gc, quaternion xyzw), `h_reliable`, `h_proximal` / `h_distal` (real convention: 0 open,
positive closing), plus `t`. World = the left hand's SLAM world, its z up = the left Grabette's
gc z at its (standing) start.

Geometry, all from the episode through the Grabette models (`rig.SIDE_SCENES`):
* twist frames: right fingers closed (proximal >= CLOSED_MIN_RAD) and the right hand turning about
  the world vertical (|w_z| >= ROLL_RATE_MIN, |w_z| / |w| >= VERTICAL_RATIO_MIN), reliable frames;
  the estimate uses the reliable frames of the TWIST RUN only (`twist_run`: the first run of them,
  unreliable gaps bridged; the pull-off after the pause also passes the rule and is left out, the
  same window as the replay's).
* bottle axis (vertical): the LEFT hand's jaw-circle centre (`jaw_circle` at its median grasp
  angles), through its gc pose, median over the twist frames (fix round 1, ruling C1). World is
  the left hand's SLAM frame and the left is fully reliable, so this carries no inter-hand fusion
  error; the right hand's cap position does (Task 3's anchor-right-on-cap absorbs it).
* the right hand's own axis estimate, a cross-check only (`info["left_jaw_vs_right_axis_mm"]`,
  flagged above CROSS_HAND_FLAG): the PIVOT of the right hand over the twist frames, the vertical
  line its motion turns about (least squares, `_pivot_xy`), accepted only when the twist spans
  >= MIN_TWIST_SPAN_DEG, the residual is <= PIVOT_RESIDUAL_MAX, the fit is well conditioned
  (<= PIVOT_COND_MAX) and it lies within PIVOT_PINCH_MAX of the tip-pinch point; else the median
  tip-pinch point. `info["right_axis_method"]` says which.
* cap centre: xy on the axis; z the median TIP-PINCH point over the twist frames: the midpoint
  of the pads' closest points (`pinch_point`) at the median twist angles, through each frame's
  gc pose. The
  real twists pinch the cap between the finger tips, ~55-70 mm from gc (pivot fits on day-1
  episodes); at those angles gc itself lies inside the closed finger links.
* open_sign: the sign of the right hand's roll about the (up) axis over the twist frames: the
  cap's opening direction. The scene's hinge axis is (0, 0, open_sign), so a positive cap angle
  is opening.
* cap radius: half the pad-surface gap at the tips at the median twist angles (`pad_gap`). On
  the day-1 data it comes out at 4-5 mm (flagged): a model/real finger mismatch (pad compliance or
  the real-to-sim finger mapping) is suspected, not a 9 mm cap; kept as ruled pending the real cap
  size.
* cap height: a MODELLING CHOICE derived from the episode's pose, not a measurement ("the pads
  cover the cap"): 2 x the right pads' vertical reach below the pinch point (95th percentile over the twist frames)
  + CAP_HEIGHT_MARGIN (32-51 mm on the day-1 lenient set over the twist run; 32-61 mm when the pull-off
  frames were included, before the final fix wave). The real right gc z is 42-71 deg from vertical during
  the twists (`info["right_gc_tilt_deg"]`), so the pads reach 15-30 mm below the pinch point; a
  shorter cap (fix round 0 used the pad half-width, 23.2 mm) put them 5-7 mm into the bottle's top.
  The bottle height inherits (true cap height - this) / 2 of error.
* bottle radius: the largest circle inscribed in the left hand's jaw at its median grasp angles
  over the twist frames (`jaw_circle`; the left gc z is near vertical at the grasp, 9-14 deg on
  day 1, `info["left_gc_tilt_deg"]`, so the jaw plane is about the bottle's cross-section).
* table z: the lowest, over the hands, of (median gc z at rest - `rest_height`), rest = the
  leading frames where the hand stands still and level. `rest_height` is the gc height above the
  Grabette's lowest point (its base) standing at the rest finger angles. Then lowered to the left
  hand's lowest collision point (finger links reach 81 mm below gc) over the grasp frames when
  that is lower (fix round 2; `info["table_z_correction_mm"]`, flagged above 5 mm), so the
  recorded grasp clears the table.
* bottle height: cap_center z - cap_height / 2 - table_z.
Implausible values raise ValueError (Review Focus 4); softer inconsistencies go to
`info["flags"]` (cap radius, cross-hand axis offset, left tilt, table_z spread between the hands,
cap bottom below the left pads' top).

Scene (`build_bimanual_bottle_scene`): both hands' floating scenes attached with mjSpec. The
template table, cube, floor and light are deleted first (task-1 review M5), each hand is attached
under a side prefix, then the prefix is STRIPPED from its elements (bodies, joints, geoms, sites,
...) and their by-name references, so the names.for_side names resolve unchanged (they are
disjoint between the hands; a clash would fail at compile); assets and default classes keep the
prefix. A table plane; the bottle on a free joint; the cap on the hinge `cap_hinge` about the
bottle axis, with frictionloss (breakaway torque) and damping. Build-time contact check
(`grasp_contacts`, over every twist frame: left as recorded, right with each frame's tip-pinch
point PINNED on the cap centre, a per-frame pin; the replay's anchor-right-on-cap instead applies
ONE constant offset, so its poses wander off this, see replay_bimanual): the 95th
percentile of a hand geom's penetration into the bottle / cap, or the table, must not exceed
CONTACT_PENETRATION_MAX.
"""
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation, Slerp

from . import names, rig
from .gen_floating_scene import PAD_HULLS, SELF_HULLS, hull_key
from .predicates import cap_angle_deg  # noqa: F401  (re-exported: the replay reads it here)
from .writer import real_grip_to_sim

SIDE_OF = {"left": "l", "right": "r"}
CAP = "cap"                              # the cap body / geom; its hinge is f"{CAP}_hinge"
BOTTLE = "bottle"

# Twist detection (right hand). Real day-1 twists: proximal 1.30-1.43 rad on the cap (1.53 free
# close), approach open ~0.9-1.0; the turn about the world vertical runs at 1-2.5 rad/s, the
# pull-off after it about a horizontal axis (|w_z| / |w| ~ 0.4-0.5).
CLOSED_MIN_RAD = 1.2
ROLL_RATE_MIN = 0.8                      # rad/s
VERTICAL_RATIO_MIN = 0.7
MIN_TWIST_FRAMES = 5
OMEGA_HALF_WINDOW = 2                    # angular velocity: centred difference over +-2 frames
TWIST_GAP_MAX = 6                        # twist_run: a gap of more reliable frames ends it (pull-off)
# Right-hand pivot fit (a cross-check; fix round 1, I1): accepted only within all four gates.
# The fit's exact null direction (along the axis) is dropped from the condition number: cond =
# s_1 / s_4 of its 5 singular values. On the day-1 data cond is ~6-10, so the cond gate does not
# discriminate: the span and pivot-vs-pinch gates do the work (kept as is, fix round 3 ruling).
MIN_TWIST_SPAN_DEG = 60.0
PIVOT_RESIDUAL_MAX = 0.005               # m, median horizontal residual
PIVOT_PINCH_MAX = 0.020                  # m, pivot vs tip-pinch point (xy)
PIVOT_COND_MAX = 10.0
CROSS_HAND_FLAG = 0.020                  # m, left-jaw axis vs right-hand axis: flagged above
TABLE_SPREAD_FLAG = 0.010                # m, table_z from the two hands' rests: flagged above
TABLE_CORRECTION_FLAG = 0.005            # m, table lowered under the left grasp: flagged above
LEFT_TILT_FLAG_DEG = 10.0               # left gc z vs vertical at the grasp: flagged above
CAP_HEIGHT_MARGIN = 0.002                # m, added to the right pads' vertical span (cap height)
# Rest: leading frames within REST_MOVE_MAX of frame 0 with gc z within REST_TILT_MAX_DEG of up
REST_MOVE_MAX = 0.01
REST_TILT_MAX_DEG = 10.0
MIN_REST_FRAMES = 5
# Plausibility (Review Focus 4)
HEIGHT_RANGE = (0.05, 0.40)
LEFT_PAD_TABLE_TOL = 0.002               # the left pads may dip at most this below the table
CAP_RADIUS_PLAUSIBLE = (0.010, 0.035)    # flagged (info), not raised
JAW_RES = 0.0005                         # jaw raster resolution (m)
# Scene
BOTTLE_MASS = 0.3                        # kg (left to the builder by the spec)
CAP_MASS = 0.01
CAP_ARMATURE = 1e-4                      # the cap's own inertia is ~1e-7: armature keeps it stable
OBJECT_FRICTION = (1.0, 0.005, 0.0001)   # bottle, cap, table; a pad contact takes the max (pads)
TIMESTEP = 0.001                         # = the floating scenes'
# Arena (task-2 review M-b): with ~100 condim-6 pad hulls per hand, a deep hand-object overlap
# makes thousands of constraint rows; MuJoCo's 14 MB default overflowed and crashed mj_forward.
ARENA_BYTES = 256 * 2 ** 20
# Build-time grasp check: a sanity check against GROSS errors (the review's C1 case was 25-41 mm),
# not a fit; 6 mm passes the left pads' lean from the 9-14 deg left gc tilt (ruling, fix round 1).
# Evaluated over every twist frame: the 95th percentile is gated (the max is reported).
CONTACT_PENETRATION_MAX = 0.006          # m, raise above (hand vs bottle/cap, hand vs table)
TABLE_CONTACT_FLAG = 0.002               # m, hand vs table: flagged above
CHECK_FILE = "bottle_bimanual_check.json"  # the contact check, written next to the scene


# --- the hand models ------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _hand(side: str):
    """(SideNames, MjModel, MjData) of the side's floating scene (dcam_left rig)."""
    m = mujoco.MjModel.from_xml_path(str(rig.SIDE_SCENES[side]["dcam_left"]))
    return names.for_side(side), m, mujoco.MjData(m)


def _geoms(m, prefix: str) -> list[int]:
    return [g for g in range(m.ngeom) if m.geom(g).name.startswith(prefix + "_hull")]


def _set_fingers(side: str, q_real):
    """Pose the side's model: root at identity, fingers at the real angles; returns (N, m, d,
    R_world_gc, p_world_gc)."""
    N, m, d = _hand(side)
    d.qpos[:] = 0
    d.qpos[m.joint(N.freejoint).qposadr[0] + 3] = 1.0
    qs = real_grip_to_sim(np.asarray([q_real], float))[0]
    d.qpos[m.joint(N.proximal).qposadr[0]] = qs[0]
    d.qpos[m.joint(N.distal).qposadr[0]] = qs[1]
    mujoco.mj_kinematics(m, d)
    s = m.site(N.gripper_center).id
    return N, m, d, d.site_xmat[s].reshape(3, 3).copy(), d.site_xpos[s].copy()


def _verts_in_gc(m, d, g, R, p) -> np.ndarray:
    """World vertices of mesh geom g, in the gc frame (R, p)."""
    mid = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    return (v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - p) @ R


def pinch_point(side: str, q_real) -> np.ndarray:
    """(3,) the tip-pinch point in the gc frame: the midpoint of the pads' closest points at the
    real finger angles (`pad_gap_points`), so a cap of radius pad_gap / 2 centred there touches
    both pads; the midpoint of the finger_tip and thumb_tip sites when the pads overlap (full
    close). (Fix round 1: the tip-site midpoint alone sat 5.7 mm off the pad gap's centre.)"""
    gap, mid = pad_gap_points(side, q_real)
    if mid is not None:
        return np.array([*mid, 0.0])
    N, m, d, R, p = _set_fingers(side, q_real)
    tips = [d.site_xpos[m.site(s).id] for s in (N.finger_tip, N.thumb_tip)]
    return (0.5 * (tips[0] + tips[1]) - p) @ R


@lru_cache(maxsize=None)
def pad_half_width(side: str = "r") -> float:
    """The pads' half-extent along gc z (the pad width / 2; 23.2 mm)."""
    _, m, d, R, p = _set_fingers(side, (0.0, 0.0))
    z = [np.abs(_verts_in_gc(m, d, g, R, p)[:, 2]).max()
         for key in PAD_HULLS for g in _geoms(m, hull_key(key, side))]
    return float(max(z))


def _pad_points(side: str, q_real):
    """{thumb, finger}: list of (n,3) pad hull vertex sets in the gc frame."""
    _, m, d, R, p = _set_fingers(side, q_real)
    thumb, finger = (hull_key(k, side) for k in PAD_HULLS)
    return {"thumb": [_verts_in_gc(m, d, g, R, p) for g in _geoms(m, thumb)],
            "finger": [_verts_in_gc(m, d, g, R, p) for g in _geoms(m, finger)]}


def _seg_closest(P, A, B):
    """(n,2) points to the m segments A->B: (n,m) distances and (n,m,2) closest segment points."""
    AB = B - A
    t = np.clip(np.einsum("nmk,mk->nm", P[:, None] - A[None], AB) / np.maximum((AB ** 2).sum(1), 1e-18), 0, 1)
    C = A[None] + t[..., None] * AB[None]
    return np.linalg.norm(P[:, None] - C, axis=2), C


def _hull2(p) -> np.ndarray:
    return p[ConvexHull(p).vertices]


def _poly_closest(a, b):
    """(distance, point on a, point on b) of two convex polygons (counter-clockwise vertices);
    (0, None, None) when they overlap."""
    if _any_inside(a, b) or _any_inside(b, a):
        return 0.0, None, None
    best = (np.inf, None, None)
    for P, Q, swap in ((a, b, False), (b, a, True)):
        D, C = _seg_closest(P, Q, np.roll(Q, -1, 0))
        i, j = np.unravel_index(np.argmin(D), D.shape)
        if D[i, j] < best[0]:
            best = (float(D[i, j]), C[i, j], P[i]) if swap else (float(D[i, j]), P[i], C[i, j])
    return best


def _any_inside(a, b) -> bool:
    """Any vertex of convex polygon b inside convex polygon a (counter-clockwise vertices).
    Not caught: an overlap with no vertex inside (edges crossing only, a "plus" shape); the pad
    hulls only overlap at a full close, corner first."""
    e = np.roll(a, -1, 0) - a
    cross = e[None, :, 0] * (b[:, None, 1] - a[None, :, 1]) - e[None, :, 1] * (b[:, None, 0] - a[None, :, 0])
    return bool(np.any(np.all(cross >= 0, axis=1)))


def pad_gap(side: str, q_real) -> float:
    """The pad-surface gap (m) between the thumb pad and the finger pad at the real angles.

    The pads are extruded along gc z over the same slab (both span +-pad_half_width), so their 3-D
    gap is the 2-D gap of their hulls projected on the gc xy (closing) plane. A cap pinched
    across its diameter at these angles has radius pad_gap / 2. 0 when the pads overlap (the
    real pads are soft and squeeze into each other at a full close)."""
    return pad_gap_points(side, q_real)[0]


def pad_gap_points(side: str, q_real) -> tuple[float, np.ndarray | None]:
    """(pad_gap, midpoint (2,) in gc xy of the two pads' closest points; None when they overlap)."""
    P = _pad_points(side, q_real)
    T = [_hull2(v[:, :2]) for v in P["thumb"]]
    F = [_hull2(v[:, :2]) for v in P["finger"]]
    # hull pairs in order of their bounding-box gap (a lower bound of their distance): stop once
    # it exceeds the best distance found
    lo = lambda P: (np.array([p.min(0) for p in P]), np.array([p.max(0) for p in P]))  # noqa: E731
    (tl, th), (fl, fh) = lo(T), lo(F)
    gap = np.linalg.norm(np.maximum(0, np.maximum(tl[:, None] - fh[None], fl[None] - th[:, None])), axis=2)
    best = (np.inf, None, None)
    for i, j in zip(*np.unravel_index(np.argsort(gap, axis=None), gap.shape)):
        if gap[i, j] > best[0]:
            break
        r = _poly_closest(T[i], F[j])
        if r[0] < best[0]:
            best = r
    return best[0], (None if best[1] is None else 0.5 * (best[1] + best[2]))


def jaw_circle(side: str, q_real) -> tuple[float, np.ndarray]:
    """(radius, centre (2,) in gc xy) of the largest circle inscribed in the hand's jaw at the
    real angles: the bottle cross-section held by a hand whose gc z is the bottle axis.

    Obstacles: every collision hull of the hand plus its housing hulls (SELF_HULLS: physical,
    though collision-free in sim), cut to the pad slab |z| <= pad_half_width and projected on gc
    xy. The circle centre is restricted to the convex outline of that cross-section (the jaw, not
    the open plane), the circle itself may cross the tip-to-tip opening, as a held bottle does.
    Raster: JAW_RES grid, Euclidean distance transform."""
    half = pad_half_width(side)                         # (poses the shared model: first)
    _, m, d, R, p = _set_fingers(side, q_real)
    housing = hull_key(SELF_HULLS[0], side)
    polys = []
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or "_hull" not in m.geom(g).name:
            continue
        if not (m.geom_contype[g] or m.geom_conaffinity[g] or m.geom(g).name.startswith(housing + "_hull")):
            continue
        v = _verts_in_gc(m, d, g, R, p)
        v = v[np.abs(v[:, 2]) <= half + 1e-9][:, :2]
        if len(v) >= 3:
            polys.append(v)
    allp = np.concatenate(polys)
    lo, hi = allp.min(0) - 0.01, allp.max(0) + 0.01
    xs = np.arange(lo[0], hi[0], JAW_RES)
    ys = np.arange(lo[1], hi[1], JAW_RES)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    pts = np.c_[X.ravel(), Y.ravel()]
    occ = np.zeros(len(pts), bool)
    for v in polys:
        try:
            h = ConvexHull(v)
        except Exception:                 # a degenerate (flat) slab cut: no area
            continue
        mn, mx = v.min(0) - JAW_RES, v.max(0) + JAW_RES
        sel = np.flatnonzero(np.all((pts >= mn) & (pts <= mx), axis=1))
        occ[sel] |= np.all(pts[sel] @ h.equations[:, :2].T + h.equations[:, 2] <= 0, axis=1)
    dist = ndimage.distance_transform_edt(~occ.reshape(X.shape)) * JAW_RES
    H = ConvexHull(allp)
    inner = np.all(pts @ H.equations[:, :2].T + H.equations[:, 2] <= 0, axis=1).reshape(X.shape)
    dist = np.where(inner, dist, 0.0)
    i = np.unravel_index(np.argmax(dist), dist.shape)
    return float(dist[i]), np.array([X[i], Y[i]])


def rest_height(side: str, q_real) -> float:
    """The gc height above the Grabette's lowest point when it stands with gc z up at the real
    finger angles: -min gc z over every mesh of the hand (visual included: the base, housing
    screws and washers are what touches the table; ~83.9 mm)."""
    N, m, d, R, p = _set_fingers(side, q_real)
    hand = {m.body(b).id for b in N.grabette_links}
    low = min(_verts_in_gc(m, d, g, R, p)[:, 2].min() for g in range(m.ngeom)
              if m.geom_bodyid[g] in hand and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH)
    return float(-low)


def _pad_low(side: str, q_real) -> np.ndarray:
    """(n,3) all pad hull vertices in the gc frame at the real angles."""
    P = _pad_points(side, q_real)
    return np.concatenate(P["thumb"] + P["finger"])


def _collision_points(side: str, q_real) -> np.ndarray:
    """(n,3) every world-colliding hull vertex of the hand (pads and finger links) in the gc frame
    at the real angles."""
    N, m, d, R, p = _set_fingers(side, q_real)
    hand = {m.body(b).id for b in N.grabette_links}
    return np.concatenate([_verts_in_gc(m, d, g, R, p) for g in range(m.ngeom)
                           if m.geom_bodyid[g] in hand and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                           and (m.geom_contype[g] or m.geom_conaffinity[g])])


# --- the estimate ---------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class BottleGeom:
    """The bottle + cap of one fused episode, in the episode's world frame (m). How each field is
    estimated (module doc for the detail):
    table_z: the table plane height: lowest over the hands of (median gc z at rest - rest_height),
        lowered to the left hand's lowest collision point over the grasp frames when that is lower
        (info["table_z_correction_mm"], flagged above TABLE_CORRECTION_FLAG);
    axis_xy: (2,) the vertical bottle/cap axis: the left jaw-circle centre at the grasp;
    radius: the bottle radius, the left jaw's inscribed circle at the grasp angles;
    height: bottle body height, table_z to the cap's bottom = cap_center z - cap_height/2 - table_z;
    cap_radius: half the right pad gap at the tips at the twist angles (flagged when implausible);
    cap_height: a modelling choice from the episode's poses, not a measurement: 2 x the right
        pads' vertical reach below the pinch point (95th percentile over the twist frames) + 2 mm (the
        pads cover the cap);
    cap_center: (3,) (axis_xy, median right tip-pinch z over the twist frames);
    open_sign: +1 / -1, the cap's opening direction about +z (the right hand's roll at the twist);
    left_grasp_gc / right_twist_gc: (n,4,4) T_world<-gc of the hands at the n twist frames: the
        left as RECORDED (the replay drives it so), the right PINNED per frame (each frame shifted so
        its tip-pinch point is the cap centre; NOT Task 3's anchor-right-on-cap, which applies one
        constant offset and keeps the real hand motion); left_grasp_q / right_twist_q:
        (n,2) their real finger angles there. The build-time contact check poses (`grasp_contacts`);
    info: diagnostics (twist frames, methods, residuals, cross-checks, tilts, margins, flags)."""
    table_z: float
    axis_xy: np.ndarray
    radius: float
    height: float
    cap_radius: float
    cap_height: float
    cap_center: np.ndarray
    open_sign: int = 1
    left_grasp_gc: np.ndarray | None = None
    left_grasp_q: np.ndarray | None = None
    right_twist_gc: np.ndarray | None = None
    right_twist_q: np.ndarray | None = None
    info: dict = field(default_factory=dict)


def poses(ep, hand: str):
    """(P (n,3), R Rotation) of the hand's gc path T_world<-gc (quaternion columns xyzw)."""
    P = ep[[f"{hand}_gc_{c}" for c in "xyz"]].to_numpy(float)
    R = Rotation.from_quat(ep[[f"{hand}_gc_q{c}" for c in "xyzw"]].to_numpy(float))
    return P, R


def _omega(R: Rotation, t: np.ndarray) -> np.ndarray:
    """(n,3) world angular velocity, centred difference over +-OMEGA_HALF_WINDOW frames."""
    k = OMEGA_HALF_WINDOW
    w = np.zeros((len(t), 3))
    if len(t) > 2 * k:
        w[k:-k] = (R[2 * k:] * R[:-2 * k].inv()).as_rotvec() / (t[2 * k:] - t[:-2 * k])[:, None]
    return w


def twist_frames(ep) -> np.ndarray:
    """Indices of the twist frames (module doc)."""
    _, R = poses(ep, "right")
    w = _omega(R, ep["t"].to_numpy(float))
    wz = np.abs(w[:, 2])
    ratio = wz / np.maximum(np.linalg.norm(w, axis=1), 1e-12)
    prox = ep["right_proximal"].to_numpy(float)
    # "closed ON THE CAP": after the fingers first opened for the approach (they rest closed, and
    # pass through the closed range while opening as the hand turns toward the bottle)
    opened = np.cumsum(prox < CLOSED_MIN_RAD) > 0
    ok = (opened & (prox >= CLOSED_MIN_RAD) & (wz >= ROLL_RATE_MIN)
          & (ratio >= VERTICAL_RATIO_MIN) & ep["right_reliable"].to_numpy(bool))
    return np.flatnonzero(ok)


def interpolate_unreliable(t: np.ndarray, P: np.ndarray, R: Rotation, reliable: np.ndarray):
    """(P, R) with every unreliable frame replaced by the interpolation between the reliable
    frames on either side (position linear in t, rotation slerp); frames before the first /
    after the last reliable one take that frame's pose. ValueError without a reliable frame."""
    ok = np.flatnonzero(np.asarray(reliable, bool))
    if len(ok) == 0:
        raise ValueError("no reliable frame")
    if len(ok) == len(t):
        return P.copy(), R
    tc = np.clip(t, t[ok[0]], t[ok[-1]])
    P2 = np.stack([np.interp(tc, t[ok], P[ok, c]) for c in range(3)], axis=1)
    R2 = Slerp(t[ok], R[ok])(tc) if len(ok) > 1 else Rotation.from_quat(np.tile(R[ok[0]].as_quat(), (len(t), 1)))
    return P2, R2


def twist_run(ep) -> np.ndarray:
    """The twist run : the first run of twist frames, detected on the right hand's
    path with its unreliable frames INTERPOLATED (twist_frames on a bridged copy: the rule's
    reliability gate would otherwise drop them and spoil their neighbours' angular velocity), split
    where a gap holds more than TWIST_GAP_MAX RELIABLE frames (a gap made of unreliable frames does
    not end it; on day 1 the inner gaps are 1 frame, the pause before the pull-off 14-42). The
    reliability of the run's frames gates what feeds the geometry / anchor estimates, not the
    run's boundaries (task-3 fix round 1, I1). ONE twist window for the estimate (here) and the
    replay (replay_bimanual), final fix wave: twist_frames alone also passes the pull-off, which
    on day 1 inflated cap_height by 8-19 mm on 8 episodes and wrongly rejected ep 45. Empty if
    there are no twist frames."""
    ep = ep.reset_index(drop=True)
    rel = ep["right_reliable"].to_numpy(bool)
    br = ep
    if not rel.all():
        P, R = poses(ep, "right")
        P, R = interpolate_unreliable(ep["t"].to_numpy(float), P, R, rel)
        br = ep.copy()
        br[[f"right_gc_{c}" for c in "xyz"]] = P
        br[[f"right_gc_q{c}" for c in "xyzw"]] = R.as_quat()
        br["right_reliable"] = True
    k = twist_frames(br)
    for i in range(len(k) - 1):
        if rel[k[i] + 1:k[i + 1]].sum() > TWIST_GAP_MAX:
            return k[:i + 1]
    return k


def _pivot_xy(P, R: Rotation, t, k) -> tuple[np.ndarray, float, float, float]:
    """(c_xy, median horizontal residual, twist span deg, condition number): the vertical line the
    right hand turns about over frames k. Unknowns: a point p fixed in gc and its world c_xy;
    (R_k p + P_k)_xy = c_xy (the point's height is free: rotation about a vertical axis, the exact
    null direction of the system, left out of the condition number)."""
    Rm = R.as_matrix()
    A = np.concatenate([np.hstack([Rm[i, :2, :], -np.eye(2)]) for i in k])
    b = np.concatenate([-P[i, :2] for i in k])
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    res = np.linalg.norm((A @ x - b).reshape(-1, 2), axis=1)
    s = np.linalg.svd(A, compute_uv=False)
    cond = float(s[0] / max(s[3], 1e-12))
    # turned angle: the integral of w_z over the episode, its span over the twist frames
    wz = _omega(R, t)[:, 2]
    theta = np.concatenate([[0.0], np.cumsum(0.5 * (wz[1:] + wz[:-1]) * np.diff(t))])
    return x[3:], float(np.median(res)), float(np.degrees(np.ptp(theta[k]))), cond


def _T(R, p) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def _tilt_deg(R: Rotation) -> np.ndarray:
    """Angle (deg) of each gc z from the world vertical."""
    return np.degrees(np.arccos(np.clip(R.as_matrix()[:, 2, 2], -1.0, 1.0)))


def _rest(ep, hand: str) -> np.ndarray:
    """Indices of the hand's leading rest frames (standing still and level, reliable)."""
    P, R = poses(ep, hand)
    up = R.as_matrix()[:, :, 2] @ np.array([0.0, 0.0, 1.0])
    still = np.linalg.norm(P - P[0], axis=1) <= REST_MOVE_MAX
    level = up >= np.cos(np.radians(REST_TILT_MAX_DEG))
    ok = still & level & ep[f"{hand}_reliable"].to_numpy(bool)
    n = int(np.argmin(ok)) if not ok.all() else len(ok)      # the leading run
    return np.arange(n)


def estimate_bottle(ep) -> BottleGeom:
    """The BottleGeom of one fused episode (a pandas DataFrame, module doc). ValueError when the
    episode has no usable twist or rest, or the geometry is implausible (radius <= 0, height
    outside HEIGHT_RANGE, cap not above the left grasp, left pads below the table)."""
    ep = ep.reset_index(drop=True)
    t = ep["t"].to_numpy(float)
    run = twist_run(ep)                                  # the twist only, not the pull-off (final fix)
    k = run[ep["right_reliable"].to_numpy(bool)[run]] if len(run) else run   # reliable: the estimates
    if len(k) < MIN_TWIST_FRAMES:
        raise ValueError(f"no twist: {len(k)} twist frames (< {MIN_TWIST_FRAMES}; right fingers closed "
                         f">= {CLOSED_MIN_RAD} rad and turning about the vertical >= {ROLL_RATE_MIN} rad/s)")
    info: dict = {"twist_frames": len(k), "twist_t": (float(t[k].min()), float(t[k].max()))}
    Pr, Rr = poses(ep, "right")
    Pl, Rl = poses(ep, "left")
    qr = ep[["right_proximal", "right_distal"]].to_numpy(float)
    ql = ep[["left_proximal", "left_distal"]].to_numpy(float)

    flags: dict = {}
    info["flags"] = flags

    # bottle: the left jaw at its grasp (the left holds during the twist) defines radius and axis
    q_grasp = np.median(ql[k], axis=0)
    radius, jc = jaw_circle("l", q_grasp)
    jaw_w = np.stack([Rl[i].apply([*jc, 0.0]) + Pl[i] for i in k])
    axis_xy = np.median(jaw_w[:, :2], axis=0)
    info["axis_method"] = "left_jaw"
    info["left_grasp_q"] = q_grasp.tolist()
    info["left_gc_tilt_deg"] = tilt_l = float(np.median(_tilt_deg(Rl[k])))
    if tilt_l > LEFT_TILT_FLAG_DEG:
        flags["left_tilt"] = (f"left gc z {tilt_l:.1f} deg from vertical at the grasp (> {LEFT_TILT_FLAG_DEG:.0f}; "
                              f"world z-up is only 'left started level')")

    # right hand: tip-pinch point per twist frame (world) and the gated pivot: a cross-check, and
    # the cap height
    q_twist = np.median(qr[k], axis=0)
    pin_gc = pinch_point("r", q_twist)                  # at the median angles (they vary ~0.02 rad)
    pinch = np.stack([Rr[i].apply(pin_gc) + Pr[i] for i in k])
    pinch_med = np.median(pinch, axis=0)
    c_xy, res, span, cond = _pivot_xy(Pr, Rr, t, k)
    pvp = float(np.linalg.norm(c_xy - pinch_med[:2]))
    info.update(pivot_residual_mm=res * 1e3, twist_span_deg=span, pivot_cond=cond, pivot_xy=c_xy.tolist(),
                pinch_xy=pinch_med[:2].tolist(), pivot_vs_pinch_xy_mm=pvp * 1e3,
                right_twist_q=q_twist.tolist(), right_gc_tilt_deg=float(np.median(_tilt_deg(Rr[k]))))
    gates = {"span": span >= MIN_TWIST_SPAN_DEG, "residual": res <= PIVOT_RESIDUAL_MAX,
             "cond": cond <= PIVOT_COND_MAX, "pivot_vs_pinch": pvp <= PIVOT_PINCH_MAX}
    info["pivot_gates"] = gates
    if all(gates.values()):
        right_xy, info["right_axis_method"] = c_xy, "pivot"
    else:
        right_xy, info["right_axis_method"] = pinch_med[:2], "pinch"
    info["right_axis_xy"] = right_xy.tolist()
    cross = float(np.linalg.norm(right_xy - axis_xy))
    info["left_jaw_vs_right_axis_mm"] = cross * 1e3
    if cross > CROSS_HAND_FLAG:
        flags["cross_hand"] = (f"right-hand cap axis {cross * 1e3:.1f} mm from the left jaw axis "
                               f"(> {CROSS_HAND_FLAG * 1e3:.0f} mm: inter-hand fusion offset)")

    cap_radius = pad_gap("r", q_twist) / 2
    # cap height (a modelling choice from this episode's poses, not a measurement): the cap spans
    # the right pads' vertical reach below the pinch point, its 95th percentile over the twist
    # frames (fix round 3; consistent with the p95 contact check: the mid-twist pose alone left
    # the pads 7-9 mm in the bottle top at other frames, the max made 54-56 mm caps), on both
    # sides, + CAP_HEIGHT_MARGIN, so the pads cover the cap, not the bottle body
    pads_r = _pad_low("r", q_twist) - pinch_point("r", q_twist)
    reach = float(np.percentile([-(Rr[i].apply(pads_r)[:, 2]).min() for i in k], 95))
    cap_height = 2 * reach + CAP_HEIGHT_MARGIN
    info["right_pad_reach_below_pinch_mm"] = reach * 1e3
    cap_center = np.array([*axis_xy, pinch_med[2]])
    lo, hi = CAP_RADIUS_PLAUSIBLE
    if not lo <= cap_radius <= hi:
        flags["cap_radius"] = (f"cap radius {cap_radius * 1e3:.1f} mm outside the plausible "
                               f"{lo * 1e3:.0f}-{hi * 1e3:.0f} mm")
    wz = _omega(Rr, t)[k, 2]
    open_sign = 1 if wz.sum() >= 0 else -1
    info["open_sign"] = open_sign

    # the contact-check poses at every twist frame: the left as recorded, the right anchored (its
    # tip-pinch point at the cap centre)
    T_left = np.stack([_T(Rl[i].as_matrix(), Pl[i]) for i in k])
    T_right = np.stack([_T(Rr[i].as_matrix(), Pr[i] + cap_center - pinch[j]) for j, i in enumerate(k)])

    # table: rest heights
    tables = {}
    for hand in ("left", "right"):
        r = _rest(ep, hand)
        if len(r) >= MIN_REST_FRAMES:
            P, _ = poses(ep, hand)
            q_rest = np.median(ep[[f"{hand}_proximal", f"{hand}_distal"]].to_numpy(float)[r], axis=0)
            tables[hand] = float(np.median(P[r, 2]) - rest_height(SIDE_OF[hand], q_rest))
    if not tables:
        raise ValueError(f"no rest: neither hand has {MIN_REST_FRAMES} leading still, level, reliable frames")
    rest_table = min(tables.values())
    info["table_z_per_hand"] = tables
    spread = max(tables.values()) - rest_table
    if spread > TABLE_SPREAD_FLAG:
        flags["table_spread"] = f"table_z from the two hands' rests differs by {spread * 1e3:.1f} mm"

    # left grasp: its gc and its lowest / highest pad point (median over the twist frames); the
    # pads-in-the-table check is against the REST table (a gross error: the pads are 23 mm below
    # gc, the links 81 mm)
    pads = _pad_low("l", q_grasp)
    left_gc_z = float(np.median(Pl[k, 2]))
    pad_z = np.array([Rl[i].apply(pads)[:, 2] + Pl[i, 2] for i in k])
    pad_low, pad_top = float(np.median(pad_z.min(1))), float(np.median(pad_z.max(1)))
    info["left_grasp_gc_z"] = left_gc_z
    info["left_pad_table_margin_mm"] = (pad_low - rest_table) * 1e3

    # table correction (fix round 2): the left hand's links reach 81 mm below gc and, at the
    # recorded grasp, can dip below the rest-based plane (world-up / tilt error); lower the table
    # to the left hand's lowest collision point over the grasp frames, so the grasp clears it
    # (the bottle lengthens by the same amount; hand-bottle placement unchanged)
    low = float(min((Rl[i].apply(_collision_points("l", ql[i]))[:, 2] + Pl[i, 2]).min() for i in k))
    table_z = min(rest_table, low)
    corr = rest_table - table_z
    info["rest_table_z"] = rest_table
    info["table_z_correction_mm"] = corr * 1e3
    if corr > TABLE_CORRECTION_FLAG:
        flags["table_correction"] = (f"table lowered {corr * 1e3:.1f} mm below the rest estimate: the "
                                     f"left links reached it at the grasp")
    height = float(cap_center[2] - cap_height / 2 - table_z)
    cap_bottom = cap_center[2] - cap_height / 2
    info["cap_bottom_above_left_pads_mm"] = (cap_bottom - pad_top) * 1e3
    if cap_bottom < pad_top:
        flags["cap_below_left_pads"] = (f"cap bottom {(pad_top - cap_bottom) * 1e3:.1f} mm below the "
                                        f"left pads' top")

    geom = BottleGeom(table_z=float(table_z), axis_xy=np.asarray(axis_xy, float), radius=float(radius),
                      height=height, cap_radius=float(cap_radius), cap_height=float(cap_height),
                      cap_center=cap_center, open_sign=open_sign, left_grasp_gc=T_left,
                      left_grasp_q=ql[k], right_twist_gc=T_right, right_twist_q=qr[k], info=info)
    bad = []
    if radius <= 0 or cap_radius <= 0:
        bad.append(f"radius {radius * 1e3:.1f} mm / cap radius {cap_radius * 1e3:.1f} mm <= 0")
    if not HEIGHT_RANGE[0] <= height <= HEIGHT_RANGE[1]:
        bad.append(f"height {height * 1e3:.0f} mm outside {HEIGHT_RANGE[0] * 1e3:.0f}-{HEIGHT_RANGE[1] * 1e3:.0f} mm")
    if cap_center[2] <= left_gc_z:
        bad.append(f"cap centre z {cap_center[2]:.3f} not above the left grasp gc z {left_gc_z:.3f}")
    if pad_low < rest_table - LEFT_PAD_TABLE_TOL:
        bad.append(f"left pads {(rest_table - pad_low) * 1e3:.1f} mm below the rest table")
    if bad:
        raise ValueError("implausible bottle geometry: " + "; ".join(bad) + f" ({geom})")
    return geom


# --- the scene ------------------------------------------------------------------------------

def pad_geom_ids(model) -> list[int]:
    """Geom ids of both hands' pad hulls in a compiled scene."""
    keys = [hull_key(k, s) + "_hull" for s in ("r", "l") for k in PAD_HULLS]
    return [g for g in range(model.ngeom) if (model.geom(g).name or "").startswith(tuple(keys))]


_RENAMED = ("bodies", "joints", "geoms", "sites", "cameras", "actuators", "sensors", "tendons")


def _attach_hand(parent: mujoco.MjSpec, side: str) -> None:
    """Attach the side's Grabette (root subtree, mocap, weld, actuators, pairs) to `parent` under
    the prefix f"{side}/", then strip the prefix from the element names (they are disjoint
    between the hands, so names.for_side lookups work); assets and default classes keep it."""
    path = Path(rig.SIDE_SCENES[side]["dcam_left"])
    child = mujoco.MjSpec.from_file(str(path))
    for b in ("table", "red_cube"):                      # the template's world (task-1 M5)
        child.delete(child.body(b))
    child.delete(child.geom("floor"))
    child.delete(child.light("main_light"))
    meshdir = path.parent / child.meshdir
    for mesh in child.meshes:                            # absolute, so the written XML loads
        mesh.file = str((meshdir / mesh.file).resolve())
    child.meshdir = ""
    prefix = f"{side}/"
    parent.attach(child, prefix=prefix, frame=parent.worldbody.add_frame())
    strip = (lambda s: s[len(prefix):] if s.startswith(prefix) else s)
    for kind in _RENAMED:
        for el in getattr(parent, kind):
            el.name = strip(el.name)
    # ... and every by-name reference to them (pairs, weld, actuator targets)
    for p in parent.pairs:
        p.geomname1, p.geomname2 = strip(p.geomname1), strip(p.geomname2)
    for e in parent.equalities:
        e.name1, e.name2 = strip(e.name1), strip(e.name2)
    for a in parent.actuators:
        a.target = strip(a.target)
    for x in parent.excludes:
        x.bodyname1, x.bodyname2 = strip(x.bodyname1), strip(x.bodyname2)


def root_from_gc(model, side: str, T_gc: np.ndarray) -> np.ndarray:
    """(4,4) the side's scene root (free joint / mocap) pose for the gc pose T_world<-gc."""
    N = names.for_side(side)
    grip, s = model.body(N.grip), model.site(N.gripper_center)
    if grip.parentid[0] != model.body(N.root_body).id or s.bodyid[0] != grip.id:
        raise ValueError(f"{side}: expected {N.root_body} -> {N.grip} -> {N.gripper_center}")

    def T_of(pos, quat):
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, quat)
        return _T(R.reshape(3, 3), pos)
    T_root_gc = T_of(grip.pos, grip.quat) @ T_of(s.pos, s.quat)      # static model frames
    return T_gc @ np.linalg.inv(T_root_gc)


def place_hand(model, data, side: str, T_gc: np.ndarray, q_real=None, *, joint: bool = True) -> None:
    """Put the side's hand at gc pose T_gc: its mocap, and (joint=True) its free joint and finger
    joints (real angles q_real; None keeps them)."""
    N = names.for_side(side)
    T = root_from_gc(model, side, T_gc)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(T[:3, :3]).ravel())
    mid = model.body(N.mocap_body).mocapid[0]
    data.mocap_pos[mid], data.mocap_quat[mid] = T[:3, 3], q
    if joint:
        a = model.joint(N.freejoint).qposadr[0]
        data.qpos[a:a + 3], data.qpos[a + 3:a + 7] = T[:3, 3], q
        if q_real is not None:
            qs = real_grip_to_sim(np.asarray([q_real], float))[0]
            data.qpos[model.joint(N.proximal).qposadr[0]] = qs[0]
            data.qpos[model.joint(N.distal).qposadr[0]] = qs[1]


CONTACT_PAIRS = ("left_pads_vs_bottle", "right_pads_vs_cap", "hand_vs_objects", "hand_vs_table")


def grasp_contacts(model, geom: BottleGeom) -> dict:
    """Both hands at geom's contact-check poses, frame by frame over the twist frames (left as
    recorded, right anchored on the cap, at each frame's finger angles), kinematics + collision
    only (no solver: a bad overlap cannot overflow the arena here).

    Returns {pair: {"p95": m, "max": m, "touch": fraction of frames in contact}} for the pairs
    CONTACT_PAIRS: left pads vs bottle, right pads vs cap, any hand geom vs bottle or cap, any hand
    geom vs the table. A frame's depth is its deepest penetration (0 without contact)."""
    TL, TR = np.asarray(geom.left_grasp_gc), np.asarray(geom.right_twist_gc)
    QL, QR = np.asarray(geom.left_grasp_q, float), np.asarray(geom.right_twist_q, float)
    if TL.ndim == 2:                                     # a single pose
        TL, TR, QL, QR = TL[None], TR[None], QL[None], QR[None]
    hands = {s: {g for g in range(model.ngeom) if model.geom_bodyid[g] in
                 {model.body(b).id for b in names.for_side(s).grabette_links}} for s in ("r", "l")}
    hand = hands["l"] | hands["r"]
    pads = set(pad_geom_ids(model))
    bottle, cap, table = model.geom(BOTTLE).id, model.geom(CAP).id, model.geom("table").id
    tests = {"left_pads_vs_bottle": lambda a, b: b == bottle and a in pads and a in hands["l"],
             "right_pads_vs_cap": lambda a, b: b == cap and a in pads and a in hands["r"],
             "hand_vs_objects": lambda a, b: b in (bottle, cap) and a in hand,
             "hand_vs_table": lambda a, b: b == table and a in hand}
    depth = {p: np.zeros(len(TL)) for p in CONTACT_PAIRS}
    touch = {p: np.zeros(len(TL), bool) for p in CONTACT_PAIRS}
    d = mujoco.MjData(model)
    for f in range(len(TL)):
        place_hand(model, d, "l", TL[f], QL[f])
        place_hand(model, d, "r", TR[f], QR[f])
        mujoco.mj_kinematics(model, d)
        mujoco.mj_collision(model, d)
        for c in d.contact[:d.ncon]:
            g1, g2, dist = int(c.geom1), int(c.geom2), float(c.dist)
            for p, hit in tests.items():
                if hit(g1, g2) or hit(g2, g1):
                    touch[p][f] = True
                    depth[p][f] = max(depth[p][f], -dist)
    return {p: {"p95": float(np.percentile(depth[p], 95)), "max": float(depth[p].max()),
                "touch": float(touch[p].mean())} for p in CONTACT_PAIRS}


def build_bimanual_bottle_scene(geom: BottleGeom, out_dir: Path, *, cap_frictionloss: float,
                                cap_damping: float, pad_friction: tuple[float, float, float]) -> Path:
    """Write out_dir/bottle_bimanual.xml: both floating Grabettes, a table plane at geom.table_z,
    the bottle (free joint) standing on it about geom.axis_xy, and the cap on `cap_hinge` (axis
    (0, 0, geom.open_sign), so a positive angle is opening; frictionloss, damping) on top of it.
    Contacts: condim 6 on the pads and the cap, pad friction `pad_friction`, elliptic cones,
    impratio 10, noslip 3; arena ARENA_BYTES. Finger actuators torque-capped as the floating
    embodiment's (GRIP_TORQUE_CAP). Returns the XML path.

    Contact check (when geom carries the grasp poses, `grasp_contacts` over the twist frames):
    ValueError if the 95th-percentile penetration of a hand geom into the bottle / cap, or into the
    table, exceeds CONTACT_PENETRATION_MAX; hand-vs-table above TABLE_CONTACT_FLAG is flagged. The
    result (per pair p95 / max / touch, and flags) is written to out_dir/CHECK_FILE.

    Mesh files are referenced by ABSOLUTE path: the XML loads only on this checkout (per-episode
    scenes built at run time; do not ship it in a dataset).
    Not modelled (task-1 review M6): the grip housing has no world contact (as in the
    single-hand scene); the finger pads and links are the hands' only contacts with the bottle."""
    from .embodiments.floating import GRIP_TORQUE_CAP
    spec = mujoco.MjSpec()
    spec.modelname = "bottle_bimanual"
    spec.compiler.degree = False
    spec.memory = ARENA_BYTES
    o = spec.option
    o.timestep, o.iterations = TIMESTEP, 100
    o.cone, o.impratio, o.noslip_iterations = mujoco.mjtCone.mjCONE_ELLIPTIC, 10.0, 3
    for side in ("r", "l"):
        _attach_hand(spec, side)
        N = names.for_side(side)
        caps = {N.proximal: GRIP_TORQUE_CAP[names.PROXIMAL], N.distal: GRIP_TORQUE_CAP[names.DISTAL]}
        for a in spec.actuators:
            if a.name in caps:
                a.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
                a.forcerange = [-caps[a.name], caps[a.name]]
    pads = tuple(hull_key(k, s) + "_hull" for s in ("r", "l") for k in PAD_HULLS)
    for g in spec.geoms:
        if g.name.startswith(pads):
            g.condim, g.friction = 6, list(pad_friction)

    wb = spec.worldbody
    wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
                pos=[0, 0, geom.table_z], friction=list(OBJECT_FRICTION), rgba=[0.55, 0.4, 0.25, 1])
    b = wb.add_body(name=BOTTLE, pos=[*geom.axis_xy, geom.table_z + geom.height / 2])
    b.add_freejoint(name=f"{BOTTLE}_freejoint")
    b.add_geom(name=BOTTLE, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[geom.radius, geom.height / 2, 0],
               mass=BOTTLE_MASS, friction=list(OBJECT_FRICTION), rgba=[0.5, 0.5, 0.55, 1])
    c = b.add_body(name=CAP, pos=[0, 0, geom.height / 2 + geom.cap_height / 2])
    c.add_joint(name=f"{CAP}_hinge", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, float(geom.open_sign)],
                frictionloss=cap_frictionloss, damping=cap_damping, armature=CAP_ARMATURE)
    c.add_geom(name=CAP, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[geom.cap_radius, geom.cap_height / 2, 0],
               mass=CAP_MASS, condim=6, friction=list(OBJECT_FRICTION), rgba=[0.2, 0.3, 0.8, 1])
    model = spec.compile()                              # fail here, not at load
    check = None
    if geom.left_grasp_gc is not None and geom.right_twist_gc is not None:
        check = grasp_contacts(model, geom)
        for pair, what in (("hand_vs_objects", "the bottle or cap"), ("hand_vs_table", "the table")):
            p95 = check[pair]["p95"]
            if p95 > CONTACT_PENETRATION_MAX:
                raise ValueError(f"broken bottle scene: at the grasp poses a hand geom sinks {p95 * 1e3:.1f} mm "
                                 f"(95th percentile over the twist frames; max {check[pair]['max'] * 1e3:.1f}) "
                                 f"into {what} (> {CONTACT_PENETRATION_MAX * 1e3:.0f} mm)")
        check["flags"] = {"hand_vs_table": f"hand sinks {check['hand_vs_table']['p95'] * 1e3:.1f} mm (p95) "
                                           f"into the table"} if check["hand_vs_table"]["p95"] > TABLE_CONTACT_FLAG else {}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    xml = out_dir / "bottle_bimanual.xml"
    xml.write_text(spec.to_xml())
    if check is not None:                               # the contact check, next to the scene
        (out_dir / CHECK_FILE).write_text(json.dumps(check, indent=1))
    return xml

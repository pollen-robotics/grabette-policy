"""Bottle M1 (Task 2): a bottle + hinged cap scene with both floating Grabettes, its geometry
estimated from ONE fused two-hand episode (no hand-entered dimension), and the cap angle.

Input: a fused episode (sim_data/t35_bottle_fused/episode_*.parquet) as a DataFrame. Per hand h
in {left, right}: `h_gc_{x,y,z,qx,qy,qz,qw}` (the model's `<side>_gripper_center` site pose,
T_world<-gc, quaternion xyzw), `h_reliable`, `h_proximal` / `h_distal` (real convention: 0 open,
positive closing), plus `t`. World = the left hand's SLAM world, its z up = the left Grabette's
gc z at its (standing) start.

Geometry, all from the episode through the Grabette models (`rig.SIDE_SCENES`):
* twist frames: right fingers closed (proximal >= CLOSED_MIN_RAD) and the right hand turning about
  the world vertical (|w_z| >= ROLL_RATE_MIN, |w_z| / |w| >= VERTICAL_RATIO_MIN), reliable frames.
* cap axis (vertical): the PIVOT of the right hand over the twist frames, the vertical line its
  motion turns about (least squares, `_pivot_xy`); when the twist is too small to fit it
  (< MIN_TWIST_SPAN_DEG) or the fit residual is above PIVOT_RESIDUAL_MAX, the median tip-pinch
  point (below) instead. `info["axis_method"]` says which.
* cap centre: xy on the axis; z the median TIP-PINCH point over the twist frames: the midpoint
  of the finger_tip and thumb_tip sites at that frame's finger angles, through its gc pose. The
  real twists pinch the cap between the finger tips, ~55-70 mm from gc (pivot fits on day-1
  episodes); at those angles gc itself lies inside the closed finger links.
* cap radius: half the pad-surface gap at the tips at the median twist angles (`pad_gap`).
* cap height: the pads' half-width along gc z (`pad_half_width`, 23.2 mm): the pads always meet
  the cap, never the bottle body below it.
* bottle radius: the largest circle inscribed in the left hand's jaw at its median grasp angles
  over the twist frames (`jaw_circle`; the left gc z is vertical at the grasp, so the jaw plane is
  the bottle's cross-section).
* table z: the lowest, over the hands, of (median gc z at rest - `rest_height`), rest = the
  leading frames where the hand stands still and level. `rest_height` is the gc height above the
  Grabette's lowest point (its base) standing at the rest finger angles.
* bottle height: cap_center z - cap_height / 2 - table_z.
Implausible values raise ValueError (Review Focus 4).

Scene (`build_bimanual_bottle_scene`): both hands' floating scenes attached with mjSpec (only
the hand subtrees + their mocap, weld, actuators and self-collision pairs; the template table,
cube, floor and light dropped, task-1 review M5), their element names restored to the
names.for_side names; a table plane; the bottle on a free joint; the cap on the hinge
`cap_hinge` about the bottle axis, with frictionloss (breakaway torque) and damping.
"""
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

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
# Pivot fit
MIN_TWIST_SPAN_DEG = 20.0
PIVOT_RESIDUAL_MAX = 0.005               # m, median horizontal residual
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
    """(3,) the tip-pinch point in the gc frame: the midpoint of the finger_tip and thumb_tip
    sites at the real finger angles."""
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


def _seg_dist(P, A, B) -> np.ndarray:
    """(n,2) points to the m segments A->B: (n,m) distances."""
    AB = B - A
    t = np.clip(np.einsum("nmk,mk->nm", P[:, None] - A[None], AB) / np.maximum((AB ** 2).sum(1), 1e-18), 0, 1)
    return np.linalg.norm(P[:, None] - (A[None] + t[..., None] * AB[None]), axis=2)


def _hull2(p) -> np.ndarray:
    return p[ConvexHull(p).vertices]


def _poly_dist(a, b) -> float:
    """Distance between two convex polygons (counter-clockwise vertices; 0 when they overlap)."""
    if _any_inside(a, b) or _any_inside(b, a):
        return 0.0
    return float(min(_seg_dist(a, b, np.roll(b, -1, 0)).min(), _seg_dist(b, a, np.roll(a, -1, 0)).min()))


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
    P = _pad_points(side, q_real)
    T = [_hull2(v[:, :2]) for v in P["thumb"]]
    F = [_hull2(v[:, :2]) for v in P["finger"]]
    return min(_poly_dist(a, b) for a in T for b in F)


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


# --- the estimate ---------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class BottleGeom:
    """The bottle + cap of one fused episode, in the episode's world frame (m). How each field is
    estimated (module doc for the detail):
    table_z: lowest over the hands of (median gc z at rest - rest_height), the table plane height;
    axis_xy: (2,) the vertical bottle/cap axis: the right hand's twist pivot (or the tip-pinch
        point when the pivot fit is unusable; info["axis_method"]);
    radius: the bottle radius, the left jaw's inscribed circle at the grasp angles;
    height: bottle body height, table_z to the cap's bottom = cap_center z - cap_height/2 - table_z;
    cap_radius: half the right pad gap at the tips at the twist angles;
    cap_height: the pads' half-width along gc z;
    cap_center: (3,) (axis_xy, median tip-pinch z over the twist frames);
    info: diagnostics (twist frames, methods, pivot residual, cross-checks, margins, flags)."""
    table_z: float
    axis_xy: np.ndarray
    radius: float
    height: float
    cap_radius: float
    cap_height: float
    cap_center: np.ndarray
    info: dict = field(default_factory=dict)


def _poses(ep, hand: str):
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
    _, R = _poses(ep, "right")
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


def _pivot_xy(P, R: Rotation, t, k) -> tuple[np.ndarray, float, float]:
    """(c_xy, median horizontal residual, twist span deg): the vertical line the right hand turns
    about over frames k. Unknowns: a point p fixed in gc and its world c_xy; (R_k p + P_k)_xy =
    c_xy (the point's height is free: rotation about a vertical axis)."""
    Rm = R.as_matrix()
    A = np.concatenate([np.hstack([Rm[i, :2, :], -np.eye(2)]) for i in k])
    b = np.concatenate([-P[i, :2] for i in k])
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    res = np.linalg.norm((A @ x - b).reshape(-1, 2), axis=1)
    # turned angle: the integral of w_z over the episode, its span over the twist frames
    wz = _omega(R, t)[:, 2]
    theta = np.concatenate([[0.0], np.cumsum(0.5 * (wz[1:] + wz[:-1]) * np.diff(t))])
    return x[3:], float(np.median(res)), float(np.degrees(np.ptp(theta[k])))


def _rest(ep, hand: str) -> np.ndarray:
    """Indices of the hand's leading rest frames (standing still and level, reliable)."""
    P, R = _poses(ep, hand)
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
    k = twist_frames(ep)
    if len(k) < MIN_TWIST_FRAMES:
        raise ValueError(f"no twist: {len(k)} twist frames (< {MIN_TWIST_FRAMES}; right fingers closed "
                         f">= {CLOSED_MIN_RAD} rad and turning about the vertical >= {ROLL_RATE_MIN} rad/s)")
    info: dict = {"twist_frames": len(k), "twist_t": (float(t[k].min()), float(t[k].max()))}
    Pr, Rr = _poses(ep, "right")
    Pl, Rl = _poses(ep, "left")
    qr = ep[["right_proximal", "right_distal"]].to_numpy(float)
    ql = ep[["left_proximal", "left_distal"]].to_numpy(float)

    # cap: tip-pinch point per twist frame (world), and the pivot
    pinch = np.stack([Rr[i].apply(pinch_point("r", qr[i])) + Pr[i] for i in k])
    pinch_med = np.median(pinch, axis=0)
    c_xy, res, span = _pivot_xy(Pr, Rr, t, k)
    info.update(pivot_residual_mm=res * 1e3, twist_span_deg=span, pivot_xy=c_xy.tolist(),
                pinch_xy=pinch_med[:2].tolist(),
                pivot_vs_pinch_xy_mm=float(np.linalg.norm(c_xy - pinch_med[:2]) * 1e3))
    if span >= MIN_TWIST_SPAN_DEG and res <= PIVOT_RESIDUAL_MAX:
        axis_xy, info["axis_method"] = c_xy, "pivot"
    else:
        axis_xy, info["axis_method"] = pinch_med[:2], "pinch"
    q_twist = np.median(qr[k], axis=0)
    cap_radius = pad_gap("r", q_twist) / 2
    cap_height = pad_half_width("r")
    cap_center = np.array([*axis_xy, pinch_med[2]])
    info["right_twist_q"] = q_twist.tolist()
    lo, hi = CAP_RADIUS_PLAUSIBLE
    info["cap_radius_flag"] = None if lo <= cap_radius <= hi else (
        f"cap radius {cap_radius * 1e3:.1f} mm outside the plausible {lo * 1e3:.0f}-{hi * 1e3:.0f} mm")

    # bottle radius: the left jaw at its grasp (the left holds during the twist)
    q_grasp = np.median(ql[k], axis=0)
    radius, _ = jaw_circle("l", q_grasp)
    info["left_grasp_q"] = q_grasp.tolist()

    # table: rest heights
    tables = {}
    for hand in ("left", "right"):
        r = _rest(ep, hand)
        if len(r) >= MIN_REST_FRAMES:
            P, _ = _poses(ep, hand)
            q_rest = np.median(ep[[f"{hand}_proximal", f"{hand}_distal"]].to_numpy(float)[r], axis=0)
            tables[hand] = float(np.median(P[r, 2]) - rest_height(SIDE_OF[hand], q_rest))
    if not tables:
        raise ValueError(f"no rest: neither hand has {MIN_REST_FRAMES} leading still, level, reliable frames")
    table_z = min(tables.values())
    info["table_z_per_hand"] = tables
    height = float(cap_center[2] - cap_height / 2 - table_z)

    # left grasp: its gc and its lowest pad point (median over the twist frames)
    pads = _pad_low("l", q_grasp)
    left_gc_z = float(np.median(Pl[k, 2]))
    pad_low = float(np.median([(Rl[i].apply(pads)[:, 2] + Pl[i, 2]).min() for i in k]))
    info["left_grasp_gc_z"] = left_gc_z
    info["left_pad_table_margin_mm"] = (pad_low - table_z) * 1e3

    geom = BottleGeom(table_z=float(table_z), axis_xy=np.asarray(axis_xy, float), radius=float(radius),
                      height=height, cap_radius=float(cap_radius), cap_height=float(cap_height),
                      cap_center=cap_center, info=info)
    bad = []
    if radius <= 0 or cap_radius <= 0:
        bad.append(f"radius {radius * 1e3:.1f} mm / cap radius {cap_radius * 1e3:.1f} mm <= 0")
    if not HEIGHT_RANGE[0] <= height <= HEIGHT_RANGE[1]:
        bad.append(f"height {height * 1e3:.0f} mm outside {HEIGHT_RANGE[0] * 1e3:.0f}-{HEIGHT_RANGE[1] * 1e3:.0f} mm")
    if cap_center[2] <= left_gc_z:
        bad.append(f"cap centre z {cap_center[2]:.3f} not above the left grasp gc z {left_gc_z:.3f}")
    if pad_low < table_z - LEFT_PAD_TABLE_TOL:
        bad.append(f"left pads {(table_z - pad_low) * 1e3:.1f} mm below the table")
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


def build_bimanual_bottle_scene(geom: BottleGeom, out_dir: Path, *, cap_frictionloss: float,
                                cap_damping: float, pad_friction: tuple[float, float, float]) -> Path:
    """Write out_dir/bottle_bimanual.xml: both floating Grabettes, a table plane at geom.table_z,
    the bottle (free joint) standing on it about geom.axis_xy, and the cap on `cap_hinge` (axis
    z, frictionloss, damping) on top of it. Contacts: condim 6 on the pads and the cap, pad
    friction `pad_friction`, elliptic cones, impratio 10, noslip 3. Finger actuators torque-capped
    as the floating embodiment's (GRIP_TORQUE_CAP). Returns the XML path.

    Not modelled (task-1 review M6): the grip housing has no world contact (as in the
    single-hand scene); the finger pads and links are the hands' only contacts with the bottle."""
    from .embodiments.floating import GRIP_TORQUE_CAP
    spec = mujoco.MjSpec()
    spec.modelname = "bottle_bimanual"
    spec.compiler.degree = False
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
    c.add_joint(name=f"{CAP}_hinge", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1],
                frictionloss=cap_frictionloss, damping=cap_damping, armature=CAP_ARMATURE)
    c.add_geom(name=CAP, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[geom.cap_radius, geom.cap_height / 2, 0],
               mass=CAP_MASS, condim=6, friction=list(OBJECT_FRICTION), rgba=[0.2, 0.3, 0.8, 1])
    spec.compile()                                      # fail here, not at load
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    xml = out_dir / "bottle_bimanual.xml"
    xml.write_text(spec.to_xml())
    return xml

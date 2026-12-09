"""Bottle M1 (Task 3): open-loop two-hand replay of a fused real demo in the bottle + cap scene
(`simgen replay-bimanual`).

One fused episode (sim_data/t35_bottle_fused/episode_*.parquet, layout in bottle.py) gives its
own scene (bottle.estimate_bottle -> bottle.build_bimanual_bottle_scene) and both hand paths:
* each hand's mocap follows its gripper_center path, moved to the scene root through the side's
  static root -> gc frames (bottle.place_hand / root_from_gc, names.for_side: no hardcoded
  single-hand names, task-1 review M7). The mocap target is set once per recorded frame and the
  physics steps to the next frame's time, as the single-hand replay (embodiments/floating.py).
* the fingers replay the recorded (proximal, distal) angles through the single-hand replay's
  "track" mapping: writer.real_grip_to_sim of the angles TRACK_LEAD_S ahead (linear in time),
  on the scene's torque-capped position actuators.
* unreliable frames (`<hand>_reliable` False: slam_aligned / interp / held / ...) are replaced by
  an interpolation between the reliable frames on either side (position linear in time, rotation
  slerp); leading / trailing ones take the nearest reliable pose.
* anchor_right_on_cap: the right path carries the inter-hand fusion offset (37-63 mm on day 1,
  bottle.py info["left_jaw_vs_right_axis_mm"]); with this option it is re-expressed relative to
  the cap estimated FROM THE RIGHT HAND (its median tip-pinch point over the twist run) and
  replayed relative to the scene's cap (geom.cap_center): T_world<-right' = T_cap_est . T_capR^-1
  . T_world<-right, a constant translation `delta` (both cap frames world-aligned; the bottle
  axis is vertical). It is ramped in over ANCHOR_RAMP_S ending at the approach frame (the right
  fingers start closing), held through the twist run, and ramped out over RELEASE_S after the
  twist end: the real pull-off lifts the cap off about a horizontal axis, which, anchored on the
  hinged sim cap, sweeps the fingers through the bottle's top (task-2 re-review).
* squeeze (params["squeeze_rad"]): Task 2 sizes the cap (pad gap / 2) and the bottle (jaw circle)
  at the median RECORDED angles, so those are the touching angles and replaying them squeezes
  nothing (a 120 deg synthetic twist turned the cap 0 deg; replay.py notes the same on the cube).
  Each hand's command is the recorded angles + squeeze_rad (both joints) from its closing onset
  (right: the approach frame; left: the same rule on its own proximal): once blocked, the
  torque-capped actuator (kp ~120, 1.6 N.m: saturated from ~0.013 rad) squeezes at its cap, as
  generation's close mode; free fingers close squeeze_rad further than recorded.
* fingers_open: the right fingers are commanded fully open from the approach frame onward (the
  control: the cap must not turn without a grip, Review Focus 2).

Twist run: bottle.twist_frames also passes the pull-off (it turns about the vertical too, while
the cap rises) on about half of the day-1 episodes, after a pause; the twist run is the first
run of twist frames (on the interpolated path) whose gaps hold <= TWIST_GAP_MAX reliable frames
(a tolerance: contiguous with room for a few slow frames; day-1 inner gaps are 1 frame), and
its last frame is the TWIST END.

Success is judged at the twist end. The day-1 demos turn the right hand only 29-64 deg relative
to the left over the twist run (never 90), so the M1 success (coordinator ruling B, 2026-12-09)
is RELATIVE: the sim cap angle (opening direction) >= min_ratio (SUCCESS_RATIO, 0.8) x the demo's
recorded relative turn (right minus left about the vertical over the twist run), with the bottle
upright (tilt < MAX_TILT_DEG) and on the table (lifted < ON_TABLE_TOL). The spec's absolute
criterion (cap >= SUCCESS_DEG = 90 deg, same bottle test) is reported as success_90. The same quantities are
reported at the episode end, where the sim (a hinged cap that cannot come off) no longer
matches the demo. Bottle slide / tilt are reported, the bottle is never welded (Review Focus 3).
"""
import json
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp

from . import bottle, names
from .embodiments.floating import TRACK_LEAD_S
from .writer import real_grip_to_sim

SIDES = {"left": "l", "right": "r"}
# The fitted contact set (scripts/bottle_m1/fit.py on day 1; committed as
# scripts/bottle_m1/params_fitted.json, a test keeps them equal). Conditional on the 4.2-4.7 mm
# sim cap radius (task-2 I3): refit when it changes. squeeze_rad 0 here; the synthetic tests,
# whose cap is touched exactly at the recorded angles, pass 0.1 explicitly.
DEFAULT_PARAMS = {"cap_frictionloss": 0.05, "cap_damping": 0.01, "pad_friction": (2.0, 0.05, 0.001),
                  "squeeze_rad": 0.0}
SUCCESS_DEG = 90.0                     # the spec's absolute criterion (success_90)
SUCCESS_RATIO = 0.8                    # success: sim cap turn >= this x the demo relative turn
MAX_TILT_DEG = 10.0
ON_TABLE_TOL = 0.01                    # m, the bottle lifted more than this is off the table
OVERRUN_TOL = 0.10                     # cap_overrun: the cap turn beyond (1 + this) x the sim hand's
OVERRUN_MIN_DEG = 1.0                  # ... relative to the bottle (and above this)
TWIST_GAP_MAX = 6                      # frames: a longer gap ends the twist run (pull-off after)
APPROACH_OPEN_TOL = 0.05               # rad: approach = last frame within this of the open minimum
ANCHOR_RAMP_S = 0.5                    # the anchor offset ramps in over this, ending at the approach
RELEASE_S = 0.5                        # ... and out over this after the twist end
VIDEO_SIZE = (480, 640)                # (height, width)
VIDEO_FPS = 30


# --- paths ------------------------------------------------------------------------------------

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
    """The twist run (module doc): the first run of twist frames, detected on the right hand's
    path with its unreliable frames INTERPOLATED (bottle.twist_frames on a bridged copy: the rule's
    reliability gate would otherwise drop them and spoil their neighbours' angular velocity), split
    where a gap holds more than TWIST_GAP_MAX RELIABLE frames (a gap made of unreliable frames does
    not end it; on day 1 the inner gaps are 1 frame, the pause before the pull-off 14-42). The
    reliability of the run's frames gates what feeds the geometry / anchor estimates, not the
    run's boundaries (fix round 1, I1). Empty if there are no twist frames."""
    ep = ep.reset_index(drop=True)
    rel = ep["right_reliable"].to_numpy(bool)
    br = ep
    if not rel.all():
        P, R = bottle._poses(ep, "right")
        P, R = interpolate_unreliable(ep["t"].to_numpy(float), P, R, rel)
        br = ep.copy()
        br[[f"right_gc_{c}" for c in "xyz"]] = P
        br[[f"right_gc_q{c}" for c in "xyzw"]] = R.as_quat()
        br["right_reliable"] = True
    k = bottle.twist_frames(br)
    for i in range(len(k) - 1):
        if rel[k[i] + 1:k[i + 1]].sum() > TWIST_GAP_MAX:
            return k[:i + 1]
    return k


def approach_frame(ep, k0: int, hand: str = "right") -> int:
    """The frame the hand's fingers start closing on its object (right: the cap, left: the bottle):
    the last frame before the twist start k0 within APPROACH_OPEN_TOL of the hand's most open
    proximal before it."""
    rp = ep[f"{hand}_proximal"].to_numpy(float)[:k0 + 1]
    return int(np.flatnonzero(rp <= rp.min() + APPROACH_OPEN_TOL)[-1])


def _T(R, p) -> np.ndarray:
    T = np.tile(np.eye(4), (len(p), 1, 1))
    T[:, :3, :3], T[:, :3, 3] = R, p
    return T


def hand_paths(ep, geom: bottle.BottleGeom, *, anchor_right_on_cap: bool) -> dict:
    """Per-frame gc poses (n,4,4) and real finger angles (n,2) of both hands, unreliable frames
    interpolated, the right one anchored on the cap if asked (module doc); plus the frames
    (approach, twist start / end), the anchor offset `delta` (3,) and the per-hand unreliable
    counts."""
    ep = ep.reset_index(drop=True)
    t = ep["t"].to_numpy(float)
    out = {"t": t, "unreliable": {}}
    for hand in ("left", "right"):
        P, R = bottle._poses(ep, hand)
        rel = ep[f"{hand}_reliable"].to_numpy(bool)
        P, R = interpolate_unreliable(t, P, R, rel)
        out[hand] = _T(R.as_matrix(), P)
        out[f"{hand}_q"] = ep[[f"{hand}_proximal", f"{hand}_distal"]].to_numpy(float)
        out["unreliable"][hand] = int((~rel).sum())
    k = twist_run(ep)
    if len(k) == 0:
        raise ValueError("no twist run")
    a = approach_frame(ep, int(k[0]))
    out.update(twist=k, twist_start=int(k[0]), twist_end=int(k[-1]), approach=a,
               left_onset=approach_frame(ep, int(k[0]), "left"))
    # the cap as the RIGHT hand sees it: its median tip-pinch point over the twist run's
    # reliable frames
    pin = bottle.pinch_point("r", np.asarray(geom.info["right_twist_q"], float))
    Tr = out["right"]
    kr = k[ep["right_reliable"].to_numpy(bool)[k]]                 # reliable frames feed the estimate
    kr = kr if len(kr) else k
    pinch = np.einsum("nij,j->ni", Tr[kr, :3, :3], pin) + Tr[kr, :3, 3]
    delta = np.asarray(geom.cap_center, float) - np.median(pinch, axis=0)
    out["delta"] = delta
    if anchor_right_on_cap:
        w = np.clip((t - (t[a] - ANCHOR_RAMP_S)) / ANCHOR_RAMP_S, 0.0, 1.0)         # 0 -> 1 at a
        w = np.minimum(w, np.clip(1.0 - (t - t[out["twist_end"]]) / RELEASE_S, 0.0, 1.0))
        Tr = Tr.copy()
        Tr[:, :3, 3] += w[:, None] * delta
        out["right"] = Tr
        out["anchor_weight"] = w
    return out


# --- the replay -------------------------------------------------------------------------------

def _yaw_step(R_prev: np.ndarray, R: np.ndarray) -> float:
    """Rotation about world z (rad) from R_prev to R (z of the relative rotation vector)."""
    return float(Rotation.from_matrix(R @ R_prev.T).as_rotvec()[2])


def _bottle_state(model, data, b: int, p0: np.ndarray) -> dict:
    z = data.xmat[b].reshape(3, 3)[:, 2]
    return {"tilt_deg": float(np.degrees(np.arccos(np.clip(z[2], -1.0, 1.0)))),
            "slide_mm": float(np.linalg.norm(data.xpos[b][:2] - p0[:2]) * 1e3),
            "lift_mm": float((data.xpos[b][2] - p0[2]) * 1e3)}


def _ok(cap_deg: float, need_deg: float, st: dict) -> bool:
    return bool(cap_deg >= need_deg and st["tilt_deg"] < MAX_TILT_DEG and st["lift_mm"] < ON_TABLE_TOL * 1e3)


def _failure(reason: str, unreliable=None, geometry=None) -> dict:
    return {"success": False, "reason": reason, "max_cap_deg": None, "final_cap_deg": None,
            "bottle_slide_mm": None, "bottle_tilt_deg": None, "pad_cap_slip_deg": None,
            "unreliable_frames": unreliable, "geometry": geometry}


def geometry_dict(geom: bottle.BottleGeom) -> dict:
    """The JSON-able geometry: the BottleGeom scalars (mm) and its flags."""
    return {"table_z": geom.table_z, "axis_xy": [float(v) for v in geom.axis_xy],
            "radius_mm": geom.radius * 1e3, "height_mm": geom.height * 1e3,
            "cap_radius_mm": geom.cap_radius * 1e3, "cap_height_mm": geom.cap_height * 1e3,
            "cap_center": [float(v) for v in geom.cap_center], "open_sign": int(geom.open_sign),
            "left_jaw_vs_right_axis_mm": geom.info.get("left_jaw_vs_right_axis_mm"),
            "table_z_correction_mm": geom.info.get("table_z_correction_mm"),
            "flags": sorted(geom.info.get("flags", {}))}


def finger_commands(paths: dict, squeeze_rad: float, fingers_open: bool) -> dict:
    """{"l", "r"}: (n,2) real finger commands per frame (before the track lead): the recorded
    angles + squeeze_rad on both joints from each hand's closing onset (module doc); with
    fingers_open the right fingers are 0 (open, no squeeze) from the approach frame on."""
    q = {"l": paths["left_q"].copy(), "r": paths["right_q"].copy()}
    q["l"][paths["left_onset"]:] += squeeze_rad
    q["r"][paths["approach"]:] += squeeze_rad
    if fingers_open:
        q["r"][paths["approach"]:] = 0.0
    return q


def replay_episode(parquet: Path, out: Path, *, anchor_right_on_cap: bool, fingers_open: bool = False,
                   video: bool = False, params: dict, stop_at_twist_end: bool = False,
                   min_ratio: float = SUCCESS_RATIO) -> dict:
    """Replay one fused episode (module doc). Writes the scene (and the video, `video`) under
    `out`. Returns a JSON-able dict:
    success (judged at the twist end: cap >= min_ratio x demo_rel_turn_deg, module doc;
    required_cap_deg is that threshold), success_90 (the spec's absolute 90 deg), transmission
    (twist-end cap angle / demo_rel_turn_deg), reason (None on success; "estimate: ..." / "contact
    check: ..." when the episode is rejected before the replay, else what failed);
    max_cap_deg (over the replay), twist_end_cap_deg, final_cap_deg (episode end);
    bottle_slide_mm / bottle_tilt_deg / bottle_lift_mm at the twist end, and *_end at the episode
    end, plus their maxima up to the twist end; over the twist run, opening direction, deg:
    hand_turn_deg (the SIM right hand about the vertical), bottle_turn_deg (the sim bottle's own
    yaw in the left grip), hand_rel_bottle_turn_deg (their difference), cap_turn_deg (on its hinge,
    relative to the bottle), pad_cap_slip_deg = hand_rel_bottle - cap_turn, cap_overrun (cap_turn
    > (1 + OVERRUN_TOL) x hand_rel_bottle: the cap out-turns the gripping hand) and
    success_no_overrun (success and not cap_overrun); demo_turn_deg / demo_rel_turn_deg (the
    recorded right hand's turn, and right minus left); hand_table_depth_mm (the deepest hand-vs-table
    contact over the replay); unreliable_frames {left, right}; the frames; anchor delta (mm);
    geometry (geometry_dict); success_end (the same test at the episode end).
    stop_at_twist_end: stop after the twist end (the fit: success is judged there)."""
    params = {**DEFAULT_PARAMS, **params}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ep = pd.read_parquet(parquet).reset_index(drop=True)
    unrel = {h: int((~ep[f"{h}_reliable"].to_numpy(bool)).sum()) for h in SIDES}
    try:
        geom = bottle.estimate_bottle(ep)
    except ValueError as e:
        return _failure(f"estimate: {str(e).split(' (BottleGeom')[0]}", unrel)
    gd = geometry_dict(geom)
    try:
        xml = bottle.build_bimanual_bottle_scene(geom, out, cap_frictionloss=params["cap_frictionloss"],
                                                 cap_damping=params["cap_damping"],
                                                 pad_friction=tuple(params["pad_friction"]))
    except ValueError as e:
        return _failure(f"contact check: {e}", unrel, gd)
    paths = hand_paths(ep, geom, anchor_right_on_cap=anchor_right_on_cap)
    t = paths["t"]
    a, k0, k1 = paths["approach"], paths["twist_start"], paths["twist_end"]
    n = k1 + 1 if stop_at_twist_end else len(t)

    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    act = {s: (m.actuator(names.for_side(s).proximal).id, m.actuator(names.for_side(s).distal).id)
           for s in ("l", "r")}
    q_cmd = finger_commands(paths, params["squeeze_rad"], fingers_open)

    def command(time):
        for s in ("l", "r"):                         # "track": the angles TRACK_LEAD_S ahead
            q = [np.interp(time + TRACK_LEAD_S, t, q_cmd[s][:, c]) for c in range(2)]
            d.ctrl[list(act[s])] = real_grip_to_sim(np.asarray([q]))[0]

    for hand, s in SIDES.items():
        bottle.place_hand(m, d, s, paths[hand][0], q_cmd[s][0])
    command(t[0])
    mujoco.mj_forward(m, d)
    b = m.body(bottle.BOTTLE).id
    p0 = d.xpos[b].copy()
    table = m.geom("table").id
    hand_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] in
                  {m.body(x).id for s in ("l", "r") for x in names.for_side(s).grabette_links}}
    gc_r = m.site(names.for_side("r").gripper_center).id
    renderer, frames, cam = None, [], None
    if video:
        renderer = mujoco.Renderer(m, *VIDEO_SIZE)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [*geom.axis_xy, geom.table_z + 0.6 * (geom.cap_center[2] - geom.table_z)]
        cam.distance, cam.azimuth, cam.elevation = 0.75, 135.0, -25.0

    cap = [bottle.cap_angle_deg(m, d)]
    states = [_bottle_state(m, d, b, p0)]
    hand_turn, R_prev, table_depth = 0.0, d.site_xmat[gc_r].reshape(3, 3).copy(), 0.0
    bottle_turn, Rb_prev = 0.0, d.xmat[b].reshape(3, 3).copy()
    for f in range(1, n):
        for hand, s in SIDES.items():
            bottle.place_hand(m, d, s, paths[hand][f], joint=False)
        command(t[f])
        mujoco.mj_step(m, d, nstep=max(1, int(round((t[f] - t[f - 1]) / m.opt.timestep))))
        R = d.site_xmat[gc_r].reshape(3, 3).copy()
        if k0 < f <= k1:
            hand_turn += _yaw_step(R_prev, R)
        R_prev = R
        Rb = d.xmat[b].reshape(3, 3).copy()
        if k0 < f <= k1:
            bottle_turn += _yaw_step(Rb_prev, Rb)
        Rb_prev = Rb
        for c in d.contact[:d.ncon]:
            if (c.geom1 == table and c.geom2 in hand_geoms) or (c.geom2 == table and c.geom1 in hand_geoms):
                table_depth = max(table_depth, -float(c.dist))
        cap.append(bottle.cap_angle_deg(m, d))
        states.append(_bottle_state(m, d, b, p0))
        if renderer is not None:
            renderer.update_scene(d, cam)
            frames.append(renderer.render().copy())
        if not np.isfinite(d.qpos).all():
            return {**_failure("sim diverged", unrel, gd)}
    cap = np.asarray(cap)
    # the recorded hands' turns about the vertical over the twist run: the right one and the
    # right-minus-left (the cap relative to the bottle in the demo), opening direction (deg)
    sign = geom.open_sign
    turn = {h: np.degrees(sign * sum(_yaw_step(paths[h][f - 1, :3, :3], paths[h][f, :3, :3])
                                     for f in range(k0 + 1, k1 + 1))) for h in SIDES}
    demo_rel = float(turn["right"] - turn["left"])
    need = min_ratio * demo_rel
    twist_cap = float(cap[k1])
    st1, stn = states[k1], states[n - 1]
    cap_turn = float(cap[k1] - cap[k0])
    # fix round 1, I3: the sim hand relative to the bottle (the cap is measured on its hinge in the
    # bottle): with a pure grip cap_turn = hand_rel; more is the cap out-turning the hand
    hand_w, bottle_w = float(np.degrees(sign * hand_turn)), float(np.degrees(sign * bottle_turn))
    hand_rel = hand_w - bottle_w
    overrun = bool(cap_turn > OVERRUN_MIN_DEG and cap_turn > (1.0 + OVERRUN_TOL) * max(hand_rel, 0.0))
    res = {
        "success": _ok(twist_cap, need, st1) and demo_rel > 0,
        "success_no_overrun": _ok(twist_cap, need, st1) and demo_rel > 0 and not overrun,
        "success_90": _ok(twist_cap, SUCCESS_DEG, st1),
        "success_end": _ok(float(cap[n - 1]), need, stn) and demo_rel > 0,
        "success_end_90": _ok(float(cap[n - 1]), SUCCESS_DEG, stn),
        "min_ratio": min_ratio, "required_cap_deg": need,
        "transmission": twist_cap / demo_rel if demo_rel > 0 else None,
        "max_cap_deg": float(cap.max()), "twist_end_cap_deg": twist_cap, "final_cap_deg": float(cap[n - 1]),
        "bottle_slide_mm": st1["slide_mm"], "bottle_tilt_deg": st1["tilt_deg"], "bottle_lift_mm": st1["lift_mm"],
        "bottle_slide_max_mm": max(s["slide_mm"] for s in states[:k1 + 1]),
        "bottle_tilt_max_deg": max(s["tilt_deg"] for s in states[:k1 + 1]),
        "bottle_slide_end_mm": stn["slide_mm"], "bottle_tilt_end_deg": stn["tilt_deg"],
        "bottle_lift_end_mm": stn["lift_mm"],
        "hand_turn_deg": hand_w, "bottle_turn_deg": bottle_w, "hand_rel_bottle_turn_deg": hand_rel,
        "cap_turn_deg": cap_turn, "cap_overrun": overrun,
        "demo_turn_deg": float(turn["right"]), "demo_rel_turn_deg": demo_rel,
        "pad_cap_slip_deg": hand_rel - cap_turn,
        "hand_table_depth_mm": table_depth * 1e3,
        "unreliable_frames": unrel,
        "frames": {"n": len(t), "replayed": n, "approach": a, "twist_start": k0, "twist_end": k1},
        "anchor": bool(anchor_right_on_cap), "fingers_open": bool(fingers_open),
        "anchor_delta_mm": [float(v) * 1e3 for v in paths["delta"]],
        "params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()},
        "geometry": gd,
    }
    res["reason"] = None if res["success"] else _why(twist_cap, need, st1)
    if frames:
        from .simeval import write_mp4
        write_mp4(out / "replay.mp4", frames, VIDEO_FPS)
        res["video"] = str(out / "replay.mp4")
    return res


def _why(cap_deg: float, need_deg: float, st: dict) -> str:
    why = []
    if cap_deg < need_deg:
        why.append(f"cap {cap_deg:.0f} deg < {need_deg:.0f} (the demo ratio)")
    if st["tilt_deg"] >= MAX_TILT_DEG:
        why.append(f"bottle tilted {st['tilt_deg']:.0f} deg")
    if st["lift_mm"] >= ON_TABLE_TOL * 1e3:
        why.append(f"bottle lifted {st['lift_mm']:.0f} mm")
    return "; ".join(why)


# --- batch (CLI) ------------------------------------------------------------------------------

def lenient_episodes(fused_dir: Path) -> list[int]:
    """The lenient set (spec): worst seam <= 20 mm and <= 5 deg, right hand >= 95 % reliable
    (recomputed from index.json, which does not list it)."""
    idx = json.loads((Path(fused_dir) / "index.json").read_text())
    return [int(x["episode_index"]) for x in idx["episodes"]
            if x["worst_seam"]["mm"] <= 20 and x["worst_seam"]["deg"] <= 5 and x["reliable_pct"]["right"] >= 95]


def _one(job) -> dict:
    fused, e, out, kw = job
    r = replay_episode(Path(fused) / f"episode_{e:06d}.parquet", Path(out) / f"episode_{e:06d}", **kw)
    r = {"episode": e, **r}
    (Path(out) / f"episode_{e:06d}.json").write_text(json.dumps(r, indent=1))
    return r


def replay_many(fused_dir: Path, episodes, out: Path, *, workers: int = 1, video_episodes=(), **kw) -> list[dict]:
    """Replay the episodes (in order) into out/episode_XXXXXX[.json]; the `video_episodes` are
    rendered serially in this process (one GPU render job at a time), the others in a
    single-thread pool. Writes out/summary.json; returns the per-episode dicts."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    vids = [e for e in episodes if e in set(video_episodes)]
    jobs = [(str(fused_dir), e, str(out), {**kw, "video": False}) for e in episodes if e not in vids]
    if workers <= 1:
        from .pool import limit_process
        limit_process(1)
        rows = [_one(j) for j in jobs]
    else:
        from .pool import single_thread_pool
        with single_thread_pool(workers) as pool:
            rows = pool.map(_one, jobs, chunksize=1)
    rows += [_one((str(fused_dir), e, str(out), {**kw, "video": True})) for e in vids]
    rows.sort(key=lambda r: list(episodes).index(r["episode"]))
    (out / "summary.json").write_text(json.dumps(summary(rows), indent=1))
    return rows


def summary(rows: list[dict]) -> dict:
    """Counts: replayed / rejected (with reasons), successes at the twist end and at the end."""
    played = [r for r in rows if r.get("max_cap_deg") is not None]
    return {"episodes": [r["episode"] for r in rows], "n": len(rows), "replayed": len(played),
            "rejected": {r["episode"]: r["reason"] for r in rows if r.get("max_cap_deg") is None},
            "success": sum(bool(r["success"]) for r in played),
            "success_end": sum(bool(r.get("success_end")) for r in played),
            "success_90": sum(bool(r.get("success_90")) for r in played),
            "success_no_overrun": sum(bool(r.get("success_no_overrun")) for r in played),
            "cap_overrun": [r["episode"] for r in played if r.get("cap_overrun")],
            "rows": rows}

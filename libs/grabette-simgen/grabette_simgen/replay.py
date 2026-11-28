"""Replay real demos in sim (`simgen replay-real`): the sim/real fidelity check.

Each kept grounding episode is replayed in a scene built from that episode's
own grounding (object / target pose, start pose, no randomization). The
gripper follows the REAL pose path (the grounding rig's pose frame, the floating
scene's root), re-anchored back into L (`grounding.root_poses_L`, the same
reconstruction as the grounding). Only the
pose path comes from the data: the fingers get the floating embodiment's
ramped, torque-capped "close" toward the episode's `grasp_q_real` from the
detected grasp frame, and "open" from the detected release frame.

Success = the task predicates only. Gripper-table penetration is measured
(all gripper mesh vertices, visual ones included, as runner.run_episode) but
does not fail a replay: a real path going through the sim table is evidence
about the sim (mesh, table plane, grasp point), not a failed demo.

Per-episode diagnostics (`info["diag"]`, one CSV row; lengths mm, angles deg):
* max_table_penetration_mm (sim, physics) and the lowest gripper mesh then
  (`pen_mesh`), its time and phase (approach / carry / retreat);
* kin_pen_mm / kin_pen_grasp_mm: the same, purely kinematic (the real pose
  and real finger angles of every frame on the sim mesh, no physics), over
  the episode / at the grasp frame;
* tip_dz_grasp_mm / tip_dxy_grasp_mm: sim fingertip midpoint (thumb_tip,
  finger_tip sites) minus the cube centre at the grasp frame, z and xy norm;
* min_tip_cube_mm: closest fingertip-midpoint to cube-centre distance within
  +-GRASP_WINDOW_S of the grasp;
* grasp_tilt_deg, grasp_point_z_mm (grounded fingertip-midpoint height at the
  grasp), grasp_proximal / grasp_distal (real), max_lift_mm;
* grasp_point_bias_xy_mm / _z_mm: the grounded grasp point (fingertip
  midpoint at the grasp-FRAME angles, i.e. the event-threshold crossing, fingers
  still wide) minus the fingertip midpoint at the hold angles (grasp_q_real),
  at the grasp-frame pose, in L: how far the grounded object pose sits from
  where the closed fingers actually meet.
"""
import csv
import math
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

from .frames import fingertip_point_in_root, mesh_points_in_root
from .grounding import _read_clean, root_poses_L
from .predicates import evaluate_success
from .runner import LIFT_CHECK_H, SETTLE_S, TABLETOP_GEOM, _gripper_mesh_verts
from .sampling import _POSE_KEY, SceneSample
from .scene import build_scene
from .skills import Plan, Waypoint
from .writer import real_grip_to_sim

GRASP_WINDOW_S = 0.5     # min fingertip-cube distance searched within +- this of the grasp
TIP_SITES = ("thumb_tip", "finger_tip")

_CLEAN_CACHE: dict[str, tuple] = {}


def _clean(clean_root: Path) -> tuple[list[np.ndarray], int]:
    """(per-episode action arrays, fps), read once per process."""
    key = str(Path(clean_root).resolve())
    if key not in _CLEAN_CACHE:
        actions, _, fps = _read_clean(Path(clean_root))
        _CLEAN_CACHE[key] = (actions, fps)
    return _CLEAN_CACHE[key]


def evenly_spaced(n: int, k: int) -> list[int]:
    """k evenly spaced indices of range(n), first and last included (all if k >= n)."""
    if k >= n:
        return list(range(n))
    return sorted({int(round(x)) for x in np.linspace(0, n - 1, k)})


def scene_from_episode(spec, e: dict, rig=None) -> SceneSample:
    """The episode's own grounded scene, no jitter: `from_grounding` placements
    take its pose, `fixed` ones their value; with the grounding `rig`, the wrist
    camera gets the episode device's measured cam0 mount (`Rig.cam0_mount`)."""
    poses = {}
    for name in spec.objects:
        p = spec.placement[name]
        if p.from_grounding is not None:
            poses[name] = tuple(float(v) for v in e[_POSE_KEY[p.from_grounding]])
        elif p.fixed is not None:
            poses[name] = (p.fixed.x, p.fixed.y, math.radians(p.fixed.yaw_deg))
        else:
            raise ValueError(f"replay: '{name}' has a uniform placement, no real pose to replay")
    return SceneSample(poses=poses, start_T_L=np.asarray(e["start_T_L"], dtype=float),
                       table_h0=float(e["table_h0"]),
                       cam0_mount_deg=None if rig is None else rig.cam0_mount(e.get("device_id")))


def replay_plan(T_L: np.ndarray, e: dict, fps: int) -> Plan:
    """One waypoint per real frame (pose = the real root pose in L); "close"
    toward `grasp_q_real` on [grasp, release), "open" otherwise; then SETTLE_S
    open at the last pose, as runner.plan_episode."""
    g, r = int(e["grasp_frame"]), int(e["release_frame"])
    q = np.asarray(e["grasp_q_real"], dtype=float)
    wps = [Waypoint(k / fps, T_L[k], "close" if g <= k < r else "open",
                    q if g <= k < r else None) for k in range(len(T_L))]
    wps.append(Waypoint((len(T_L) - 1) / fps + SETTLE_S, T_L[-1], "open"))
    return Plan(wps)


def _kinematic_penetration(T_L: np.ndarray, q_real: np.ndarray, scene_xml=None) -> np.ndarray:
    """Per frame: depth (m, >0 = below) of the lowest sim gripper mesh vertex under
    the table (L z = 0), with the real pose and real finger angles, no physics."""
    q_sim = real_grip_to_sim(q_real)
    return np.array([-float((T[:3, 3] + mesh_points_in_root(*q, scene_xml) @ T[:3, :3].T)[:, 2].min())
                     for T, q in zip(T_L, q_sim)])


def _phase(k: int, g: int, r: int) -> str:
    return "approach" if k < g else ("carry" if k < r else "retreat")


def replay_episode(spec, grounding, clean_root: Path, episode_id: int, emb) -> tuple[bool, dict]:
    """Replay clean episode `episode_id` (a kept grounding episode) in its own scene.

    Returns (success, info); info = {"predicates", "reason" (None | "not_lifted:<obj>"
    | "failed:<pred>+..."), "max_table_penetration" (m, reported only), "max_lift",
    "diag": the CSV row (see module doc)}.
    """
    e = next((x for x in grounding.episodes if x["episode"] == episode_id), None)
    if e is None:
        raise KeyError(f"episode {episode_id} is not a kept grounding episode")
    actions, fps = _clean(clean_root)
    a = actions[episode_id]
    T_L = root_poses_L(a, np.asarray(e["start_T_L"], dtype=float), *grounding.rig.pose_correction)
    rig = getattr(emb, "rig", None)
    scene_xml = None if rig is None else rig.scene_xml
    g, r = int(e["grasp_frame"]), int(e["release_frame"])

    scene = scene_from_episode(spec, e, grounding.rig)
    model, idx = build_scene(spec, emb, scene, None)
    sim = emb.make_sim(model)
    emb.reset(sim, scene)
    plan = replay_plan(T_L, e, fps)

    picked = [p["object"] for call in spec.solver for n, p in call.items() if n == "pick"]
    obj = picked[0]
    table = model.geom(TABLETOP_GEOM).id
    verts = _gripper_mesh_verts(model, idx.gripper_bodies)
    tips = [model.site(s).id for s in TIP_SITES]
    max_lift = {o: -np.inf for o in picked}
    pen = {"depth": 0.0, "geom": None, "frame": None}
    tip_xyz, obj_xyz = [], []

    def track(k, s):
        d = s.data
        for o in picked:
            max_lift[o] = max(max_lift[o], float(d.xpos[idx.body[o]][2] - idx.spawn_z[o]))
        top = float(d.geom_xpos[table][2] + s.model.geom_size[table][2])
        for gid, V in verts:                    # per geom: which one is lowest
            depth = top - float(d.geom_xpos[gid][2] + (V @ d.geom_xmat[gid].reshape(3, 3)[2]).min())
            if depth > pen["depth"]:
                pen.update(depth=depth, geom=gid, frame=k)
        tip_xyz.append(0.5 * (d.site_xpos[tips[0]] + d.site_xpos[tips[1]]))
        obj_xyz.append(d.xipos[idx.body[obj]].copy())

    emb.execute(sim, plan, track, render=False)
    mujoco.mj_forward(sim.model, sim.data)
    ok, detail = evaluate_success(spec, sim.model, sim.data, idx)
    reason = None
    if not ok:
        dropped = [o for o in picked if max_lift[o] < LIFT_CHECK_H]
        reason = (f"not_lifted:{dropped[0]}" if dropped
                  else "failed:" + "+".join(k for k, v in detail.items() if not v))

    tip_xyz, obj_xyz = np.asarray(tip_xyz), np.asarray(obj_xyz)
    rel = tip_xyz[g] - obj_xyz[g]
    w = round(GRASP_WINDOW_S * fps)
    win = slice(max(0, g - w), min(len(tip_xyz), g + w + 1))
    kin = _kinematic_penetration(T_L, a[:, 6:8], scene_xml)
    # grounding's grasp point (fingertip midpoint at the grasp-FRAME angles) vs the
    # same at the hold angles (grasp_q_real), both at the grasp-frame pose, in L
    q_g, q_h = real_grip_to_sim(np.stack([a[g, 6:8], np.asarray(e["grasp_q_real"])]))
    bias = T_L[g, :3, :3] @ (fingertip_point_in_root(*q_g, scene_xml)[:3, 3]
                             - fingertip_point_in_root(*q_h, scene_xml)[:3, 3])
    if pen["geom"] is None:
        pen_mesh = ""
    else:
        pen_mesh = model.geom(pen["geom"]).name or model.mesh(model.geom_dataid[pen["geom"]]).name
    diag = {
        "max_table_penetration_mm": round(pen["depth"] * 1e3, 3),
        "pen_mesh": pen_mesh,
        "pen_t_s": "" if pen["frame"] is None else round(pen["frame"] / fps, 3),
        "pen_phase": "" if pen["frame"] is None else _phase(pen["frame"], g, r),
        "kin_pen_mm": round(max(0.0, float(kin.max())) * 1e3, 3),
        "kin_pen_grasp_mm": round(max(0.0, float(kin[g])) * 1e3, 3),
        "tip_dz_grasp_mm": round(float(rel[2]) * 1e3, 3),
        "tip_dxy_grasp_mm": round(float(np.linalg.norm(rel[:2])) * 1e3, 3),
        "min_tip_cube_mm": round(float(np.linalg.norm(tip_xyz[win] - obj_xyz[win], axis=1).min()) * 1e3, 3),
        "grasp_tilt_deg": round(float(e["grasp_tilt_deg"]), 3),
        "grasp_point_z_mm": round(float(e["grasp_point_z"]) * 1e3, 3),
        "grasp_point_bias_xy_mm": round(float(np.linalg.norm(bias[:2])) * 1e3, 3),
        "grasp_point_bias_z_mm": round(float(bias[2]) * 1e3, 3),
        "grasp_proximal": round(float(e["grasp_q_real"][0]), 4),
        "grasp_distal": round(float(e["grasp_q_real"][1]), 4),
        "max_lift_mm": round(float(max_lift[obj]) * 1e3, 3),
        "grasp_t_s": round(g / fps, 3),
        "release_t_s": round(r / fps, 3),
    }
    return ok, {"predicates": detail, "reason": reason, "max_lift": max_lift,
                "max_table_penetration": pen["depth"], "diag": diag}


# --- batch (CLI) -----------------------------------------------------------------

def _replay_one(args) -> dict:
    """(task, clean_root, episode id, embodiment) -> CSV row."""
    from .embodiments import get_embodiment
    from .grounding import load_grounding
    from .spec import load_task
    task, clean_root, episode_id, embodiment = args
    spec = load_task(task)
    g = load_grounding(task, spec, pool=False)
    ok, info = replay_episode(spec, g, clean_root, episode_id, get_embodiment(embodiment, rig=g.rig))
    return {"episode": episode_id, "success": bool(ok), "reason": info["reason"] or "",
            "max_table_penetration_mm": round(info["max_table_penetration"] * 1e3, 3),
            **{k: v for k, v in info["diag"].items() if k not in ("episode", "max_table_penetration_mm")}}


def replay_many(task: Path, clean_root: Path, episode_ids, embodiment: str = "floating",
                workers: int = 1) -> list[dict]:
    """CSV rows of the given clean episode ids, in order."""
    jobs = [(Path(task), Path(clean_root), int(i), embodiment) for i in episode_ids]
    if workers <= 1:
        return [_replay_one(j) for j in jobs]
    from multiprocessing import get_context
    with get_context("spawn").Pool(workers) as pool:
        return pool.map(_replay_one, jobs, chunksize=1)


def write_csv(rows: list[dict], path: Path) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _corr(x, y) -> tuple[float, float]:
    """(Pearson, Spearman) of two equal-length sequences; nan when undefined."""
    from scipy.stats import pearsonr, spearmanr
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return math.nan, math.nan
    return float(pearsonr(x, y)[0]), float(spearmanr(x, y)[0])


def summary(rows: list[dict]) -> str:
    """Success rate, failure reasons and table, penetration percentiles and their
    correlation with the grasp tilt."""
    n = len(rows)
    ok = sum(r["success"] for r in rows)
    lines = [f"success rate: {ok}/{n} = {ok / n:.0%}"]
    for reason, c in Counter(r["reason"] for r in rows if not r["success"]).most_common():
        lines.append(f"  {c:4d}  {reason}")
    fails = [r for r in rows if not r["success"]]
    if fails:
        lines.append(f"{'episode':>8}  {'min tip-cube (mm)':>17}  {'tilt':>6}  reason")
        for r in fails:
            lines.append(f"{r['episode']:>8}  {r.get('min_tip_cube_mm', math.nan):>17}  "
                         f"{r.get('grasp_tilt_deg', math.nan):>6}  {r['reason']}")
    tilt = [r.get("grasp_tilt_deg", math.nan) for r in rows]
    for key, label in (("max_table_penetration_mm", "penetration (sim)"),
                       ("kin_pen_mm", "penetration (kinematic)"),
                       ("kin_pen_grasp_mm", "penetration at grasp (kinematic)")):
        v = [r[key] for r in rows if key in r]
        if len(v) != n:
            continue
        p = np.percentile(v, [50, 90, 100])
        pr, sr = _corr(v, tilt)
        over = sum(x > 1.0 for x in v)
        lines.append(f"{label} mm: p50 {p[0]:.2f}  p90 {p[1]:.2f}  max {p[2]:.2f}  "
                     f"(>1 mm: {over}/{n});  corr with tilt: pearson {pr:.2f}, spearman {sr:.2f}")
    for key in ("tip_dz_grasp_mm", "tip_dxy_grasp_mm", "min_tip_cube_mm", "grasp_point_z_mm",
                "grasp_point_bias_xy_mm", "grasp_point_bias_z_mm"):
        v = [r[key] for r in rows if key in r]
        if len(v) == n:
            p = np.percentile(v, [10, 50, 90])
            lines.append(f"{key}: p10 {p[0]:.1f}  p50 {p[1]:.1f}  p90 {p[2]:.1f}")
    meshes = Counter(r.get("pen_mesh") for r in rows if r.get("max_table_penetration_mm", 0) > 1.0)
    if meshes:
        lines.append("lowest mesh when > 1 mm: " + ", ".join(f"{m} {c}" for m, c in meshes.most_common()))
    phases = Counter(r.get("pen_phase") for r in rows if r.get("max_table_penetration_mm", 0) > 1.0)
    if phases:
        lines.append("phase when > 1 mm: " + ", ".join(f"{m} {c}" for m, c in phases.most_common()))
    return "\n".join(lines)

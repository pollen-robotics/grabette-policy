"""Style-pool sweep: which real demo styles succeed in sim (`simgen style-pool`).

Some real styles fail in sim (e.g. flatter grasps the all-geometry table
clearance lifts above the cube). The sweep runs each grounding episode's style
(no jitter) on the grounded scenes of seeds 0..seeds-1 and keeps the episodes
with at least `min_success` successes. The result, `style_pool.json` next to
the grounding file, is loaded by `grounding.load_grounding`, which checks its
recorded grounding sha256 (error) and spec hash (warning).

Task 10e: each style also gets its demo's reach progress profiles
(`reach_profiles`, from the clean dataset of the grounding's `meta["clean_root"]`),
used by the sweep and stored in the file for the kept styles.
"""
import datetime
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .grounding import STYLE_POOL, Grounding, file_sha256, grounding_path, root_poses_L
from .sampling import episode_style
from .skills import REACH_KNOTS

LOW_DISTAL = 0.3        # rad, real: below = the low-distal grasp mode
REACH_MIN_ROT_DEG = 5.0  # below this demo reach rotation, the rotation profile is linear
REACH_MIN_TRANS = 0.02   # (m) below this demo reach translation, the translation profile is linear
# Motion onset of a demo reach: the hand has left its frame-0 pose by more than this
# (position OR rotation). The demos start with the hand ~still (pose noise well below
# these) for a large part of the reach (task-10e report); that wait is kept as a wait
# (`reach_idle_s`) and the profiles describe only the motion after it.
ONSET_DIST = 0.01        # m
ONSET_ANGLE_DEG = 3.0


def reach_end(x: np.ndarray, kc: int, pregrasp_dist: float) -> int:
    """Demo pre-grasp frame: the last frame before the contact frame kc where the hand
    (root position x (N,3)) is still >= pregrasp_dist from its contact-frame position;
    kc if there is none."""
    far = np.nonzero(np.linalg.norm(x[:kc] - x[kc], axis=1) >= pregrasp_dist)[0]
    return int(far[-1]) if len(far) else kc


def motion_onset(T: np.ndarray) -> int:
    """First frame of poses T (N,4,4) more than ONSET_DIST or ONSET_ANGLE_DEG away from
    frame 0; the last frame if none."""
    R = Rotation.from_matrix(T[:, :3, :3])
    moved = (np.linalg.norm(T[:, :3, 3] - T[0, :3, 3], axis=1) > ONSET_DIST) | \
        (np.degrees((R[0].inv() * R).magnitude()) > ONSET_ANGLE_DEG)
    return int(np.argmax(moved)) if moved.any() else len(T) - 1


def progress_profiles(T: np.ndarray, k: int = REACH_KNOTS) -> tuple[np.ndarray, np.ndarray]:
    """(rotation, translation) progress (k,) of the poses T (N,4,4) of a reach, at the
    normalized times linspace(0, 1, k) (frames evenly spaced in tau over [0, 1]).
    Rotation: geodesic angle(R_0, R_tau) / angle(R_0, R_end); translation: projection
    of x_tau - x_0 on x_end - x_0, over |x_end - x_0|. Clipped to [0, 1] and made
    non-decreasing (running max: the sim never goes back). Linear when the demo's total
    rotation < REACH_MIN_ROT_DEG (or translation < REACH_MIN_TRANS) or N < 2."""
    knots = np.linspace(0.0, 1.0, k)
    if len(T) < 2:
        return knots.copy(), knots.copy()
    tau = np.linspace(0.0, 1.0, len(T))
    R = Rotation.from_matrix(T[:, :3, :3])
    ang = (R[0].inv() * R).magnitude()
    dx = T[:, :3, 3] - T[0, :3, 3]
    dist = float(np.linalg.norm(dx[-1]))

    def profile(v, ok):
        if not ok:
            return knots.copy()
        v = np.clip(v, 0.0, 1.0)
        v[-1] = 1.0                                # = 1 by definition (no float residue)
        return np.interp(knots, tau, np.maximum.accumulate(v))

    rot = profile(ang / max(ang[-1], 1e-12), math.degrees(ang[-1]) >= REACH_MIN_ROT_DEG)
    trans = profile(dx @ dx[-1] / max(dist, 1e-12) ** 2, dist >= REACH_MIN_TRANS)
    return rot, trans


def reach_window(T: np.ndarray, e: dict) -> tuple[int, int]:
    """(motion onset, demo pre-grasp frame) of grounding episode e's reach, T (N,4,4) its
    root poses in L. The reach runs from frame 0 (the origin of the style timing) to
    the pre-grasp frame (`reach_end`); the motion from the onset (`motion_onset`)."""
    k1 = reach_end(T[:, :3, 3], int(e["grip_contact_frame"]), float(e["pregrasp_dist"]))
    return motion_onset(T[:k1 + 1]), k1


def reach_profiles(g: Grounding, clean_root: Path | None = None) -> dict[int, dict]:
    """{episode id: {"reach_idle_s", "reach_motion_s", "push_s", "reach_rot",
    "reach_trans"}} of every grounding episode, from its real reach (`reach_window`;
    root poses in L read as grounding / replay read them): its timing (s): frame 0 ->
    motion onset, onset -> pre-grasp frame, pre-grasp frame -> contact frame; and the
    progress profiles of the motion [onset, pre-grasp]. clean_root: the clean dataset
    (None = the grounding's meta["clean_root"])."""
    from .replay import _clean
    actions, fps = _clean(Path(clean_root or g.meta["clean_root"]))
    out = {}
    for e in g.episodes:
        T = root_poses_L(actions[e["episode"]], np.asarray(e["start_T_L"], dtype=float),
                         *g.rig.pose_correction)
        k0, k1 = reach_window(T, e)
        rot, trans = progress_profiles(T[k0:k1 + 1])
        out[e["episode"]] = {"reach_idle_s": k0 / fps, "reach_motion_s": (k1 - k0) / fps,
                             "push_s": (int(e["grip_contact_frame"]) - k1) / fps,
                             "reach_rot": rot.tolist(), "reach_trans": trans.tolist()}
    return out


def _sweep_one(args) -> dict:
    """(task dir, embodiment, grounding position, seeds, reach profiles) -> per-run
    results of that style."""
    from .embodiments import get_embodiment
    from .grounding import load_grounding
    from .runner import run_episode
    from .spec import load_task
    task, embodiment, i, seeds, reach = args
    spec = load_task(task)
    g = load_grounding(task, spec, pool=False)
    e = g.episodes[i]
    emb = get_embodiment(embodiment, rig=g.rig)        # the grounding's recording rig
    style = episode_style(e, reach=reach)
    runs = []
    for seed in seeds:
        _, ok, info = run_episode(spec, emb, seed, grounding=g, render=False, style=style)
        runs.append({"seed": seed, "ok": bool(ok), "reason": info["reason"],
                     "max_table_penetration_mm": round(info["max_table_penetration"] * 1e3, 3)})
    return {"episode": e["episode"], "grasp_q_real": e["grasp_q_real"], "runs": runs, "reach": reach}


def sweep(task: Path, seeds: int, embodiment: str = "floating", workers: int = 1) -> list[dict]:
    """Per grounding episode: its style (with its reach profiles) runs on seeds 0..seeds-1."""
    from .spec import load_task
    g = Grounding.from_json(grounding_path(task, load_task(task)))
    reach = reach_profiles(g)
    jobs = [(Path(task), embodiment, i, list(range(seeds)), reach[e["episode"]])
            for i, e in enumerate(g.episodes)]
    if workers <= 1:
        from .pool import limit_process
        limit_process(1)                       # serial: same caps as a worker
        return [_sweep_one(j) for j in jobs]
    from .pool import single_thread_pool
    with single_thread_pool(workers) as pool:
        return pool.map(_sweep_one, jobs, chunksize=1)


def write_pool(task: Path, rows: list[dict], min_success: int, embodiment: str) -> dict:
    """Write STYLE_POOL next to the grounding; returns its provenance."""
    from .spec import load_task
    spec = load_task(task)
    gpath = grounding_path(task, spec)
    seeds = [r["seed"] for r in rows[0]["runs"]]
    n_ok = {r["episode"]: sum(x["ok"] for x in r["runs"]) for r in rows}
    keep = [ep for ep, k in n_ok.items() if k >= min_success]
    low = {r["episode"] for r in rows if r["grasp_q_real"][1] < LOW_DISTAL}
    prov = {
        "what": "grounding episodes (`episode` ids) whose skill style sampling.sample_style uses",
        "command": f"simgen style-pool {Path(task).name} --seeds {len(seeds)} "
                   f"--min-success {min_success} --embodiment {embodiment}",
        "criterion": f"the episode's style (no jitter) succeeds on >= {min_success} of the "
                     f"grounded scenes of seeds {seeds[0]}-{seeds[-1]} ({embodiment})",
        "date": datetime.date.today().isoformat(),
        "grounding_sha256": file_sha256(gpath),
        "spec_hash": spec.spec_hash(),
        "kept": len(keep), "total": len(rows),
        "kept_low_distal": sum(e in low for e in keep), "total_low_distal": len(low),
        "per_style_ok": {str(ep): f"{k}/{len(seeds)}" for ep, k in n_ok.items()},
        "reach_profiles": f"per kept episode: the demo reach's timing (s: idle until the motion "
                          f"onset > {ONSET_DIST} m or {ONSET_ANGLE_DEG} deg, onset -> pre-grasp, "
                          f"pre-grasp -> contact) and its motion's rotation / "
                          f"translation progress at {REACH_KNOTS} evenly spaced normalized times "
                          f"(style_pool.reach_profiles)",
    }
    # the kept styles' reach progress profiles (REACH_KNOTS values each, see reach_profiles)
    reach = {str(r["episode"]): r["reach"] for r in rows if r["episode"] in keep}
    (gpath.parent / STYLE_POOL).write_text(
        json.dumps({"provenance": prov, "episodes": keep, "reach_profiles": reach}, indent=1) + "\n")
    return prov

"""Style-pool sweep: which real demo styles succeed in sim (`simgen style-pool`).

Some real styles fail in sim (e.g. flatter grasps the all-geometry table
clearance lifts above the cube). The sweep runs each grounding episode's style
(no jitter) on the `seeds` grounded scenes (among seeds 0..MATCH_CANDIDATES-1) whose
geometry is nearest its demo's (`sampling.nearest_scenes`): where generation's pairing
(`sampling.nearest_styles`) uses it. It keeps the episodes with at least `min_success`
successes. (Before: the same seeds 0..seeds-1 for every style; on grab_coke_can, 3 of
those 5 scenes had the can on the right, and no left-can style was kept: 0/68 vs 29/68
on matched scenes.) The result, `style_pool.json` next to
the grounding file, is loaded by `grounding.load_grounding`, which checks its
recorded grounding sha256 (error) and spec hash (warning).

Task 10f: each style also gets its demo's own hand path (`demo_paths`, from the
clean dataset of the grounding's `meta["clean_root"]`), warped by the skills, used
by the sweep and stored in the file for the kept styles.
"""
import datetime
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .grounding import STYLE_POOL, Grounding, file_sha256, grounding_path, root_poses_L
from .sampling import episode_style

LOW_DISTAL = 0.3        # rad, real: below = the low-distal grasp mode
PATH_HZ = 15            # demo path sampling rate in the pool file (keeps it a few MB)
# Motion onset of a demo reach: the hand has left its frame-0 pose by more than this
# (position OR rotation). The demos start with the hand ~still (pose noise well below
# these) for a large part of the reach (task-10e report); the warped reach keeps that
# idle with its start correction fully applied (skills module doc).
ONSET_DIST = 0.01        # m
ONSET_ANGLE_DEG = 3.0
# Lift-off (Task 10f fix round 2): the warped carry starts where the demo hand has left
# its contact pose by more than this. Much tighter than the reach onset: the hand must be
# nearly at rest where the warped carry starts (the sim starts it from rest). At 1 cm /
# 3 deg the demo hand already moves at p50 0.18 m/s there; at 3 mm / 1 deg, p50 0.04 m/s.
LIFTOFF_DIST = 0.003     # m
LIFTOFF_ANGLE_DEG = 1.0
# Candidate scenes (seeds 0..MATCH_CANDIDATES-1) the sweep picks each style's nearest
# scenes from. grab_coke_can, 300: the 5 nearest scenes of every one of its 126 styles are
# on the side of its demo (start -> can bearing).
MATCH_CANDIDATES = 300


def reach_end(x: np.ndarray, kc: int, pregrasp_dist: float) -> int:
    """Demo pre-grasp frame: the last frame before the contact frame kc where the hand
    (root position x (N,3)) is still >= pregrasp_dist from its contact-frame position;
    kc if there is none."""
    far = np.nonzero(np.linalg.norm(x[:kc] - x[kc], axis=1) >= pregrasp_dist)[0]
    return int(far[-1]) if len(far) else kc


def motion_onset(T: np.ndarray, dist: float = ONSET_DIST, angle_deg: float = ONSET_ANGLE_DEG) -> int:
    """First frame of poses T (N,4,4) more than `dist` (m) or `angle_deg` away from
    frame 0; the last frame if none."""
    R = Rotation.from_matrix(T[:, :3, :3])
    moved = (np.linalg.norm(T[:, :3, 3] - T[0, :3, 3], axis=1) > dist) | \
        (np.degrees((R[0].inv() * R).magnitude()) > angle_deg)
    return int(np.argmax(moved)) if moved.any() else len(T) - 1


def reach_window(T: np.ndarray, e: dict) -> tuple[int, int]:
    """(motion onset, demo pre-grasp frame) of grounding episode e's reach, T (N,4,4) its
    root poses in L. The reach runs from frame 0 (the origin of the style timing) to
    the pre-grasp frame (`reach_end`); the motion from the onset (`motion_onset`)."""
    k1 = reach_end(T[:, :3, 3], int(e["grip_contact_frame"]), float(e["pregrasp_dist"]))
    return motion_onset(T[:k1 + 1]), k1


def carry_start(T: np.ndarray, kc: int, kr: int) -> int:
    """Demo lift-off (Task 10f fix rounds 1-2): the first frame after the contact frame kc
    where the hand (poses T (N,4,4)) has moved more than LIFTOFF_DIST or turned more than
    LIFTOFF_ANGLE_DEG from its contact pose (`motion_onset` on T[kc:kr + 1]); kc if it
    never does before the release onset kr (the carry then starts at contact)."""
    k = kc + motion_onset(T[kc:kr + 1], LIFTOFF_DIST, LIFTOFF_ANGLE_DEG)
    return k if k < kr else kc


def demo_paths(g: Grounding, clean_root: Path | None = None) -> dict[int, dict]:
    """{episode id: {"t", "pose", "t_onset", "t_pregrasp", "t_contact", "t_liftoff",
    "t_release"}} of every grounding episode (Task 10f, sampling.demo_path): its root
    poses in L (read as grounding / replay read them) at PATH_HZ from frame 0 to its last
    frame, the key frames always included (motion onset and pre-grasp frame of
    `reach_window`, finger contact, lift-off (`carry_start`), release onset); "t": sample
    times (s), "pose": rows (x, y, z, rotvec), rounded to 1e-6. clean_root: the clean
    dataset (None = the grounding's meta["clean_root"])."""
    from .replay import _clean
    actions, fps = _clean(Path(clean_root or g.meta["clean_root"]))
    step = round(fps / PATH_HZ)
    out = {}
    for e in g.episodes:
        T = root_poses_L(actions[e["episode"]], np.asarray(e["start_T_L"], dtype=float),
                         *g.rig.pose_correction)
        k0, k1 = reach_window(T, e)
        kc, kr = int(e["grip_contact_frame"]), int(e["release_frame"])
        kl = carry_start(T, kc, kr)
        ks = sorted(set(range(0, len(T), step)) | {k0, k1, kc, kl, kr, len(T) - 1})
        pose = np.c_[T[ks, :3, 3], Rotation.from_matrix(T[ks, :3, :3]).as_rotvec()]
        out[e["episode"]] = {"t": [k / fps for k in ks], "pose": np.round(pose, 6).tolist(),
                             "t_onset": k0 / fps, "t_pregrasp": k1 / fps,
                             "t_contact": kc / fps, "t_liftoff": kl / fps, "t_release": kr / fps}
    return out


def _sweep_one(args) -> dict:
    """(task dir, embodiment, grounding position, seeds, demo path, spare seeds) -> per-run
    results of that style. With spec.arm_reachable (Task 24) a draw no OpenArm placement
    reaches (or, Task 25, whose reaching placements all collide) is rejected (listed in
    "unreachable" with its cause) and redrawn with the next spare seed (the next nearest
    scenes, see `sweep`; at most len(spares) redraws)."""
    from .embodiments import get_embodiment
    from .grounding import load_grounding
    from .runner import ARM_REJECTS, run_episode
    from .spec import load_task
    task, embodiment, i, seeds, path, spares = args
    spec = load_task(task)
    g = load_grounding(task, spec, pool=False)
    e = g.episodes[i]
    emb = get_embodiment(embodiment, rig=g.rig)        # the grounding's recording rig
    style = episode_style(e, path=path)
    runs, unreachable = [], []
    extra = iter(spares)
    todo = list(seeds)
    while todo:
        seed = todo.pop(0)
        _, ok, info = run_episode(spec, emb, seed, grounding=g, render=False, style=style)
        if info["reason"] in ARM_REJECTS:
            unreachable.append({"seed": seed, "cause": info["reason"], "failure": info["arm_reach"]["failure"]})
            nxt = next(extra, None)
            if nxt is not None:
                todo.append(nxt)
            continue
        runs.append({"seed": seed, "ok": bool(ok), "reason": info["reason"],
                     "max_table_penetration_mm": round(info["max_table_penetration"] * 1e3, 3)})
    return {"episode": e["episode"], "grasp_q_real": e["grasp_q_real"], "runs": runs, "path": path,
            "seeds": list(seeds), "unreachable": unreachable}


def sweep(task: Path, seeds: int, embodiment: str = "floating", workers: int = 1,
          candidates: int = MATCH_CANDIDATES) -> list[dict]:
    """Per grounding episode: its style (with its demo path) runs on the `seeds` scenes of
    seeds 0..candidates-1 nearest its demo's geometry (`nearest_scenes`); the next 2 x seeds
    nearest are its spares (redraws after an arm rejection)."""
    from .grounding import load_grounding
    from .sampling import nearest_scenes, sample_scene
    from .spec import load_task
    spec = load_task(task)
    g = load_grounding(task, spec, pool=False)
    # the scene of a seed is the first draw of its rng (runner.sample_episode)
    scenes = {s: sample_scene(spec, g, np.random.default_rng(s)) for s in range(candidates)}
    paths = demo_paths(g)
    jobs = []
    for i, e in enumerate(g.episodes):
        near = nearest_scenes(e, scenes, spec)
        jobs.append((Path(task), embodiment, i, near[:seeds], paths[e["episode"]],
                     near[seeds:3 * seeds]))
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
    seeds = rows[0].get("seeds") or [r["seed"] for r in rows[0]["runs"]]     # the requested ones
    n_ok = {r["episode"]: sum(x["ok"] for x in r["runs"]) for r in rows}
    unreachable = {str(r["episode"]): r["unreachable"] for r in rows if r.get("unreachable")}
    keep = [ep for ep, k in n_ok.items() if k >= min_success]
    low = {r["episode"] for r in rows if r["grasp_q_real"][1] < LOW_DISTAL}
    prov = {
        "what": "grounding episodes (`episode` ids) whose skill style sampling.sample_style uses",
        "command": f"simgen style-pool {Path(task).name} --seeds {len(seeds)} "
                   f"--min-success {min_success} --embodiment {embodiment}",
        "criterion": f"the episode's style (no jitter) succeeds on >= {min_success} of the "
                     f"{len(seeds)} grounded scenes (among seeds 0-{MATCH_CANDIDATES - 1}) whose "
                     f"geometry is nearest its demo's (sampling.nearest_scenes; per_style_seeds) "
                     f"({embodiment})"
                     + (f"; with the arm_reachable filter, a draw no OpenArm placement reaches (or, with "
                        f"the arm_collision_gate, whose reaching placements all collide) is "
                        f"redrawn with the next nearest scenes (at most {2 * len(seeds)} "
                        f"redraws per style), so the scenes are the first {len(seeds)} reachable ones; "
                        f"per_style_ok = successes / {len(seeds)} requested runs (user decision "
                        f"2026-12-02: a style left with fewer reachable runs is dropped, pool "
                        f"accepted at its kept count)" if unreachable else ""),
        "date": datetime.date.today().isoformat(),
        "grounding_sha256": file_sha256(gpath),
        "spec_hash": spec.spec_hash(),
        "kept": len(keep), "total": len(rows),
        "kept_low_distal": sum(e in low for e in keep), "total_low_distal": len(low),
        "per_style_ok": {str(ep): f"{k}/{len(seeds)}" for ep, k in n_ok.items()},
        "per_style_seeds": {str(r["episode"]): [x["seed"] for x in r["runs"]] for r in rows},
        **({"unreachable_redrawn": {"what": "draws no OpenArm placement reaches (spec arm_reachable; cause "
                                            "unreachable_arm) or whose reaching placements all collide (spec "
                                            "arm_collision_gate; cause arm_collision; "
                                            "arm_reach.py): rejected, redrawn with the next nearest "
                                            "scenes", "per_style": unreachable}}
           if unreachable else {}),
        "demo_paths": f"per kept episode: the demo's root poses in L at {PATH_HZ} Hz from frame 0 "
                      f"to its end (t (s), pose = x y z rotvec), with its key frame times: motion "
                      f"onset (> {ONSET_DIST} m or {ONSET_ANGLE_DEG} deg from frame 0), pre-grasp, "
                      f"contact, lift-off (> {LIFTOFF_DIST} m or {LIFTOFF_ANGLE_DEG} deg from the "
                      f"contact pose; the carry's start), release onset (style_pool.demo_paths)",
    }
    # the kept styles' own hand paths (see demo_paths)
    paths = {str(r["episode"]): r["path"] for r in rows if r["episode"] in keep}
    (gpath.parent / STYLE_POOL).write_text(
        json.dumps({"provenance": prov, "episodes": keep, "demo_paths": paths}, indent=1) + "\n")
    return prov

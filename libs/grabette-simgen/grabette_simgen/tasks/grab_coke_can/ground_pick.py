"""`simgen ground` for a pick-only task (grab_coke_can): no engine change.

Two runtime substitutions, both needed by this dataset (see REPORT.md):
1. events: a demo without a release gets its last frame as the release (below);
2. clean -> orig episode mapping: compared on whole episodes (`match_episodes_exact`).
And one post-step: the can pose is a housing fit (`housing_fit`, below), not the engine's
fingertip midpoint.

The real demos grab the can and lift it; the fingers never open again. The engine's event
detector (grounding.detect_events) needs a release after the grasp, so `simgen ground` rejects
every such episode ("release_before_grasp": the only downward crossing is the opening before
the grasp). This script runs the same extraction with one change: when the real episode has
no release, the release is its last frame (the demo ends holding the can). Every other rule
(threshold, debounce, lost-tracking window, the 80 % gate) is the engine's.

Usage (same arguments as `simgen ground`):
    MUJOCO_GL=cgl python ground_pick.py CLEAN --raw-repo R --orig-root ORIG --task T --out T/grounding.json
"""
import argparse
import functools
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from grabette_simgen import grounding as G
from grabette_simgen.spec import load_task

_detect = G.detect_events

# --- Housing fit (operator decision, 2026-12-03) -------------------------------------------
# The real demos hold the can deep in the Grabette, against the housing, the distal wrapped
# around it. The engine's fallback puts the can at the fingertip midpoint (no `detect:` for
# cylinders), so every sim grasp was a fingertip grasp. Here the can (a vertical cylinder on
# the table) is placed, at the contact-frame hand pose, touching the housing and the distal.
# At the real hold angles the rigid 66 mm can does not fit in the sim gripper (worst
# penetration p50 3.7 mm, REPORT.md): the fit opens the fingers by the smallest offset where
# it does, and records that offset (the sim holds ~0.1 rad less closed than the real hand).
# Parts: CoACD collision hulls of gen_floating_scene. The housing hulls (grip_r) are SELF_HULLS:
# contype 0, they do not collide with the can in sim (open item, REPORT.md).
FIT_PARTS = {"housing": ("grip_r",), "thumb": ("grip_soft_tip_r",),
             "prox": ("proximal_bend_r", "proximal_shell_r", "pivot_bot_r"),
             "dlink": ("distal_r",), "dpad": ("distal_soft_tip",)}
PADS = ("thumb", "dpad")
PAD_FREE = 0.002     # free pad compression (m): the soft pads squeeze, as the real ones
MAX_PEN = 0.0005     # accepted worst penetration beyond PAD_FREE (m)
TOUCH = 0.001        # "touching": housing and distal both within this distance (m)
SPAN, COARSE = 0.08, 0.004   # xy search: +-SPAN around the fingertip estimate, coarse step (m)
# finger offsets tried (rad, real convention), nearest to the real hold angles first
OFFSETS = sorted(((dp, dd) for dp in np.arange(0.0, -0.201, -0.02) for dd in np.arange(0.0, -0.301, -0.03)),
                 key=lambda o: np.hypot(*o))


@functools.lru_cache(maxsize=2)
def _fit_model(scene_xml: str, radius: float, height: float):
    """Floating scene + a non-colliding query cylinder `fit_can`; (model, data, can id,
    {part: geom ids})."""
    import mujoco
    ms = mujoco.MjSpec.from_file(scene_xml)
    ms.worldbody.add_geom(name="fit_can", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                          size=[radius, height / 2, 0.0], contype=0, conaffinity=0)
    m = ms.compile()
    names = [m.geom(i).name for i in range(m.ngeom)]
    parts = {k: [i for i, n in enumerate(names) if any(n.startswith(f"{p}_hull") for p in ps)]
             for k, ps in FIT_PARTS.items()}
    if not all(parts.values()):
        raise ValueError(f"{scene_xml}: missing collision hulls {[k for k, v in parts.items() if not v]}")
    return m, mujoco.MjData(m), m.geom("fit_can").id, parts


def _pose_gripper(m, d, T_L_root, q_real) -> None:
    """Gripper root at T_L_root, fingers at the REAL-convention angles q_real."""
    import mujoco
    from grabette_simgen.writer import real_grip_to_sim
    d.qpos[:] = m.qpos0
    a = m.joint("grabette_freejoint").qposadr[0]
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(T_L_root[:3, :3]).ravel())
    d.qpos[a:a + 3], d.qpos[a + 3:a + 7] = T_L_root[:3, 3], quat
    d.qpos[m.joint("proximal").qposadr[0]], d.qpos[m.joint("distal").qposadr[0]] = \
        real_grip_to_sim(np.asarray(q_real, dtype=float)[None])[0]
    mujoco.mj_kinematics(m, d)


def _score(m, d, can, parts, xy, half_h) -> float:
    """Worst penetration (m, pads minus PAD_FREE) of the can at xy, or inf if it does not
    touch both the housing and the distal (checked first: cheap rejection)."""
    import mujoco
    d.geom_xpos[can] = [xy[0], xy[1], half_h]
    d.geom_xmat[can] = np.eye(3).ravel()
    fr = np.zeros(6)
    dist = lambda k: min(mujoco.mj_geomDistance(m, d, can, g, 0.05, fr) for g in parts[k])
    D = {"housing": dist("housing")}
    if D["housing"] > TOUCH:
        return np.inf
    D["dpad"], D["dlink"] = dist("dpad"), dist("dlink")
    if min(D["dpad"], D["dlink"]) > TOUCH:
        return np.inf
    D["thumb"], D["prox"] = dist("thumb"), dist("prox")
    return max(-v - (PAD_FREE if k in PADS else 0.0) for k, v in D.items())


def fit_xy(T_L_root, q_real, radius, height, xy0, scene_xml):
    """Can xy touching housing and distal with the least worst penetration, gripper at
    T_L_root with fingers at q_real: (x, y, worst penetration m); None if no xy touches both."""
    m, d, can, parts = _fit_model(str(scene_xml), float(radius), float(height))
    _pose_gripper(m, d, np.asarray(T_L_root, dtype=float), q_real)
    best, c = (np.inf, None), np.asarray(xy0, dtype=float)
    for step, span in ((COARSE, SPAN), (COARSE / 4, COARSE), (COARSE / 16, COARSE / 4)):
        if best[1] is not None:
            c = best[1]
        for dx in np.arange(-span, span + 1e-9, step):
            for dy in np.arange(-span, span + 1e-9, step):
                xy = c + (dx, dy)
                w = _score(m, d, can, parts, xy, height / 2)
                if w < best[0]:
                    best = (w, xy)
    return None if best[1] is None else (float(best[1][0]), float(best[1][1]), float(best[0]))


def _contact_pose(e, half_h) -> np.ndarray:
    """Gripper root at the contact frame in L (object pose @ grasp_T_obj)."""
    x, y, yaw = e["object_pose_L"]
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
    T[:3, 3] = [x, y, half_h]
    return T @ np.asarray(e["grasp_T_obj"], dtype=float)


def housing_fit(args):
    """(episode dict, radius, height, scene xml) -> (episode id, fit dict or None): the
    smallest finger opening (OFFSETS) where the can fits against housing and distal."""
    e, radius, height, scene_xml = args
    T = _contact_pose(e, height / 2)
    q = np.asarray(e["grip_traj_real"][-1][1:], dtype=float)     # the demo's squeeze (pick's target)
    for off in OFFSETS:
        r = fit_xy(T, q + off, radius, height, e["object_pose_L"][:2], scene_xml)
        if r is not None and r[2] <= MAX_PEN:
            return e["episode"], {"xy": r[:2], "pen": r[2], "offset": [float(off[0]), float(off[1])]}
    return e["episode"], None


def apply_housing_fit(gr, spec, workers: int) -> None:
    """Replace each episode's fingertip can pose by its housing fit (pool of workers,
    one progress line per episode); episodes without a fit move to `excluded`."""
    from grabette_simgen.pool import single_thread_pool
    ospec = spec.objects[G.grounded_object(spec)[0]]
    jobs = [(e, ospec.radius, ospec.height, str(gr.rig.scene_xml)) for e in gr.episodes]
    fits = {}
    with single_thread_pool(workers) as pool:
        for k, (ep, f) in enumerate(pool.imap_unordered(housing_fit, jobs), 1):
            fits[ep] = f
            print(f"housing fit {k}/{len(jobs)} ep {ep}: " + ("none" if f is None else
                  f"offset {f['offset']} pen {f['pen'] * 1e3:.2f} mm"), flush=True)
    kept = []
    for e in gr.episodes:
        f = fits[e["episode"]]
        if f is None:
            gr.excluded.append({"episode": e["episode"], "orig_episode": e["orig_episode"],
                                "reason": "no_housing_fit"})
            continue
        T = _contact_pose(e, ospec.height / 2)
        e["object_pose_L"] = [f["xy"][0], f["xy"][1], e["object_pose_L"][2]]
        e["object_pose_source"] = "housing_fit"
        e["object_fit_pen_m"] = f["pen"]
        e["grip_fit_offset_real"] = f["offset"]       # sim hold opening vs the real squeeze (rad)
        T_obj = np.eye(4)
        T_obj[:3, :3] = Rotation.from_euler("z", e["object_pose_L"][2]).as_matrix()
        T_obj[:3, 3] = [*f["xy"], ospec.height / 2]
        e["grasp_T_obj"] = G._jsonable(np.linalg.inv(T_obj) @ T)
        kept.append(e)
    gr.episodes = kept
    gr.excluded.sort(key=lambda x: x["episode"])
    gr.meta["object_pose"] = (f"housing fit (tasks/grab_coke_can/ground_pick.py): can against housing "
                              f"and distal, pads {PAD_FREE * 1e3:.0f} mm free, worst pen <= {MAX_PEN * 1e3} mm")


def detect_pick_only(proximal, fps, thr_frac=G.THR_FRAC, debounce_s=G.DEBOUNCE_S, is_lost=None):
    """The engine's detect_events on the episode followed by a synthetic opening: a real
    release is kept; without one, the release is the last real frame."""
    x = np.asarray(proximal, dtype=float).ravel()
    n = len(x)
    pad = max(1, int(np.ceil(debounce_s * fps))) + 1
    xp = np.r_[x, np.full(pad, x.min())]            # fingers fully open after the end
    lp = None if is_lost is None else np.r_[np.asarray(is_lost, dtype=float).ravel(), np.zeros(pad)]
    ev = _detect(xp, fps, thr_frac, debounce_s, is_lost=lp)
    if isinstance(ev, G.Rejection):
        return ev
    return G.Events(ev.grasp, min(ev.release, n - 1), ev.thr)


def match_episodes_exact(cleaned, orig):
    """Original index of each cleaned episode: same length and identical actions (all frames).

    The engine's mapping (convert_to_jointspace.match_episodes) keys on (length, first frame)
    only. Here every episode starts at the re-anchored pose with the fingers at the same
    closed rest angle, so two originals of the same length share that key (clean episode 7)."""
    out = []
    for i, a in enumerate(cleaned):
        a = np.asarray(a, dtype=orig[0].dtype)
        cands = [j for j, o in enumerate(orig) if len(o) == len(a) and np.array_equal(o, a)]
        if len(cands) != 1:
            raise ValueError(f"cleaned episode {i}: {len(cands)} matching original episodes (expected 1)")
        out.append(cands[0])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clean_root", type=Path)
    p.add_argument("--raw-repo", required=True)
    p.add_argument("--orig-root", type=Path, required=True)
    p.add_argument("--task", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    G.detect_events = detect_pick_only               # used by extract_grounding (module global)
    G._cvt().match_episodes = match_episodes_exact   # runtime patch only, the file is untouched
    spec = load_task(a.task)
    gr = G.extract_grounding(a.clean_root, a.raw_repo, a.clean_root.parent, orig_root=a.orig_root,
                             spec=spec, workers=a.workers)
    apply_housing_fit(gr, spec, a.workers)
    off = np.array([e["grip_fit_offset_real"] for e in gr.episodes])
    shift = [np.hypot(*np.subtract(e["object_pose_L"][:2], e["object_pose_fingertip_L"][:2])) * 1e3
             for e in gr.episodes]
    print(f"housing fit: {len(gr.episodes)} fitted, "
          f"{sum(x['reason'] == 'no_housing_fit' for x in gr.excluded)} without fit; offset (rad) "
          f"proximal p50 {np.median(off[:, 0]):.2f}, distal p50 {np.median(off[:, 1]):.2f}; "
          f"|fit - fingertip| xy p50 {np.median(shift):.0f} mm "
          "(the engine summary below still calls these poses 'fingertip fallback')")
    gr.to_json(a.out)
    print(gr.summary())
    print(f"-> {a.out}")
    if gr.kept_fraction < G.MIN_KEPT:
        print(f"FAIL: kept fraction {gr.kept_fraction:.0%} < {G.MIN_KEPT:.0%}")
        sys.exit(1)


if __name__ == "__main__":
    main()

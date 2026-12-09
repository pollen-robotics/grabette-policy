"""Bottle M1 (Task 3, step 5): contact-parameter fit of the two-hand replay.

Grid over cap_frictionloss x cap_damping x pad friction x squeeze_rad, on FIT_N of the replayable
lenient episodes (evenly spaced), in both modes (as recorded / anchored on the cap), each with
the fingers closed (as recorded) and open (the control). Every replay stops at the twist end,
where success is judged (replay_bimanual module doc).

Choice: among the grid points with NO open-finger success (both modes) and an open-finger cap
turn of at most OPEN_MAX_DEG on every episode, the one with the most successes (both modes
summed); ties broken by the larger median transmission (twist-end cap / demo relative turn) in
the anchored mode, then by the larger cap_frictionloss (more breakaway margin).

Conditional on the cap radius: the scene's cap is the model's pad gap / 2 at the recorded twist
angles, 4.2-4.7 mm on day 1 (flagged on every episode, task-2 I3, pending the real cap size /
finger calibration); torque arm, breakaway and friction scale with it, so these parameters hold
for that cap only.

Usage: python fit.py OUT_DIR [--workers 3] [--fused DIR]   (writes OUT_DIR/grid.json, prints the table)
"""
import argparse
import itertools
import json
import os
from pathlib import Path

import numpy as np

FUSED = Path("/home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/sim_data/t35_bottle_fused")
FIT_N = 8
OPEN_MAX_DEG = 5.0
GRID = {
    "cap_frictionloss": [0.02, 0.05, 0.1],
    "cap_damping": [0.002, 0.01],
    "pad_friction": [(1.0, 0.05, 0.001), (1.5, 0.05, 0.001), (2.0, 0.05, 0.001)],
    "squeeze_rad": [0.0, 0.1],
}


def _job(args):
    e, out, params, anchor, fo, fused = args
    from grabette_simgen import replay_bimanual as rb
    r = rb.replay_episode(Path(fused) / f"episode_{e:06d}.parquet", Path(out), anchor_right_on_cap=anchor,
                          fingers_open=fo, params=params, stop_at_twist_end=True)
    keep = ("success", "twist_end_cap_deg", "demo_rel_turn_deg", "transmission", "bottle_tilt_deg",
            "bottle_slide_mm", "reason")
    return {"episode": e, "anchor": anchor, "fingers_open": fo, "params": params, **{k: r.get(k) for k in keep}}


def replayable(eps, fused: Path = FUSED):
    """The episodes estimate_bottle + the build contact check accept (no replay)."""
    import tempfile

    import pandas as pd

    from grabette_simgen import bottle, replay_bimanual as rb
    ok, rejected = [], {}
    p = rb.DEFAULT_PARAMS
    for e in eps:
        try:
            g = bottle.estimate_bottle(pd.read_parquet(fused / f"episode_{e:06d}.parquet"))
            with tempfile.TemporaryDirectory() as tmp:
                bottle.build_bimanual_bottle_scene(g, tmp, cap_frictionloss=p["cap_frictionloss"],
                                                   cap_damping=p["cap_damping"], pad_friction=p["pad_friction"])
            ok.append(e)
        except ValueError as err:
            rejected[e] = str(err).split(" (BottleGeom")[0]
    return ok, rejected


def choose(rows):
    """(best params key, per-point stats) by the rule in the module doc."""
    pts = {}
    for r in rows:
        key = json.dumps(r["params"], sort_keys=True)
        s = pts.setdefault(key, {"params": r["params"], "success": 0, "success_anchor": 0, "success_recorded": 0,
                                 "open_success": 0, "open_max_deg": 0.0, "transmission_anchor": []})
        if r["fingers_open"]:
            s["open_success"] += bool(r["success"])
            if r["twist_end_cap_deg"] is not None:
                s["open_max_deg"] = max(s["open_max_deg"], abs(r["twist_end_cap_deg"]))
        else:
            s["success"] += bool(r["success"])
            s["success_anchor" if r["anchor"] else "success_recorded"] += bool(r["success"])
            if r["anchor"] and r["transmission"] is not None:
                s["transmission_anchor"].append(r["transmission"])
    for s in pts.values():
        s["transmission_anchor"] = float(np.median(s["transmission_anchor"])) if s["transmission_anchor"] else 0.0
    ok = [k for k, s in pts.items() if s["open_success"] == 0 and s["open_max_deg"] <= OPEN_MAX_DEG]
    best = max(ok, key=lambda k: (pts[k]["success"], pts[k]["transmission_anchor"],
                                  pts[k]["params"]["cap_frictionloss"])) if ok else None
    return best, pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--fused", type=Path, default=FUSED)
    a = ap.parse_args()
    from grabette_simgen import replay_bimanual as rb
    from grabette_simgen.pool import single_thread_pool
    from grabette_simgen.replay import evenly_spaced
    os.environ.setdefault("MUJOCO_GL", "egl")
    lenient = rb.lenient_episodes(a.fused)
    ok, rejected = replayable(lenient, a.fused)
    fit_eps = [ok[i] for i in evenly_spaced(len(ok), FIT_N)]
    print(f"lenient {len(lenient)}, replayable {len(ok)}, rejected {rejected}; fit episodes {fit_eps}", flush=True)
    points = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    jobs = [(e, str(a.out / "scenes" / f"{e}_{j}_{int(anc)}{int(fo)}"), p, anc, fo, str(a.fused))
            for j, p in enumerate(points) for e in fit_eps for anc in (False, True) for fo in (False, True)]
    print(f"{len(points)} grid points, {len(jobs)} replays", flush=True)
    with single_thread_pool(a.workers) as pool:
        rows = pool.map(_job, jobs, chunksize=4)
    best, pts = choose(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "grid.json").write_text(json.dumps({"fit_episodes": fit_eps, "lenient": lenient, "rejected": rejected,
                                                 "grid": GRID, "open_max_deg": OPEN_MAX_DEG, "rows": rows,
                                                 "points": pts, "best": best}, indent=1))
    print("frictionloss damping pad_mu squeeze | succ (rec / anch) | open succ, open max deg | anchored transmission")
    for k, s in sorted(pts.items(), key=lambda kv: -kv[1]["success"]):
        p = s["params"]
        print(f"{p['cap_frictionloss']:.3f} {p['cap_damping']:.3f} {p['pad_friction'][0]:.1f} {p['squeeze_rad']:.1f} | "
              f"{s['success']:2d} ({s['success_recorded']} / {s['success_anchor']}) | {s['open_success']}, "
              f"{s['open_max_deg']:.1f} | {s['transmission_anchor']:.2f}{'  <- chosen' if k == best else ''}")
    print("best:", best)


if __name__ == "__main__":
    main()

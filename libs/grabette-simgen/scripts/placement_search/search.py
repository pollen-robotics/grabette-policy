"""OpenArm nominal placement search with driver-aware IK (Task 23 -> PLACEMENTS["t23"] in
grabette_simgen/embodiments/openarm.py; report .superpowers/sdd/2026-11-27-grabette-simgen/task-23-pedestal-report.md).

Uses openarm_gripette_simu/examples/convert_to_jointspace.py `search_nominal` unchanged (coarse grid, then
+-0.05 m / +-15 deg fine grid; score = episodes feasible as-is by Retargeter.chain, then mean feasible
prefix), its workers built by `_init_worker(..., kin_kw=common.kin_kw())` (driver-aware IK), with a wider
coarse box than the converter's default, once per table depth below the shoulder. Prints, per depth, the
best and whether it lies on the coarse / fine box edge.

Workflow (Task 23 command lines; S=libs/grabette-simgen/scripts/placement_search, SD=sim_data, run each as
`uv run --package grabette-simgen python $S/<script> ...`, CPU only):
  1. trajectories.py plan  traj_plan0_130.npz --seeds 0:130
     trajectories.py plan  traj_eye100.npz --seeds-of $SD/pilot_v14_eye100_raw
     trajectories.py dataset traj_v12.npz $SD/pilot_v12_500_graspproj --episodes 100
  2. search.py ns.json traj_plan0_130.npz:5 traj_v12.npz:4 --depths 0.42,0.34,0.50,0.46,0.38
     (search set: every 5th plan, every 4th pilot_v12 episode = 51; ~25 min per depth with 4 workers)
  3. rescore.py local.json --cands cands.json traj_eye100.npz traj_v12.npz   (the per-depth bests, the
     old placement and a local grid around the best, on the full 200 episodes; cands.json = a JSON list of
     [table_below_shoulder, x, y, psi_deg], or use --grid)
  4. topview.py traj_eye100.npz topview.png t19=0.34,0.1375,-0.2,15 t23=0.42,0.05,-0.2875,-11.25 ...
     (needs `--with matplotlib`)
  5. arm replay ceilings: `simgen eval TASK --replay $SD/pilot_v14_eye100_graspproj --episodes 100
     --embodiment openarm --control-frame {oak_l,pose} --placement {t19,t23,t23_table034} --out DIR`
     (nocorr_eval.py: the same with the per-seed placement correction disabled), then
     replay_breakdown.py DIR... for the failure classes.
"""
import argparse
import json
import logging
import os
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from common import CONVERTER_DIR, LIMITS_KW, N_ITER, converter_episode, kin_kw, load_trajectories, shoulder_z

sys.path.insert(0, str(CONVERTER_DIR))
import convert_to_jointspace as cj  # noqa: E402

COARSE = ((-0.15, 0.40, 0.05), (-0.60, 0.10, 0.05), (-75.0, 60.0, 15.0))   # x m, y m, psi deg


def _init(*args):
    os.nice(10)
    cj._init_worker(*args)


def episodes(specs) -> dict:
    """FILE[:K] -> every K-th trajectory of FILE, in the converter's episode form."""
    out = {}
    for s in specs:
        f, _, k = s.partition(":")
        eps = load_trajectories([f])
        for key in list(eps)[::int(k or 1)]:
            out[key] = converter_episode(eps[key])
    return out


def edges(best, scores, coarse=COARSE, fine_half=(0.05, 0.05, 15.0)) -> tuple[list, list]:
    """Axes on which `best` lies on the coarse box edge, and on the fine box edge (around the coarse best)."""
    n_coarse = int(np.prod([round((b - a) / s) + 1 for a, b, s in coarse]))
    cb = max(scores[:n_coarse], key=lambda t: (t[3], t[4]))
    names = ("x", "y", "psi")
    on_box = [names[i] for i, (a, b, _) in enumerate(coarse) if min(abs(best[i] - a), abs(best[i] - b)) < 1e-6]
    on_fine = [names[i] for i in range(3) if abs(abs(best[i] - cb[i]) - fine_half[i]) < 1e-6]
    return on_box, on_fine


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path, help="results json (per depth: best, ok, all scores); appended to")
    p.add_argument("trajs", nargs="+", help="trajectory files, FILE[:K] = every K-th episode")
    p.add_argument("--depths", default="0.42,0.34,0.50,0.46,0.38",
                   help="table depths below the shoulder pitch axis (m), comma separated")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
    eps = episodes(args.trajs)
    sz = shoulder_z()
    res = json.loads(args.out.read_text()) if args.out.exists() else {}
    init = (LIMITS_KW, N_ITER, eps, kin_kw())
    with get_context("spawn").Pool(args.workers, initializer=_init, initargs=init) as pool:
        for tb in (float(v) for v in args.depths.split(",")):
            scores = []
            best, ok = cj.search_nominal(pool, sz - tb, args.workers, coarse_axes=COARSE, scores=scores)
            rows = [[float(q.x), float(q.y), float(q.psi_deg), int(s), float(f)] for q, s, f in scores]
            b = (float(best.x), float(best.y), float(best.psi_deg))
            on_box, on_fine = edges(b, rows)
            res[str(tb)] = {"table_below_shoulder": tb, "x": b[0], "y": b[1], "psi_deg": b[2], "ok": int(ok),
                            "n": len(eps), "box_edge": on_box, "fine_edge": on_fine, "scores": rows}
            print(f"table {tb}: best x {b[0]:.4f} y {b[1]:.4f} psi {b[2]:.2f} -> {ok}/{len(eps)}; "
                  f"coarse box edge {on_box or 'none'}, fine box edge {on_fine or 'none'}", flush=True)
            args.out.write_text(json.dumps(res))


if __name__ == "__main__":
    main()

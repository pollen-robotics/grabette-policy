"""Re-score placement candidates on full trajectory sets with the driver-aware Retargeter (see search.py).

  rescore.py OUT.json TRAJ.npz [TRAJ.npz ...] (--cands CANDS.json | --grid TB X Y PSI)
CANDS.json: [[table_below_shoulder, x, y, psi_deg], ...]; --grid: each axis "v1,v2,..".
Per candidate and episode: Retargeter.chain (early stop) ok / reason / min joint margin / per-joint
margins. Prints candidates ranked by episodes reachable end to end, with the counts reachable with >= 2 deg
margin beyond the 3 deg driver buffer and with >= 0.1 rad, per trajectory file.
"""
import argparse
import contextlib
import io
import itertools
import json
import os
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from common import base_in_L, load_trajectories, retargeter, shoulder_z

_W = {}


def _job(args):
    if not _W:
        os.nice(10)
        _W["rt"], _W["sz"] = retargeter(), shoulder_z()
    key, C, cand = args
    rt = _W["rt"]
    Ts = np.linalg.inv(base_in_L(C[0], cand, _W["sz"])) @ C
    with contextlib.redirect_stdout(io.StringIO()):
        r = rt.chain(Ts, _W["sz"] - cand[0], early_stop=True)
    jm = np.minimum(r.q - rt.q_lo, rt.q_hi - r.q).min(axis=0)          # per joint, over the solved frames
    return key, cand, bool(r.ok), r.reason, float(r.min_joint_margin), [float(v) for v in jm]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("trajs", nargs="+")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--cands", type=Path)
    g.add_argument("--grid", nargs=4, metavar=("TB", "X", "Y", "PSI"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--top", type=int, default=20)
    args = p.parse_args()
    cands = (json.loads(args.cands.read_text()) if args.cands else
             [list(c) for c in itertools.product(*[[float(v) for v in a.split(",")] for a in args.grid])])
    eps = load_trajectories(args.trajs)
    jobs = [(k, C, tuple(c)) for c in cands for k, C in eps.items()]
    with get_context("spawn").Pool(args.workers) as pool:
        res = pool.map(_job, jobs, chunksize=8)
    rows = {}
    for key, cand, ok, reason, margin, jm in res:
        rows.setdefault(json.dumps(cand), []).append({"ep": key, "ok": ok, "reason": reason, "margin": margin,
                                                      "jm": jm})
    summ = []
    for c, R in rows.items():
        by = {}
        for r in R:
            s = r["ep"].split(":")[0]
            by[s] = by.get(s, 0) + int(r["ok"])
        summ.append({"cand": json.loads(c), "n": len(R), "ok": sum(int(r["ok"]) for r in R),
                     "ok_2deg": sum(int(r["ok"] and min(r["jm"]) >= np.radians(2.0)) for r in R),
                     "ok_0.1rad": sum(int(r["ok"] and r["margin"] >= 0.1) for r in R), "by_set": by})
    summ.sort(key=lambda s: (-s["ok"], -s["ok_2deg"]))
    args.out.write_text(json.dumps({"summary": summ, "episodes": rows}))
    for s in summ[:args.top]:
        print(s["cand"], f"ok {s['ok']}/{s['n']}  >=2deg {s['ok_2deg']}  >=0.1rad {s['ok_0.1rad']}", s["by_set"])


if __name__ == "__main__":
    main()

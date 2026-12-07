"""D1 C1 probe 3: does chain_at_base / search depend on the search process's HISTORY?
Per seed s: in process X, query chain_at_base(s) first; in process Y, run searches of all other
seeds first, then chain_at_base(s). Usage: python probe_hist.py TREE"""
import os
import sys

R = os.path.abspath(sys.argv[1])
PKGS = [f"{R}/libs/grabette-simgen", f"{R}/robots/openarm/openarm_gripette_model", f"{R}/robots/openarm/openarm_gripette_simu",
        f"{R}/libs/gripette-core", f"{R}/libs/gripette-sim", f"{R}/robots/openarm/openarm_gripette"]
os.environ["PYTHONPATH"] = ":".join(PKGS)
sys.path[:0] = PKGS + [f"{R}/libs/grabette-simgen/tests"]
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
from test_arm_reach import _traj  # noqa: E402

from grabette_simgen.arm_reach import SearchProcess  # noqa: E402

SEEDS = (0, 5, 11, 55)
sp = SearchProcess()
try:
    bases = {s: sp.search(_traj(s)) for s in SEEDS}
finally:
    sp.close()
bases = {s: r for s, r in bases.items() if r.feasible}
q = lambda c: np.asarray(c.q)  # noqa: E731
for s, r in bases.items():
    x = SearchProcess()
    try:
        a = x.chain_at_base(_traj(s)[:1], r.T_L_base, r.placement[0])
    finally:
        x.close()
    y = SearchProcess()
    try:
        for o in SEEDS:
            if o != s:
                y.search(_traj(o))
                y.chain_at_base(_traj(o)[:1], bases.get(o, r).T_L_base, r.placement[0])
        b = y.chain_at_base(_traj(s)[:1], r.T_L_base, r.placement[0])
    finally:
        y.close()
    print(f"{os.path.basename(R)} seed {s}: fresh vs after history: max |dq| {float(np.abs(q(a) - q(b)).max()):.3g}",
          flush=True)

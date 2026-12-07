"""D1 C1 bisection probe: env-padding sensitivity of a fresh SearchProcess, on an extracted tree.
Usage: python probe.py TREE [pads...]   (PYTHONPATH of parent AND search processes -> TREE)"""
import os
import sys

R = os.path.abspath(sys.argv[1])
PADS = [int(p) for p in sys.argv[2:]] or [0, 1, 37]
PKGS = [f"{R}/libs/grabette-simgen", f"{R}/robots/openarm/openarm_gripette_model", f"{R}/robots/openarm/openarm_gripette_simu",
        f"{R}/libs/gripette-core", f"{R}/libs/gripette-sim", f"{R}/robots/openarm/openarm_gripette"]
os.environ["PYTHONPATH"] = ":".join(PKGS)
sys.path[:0] = PKGS + [f"{R}/libs/grabette-simgen/tests"]
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import grabette_simgen  # noqa: E402
import openarm_gripette_model  # noqa: E402

assert grabette_simgen.__file__.startswith(R) and openarm_gripette_model.__file__.startswith(R)
from test_arm_reach import _traj  # noqa: E402

from grabette_simgen.arm_reach import SearchProcess  # noqa: E402

SEEDS = (7, 55, 0, 5, 11)
ref = None
for pad in PADS:
    os.environ.pop("D1REVIEW_PAD", None)
    if pad:
        os.environ["D1REVIEW_PAD"] = "x" * pad
    sp = SearchProcess()
    try:
        r = {s: sp.search(_traj(s)) for s in SEEDS}
        starts = {s: sp.chain_at_base(_traj(s)[:1], r[s].T_L_base, r[s].placement[0]) for s in SEEDS if r[s].feasible}
    finally:
        sp.close()
    key = ({s: (x.placement, x.min_joint_margin, x.n_chains) for s, x in r.items()},
           {s: np.asarray(c.q).tobytes() for s, c in starts.items()})
    if ref is None:
        ref = key
    diff = [s for s in SEEDS if key[0][s] != ref[0][s]]
    dstart = [s for s in starts if key[1][s] != ref[1].get(s)]
    print(f"{os.path.basename(R)} pad {pad}: searches differing from first: {diff}; start chains differing: {dstart}; "
          + "; ".join(f"{s}: {x.placement} m={x.min_joint_margin:.6g}" for s, x in r.items()), flush=True)

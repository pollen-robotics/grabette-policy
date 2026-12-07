"""D1 C1 bisection probe 2: shift the search process's context by keeping K extra pipes open in the
parent (fd numbers in the child's argv change: '5 8' vs '11 14' ...). Usage: python probe_fd.py TREE"""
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

SEEDS = (7, 55, 0, 5, 11)
ref = None
for k in (0, 1, 2, 3, 6, 40):
    extra = [os.pipe() for _ in range(k)]
    sp = SearchProcess()
    try:
        r = {s: sp.search(_traj(s)) for s in SEEDS}
        starts = {s: sp.chain_at_base(_traj(s)[:1], r[s].T_L_base, r[s].placement[0]) for s in SEEDS if r[s].feasible}
        argv = sp.proc.args[3:5]
    finally:
        sp.close()
        for a, b in extra:
            os.close(a)
            os.close(b)
    key = ({s: (x.placement, x.min_joint_margin, x.n_chains) for s, x in r.items()},
           {s: np.asarray(c.q).tobytes() for s, c in starts.items()})
    if ref is None:
        ref = key
    diff = [s for s in SEEDS if key[0][s] != ref[0][s]]
    dstart = [s for s in starts if key[1][s] != ref[1].get(s)]
    print(f"{os.path.basename(R)} extra fds {k} argv {argv}: searches differing: {diff}; starts differing: {dstart}; "
          + "; ".join(f"{s}: {x.placement} m={x.min_joint_margin:.6g}" for s, x in r.items()), flush=True)

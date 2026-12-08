"""T29 probe C: search + start chain per seed, every package imported from an extracted TREE
(parent and the search process, via PYTHONPATH). Prints one digest line per seed; compare the
output of two trees at different install paths. Usage: python probe_path.py TREE"""
import hashlib
import os
import sys

R = os.path.abspath(sys.argv[1])
PKGS = [f"{R}/libs/grabette-simgen", f"{R}/robots/openarm/openarm_gripette_model", f"{R}/robots/openarm/openarm_gripette_simu",
        f"{R}/libs/gripette-core", f"{R}/libs/gripette-sim", f"{R}/robots/openarm/openarm_gripette"]
os.environ["PYTHONPATH"] = ":".join(PKGS)
sys.path[:0] = PKGS + [f"{R}/libs/grabette-simgen/tests"]
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np  # noqa: E402
import grabette_simgen  # noqa: E402
import openarm_gripette_model  # noqa: E402

assert grabette_simgen.__file__.startswith(R) and openarm_gripette_model.__file__.startswith(R)
from test_arm_reach import _traj  # noqa: E402

from grabette_simgen.arm_reach import SearchProcess  # noqa: E402

SEEDS = (0, 5, 7, 11, 55, 64)
sp = SearchProcess()
try:
    for s in SEEDS:
        C = _traj(s)
        r = sp.search(C)
        h = hashlib.sha1(repr((r.feasible, r.placement, r.min_joint_margin, r.n_chains, r.stage)).encode())
        if r.feasible:
            c = sp.chain_at_base(C, r.T_L_base, r.placement[0])
            h.update(np.asarray(c.q).tobytes())
            qs = f"start q0 {np.asarray(c.q)[0].round(4).tolist()}"
        else:
            qs = "infeasible"
        print(f"seed {s}: digest {h.hexdigest()[:10]} placement {r.placement} margin {r.min_joint_margin!r} "
              f"n {r.n_chains} {qs}", flush=True)
finally:
    sp.close()

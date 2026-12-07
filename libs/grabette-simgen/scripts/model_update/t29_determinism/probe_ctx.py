"""T29 probe D: one fresh process = one context. Imports the eval stack (as `simgen eval`), builds
ONE Kinematics as simeval_openarm does, prints its placo task order and a digest of fixed IK
answers. Run it several times with PYTHONHASHSEED varied / fixed. Usage: python probe_ctx.py"""
import hashlib
import os
import sys

import numpy as np


def fd1_to(path):
    sys.stdout.flush()
    saved = os.dup(1)
    f = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    os.dup2(f, 1)
    os.close(f)
    return saved


def fd1_back(saved):
    os.dup2(saved, 1)
    os.close(saved)


saved = fd1_to(os.devnull)
import grabette_simgen.simeval_openarm  # noqa: E402,F401  (the eval stack's imports)
from grabette_simgen.arm_reach import IK_ORIENTATION_WEIGHT, IK_POSITION_WEIGHT  # noqa: E402
from openarm_gripette_simu.kinematics import Kinematics  # noqa: E402
kin = Kinematics(position_weight=IK_POSITION_WEIGHT, orientation_weight=IK_ORIENTATION_WEIGHT)
fd1_back(saved)
p = os.path.join(os.environ.get("T29_TMP", "/tmp"), f"dump_{os.getpid()}.txt")
saved = fd1_to(p)
kin.solver.dump_status()
fd1_back(saved)
with open(p) as f:
    order = tuple(ln.split("* ", 1)[1].split(" [")[0] for ln in f if ln.startswith("  * ") and "[" in ln)
os.remove(p)
Q = np.random.default_rng(0).uniform(-0.6, 0.6, size=(15, 7))
out = [kin.inverse(kin.forward(q), np.zeros(7), n_iter=20) for q in Q]
print("order", order, "digest", hashlib.sha1(np.asarray(out).tobytes()).hexdigest()[:10], flush=True)

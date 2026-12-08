"""T29 probe B: per Kinematics build in ONE process (heap perturbed between builds), the order of
placo's soft tasks (KinematicsSolver::dump_status iterates the std::set<Task*>, i.e. pointer
order) and the digest of fixed IK answers. Usage: python probe_order.py [K]
If the digest is a function of the task order, the order is the cause."""
import collections
import hashlib
import os
import sys
import tempfile

import numpy as np

K = int(sys.argv[1]) if len(sys.argv) > 1 else 30


def fd1_to(path):
    """Redirect the C++ stdout (fd 1) to path; returns the saved fd."""
    sys.stdout.flush()
    saved = os.dup(1)
    f = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    os.dup2(f, 1)
    os.close(f)
    return saved


def fd1_back(saved):
    os.dup2(saved, 1)
    os.close(saved)


tmp = tempfile.mkdtemp()
saved = fd1_to(os.devnull)
from grabette_simgen.arm_reach import driver_kinematics_kw  # noqa: E402
from openarm_gripette_simu.kinematics import Kinematics  # noqa: E402
kw = driver_kinematics_kw()
fd1_back(saved)

rng = np.random.default_rng(0)
Q = rng.uniform(-0.6, 0.6, size=(15, 7))
keep = []
rows = []
for k in range(K):
    keep.append([bytearray(600 + 97 * k + 13 * j) for j in range(k % 7 + 1)])
    saved = fd1_to(os.devnull)
    kin = Kinematics(**kw)
    fd1_back(saved)
    p = os.path.join(tmp, f"dump{k}.txt")
    saved = fd1_to(p)
    kin.solver.dump_status()
    fd1_back(saved)
    with open(p) as f:
        order = tuple(ln.split("* ", 1)[1].split(" [")[0] for ln in f if ln.startswith("  * ") and "[" in ln)
    targets = [kin.forward(q) for q in Q]
    out = [kin.inverse(T, np.zeros(7), n_iter=20) for T in targets]
    rows.append((order, hashlib.sha1(np.asarray(out).tobytes()).hexdigest()[:10]))
    keep.append(kin)
by = collections.defaultdict(collections.Counter)
for order, dig in rows:
    by[order][dig] += 1
print(f"{K} builds; distinct answer sets: {len(set(d for _, d in rows))}; distinct task orders: {len(by)}")
for order, c in by.items():
    print(" order", order, "-> digests", dict(c))

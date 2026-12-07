"""T29 fix check: K Kinematics builds in one process, heap perturbed; solver builds per Kinematics,
final task order, digest of fixed IK answers. Usage: python probe_fixed.py [K]"""
import collections
import hashlib
import os
import sys

import numpy as np

null = os.open(os.devnull, os.O_WRONLY)
saved = os.dup(2)
os.dup2(null, 2)                     # placo's collision warnings
from gripette_core import kinematics as gk  # noqa: E402
from grabette_simgen.arm_reach import driver_kinematics_kw  # noqa: E402
from openarm_gripette_simu.kinematics import Kinematics  # noqa: E402

K = int(sys.argv[1]) if len(sys.argv) > 1 else 30
kw = driver_kinematics_kw()
calls = []
orig = gk.Kinematics._make_solver


def counting(self, *a, **k):
    calls[-1] += 1
    return orig(self, *a, **k)


gk.Kinematics._make_solver = counting
Q = np.random.default_rng(0).uniform(-0.6, 0.6, size=(15, 7))
keep, rows = [], []
for k in range(K):
    keep.append([bytearray(600 + 97 * k + 13 * j) for j in range(k % 7 + 1)])
    calls.append(0)
    kin = Kinematics(**kw)
    order = tuple(gk.solver_task_order(kin.solver))
    out = [kin.inverse(kin.forward(q), np.zeros(7), n_iter=20) for q in Q]
    rows.append((order, hashlib.sha1(np.asarray(out).tobytes()).hexdigest()[:10]))
    keep.append(kin)
os.dup2(saved, 2)
print(f"{K} builds; solver builds per Kinematics: {dict(collections.Counter(calls))}; max {max(calls)}")
print("orders:", dict(collections.Counter(o for o, _ in rows)))
print("digests:", dict(collections.Counter(d for _, d in rows)))

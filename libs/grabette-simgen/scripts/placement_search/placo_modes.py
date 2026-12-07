"""Task 24 review C1 root cause: N driver-aware Kinematics built one after another in ONE process, each
answering the same 15 IK queries from the same seeds; prints how many distinct answer sets (hash -> count)
the objects give (round 1: 5 sets over 30 objects). usage: placo_modes.py base N"""
import contextlib
import hashlib
import io
import os
import sys
from collections import Counter

os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np  # noqa: E402

from grabette_simgen.arm_reach import driver_kinematics_kw  # noqa: E402
from openarm_gripette_simu.kinematics import Kinematics  # noqa: E402

variant = sys.argv[1]
rng = np.random.default_rng(0)
targets = []
with contextlib.redirect_stdout(io.StringIO()):
    k0 = Kinematics(**driver_kinematics_kw())
for _ in range(15):
    qt = rng.uniform(-0.8, 0.8, 7)
    qt[3] = abs(qt[3]) + 0.3
    T = k0.forward(qt)
    T[:3, 3] += rng.normal(0, 0.05, 3)
    targets.append(T)
print("tasks_count", k0.solver.tasks_count)
keep = []
hashes = Counter()
for i in range(int(sys.argv[2])):
    with contextlib.redirect_stdout(io.StringIO()):
        kin = Kinematics(**driver_kinematics_kw())
    keep.append(kin)                               # keep alive: new objects at new addresses
    junk = [np.empty(rng.integers(10, 5000)) for _ in range(rng.integers(1, 20))]
    keep.append(junk)
    q0 = kin.robot.state.q.copy()
    out = []
    for T in targets:
        kin.robot.state.q = q0.copy()
        out.append(kin.inverse(T, current_joint_positions=np.zeros(7), n_iter=300))
    hashes[hashlib.sha1(np.array(out).tobytes()).hexdigest()[:8]] += 1
print(variant, dict(hashes))

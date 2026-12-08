"""Time of one _make_solver + solver_task_order (the retry unit), OpenArm."""
import os
import time

os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
from gripette_core import kinematics as gk  # noqa: E402
from openarm_gripette_simu.kinematics import Kinematics  # noqa: E402

kin = Kinematics(position_weight=100.0, orientation_weight=10.0)
T = kin.robot.get_T_world_frame(kin.spec.camera_frame)
keep = []
t = time.perf_counter()
for _ in range(200):
    s = kin._make_solver(kin.spec, kin.spec.camera_frame, T, 100.0, 10.0)
    gk.solver_task_order(s[0])
    keep.append(s)
print(f"per retry: {(time.perf_counter() - t) / 200 * 1e3:.2f} ms")

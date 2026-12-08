"""Review: in this fresh process, build K Kinematics (OpenArm, or reBot with argv[2]=rebot);
print solver builds per Kinematics, or the exception."""
import os
import sys

null = os.open(os.devnull, os.O_WRONLY)
os.dup2(null, 2)
from gripette_core import kinematics as gk  # noqa: E402

K = int(sys.argv[1])
arm = sys.argv[2] if len(sys.argv) > 2 else "openarm"
calls = []
orig = gk.Kinematics._make_solver


def counting(self, *a, **k):
    calls[-1] += 1
    return orig(self, *a, **k)


gk.Kinematics._make_solver = counting
keep = []
for _ in range(K):
    calls.append(0)
    try:
        if arm == "rebot":
            from rebot_gripette.spec import REBOT_SPEC
            keep.append(gk.Kinematics(REBOT_SPEC))
        else:
            from openarm_gripette_simu.kinematics import Kinematics
            keep.append(Kinematics(position_weight=100.0, orientation_weight=10.0))
    except Exception as e:  # noqa: BLE001
        print("RESULT", arm, "EXC", type(e).__name__, str(e)[:200], "calls", calls, flush=True)
        sys.exit(0)
print("RESULT", arm, "calls", calls, "order", gk.solver_task_order(keep[-1].solver), flush=True)

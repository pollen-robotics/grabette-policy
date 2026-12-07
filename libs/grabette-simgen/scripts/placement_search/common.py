"""Shared helpers of the OpenArm placement search scripts (Task 23, see search.py for the workflow).

Driver-aware retargeting: openarm_gripette_simu's Retargeter on a Kinematics whose IK limits are the
driver's RIGHT_DEFAULT_JOINTS_LIMITS shrunk by 3 deg (wrist roll also within ROLL_IK_LIMIT 37 deg,
`driver_ik_limits`), the real server's IK weights 100 / 10, and retarget.Limits with qstep_max 0.30 rad
per 10 Hz frame (3 rad/s, stricter than the driver's 8 deg / 20 ms = 7 rad/s).

Trajectories (trajectories.py) are .npz files {seed: (N, 4, 4)}: the arm control frame (oak_l) in the
episode's level frame L, at 10 Hz from the record start.
"""
import contextlib
import io
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

STRIDE = 3                    # 30 fps record -> 10 Hz
LIMITS_KW = {"qstep_max": 0.30}   # rad per 10 Hz frame
N_ITER = 20                   # IK iterations per warm-started frame
DRIVER_MARGIN_DEG = 3.0
TASK = Path(__file__).resolve().parents[2] / "grabette_simgen" / "tasks" / "red_cube_green_tray"
CONVERTER_DIR = (Path(__file__).resolve().parents[4] / "robots" / "openarm" / "openarm_gripette_simu"
                 / "examples")


def kin_kw() -> dict:
    """Kinematics kwargs of the driver-aware IK."""
    from openarm_gripette.config_openarm7_follower import RIGHT_DEFAULT_JOINTS_LIMITS as LIM
    from openarm_gripette_simu.kinematics import driver_ik_limits
    drv = [LIM[f"joint_{i}"] for i in range(1, 8)]          # ArmSpec order = joint_1..joint_7
    return {"joint_limits": driver_ik_limits(drv, margin_deg=DRIVER_MARGIN_DEG),
            "position_weight": 100.0, "orientation_weight": 10.0}


def retargeter():
    """Driver-aware Retargeter (as convert_to_jointspace._init_worker builds it with kin_kw)."""
    from dataclasses import replace

    from openarm_gripette_simu.kinematics import Kinematics
    from openarm_gripette_simu.retarget import Limits, Retargeter, load_retarget_model
    with contextlib.redirect_stdout(io.StringIO()):
        return Retargeter(Kinematics(**kin_kw()), load_retarget_model(), replace(Limits(), **LIMITS_KW),
                          n_iter=N_ITER)


def shoulder_z() -> float:
    """Height of the shoulder pitch axis in the robot base frame."""
    import mujoco
    from openarm_gripette_simu.kinematics import ARM_JOINT_NAMES
    from openarm_gripette_simu.retarget import load_retarget_model
    with contextlib.redirect_stdout(io.StringIO()):
        m = load_retarget_model()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    return float(d.xanchor[m.joint(ARM_JOINT_NAMES[0]).id][2])


def base_in_L(C0: np.ndarray, cand, sz: float) -> np.ndarray:
    """(4,4) robot base in L of an episode whose anchor control frame is C0 = T_L_C0, for a candidate
    (table_below_shoulder, x, y, psi_deg) (the eval's placement, embodiments/openarm.py)."""
    from openarm_gripette_simu.retarget import Placement, world_poses
    tb, x, y, psi = cand
    nrm = C0[:3, :3].T @ np.array([0.0, 0.0, 1.0])
    T_B_C0 = world_poses(np.zeros((1, 3)), np.eye(3)[None], nrm, float(C0[2, 3]),
                         Placement(sz - tb, x, y, psi))[0]
    return C0 @ np.linalg.inv(T_B_C0)


def load_trajectories(paths) -> dict:
    """{"<file stem>:<seed>": (N,4,4)} of trajectory files (stem prefix `traj_` dropped)."""
    eps = {}
    for f in paths:
        z = np.load(f)
        for k in z.files:
            eps[f"{Path(f).stem.removeprefix('traj_')}:{k}"] = z[k]
    return eps


def converter_episode(C: np.ndarray) -> dict:
    """A trajectory in convert_to_jointspace's episode form {t, R, n, h0}: motion relative to the frame-0
    control frame, table normal in that frame, its height above the table."""
    rel = np.linalg.inv(C[0]) @ C
    return {"t": rel[:, :3, 3], "R": rel[:, :3, :3],
            "n": C[0][:3, :3].T @ np.array([0.0, 0.0, 1.0]), "h0": float(C[0][2, 3])}

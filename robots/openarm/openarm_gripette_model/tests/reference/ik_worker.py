"""IK part of the snapshot, run in its own minimal interpreter (see snapshot.py).

Placo's IK (300 QP iterations) amplifies ULP-level differences of its process
environment to ~1e-11..1e-10 rad, with model and code unchanged: an earlier
Kinematics instance that solved IK in the same process, and the set of
libraries / env already loaded (mujoco+EGL setup, etc.) both shift it. This
worker keeps the environment minimal and fixed: a fresh interpreter, numpy +
the repo's kinematics only, one Kinematics instance.

    python ik_worker.py ORIENTATION_WEIGHT IN_TARGETS.npy IN_SEED.npy OUT.npz
"""

import sys

import numpy as np

from openarm_gripette_simu import kinematics as K


def main():
    ow, q_targets, seed, out = (float(sys.argv[1]), np.load(sys.argv[2]),
                                np.load(sys.argv[3]), sys.argv[4])
    res = {}
    ik_frames = {"control": K.CONTROL_FRAME, "gripper": K.GRIPPER_FRAME,
                 "camera": K.CAMERA_FRAME}
    kin = K.Kinematics(orientation_weight=ow)
    for tag, frame in ik_frames.items():
        targets = np.stack([kin.forward(q, frame=frame) for q in q_targets])
        sols = np.stack([kin.inverse(T, current_joint_positions=seed, n_iter=300, frame=frame)
                         for T in targets])
        res[f"{tag}/target"] = targets
        res[f"{tag}/solution"] = sols
        res[f"{tag}/reached"] = np.stack([kin.forward(q, frame=frame) for q in sols])
    np.savez(out, **res)


if __name__ == "__main__":
    main()

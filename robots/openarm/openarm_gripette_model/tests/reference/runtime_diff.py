"""Runtime wrapper path, for the old-vs-new gate (gate.py): the code the
snapshot does not exercise. Renderer stubbed (no GL context, no rendering).

  * the eval server as `python -m openarm_gripette_simu` builds it on
    table_grasp.xml: init, a seeded reset_episode_random (in-process IK +
    collision check), 600 steps of arm + finger commands, GripperServicer
    motor positions/loads, a reset_arm mimic teleport, camera and actuators;
  * the OpenArm class on the free-floating Grabette scene (its own camera);
  * the reBot default scene: camera, actuators, 300 steps.

Outputs are keyed by ROLE (not by model name), so old and new trees compare
directly. Works on the pre-rename tree too (older signatures handled).

    python runtime_diff.py OUT.npz      # code taken from sys.path / PYTHONPATH
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES",
                      "/usr/share/glvnd/egl_vendor.d/10_nvidia.json")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402


class _NoRenderer:
    def __init__(self, *a, **k):
        pass


def main():
    out_path = sys.argv[1]
    mujoco.Renderer = _NoRenderer          # before any Simulation is built
    import gripette_sim.simulation as gss
    gss.Simulation.render_camera = lambda self, out_size=None: np.zeros((2, 2, 3), np.uint8)

    from gripette_sim.gripper_service import GripperServicer
    from openarm_gripette_simu.server import SimulationServer
    from openarm_gripette_simu.simulation import Simulation
    from rebot_gripette_simu.simulation import Simulation as ReBot
    import openarm_gripette_simu

    scenes = Path(openarm_gripette_simu.__file__).resolve().parents[1] / "scenes"
    out = {}

    def cam(sim, tag):
        cid = sim._cam_id
        out[f"{tag}/cam_id"] = np.array([cid])
        out[f"{tag}/cam_pos"] = sim.model.cam_pos[cid].copy()
        out[f"{tag}/cam_quat"] = sim.model.cam_quat[cid].copy()
        out[f"{tag}/cam_body"] = np.array([sim.model.cam_bodyid[cid]])
        out[f"{tag}/act_ids"] = np.array([sim._actuator_ids[n] for n in sim.actuator_names])

    # 1. Eval server.
    srv = SimulationServer(scene_xml=str(scenes / "table_grasp.xml"),
                           initial_arm_joints=[1.0, 0.0, 0.0, 0.5, 0.0, 0.3, 1.5])
    sim = srv._sim
    cam(sim, "server")
    out["server/qpos_init"] = sim.data.qpos.copy()
    srv._rng = np.random.default_rng(0)
    out["server/reset_episode"] = np.array(srv.reset_episode_random() or [np.nan])
    # The reset ran placo IK IN this (busy) process: its result carries the
    # ~1e-12 process-context noise (see gate.py), so it is compared with a
    # tolerance (key prefix "ik_"). Everything after restarts from a FIXED
    # arm pose, so physics, servicer and teleport compare bit-for-bit.
    out["ik_server/qpos_reset"] = sim.data.qpos.copy()
    sim.reset_arm(np.array([0.9, 0.05, -0.05, 0.6, 0.1, 0.2, 1.4]))
    out["server/qpos_fixed_start"] = sim.data.qpos.copy()
    gs = GripperServicer(sim, srv, srv._lock, 0.0)
    q_arm = sim.get_arm_positions()
    fingers = sim.actuator_names[-2:]
    traj, motor = [], []
    for k in range(600):
        sim.set_arm_commands(q_arm + 0.2 * np.sin(0.01 * k))
        if k > 300:
            sim.set_joint_commands(np.array([1.0, 1.2]), fingers)
        sim.step()
        if k % 20 == 0:
            traj.append(sim.data.qpos.copy())
            motor.append([*gs._get_motor_positions(), *gs._get_motor_loads()])
    out["server/traj"] = np.array(traj)
    out["server/motor"] = np.array(motor)
    sim.reset_arm(np.array([0.2, 0.1, -0.1, 1.0, 0.2, -0.3, 0.4]))   # mimic teleport
    out["server/qpos_teleport"] = sim.data.qpos.copy()

    # 2. OpenArm class on the free-floating Grabette scene (its own camera).
    try:
        g = Simulation(scene_xml=str(scenes / "grabette_grasp.xml"),
                       camera_name="gripette_cam")
    except TypeError:                      # pre-#42 signature
        g = Simulation(scene_xml=str(scenes / "grabette_grasp.xml"))
    out["grabette/cam_id"] = np.array([g._cam_id])
    out["grabette/cam_pos"] = g.model.cam_pos[g._cam_id].copy()

    # 3. reBot, default scene.
    r = ReBot()
    cam(r, "rebot")
    for k in range(300):
        r.set_joint_commands(0.2 * np.sin(0.01 * k) * np.ones(len(r.actuator_names)))
        r.step()
    out["rebot/qpos"] = r.data.qpos.copy()

    np.savez(out_path, **out)


if __name__ == "__main__":
    main()

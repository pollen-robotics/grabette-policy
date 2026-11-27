"""Floating Gripette: the gripper alone, driven through a mocap weld (as collect_grasp_dataset.py).

Scene: openarm_gripette_simu/scenes/grabette_grasp.xml. Its `grabette_root` body
frame IS oak_l; it has a freejoint and is welded (identity relpose) to the mocap
body `grabette_mocap`. Moving the mocap drags the gripper under physics, so
contacts push back on it. The two finger joints are driven by the scene's own
compliant position actuators.
"""
from pathlib import Path
from typing import Callable

import mujoco
import numpy as np

import openarm_gripette_simu

from ..episode import EpisodeRecord
from ..sampling import SceneSample
from ..skills import Plan
from .base import ModelSimulation

SCENE = (Path(openarm_gripette_simu.__file__).resolve().parent.parent
         / "scenes" / "grabette_grasp.xml")
# Top face of the scene's tabletop geom (body z 0 + geom z 0.34 + half-height 0.01).
TABLE_TOP_Z = 0.35
FPS = 30
IMG_SIZE = (960, 720)            # (width, height), the real Grabette stream


class FloatingGripette:
    name = "floating"
    base_scene = SCENE
    strip_bodies = ("table", "red_cube")
    gripper_root_body = "grabette_root"
    # Collision geoms of the two soft tips; unnamed in the XML, named by edit_spec.
    finger_tip_geoms = ("grip_soft_tip_r_collision", "distal_soft_tip_collision")

    def __init__(self):
        self._T_wL: np.ndarray | None = None     # set by reset()

    # --- scene ------------------------------------------------------------
    def edit_spec(self, ms: mujoco.MjSpec) -> None:
        """Name the finger-tip collision geoms (meshes grip_soft_tip_r / distal_soft_tip)."""
        for name in self.finger_tip_geoms:
            mesh = name.removesuffix("_collision")
            hits = [g for g in ms.geoms if g.meshname == mesh and g.contype != 0]
            if len(hits) != 1:
                raise ValueError(f"expected one collision geom on mesh '{mesh}', got {len(hits)}")
            hits[0].name = name

    def T_world_L(self, scene: SceneSample | None) -> np.ndarray:
        """L at the world origin, its z = 0 at the scene's table-top height."""
        T = np.eye(4)
        T[2, 3] = TABLE_TOP_Z
        return T

    def start_T_world(self, scene: SceneSample) -> np.ndarray:
        return self.T_world_L(scene) @ scene.start_T_L

    def make_sim(self, model: mujoco.MjModel) -> ModelSimulation:
        return ModelSimulation(model, arm_joint_names=[])

    # --- run --------------------------------------------------------------
    def reset(self, sim: ModelSimulation, scene: SceneSample) -> None:
        """Fresh state; gripper (mocap AND freejoint, so the weld does not yank) at the start pose, open."""
        m, d = sim.model, sim.data
        mujoco.mj_resetData(m, d)
        self._T_wL = self.T_world_L(scene)
        pos, quat = _pos_quat(self.start_T_world(scene))
        mid = int(m.body("grabette_mocap").mocapid[0])
        d.mocap_pos[mid], d.mocap_quat[mid] = pos, quat
        adr = m.joint("grabette_freejoint").qposadr[0]
        d.qpos[adr:adr + 3], d.qpos[adr + 3:adr + 7] = pos, quat
        sim.reset_joints(np.zeros(2))            # fingers open, ctrl = 0, qvel = 0, mj_forward

    def execute(self, sim: ModelSimulation, plan: Plan,
                record_cb: Callable[[int, ModelSimulation], None] | None = None, *,
                render: bool = True) -> EpisodeRecord:
        """Drive the mocap along `plan` at 30 fps and record every frame.

        Frame k is recorded after the command for t = k/30 was applied and
        simulated for one tick (frame 0 = the reset state, no stepping).
        Gripper: "open" -> 0, "close" -> each joint's closed limit (the
        compliant actuator caps the force, the object stops the fingers),
        "hold" -> keep the previous command.
        """
        if self._T_wL is None:
            raise RuntimeError("FloatingGripette.execute: call reset() first")
        m, d = sim.model, sim.data
        T_wL = self._T_wL
        mid = int(m.body("grabette_mocap").mocapid[0])
        root = m.body("grabette_root").id
        closed = np.array([m.joint("proximal").range[0], m.joint("distal").range[1]])
        substeps = round((1.0 / FPS) / m.opt.timestep)
        n = int(round(plan.duration * FPS)) + 1

        cmd = np.zeros(2)
        T_w, g_q, images = [], [], []
        for k in range(n):
            T_L, grip = plan.sample(k / FPS)
            d.mocap_pos[mid], d.mocap_quat[mid] = _pos_quat(T_wL @ T_L)
            if grip == "open":
                cmd = np.zeros(2)
            elif grip == "close":
                cmd = closed.copy()
            sim.set_joint_commands(cmd)
            if k > 0:
                for _ in range(substeps):
                    sim.step()
            mujoco.mj_forward(m, d)             # kinematics of the current state
            T = np.eye(4)
            T[:3, :3] = d.xmat[root].reshape(3, 3)
            T[:3, 3] = d.xpos[root]
            T_w.append(T)
            g_q.append(sim.get_joint_positions())
            if render:
                images.append(sim.render_camera(out_size=IMG_SIZE))
            if record_cb is not None:
                record_cb(k, sim)

        T_w = np.stack(T_w)
        return EpisodeRecord(
            T_world_oak=T_w,
            T_L_oak=np.linalg.inv(T_wL) @ T_w,
            grip_q=np.stack(g_q),
            images=images,
            arm_q=None,
            fps=FPS,
            meta={"embodiment": self.name, "substeps": substeps},
        )


def _pos_quat(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(4,4) -> (pos (3,), MuJoCo quat (w, x, y, z))."""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(T[:3, :3], dtype=float).ravel())
    return T[:3, 3].copy(), q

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
from gripette_sim.simulation import Simulation

from ..episode import EpisodeRecord
from ..sampling import SceneSample
from ..skills import Plan
from ..writer import sim_grip_to_real

SCENE = (Path(openarm_gripette_simu.__file__).resolve().parent.parent
         / "scenes" / "grabette_grasp.xml")
# Top face of the scene's tabletop geom (body z 0 + geom z 0.34 + half-height 0.01).
TABLE_TOP_Z = 0.35
FPS = 30
IMG_SIZE = (960, 720)            # (width, height), the real Grabette stream

# Gripper actuation, mirroring the real Gripette servos (see the tuning sweep in
# the task-6 report). The scene's finger actuators are stiff position servos
# (kp=120, no force limit): a step command to the closed limit would apply
# ~190 N.m and can fling a 15 g cube. Two fixes, both outside the scene XML:
# * GRIP_TORQUE_CAP: actuator forcerange (N.m) set by `edit_spec`, the sim
#   analog of the servo torque limit. The fingers stop where the object blocks
#   them and squeeze with at most this torque.
# * CLOSE_RAMP_S: a "close" command is interpolated from the current command to
#   the close target over this time (a servo's finite speed), so the fingers
#   meet the object slowly instead of slamming into it.
# The close target is the skill's demo finger angles (Waypoint.close_q_real),
# not the joint limit. In sim the pad collision hulls are ~2 mm proud of the
# fingertip sites on each side (hull gap 21 mm at the demo angles vs a 25 mm
# cube), so the finger is stopped by the cube short of the target and squeezes
# at the cap. Values retuned for this fingertip pinch (task-8b report, seeds
# 0-19, solves / pinch-at-hold): cap 0.5 -> 3/20 (not_lifted), 0.8 -> 20/20 but
# the pinch is lost at the hold on 19/20 (too weak a squeeze), 1.2 / 1.6 / 2.0 /
# 3.0 -> 20/20 and pinch 20/20; ramp 0.2 / 0.4 / 0.8 s all 20/20 at 1.2-2.0.
# Mid-plateau: 1.6 N.m, 0.4 s. Per joint because MuJoCo applies the distal
# actuator's reaction to the proximal link: a dict keeps the two tunable
# separately (equal values work).
GRIP_TORQUE_CAP = {"proximal": 1.6, "distal": 1.6}
CLOSE_RAMP_S = 0.4
# "open" is ramped too: a step to 0 slams the proximal into its open limit and
# overshoots it by ~20 mrad (real proximal < 0, outside the real data range).
OPEN_RAMP_S = 0.4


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
        """Name the finger-tip collision geoms (meshes grip_soft_tip_r / distal_soft_tip)
        and cap the finger actuators' torque at GRIP_TORQUE_CAP."""
        for name in self.finger_tip_geoms:
            mesh = name.removesuffix("_collision")
            hits = [g for g in ms.geoms if g.meshname == mesh and g.contype != 0]
            if len(hits) != 1:
                raise ValueError(f"expected one collision geom on mesh '{mesh}', got {len(hits)}")
            hits[0].name = name
        for act, cap in GRIP_TORQUE_CAP.items():
            a = ms.actuator(act)
            a.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
            a.forcerange = [-cap, cap]

    def T_world_L(self, scene: SceneSample | None) -> np.ndarray:
        """L at the world origin, its z = 0 at the scene's table-top height."""
        T = np.eye(4)
        T[2, 3] = TABLE_TOP_Z
        return T

    def start_T_world(self, scene: SceneSample) -> np.ndarray:
        return self.T_world_L(scene) @ scene.start_T_L

    def make_sim(self, model: mujoco.MjModel) -> Simulation:
        return Simulation.from_model(model, arm_joint_names=[])

    # --- run --------------------------------------------------------------
    def reset(self, sim: Simulation, scene: SceneSample) -> None:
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

    def execute(self, sim: Simulation, plan: Plan,
                record_cb: Callable[[int, Simulation], None] | None = None, *,
                render: bool = True) -> EpisodeRecord:
        """Drive the mocap along `plan` at 30 fps and record every frame.

        Frame k is recorded after the command for t = k/30 was applied and
        simulated for one tick (frame 0 = the reset state, no stepping).
        Gripper: "close" -> ramp from the current command to the waypoint's
        `close_q_real` (mapped to sim; the joint limits if None) over
        CLOSE_RAMP_S (the torque cap limits the squeeze, the object stops the
        fingers); "open" -> ramp from the current command to 0 over
        OPEN_RAMP_S; "hold" -> keep the previous grip (a ramp in progress
        continues). A repeated "open" / "close" does not restart its ramp.
        """
        if self._T_wL is None:
            raise RuntimeError("FloatingGripette.execute: call reset() first")
        m, d = sim.model, sim.data
        T_wL = self._T_wL
        mid = int(m.body("grabette_mocap").mocapid[0])
        root = m.body("grabette_root").id
        limits = np.array([m.joint("proximal").range[0], m.joint("distal").range[1]])
        substeps = round((1.0 / FPS) / m.opt.timestep)
        n = int(round(plan.duration * FPS)) + 1

        cmd, mode = np.zeros(2), "open"         # reset state: open, command 0
        ramp_from, ramp_to, ramp_t0, ramp_s = cmd, cmd, 0.0, 1.0
        T_w, g_q, images = [], [], []
        for k in range(n):
            t = k / FPS
            T_L, grip = plan.sample(t)
            d.mocap_pos[mid], d.mocap_quat[mid] = _pos_quat(T_wL @ T_L)
            if grip in ("open", "close") and grip != mode:     # start a new ramp
                mode, ramp_from, ramp_t0 = grip, cmd.copy(), t
                if grip == "open":
                    ramp_to, ramp_s = np.zeros(2), OPEN_RAMP_S
                else:
                    q = plan.close_q_real(t)      # the skill's target (real), else the limits
                    ramp_to = limits if q is None else sim_grip_to_real(np.asarray(q)[None])[0]
                    ramp_s = CLOSE_RAMP_S
            s = min(1.0, (t - ramp_t0) / ramp_s)
            cmd = ramp_from + s * (ramp_to - ramp_from)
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

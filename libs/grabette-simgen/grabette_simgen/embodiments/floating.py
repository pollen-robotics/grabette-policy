"""Floating Gripette: the gripper alone, driven through a mocap weld (as collect_grasp_dataset.py).

Scene: the rig's floating scene (`rig.Rig.scene_xml`; default rig = Orbbec
dcam_left, simgen's generated assets/grabette_right_dcam_left; OAK rig =
openarm_gripette_simu/scenes/grabette_grasp.xml). Its `grabette_root` body
frame IS the rig's pose frame; it has a freejoint and is welded (identity
relpose) to the mocap body `grabette_mocap`. Moving the mocap drags the gripper
under physics, so contacts push back on it. The two finger joints are driven by
the scene's own compliant position actuators. The wrist camera renders through
the rig's RPi calibration (gripette_sim FisheyeCamera(calib=...)).

Every pose it takes (scene.start_T_L, plan waypoints) and records is the ROOT's;
the dataset pose frame differs from it by the rig's pose-origin correction
(`rig.Rig.pose_correction`), applied only at the data boundaries: grounding
(dataset -> root) and the writer (root -> dataset), from `record.meta`.
"""
from typing import Callable

import mujoco
import numpy as np
from gripette_sim.camera import FisheyeCamera
from gripette_sim.simulation import Simulation

from .. import names
from ..episode import EpisodeRecord
from ..rig import Rig, default_rig
from ..sampling import SceneSample
from ..skills import Plan
from ..writer import real_grip_to_sim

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
GRIP_TORQUE_CAP = {names.PROXIMAL: 1.6, names.DISTAL: 1.6}
CLOSE_RAMP_S = 0.4
# "open" is ramped too: a step to 0 slams the proximal into its open limit and
# overshoots it by ~20 mrad (real proximal < 0, outside the real data range).
# Task 10a had raised it to 0.6 s to mask this open-limit overshoot (17.5 mrad at
# 0.4 s with the regrounded styles). Task 10c puts it back to 0.4 s as briefed
# (task-10c report): solves unchanged (seed0 1000: 18/20, 2000: 20/20 at both 0.4
# and 0.6 s), and the open overshoot at the release is back, max 21.5 mrad (0.6 s:
# 5.2 mrad).
OPEN_RAMP_S = 0.4
# "track" grip mode (Task 10c): the fingers are commanded the plan's per-waypoint
# real angles (Waypoint.q_real, mapped to sim) with no ramp, through the same
# torque-capped position actuators. Those actuators lag their command, so the
# command at t is the angle the plan wants at t + TRACK_LEAD_S: ONE global
# constant for this embodiment, measured with `simgen track-lead` (replay.
# measure_track_lead): free fingers (no object, started at the first real angles)
# replay the real finger traces of 20 evenly spaced red-cube episodes with no lead;
# the lead is the shift s minimizing RMS(achieved(t) - commanded(t - s)) over 0-200 ms
# in 1/120 s steps. Result: 58.3 ms for both joints (task-10c report).
TRACK_LEAD_S = 0.058

# Wrist camera vs the gripper's own geometry (Task 11d). The camera's optical centre lies INSIDE
# its module mesh (arducam_fisheye; first surface 3 mm away), which MuJoCo used to hide only by
# its near clipping plane, znear x extent = 20.7 mm in a generated scene. That plane also cut the
# white housing shell (grip_shell_r, 11.8 mm from the lens at the nominal mount) and showed its
# inside and the navy Orbbec behind it in the bottom-left corner of every wrist image, where the
# real frames show the white housing (task-11d report). Now the module is hidden from the render
# (HIDDEN_GEOM_GROUP: not among the drawn groups 0-2; physics and the clearance check do not use
# geom groups) and the near plane is WRIST_NEAR_M, below the closest housing surface over the
# whole camera jitter range (test_wrist_view).
CAMERA_MODULE_MESH = "arducam_fisheye"
HIDDEN_GEOM_GROUP = 5
WRIST_NEAR_M = 0.005


def _pose_frame_tag_or_none(rig: Rig) -> str | None:
    """The rig's pose-frame tag (rig.pose_frame_tag), None when it is unknown or only assumed: the
    writer then leaves the dataset untagged (never guessed)."""
    from ..rig import pose_frame_tag
    try:
        return pose_frame_tag(rig)
    except ValueError:
        return None


class FloatingGripette:
    name = "floating"
    fps = FPS                    # control / record rate (replay checks the dataset's against it)
    strip_bodies = ("table", "red_cube")
    gripper_root_body = "grabette_root"
    # Collision geoms of the two soft tips (thumb, finger): each pad is a set of CoACD convex
    # hulls named <mesh>_hull0, _hull1, ... by gen_floating_scene (Task 22; scene.tip_geoms).
    finger_tip_geoms = ("grip_soft_tip_r_hull", "distal_soft_tip_hull")

    def __init__(self, rig: Rig | None = None):
        self.rig = default_rig() if rig is None else rig
        self.base_scene = self.rig.scene_xml
        self.track_lead_s = TRACK_LEAD_S         # an attribute only so the lead can be measured
        self._T_wL: np.ndarray | None = None     # set by reset()

    # --- scene ------------------------------------------------------------
    def edit_spec(self, ms: mujoco.MjSpec) -> None:
        """Cap the finger actuators' torque at GRIP_TORQUE_CAP and hide the wrist camera's own
        module from the render (CAMERA_MODULE_MESH -> HIDDEN_GEOM_GROUP)."""
        module = [g for g in ms.geoms if g.meshname == CAMERA_MODULE_MESH]
        if len(module) != 1:
            raise ValueError(f"expected one geom on mesh '{CAMERA_MODULE_MESH}', got {len(module)}")
        module[0].group = HIDDEN_GEOM_GROUP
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

    def make_sim(self, model: mujoco.MjModel, look: dict | None = None) -> Simulation:
        """Simulation over `model`, its wrist camera remapped with the rig's intrinsics.
        Simulation builds the default FisheyeCamera; it is swapped here (same
        1296x972 pinhole size, so its renderer stays valid) instead of changing
        Simulation's signature.
        With a from_demos `look` (RandomizationSample.look), `render_camera` is the
        full-frame fisheye instead (fisheye.py: the whole KB8 frame at IMG_SIZE, the set's
        vignette x tone gain), built at its first call (none for render=False runs).
        The near clipping plane is set to WRIST_NEAR_M (MuJoCo's is znear x the scene extent)."""
        model.vis.map.znear = WRIST_NEAR_M / model.stat.extent
        sim = Simulation.from_model(model, arm_joint_names=[], gripper_joint_names=list(names.GRIPPER_JOINTS),
                                    camera_name=names.WRIST_CAMERA)
        fish = FisheyeCamera(calib=self.rig.intrinsics)
        if (fish.pinhole_width, fish.pinhole_height) != (sim._fisheye.pinhole_width,
                                                         sim._fisheye.pinhole_height):
            raise ValueError("rig intrinsics size differs from the sim renderer's")
        sim._fisheye = fish
        if look is not None:
            from ..fisheye import install
            from ..realism import LENS_BLUR_PX, camera_gain
            cam = self.rig.camera(*IMG_SIZE)
            install(sim, cam, *IMG_SIZE, gain=lambda: camera_gain(look["root"], look["vignette_set"],
                                                                  tuple(look["tone"]), cam, *IMG_SIZE),
                    blur_px=LENS_BLUR_PX)
        return sim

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
        OPEN_RAMP_S; "track" -> command `plan.track_q_real(t + track_lead_s)`
        (mapped to sim), no ramp; "hold" -> keep the previous grip (a ramp in
        progress continues, after "track" the last command stays). A repeated
        "open" / "close" does not restart its ramp.
        """
        if self._T_wL is None:
            raise RuntimeError("FloatingGripette.execute: call reset() first")
        m, d = sim.model, sim.data
        T_wL = self._T_wL
        mid = int(m.body("grabette_mocap").mocapid[0])
        root = m.body("grabette_root").id
        limits = np.array([m.joint(names.PROXIMAL).range[0], m.joint(names.DISTAL).range[1]])
        substeps = round((1.0 / FPS) / m.opt.timestep)
        n = int(round(plan.duration * FPS)) + 1

        cmd, mode = np.zeros(2), "open"         # reset state: open, command 0
        ramp_from, ramp_to, ramp_t0, ramp_s = cmd, cmd, 0.0, 1.0
        T_w, g_q, images = [], [], []
        for k in range(n):
            t = k / FPS
            T_L, grip = plan.sample(t)
            d.mocap_pos[mid], d.mocap_quat[mid] = _pos_quat(T_wL @ T_L)
            if grip == "track":                  # real angles, led by the actuator lag
                mode = "track"
                cmd = real_grip_to_sim(plan.track_q_real(t + self.track_lead_s)[None])[0]
            elif grip in ("open", "close") and grip != mode:   # start a new ramp
                mode, ramp_from, ramp_t0 = grip, cmd.copy(), t
                if grip == "open":
                    ramp_to, ramp_s = np.zeros(2), OPEN_RAMP_S
                else:
                    q = plan.close_q_real(t)      # the skill's target (real), else the limits
                    ramp_to = limits if q is None else real_grip_to_sim(np.asarray(q)[None])[0]
                    ramp_s = CLOSE_RAMP_S
            if mode != "track":                   # ramps; "hold" after "track" keeps cmd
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
            T_world_root=T_w,
            T_L_root=np.linalg.inv(T_wL) @ T_w,
            grip_q=np.stack(g_q),
            images=images,
            arm_q=None,
            fps=FPS,
            # T_*_root are the scene root's (URDF dcam_left) poses; the writer moves them
            # into the dataset pose frame by this correction (frames.pose_from_root)
            meta={"embodiment": self.name, "substeps": substeps, "pose_frame": self.rig.pose_frame,
                  "pose_frame_tag": _pose_frame_tag_or_none(self.rig),
                  "pose_origin_offset_m": self.rig.pose_origin_offset_m,
                  "pose_origin_rotvec_deg": self.rig.pose_origin_rotvec_deg},
        )


def _pos_quat(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(4,4) -> (pos (3,), MuJoCo quat (w, x, y, z))."""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(T[:3, :3], dtype=float).ravel())
    return T[:3, 3].copy(), q

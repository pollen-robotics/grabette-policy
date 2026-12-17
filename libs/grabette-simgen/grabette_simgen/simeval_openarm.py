"""Closed-loop evaluation on the OpenArm + Gripette (Task 19, `simgen eval --embodiment openarm`).

Same seeds, scenes, looks, lights, distractors, wrist render, observation encoding, gripper
decode + eval servo model, success predicates and scoring as the floating eval (simeval.py);
the gripper is carried by the arm (embodiments/openarm.py: placement, frames) and driven
through the REAL ROBOT's control path:

* client (evaluate.py, sync): each action becomes a body-local delta of the pose frame,
  T(a_{k-1})^-1 T(a_k), i.e. what grabette_chunkrel.ChunkRelativeDeltas emits within a chunk
  (the chunk's reference cancels; across a re-plan the reference is the last COMMANDED pose,
  so the first delta of a chunk is its first offset, as after ChunkRelativeDeltas.reset). One
  SendCartesianDelta per 30 Hz frame, rotation as grabette_chunkrel.rotvec_to_r6d. A rejected
  delta is lost (the client's cursor has moved on, as in evaluate.py); a "frozen" reply ends
  the episode (evaluate.py aborts it): reason `arm_frozen`.
* the frame the delta drives: the real stack's CONTROL_FRAME, P since #42 (the kinematics serves
  P; `control_frame="control"`). The policy's deltas are of the dataset's pose frame, the rig's:
  moved to P by the one per-rig constant (rig.P_in_pose_frame: identity for dcam_left, whose pose
  frame is P; cad_oak_l -> P for oak_l), dC = T_P_rig dP T_rig_P. Before, CONTROL_FRAME was
  the OAK-era `oak_l` and a "pose" mode moved the deltas to P on the arm (X d X^-1); both
  former values ("oak_l", "pose") are accepted as deprecated aliases of "control" (a warning):
  they now drive the same frame.
* server: gripette_core.arm_service.ArmServicer itself (the class grpc_server_real runs), with
  grpc_server_real's defaults: Placo IK of OPENARM_SPEC limited to the driver's joint limits
  minus 3 deg (kinematics.driver_ik_limits, as the demos' placement search) with position /
  orientation weights 100 / 10, 500 iterations seeded from the last commanded joints; the
  target-lead guard at 80 mm, the IK-jump watchdog (15 deg, latch after 2), the collision gate
  (ArmCollisionGate.as_joint_gate, 10 mm, self + base; NOT the table, whose height the real server
  does not know: an arm link reaching the table is reported, not prevented; a refused command is
  rolled back and the arm holds, counted as rejects["gate"]; refused without a break for
  GATE_LATCH_S the server latches and the episode ends: reason `arm_blocked`), re-sync of the integrator to
  FK(IK). Its interpolation thread is stopped and its body (interp_mode: exp, alpha 0.3, by
  default; the real server's default is ff2) run here at 50 Hz of SIM time.
* driver (openarm_gripette.OpenArm7Follower.send_action): every interpolator command is
  clipped to RIGHT_DEFAULT_JOINTS_LIMITS (wrist roll +-40 deg) and then to +-8 deg from the
  present position (max_relative_target), then MuJoCo's joint position actuators (the arm
  model's kp 500, dampratio 1) track it under physics.

Arm-specific per-episode diagnostics (`arm` in the episode json): server rejections by kind,
the integrator's divergence from the ideal integrated command (IK compromise / rejections:
unreachable), joint limits (IK limit active, driver clip), arm (non-gripper) link contacts
with the table / objects / distractors, pedestal clearance; tracking of the control frame vs
the integrator target (dynamics) and of the pose frame vs the policy's command.

Collision gate (Task 25, openarm_gripette_simu.collision_gate, on the MEASURED arm and finger
joints after every frame; the table plane at the placement's table height): frames closer than
GATE_MARGIN by kind (self / body / table), the closest gap and pair, recorded and NOT terminating
(like the gripper-table contact). The arm model's physics does not collide the robot's own links
with each other (robot.xml collision class: contype 2, conaffinity 1), so a self- or base
collision would pass through: when a self / body pair actually interpenetrates (hull distance
< 0, confirmed on the exact meshes: ArmCollisionGate.mesh_distance), the episode ends with
reason `arm_collision` (the real arm would have hit itself). The server's gate (above) refuses
such commands before they are sent; what can still collide is the measured arm going past the
accepted targets (tracking, interpolation).
"""
import contextlib
import io
import logging

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from . import names
from .embodiments.floating import FPS, IMG_SIZE
from .embodiments.openarm import ROBOT_ROOT_BODY, control_in_world
from .frames import pose_from_root, pose_to_T
from .predicates import evaluate_success
from .randomize import jitter_intrinsics
from .runner import (GRIP_NOISE_RAD, LEAD_TRIM_S, LIFT_CHECK_H, MAX_TABLE_PENETRATION, MAX_TRACK_ROT_DEG,
                     REST_V, TABLETOP_GEOM, UNREACHABLE_ARM, _gripper_mesh_verts, plan_episode, sample_episode)
from .scene import build_scene
from .simeval import (ANCHOR_POSE, EVAL_FINGER_SPEED_RAD_S, EVAL_GRIP_CAP_NM, INVALID_STARTS,
                      OBS_NOISE_STREAM, SUCCESS_HOLD_S, SimEvalEnv, _rot_deg, grip_command_real,
                      grip_state, resize_like_dataset, world_from_action)

# grpc_server_real.py CLI defaults (the real OpenArm server)
IK_POSITION_WEIGHT, IK_ORIENTATION_WEIGHT = 100.0, 10.0
INTERP_HZ, INTERP_ALPHA = 50.0, 0.3
MAX_IK_JUMP_DEG, MAX_IK_JUMP_VIOLATIONS, MAX_TARGET_LEAD_MM = 15.0, 2, 80.0
MAX_RELATIVE_TARGET_DEG = 8.0
GATE_LATCH_S = 1.0           # --collision_gate_latch_s: gate refusals for 1 s -> latch ("arm_blocked")
# grpc_server_real's default --arm_joint_map: ArmSpec order -> driver motor names
DRIVER_JOINTS = ("joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "joint_7")
# "unreachable": the integrator left the ideal command by more than the retargeting's pose
# tolerances (retarget.Limits pos_tol / rot_tol_deg)
UNREACHABLE_MM, UNREACHABLE_DEG = 10.0, 5.0
GATE_GAP_CAP = 0.02           # m: gaps measured up to this (the gate refuses below its margin)
IK_LIMIT_EPS = 1e-3          # rad: a commanded joint this close to its IK limit is "at the limit"
FINGERS = list(names.GRIPPER_JOINTS)
# --control-frame: the real stack's control frame (= P since #42); the pre-#42 values are
# deprecated aliases that now drive the same frame (warned once per env)
CONTROL_FRAMES = ("control",)
DEPRECATED_CONTROL_FRAMES = {
    "oak_l": "the pre-#42 control frame name; the control frame is P now",
    "pose": "'pose' moved the deltas to P on the arm; the control frame IS P now",
}


def resolve_control_frame(value: str, warn: bool = True) -> str:
    """"control" for "control" and the deprecated aliases (with a logged warning unless the caller
    already warned, `warn=False`); else ValueError."""
    if value in DEPRECATED_CONTROL_FRAMES:
        if warn:
            logging.getLogger(__name__).warning(
            f"control_frame {value!r} is deprecated ({DEPRECATED_CONTROL_FRAMES[value]}): using 'control'")
        return "control"
    if value not in CONTROL_FRAMES:
        raise ValueError(f"control_frame must be one of {CONTROL_FRAMES + tuple(DEPRECATED_CONTROL_FRAMES)}, "
                         f"got {value!r}")
    return value
# arm flags that make a failed episode "kinematic" (OpenArmEvalEnv.arm_flags)
KINEMATIC_FLAGS = {"frozen", "blocked", "rejected", "unreachable", "driver_clip", "arm_contact", "pedestal", "arm_collision"}

class SimArm:
    """gripette_core ArmInterface over the MuJoCo arm, with the real driver's command clips
    (OpenArm7Follower.send_action: joint limits, then max_relative_target vs present)."""

    def __init__(self, sim):
        from openarm_gripette.config_openarm7_follower import RIGHT_DEFAULT_JOINTS_LIMITS as LIM
        self.sim = sim
        self.lo = np.radians([LIM[j][0] for j in DRIVER_JOINTS])
        self.hi = np.radians([LIM[j][1] for j in DRIVER_JOINTS])
        self.max_rel = np.radians(MAX_RELATIVE_TARGET_DEG)
        self.limit_clips = np.zeros(7, int)      # interpolator ticks clipped, per joint
        self.rel_clips = np.zeros(7, int)

    def get_positions(self) -> np.ndarray:
        return self.sim.get_arm_positions()

    def send_command_rad(self, q) -> None:
        q = np.asarray(q, dtype=float)
        c = np.clip(q, self.lo, self.hi)
        self.limit_clips += np.abs(c - q) > 1e-9
        present = self.get_positions()
        s = np.clip(c, present - self.max_rel, present + self.max_rel)
        self.rel_clips += np.abs(s - c) > np.radians(1e-4)
        self.sim.set_arm_commands(s)

    def set_torque(self, enable: bool) -> None:
        pass


def _T(R, p) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def body_delta(prev_pose6, pose6) -> np.ndarray:
    """(4,4) body-local delta T(prev)^-1 T(pose) between two re-anchored poses (6,): what
    grabette_chunkrel.ChunkRelativeDeltas.step emits for consecutive actions of a chunk."""
    p, q = np.asarray(prev_pose6, float), np.asarray(pose6, float)
    return np.linalg.inv(pose_to_T(p[:3], p[3:6])) @ pose_to_T(q[:3], q[3:6])


def delta_request(dT: np.ndarray):
    """A (4,4) body-local delta as evaluate.py sends it: arm_pb2.CartesianDelta(dx, dy, dz,
    dr6d = grabette_chunkrel.rotvec_to_r6d)."""
    from gripette_core.proto import arm_pb2
    from grabette_chunkrel.chunk_relative import rotvec_to_r6d
    rv = Rotation.from_matrix(dT[:3, :3]).as_rotvec()
    return arm_pb2.CartesianDelta(dx=float(dT[0, 3]), dy=float(dT[1, 3]), dz=float(dT[2, 3]),
                                  dr6d=[float(v) for v in rotvec_to_r6d(rv)])


class OpenArmEvalEnv(SimEvalEnv):
    """The OpenArm + Gripette in a generated scene, stepped one action per frame (30 Hz)."""

    def __init__(self, spec, emb, grounding, contract, render: bool = True, start: str = "rest",
                 control_frame: str = "control", stored_placements: dict | None = None,
                 interp_mode: str = "exp"):
        """interp_mode: the server's joint interpolator (gripette_core.arm_service.INTERP_MODES;
        recorded in the episode stats; grpc_server_real's default is "ff2"). start: as SimEvalEnv ("rest": the scene's start pose; "record": the generated
        record's frame 0, from the plan). control_frame: "control" (the real stack's control
        frame = P; "oak_l" / "pose": deprecated aliases, see the module doc). stored_placements: {seed:
        ArmReach json} (a replayed dataset's meta/simgen.json "arm_placement"): per_episode
        uses these instead of searching again (placo IK differs in the last bits between
        processes, which can change the search's answer)."""
        super().__init__(spec, emb, grounding, contract, render=render, start=start)
        self.stored_placements = dict(stored_placements or {})
        self.reach_source = None
        self.control_frame = resolve_control_frame(control_frame)
        self.interp_mode = interp_mode
        self._T_P_rig = np.linalg.inv(emb.T_rig_P)           # the rig's pose frame in P (rig.P_in_pose_frame)
        with contextlib.redirect_stdout(io.StringIO()):
            from openarm_gripette.config_openarm7_follower import RIGHT_DEFAULT_JOINTS_LIMITS as LIM
            from openarm_gripette_simu.kinematics import ARM_JOINT_NAMES, Kinematics, driver_ik_limits
            # grpc_server_real: IK limited to the driver's limits (the ones SimArm clips to)
            self._kin = Kinematics(position_weight=IK_POSITION_WEIGHT,
                                   orientation_weight=IK_ORIENTATION_WEIGHT,
                                   joint_limits=driver_ik_limits([LIM[j] for j in DRIVER_JOINTS]))
        pm = self._kin.robot.model
        idx = [self._kin.robot.get_joint_offset(n) for n in ARM_JOINT_NAMES]
        self._q_lo = np.array([pm.lowerPositionLimit[i] for i in idx])
        self._q_hi = np.array([pm.upperPositionLimit[i] for i in idx])
        self._R_jit = emb.camera_jitter_rotation()
        logging.getLogger("gripette_core.arm_service").setLevel(logging.CRITICAL)
        self.invalid_start = None
        from openarm_gripette_simu.collision_gate import GATE_MARGIN, SETPOINT_SLACK, ArmCollisionGate
        self._gate = ArmCollisionGate(detect=GATE_GAP_CAP)    # per-frame check, measured joints (Task 25)
        self._srv_gate = ArmCollisionGate()                   # the server's joint_gate (grpc_server_real: no table)
        self._srv_setpoint_gate = ArmCollisionGate(margin=GATE_MARGIN - SETPOINT_SLACK)      # and its setpoint_gate

    # --- episode ---------------------------------------------------------------
    def reset(self, seed: int, third_person: bool = False) -> dict | None:
        """Seed's scene (as generate / the floating eval), the arm placed and settled at the
        start for LEAD_TRIM_S, the server in its post-Reset state; returns the frame-0 obs, or
        None when no placement reaches the start (invalid_start = "start_infeasible") or, with
        the per-episode placement (Task 24: searched on the seed's planned episode, as
        generation does), no placement reaches that episode ("unreachable_arm")."""
        self.close()
        scene, rand, style = sample_episode(self.spec, self.g, seed, self.rig)
        self.seed, self.invalid_start = seed, None
        per_episode = getattr(self.emb, "per_episode", False)
        plan = (plan_episode(self.spec, scene, style, self.rig.scene_xml)
                if self.start == "record" or per_episode else None)
        T_L_P0 = self._record_anchor(plan) if self.start == "record" else None
        reach = None
        self.reach_source = None
        if per_episode:                      # Task 24: the arm placed where this seed's plan is reachable
            from .arm_reach import ArmReach, episode_reach
            if seed in self.stored_placements:      # the generation's own search of this episode
                reach, self.reach_source = ArmReach.from_json(self.stored_placements[seed]), "dataset"
            else:
                reach, self.reach_source = episode_reach(plan, self.rig, gate=self.spec.arm_collision_gate), "search"
        pl = self.placement = self.emb.place(scene, T_L_P0, **({"reach": reach} if per_episode else {}))
        self._init_counters()
        if not pl.feasible:
            self.invalid_start = UNREACHABLE_ARM if reach is not None and not reach.feasible else "start_infeasible"
            return None
        model, idx = build_scene(self.spec, self.emb, scene, rand)
        cam = model.camera(names.WRIST_CAMERA).id            # the floating jitter, same place
        model.cam_pos[cam] += (self._R_jit - np.eye(3)) @ np.asarray(rand.camera_jitter, float)
        sim = self.emb.make_sim(model, look=rand.look, intrinsics=jitter_intrinsics(self.rig.intrinsics, rand))
        self.emb.reset(sim, scene)
        self.sim, self.idx = sim, idx
        m, d = sim.model, sim.data
        self._substeps = round((1.0 / FPS) / m.opt.timestep)
        self._lo = np.array([m.joint(f).range[0] for f in FINGERS])
        self._hi = np.array([m.joint(f).range[1] for f in FINGERS])
        self._table = m.geom(TABLETOP_GEOM).id
        for a in FINGERS:                                   # eval servo model (simeval)
            i = m.actuator(a).id
            m.actuator_forcelimited[i] = 1
            m.actuator_forcerange[i] = [-EVAL_GRIP_CAP_NM, EVAL_GRIP_CAP_NM]
        self._verts = _gripper_mesh_verts(m, idx.gripper_bodies)
        robot = self._descendants(m, m.body(ROBOT_ROOT_BODY).id)
        self._arm_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] in robot - set(idx.gripper_bodies)}
        self._robot_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] in robot}
        from openarm_gripette_simu.pedestal import PedestalClearance
        self._ped = PedestalClearance(m)
        self._gate.table_z = self.emb.table_z                # the table top in the robot base frame
        self._picked = [p["object"] for call in self.spec.solver for n, p in call.items() if n == "pick"]
        self._noise = np.random.default_rng([int(seed), OBS_NOISE_STREAM])
        self.grip_cmd = np.zeros(2)
        self._arm = SimArm(sim)
        self.t_sim, self._next_tick = 0.0, 0.0
        self.max_pen = self._penetration()
        for _ in range(round(LEAD_TRIM_S * FPS)):           # settle on the start joints
            self._physics_step(interp=False)
            self.max_pen = max(self.max_pen, self._penetration())
        # the real server after its Reset: interpolator state = the start joints, integrator
        # target = FK of the measured joints (ArmServicer.Reset's resync)
        from gripette_core.arm_service import ArmServicer
        self.srv = ArmServicer(self._arm, self._kin, pl.q0, 0.0, interp_hz=INTERP_HZ,
                               interp_alpha=INTERP_ALPHA, max_ik_jump_deg=MAX_IK_JUMP_DEG,
                               max_ik_jump_violations=MAX_IK_JUMP_VIOLATIONS,
                               max_target_lead_mm=MAX_TARGET_LEAD_MM, interp_mode=self.interp_mode,
                               joint_gate=self._srv_gate.as_joint_gate(),
                               setpoint_gate=self._srv_setpoint_gate.as_joint_gate(),
                               gate_latch_s=GATE_LATCH_S,
                               clock=lambda: self.t_sim)    # targets stamped in sim time
        self.srv.stop()                                     # its thread: run on sim time instead
        self.srv._current_cmd_joints = pl.q0.copy()
        self.srv._latest_target_joints = pl.q0.copy()
        self.srv._sync_target_from_robot()
        self._next_tick = self.t_sim
        self._T_Bw = np.linalg.inv(pl.T_world_base)       # world -> robot base (the server's frame)
        self.T_wC0 = self._T_world_control()
        self.T_wP0 = self.T_wC0 @ self._T_P_rig              # the anchor, in the rig's pose frame
        self.T_ideal = self._T_target()                     # integrated command, no rejection
        self.start_penetration = self.max_pen > MAX_TABLE_PENETRATION
        if third_person:
            self._init_third_person()
        return self._obs()

    def _init_counters(self) -> None:
        self.cmd_pose = ANCHOR_POSE.copy()
        self.k = 0
        self.max_track = 0.0
        self.max_pen = 0.0
        self.max_lift = {}
        self.pos_err, self.rot_err, self.ctrl_pos, self.ctrl_rot = [], [], [], []
        self._ok_run = 0
        self.contact_frames, self.contact_max, self.contact_first_s = 0, 0.0, None
        self.start_penetration = False
        self.rejects = {"ik_jump": 0, "target_lead": 0, "contact_relax": 0, "ik_error": 0, "gate": 0, "other": 0}
        self.frozen = False
        self.blocked = False                                # the server's collision gate latch
        self.div_mm = self.div_deg = 0.0
        self.unreachable_frames = 0
        self.ik_limit_frames = np.zeros(7, int)
        self.arm_contact = {}                               # partner -> frames
        self.arm_contact_first_s = None
        self.ped_min = np.inf
        self.ped_frames = 0
        self.gate_frames = {}                               # kind -> frames closer than the margin
        self.gate_min = None                                # closest gap: (m, kind, pair)
        self.gate_first_s = None
        self.collision = None                               # first self / body interpenetration
        self._ext = self._ext_cam = None
        self._arm = None

    def _record_anchor(self, plan) -> np.ndarray:
        """T_L_P of the generated record's frame 0: the seed's plan at trim_rest's first frame
        (LEAD_TRIM_S or the first frame moving >= REST_V), kinematically (the floating
        "record" start reaches it under physics, ~0.5 mm of weld sag apart)."""
        n = round(LEAD_TRIM_S * FPS)
        p = np.array([plan.sample(k / FPS)[0][:3, 3] for k in range(n + 1)])
        moving = np.flatnonzero(np.linalg.norm(np.diff(p, axis=0), axis=1) * FPS >= REST_V)
        a = min(int(moving[0]), n) if len(moving) else n
        return pose_from_root(plan.sample(a / FPS)[0], *self.rig.pose_correction)

    def step(self, action) -> tuple[dict, bool, dict]:
        """Apply one 8-D absolute re-anchored action for 1/30 s through the real control path."""
        a = np.asarray(action, dtype=float).reshape(8)
        m, d = self.sim.model, self.sim.data
        # client: body-local delta of the pose frame (ChunkRelativeDeltas' algebra); a
        # camera-frame agent's poses are mapped to P first (Task 28; P: unchanged)
        p6 = self.pose_action(a[:6])
        dP = body_delta(self.pose_action(self.cmd_pose), p6)
        self.cmd_pose = a[:6].copy()
        dC = self._T_P_rig @ dP @ self.emb.T_rig_P            # rig pose frame delta -> P (identity: dcam_left)
        self.T_ideal = self.T_ideal @ dC
        resp = self.srv.SendCartesianDelta(delta_request(dC), None)
        if not resp.success:
            e = resp.error
            if "frozen" in e:
                if "collision gate" in e:       # the gate latch, not the IK-jump one
                    self.blocked = True
                else:
                    self.frozen = True
            kind = ("ik_jump" if e.startswith("IK jump") else "target_lead" if e.startswith("target lead")
                    else "contact_relax" if e.startswith("contact") else "ik_error" if e.startswith("IK failed")
                    else "gate" if e.startswith("blocked") else None if "frozen" in e else "other")
            if kind is not None:
                self.rejects[kind] += 1
        # gripper: as the floating eval (decode, real path's command clamp, servo model); the
        # arm model's fingers use the real sign convention (no sim flip)
        from grabette_dataset_tools.grasp_projection import clamp_to_command_limits
        g = grip_command_real(a[6:8], self.contract.projection)
        g = np.array(clamp_to_command_limits(float(g[0]), float(g[1]))[:2])
        target = np.clip(g, self._lo, self._hi)
        lim = EVAL_FINGER_SPEED_RAD_S / FPS
        self.grip_cmd = self.grip_cmd + np.clip(target - self.grip_cmd, -lim, lim)
        self._physics_step()
        self.k += 1

        # tracking: pose frame vs the policy's command (as floating), control frame vs the
        # integrator target (dynamics), integrator vs the ideal command (kinematics)
        T_wC = self._T_world_control()
        T_wP = T_wC @ self._T_P_rig                          # the rig's pose frame
        T_wP_cmd = world_from_action(self.T_wP0, p6)
        self.pos_err.append(float(np.linalg.norm(T_wP[:3, 3] - T_wP_cmd[:3, 3])))
        self.rot_err.append(_rot_deg(T_wP_cmd[:3, :3], T_wP[:3, :3]))
        T_tgt = self._T_target()                            # robot base frame (the server's)
        T_BC = self._T_Bw @ T_wC
        self.ctrl_pos.append(float(np.linalg.norm(T_BC[:3, 3] - T_tgt[:3, 3])))
        ctrl_rot = _rot_deg(T_tgt[:3, :3], T_BC[:3, :3])
        self.ctrl_rot.append(ctrl_rot)
        self.max_track = max(self.max_track, ctrl_rot)
        div_mm = 1e3 * float(np.linalg.norm(T_tgt[:3, 3] - self.T_ideal[:3, 3]))
        div_deg = _rot_deg(T_tgt[:3, :3], self.T_ideal[:3, :3])
        self.div_mm, self.div_deg = max(self.div_mm, div_mm), max(self.div_deg, div_deg)
        self.unreachable_frames += int(div_mm > UNREACHABLE_MM or div_deg > UNREACHABLE_DEG)
        qc = self.srv._latest_target_joints
        self.ik_limit_frames += (qc - self._q_lo < IK_LIMIT_EPS) | (self._q_hi - qc < IK_LIMIT_EPS)
        self._arm_contacts()
        ped = self._ped.clearance(self.sim.get_arm_positions())
        self.ped_min = min(self.ped_min, ped)
        self.ped_frames += int(ped < 0.0)
        self._gate_frame()
        pen = self._penetration()
        self.max_pen = max(self.max_pen, pen)
        if pen > MAX_TABLE_PENETRATION:
            self.contact_frames += 1
            self.contact_max = max(self.contact_max, pen)
            if self.contact_first_s is None:
                self.contact_first_s = self.k / FPS
        for o in self._picked:
            self.max_lift[o] = max(self.max_lift.get(o, 0.0),
                                   float(d.xpos[self.idx.body[o]][2] - self.idx.spawn_z[o]))
        ok, detail = evaluate_success(self.spec, m, d, self.idx)
        self._ok_run = self._ok_run + 1 if ok else 0
        # gripper_blocked: the gripper > 30 deg off what the arm is commanded to (its joints'
        # FK = the integrator target), i.e. pinned or twisted by a collision; arm_frozen: the
        # server's IK-jump latch (the real eval aborts the episode)
        reason = ("arm_frozen" if self.frozen else "arm_blocked" if self.blocked else
                  "arm_collision" if self.collision is not None else
                  "gripper_blocked" if self.max_track > MAX_TRACK_ROT_DEG else None)
        success = reason is None and self._ok_run >= round(SUCCESS_HOLD_S * FPS)
        return self._obs(), success or reason is not None, {"success": success, "reason": reason,
                                                            "predicates": detail}

    def timeout_reason(self, detail: dict) -> str:
        dropped = [o for o in self._picked if self.max_lift.get(o, 0.0) < LIFT_CHECK_H]
        return "timeout:" + (f"not_lifted:{dropped[0]}" if dropped
                             else "failed:" + "+".join(k for k, v in detail.items() if not v))

    def stats(self) -> dict:
        s = super().stats()
        cp, cr = np.asarray(self.ctrl_pos) * 1e3, np.asarray(self.ctrl_rot)
        q = (lambda x, p: float(np.percentile(x, p)) if len(x) else 0.0)
        pl = self.placement
        flags = self.arm_flags()
        s["arm"] = {
            "control_frame": self.control_frame,
            "interp_mode": self.interp_mode,
            "placement": None if pl is None else {
                "nominal": self.emb.placement_name, "feasible": pl.feasible, "delta": None if pl.delta is None else list(pl.delta),
                "corrected": pl.corrected, "reasons": pl.reasons,
                "start_joint_margin": None if pl.chain is None else float(pl.chain.min_joint_margin),
                "per_episode": pl.reach, "per_episode_source": self.reach_source},
            "rejects": dict(self.rejects), "frozen": self.frozen, "blocked": self.blocked,
            "cmd_divergence": {"max_mm": self.div_mm, "max_deg": self.div_deg,
                               "unreachable_frames": self.unreachable_frames},
            "ik_limit_frames": self.ik_limit_frames.tolist(),
            "driver_limit_clips": [] if self._arm is None else self._arm.limit_clips.tolist(),
            "driver_relative_clips": [] if self._arm is None else self._arm.rel_clips.tolist(),
            "arm_link_contact_frames": dict(self.arm_contact), "arm_link_contact_first_s": self.arm_contact_first_s,
            "pedestal_min_clearance_mm": None if not np.isfinite(self.ped_min) else 1e3 * self.ped_min,
            "pedestal_penetration_frames": self.ped_frames,
            "gate": {"margin_mm": 1e3 * self._gate.margin, "violation_frames": dict(self.gate_frames),
                     "first_s": self.gate_first_s,
                     "min_gap_mm": None if self.gate_min is None else 1e3 * self.gate_min[0],
                     "min_gap_kind": None if self.gate_min is None else self.gate_min[1],
                     "min_gap_pair": None if self.gate_min is None else list(self.gate_min[2]),
                     "collision": self.collision},
            "ctrl_track_pos_mm": {"p50": q(cp, 50), "p95": q(cp, 95), "max": q(cp, 100)},
            "ctrl_track_rot_deg": {"p50": q(cr, 50), "p95": q(cr, 95), "max": q(cr, 100)},
            "flags": flags,
        }
        return s

    @staticmethod
    def summary_extra(results: list[dict]) -> dict:
        """simeval.evaluate's hook: the arm aggregates (module function `summary_extra`)."""
        return summary_extra(results)

    def arm_flags(self) -> list[str]:
        """Kinematic / arm-collision events of the episode (empty = none): frozen (IK-jump
        latch), rejected (a delta refused by the server), unreachable (integrator > 10 mm /
        5 deg off the ideal command), driver_clip (a command altered by the driver's joint
        limits or 8 deg step cap), arm_contact, pedestal (a guarded link inside the column
        proxy), arm_collision (a self / body interpenetration, Task 25); ik_limit (a joint at its
        IK limit) and gate (a frame closer than the collision gate's margin, Task 25) are
        informational: the 7-DoF IK may still reach the pose, which `unreachable` measures; a
        near miss is not a collision."""
        f = []
        if self.collision is not None:
            f.append("arm_collision")
        if self.gate_frames:
            f.append("gate")
        if self.frozen:
            f.append("frozen")
        if self.blocked:
            f.append("blocked")
        if any(v for k, v in self.rejects.items()):
            f.append("rejected")
        if self.unreachable_frames:
            f.append("unreachable")
        if self._arm is not None and (self._arm.limit_clips.any() or self._arm.rel_clips.any()):
            f.append("driver_clip")
        if self.arm_contact:
            f.append("arm_contact")
        if self.ped_frames:
            f.append("pedestal")
        if self.ik_limit_frames.any():
            f.append("ik_limit")
        return f

    # --- internals -------------------------------------------------------------
    @staticmethod
    def _descendants(m, root: int) -> set:
        out = set()
        for b in range(m.nbody):
            a = b
            while a > 0 and a != root:
                a = int(m.body_parentid[a])
            if a == root:
                out.add(b)
        return out

    def _T_world_control(self) -> np.ndarray:
        return control_in_world(self.sim.model, self.sim.data)

    def _T_target(self) -> np.ndarray:
        from gripette_core.rotation import rotation_6d_to_matrix
        return _T(rotation_6d_to_matrix(self.srv._target_r6d), self.srv._target_pos)

    def _physics_step(self, interp: bool = True) -> None:
        """Finger commands + 1/30 s of physics, the server's interpolator ticking at INTERP_HZ
        of sim time (ArmServicer._interp_loop's body)."""
        self.sim.set_joint_commands(self.grip_cmd, FINGERS)
        dt = self.sim.model.opt.timestep
        for _ in range(self._substeps):
            if interp and self.t_sim >= self._next_tick - 1e-9:
                self._interp_tick()
                self._next_tick += 1.0 / INTERP_HZ
            self.sim.step()
            self.t_sim += dt
        mujoco.mj_forward(self.sim.model, self.sim.data)

    def _interp_tick(self) -> None:
        s = self.srv
        if s._interp_enabled and s._latest_target_joints is not None:
            if s._current_cmd_joints is None:
                s._current_cmd_joints = self._arm.get_positions()
            s._current_cmd_joints = s._interp_next(s._latest_target_joints, self.t_sim)   # the server's own tick
            self._arm.send_command_rad(s._current_cmd_joints)

    def _gate_frame(self) -> None:
        """The collision gate on the measured joints of this frame (module doc)."""
        gaps = self._gate.gaps(self.sim.get_arm_positions(), self.sim.get_joint_positions(FINGERS))
        hit = False
        for kind, g in gaps.items():
            if self.gate_min is None or g.dist < self.gate_min[0]:
                self.gate_min = (g.dist, kind, g.pair)
            if g.dist < self._gate.margin:
                self.gate_frames[kind] = self.gate_frames.get(kind, 0) + 1
                hit = True
            if kind in ("self", "body") and g.dist < 0.0 and self.collision is None \
                    and self._gate.mesh_distance(g.pair) <= 0.0:     # the meshes, not only the hulls
                self.collision = {"t_s": self.k / FPS, "kind": kind, "pair": list(g.pair), "dist_mm": 1e3 * g.dist}
        if hit and self.gate_first_s is None:
            self.gate_first_s = self.k / FPS

    def _arm_contacts(self) -> None:
        """Arm (non-gripper) links touching anything outside the robot this frame."""
        m, d = self.sim.model, self.sim.data
        hit = set()
        for i in range(d.ncon):
            c = d.contact[i]
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if a in self._arm_geoms and b not in self._robot_geoms:
                    hit.add(m.body(int(m.geom_bodyid[b])).name if m.geom(b).name == "" else m.geom(b).name)
        for h in hit:
            self.arm_contact[h] = self.arm_contact.get(h, 0) + 1
        if hit and self.arm_contact_first_s is None:
            self.arm_contact_first_s = self.k / FPS

    def _obs(self) -> dict:
        q_real = self.sim.get_joint_positions(FINGERS)            # arm model: real convention
        q_real = q_real + self._noise.normal(0.0, GRIP_NOISE_RAD)
        obs = {"observation.state": grip_state(q_real, self.contract.projection)}
        if self.render:
            full = self.sim.render_camera(out_size=IMG_SIZE)
            obs["full_image"] = full
            obs["observation.images.cam0"] = resize_like_dataset(full, self.contract.image_hw)
        return obs

    def _init_third_person(self, h: int = 360, w: int = 480) -> None:
        super()._init_third_person(h, w)
        self._ext_cam.distance, self._ext_cam.elevation = 1.15, -30.0

    def third_person(self) -> np.ndarray:
        """(360,480,3) view of the arm and the workspace, from across the table."""
        d, b = self.sim.data, self.idx.body
        names = [n for n in ("cube", "tray") if n in b] or list(b)[:1]
        work = np.mean([d.xpos[b[n]] for n in names], axis=0)
        base = self.placement.T_world_base[:3, 3]
        v = base[:2] - work[:2]
        self._ext_cam.azimuth = float(np.degrees(np.arctan2(v[1], v[0]))) + 40.0
        self._ext_cam.lookat[:] = 0.6 * work + 0.4 * base + [0, 0, 0.1]
        self._ext.update_scene(d, camera=self._ext_cam)
        return self._ext.render().copy()


def recorded_placements(dataset_root) -> dict:
    """{seed: ArmReach json} of a simgen dataset's meta/simgen.json "arm_placement" (Task 24,
    aligned with its "seeds"; empty for a dataset generated without the arm_reachable filter)."""
    import json
    from pathlib import Path
    sj = json.loads((Path(dataset_root) / "meta" / "simgen.json").read_text())
    arm = sj.get("arm_placement") or []
    if arm and len(arm) != len(sj["seeds"]):
        raise ValueError(f"{dataset_root}: {len(arm)} arm placements for {len(sj['seeds'])} seeds")
    return {int(s): a for s, a in zip(sj["seeds"], arm) if a is not None}


def summary_extra(results: list[dict]) -> dict:
    """Arm aggregates over the valid episodes: placement corrections, arm flags (all, failed),
    failure class (kinematic = a failed episode with a KINEMATIC_FLAGS flag, else physics:
    tracking dynamics, grasp, placement), tracking."""
    valid = [r for r in results if r["reason"] not in INVALID_STARTS]
    placed = [r for r in results if r.get("arm", {}).get("placement") and r["arm"]["placement"]["feasible"]]
    flags_all, flags_fail, klass = {}, {}, {"kinematic": 0, "physics": 0}
    for r in valid:
        f = r["arm"]["flags"]
        for x in f:
            flags_all[x] = flags_all.get(x, 0) + 1
        if not r["success"]:
            for x in f:
                flags_fail[x] = flags_fail.get(x, 0) + 1
            klass["kinematic" if set(f) & KINEMATIC_FLAGS else "physics"] += 1
    med = (lambda xs: float(np.median(xs)) if xs else None)
    return {"arm": {
        "control_frame": valid[0]["arm"]["control_frame"] if valid else None,
        "interp_mode": valid[0]["arm"].get("interp_mode") if valid else None,
        "nominal_placement": placed[0]["arm"]["placement"].get("nominal") if placed else None,
        "placed_seeds": len(placed),
        "corrected_seeds": [r["seed"] for r in placed if r["arm"]["placement"]["corrected"]],
        "corrected_share": (sum(r["arm"]["placement"]["corrected"] for r in placed) / len(placed)) if placed else None,
        "infeasible_start_seeds": [r["seed"] for r in results if r["reason"] == "start_infeasible"],
        "flags_all_episodes": flags_all, "flags_failed_episodes": flags_fail, "failure_class": klass,
        "ctrl_track_pos_mm_median_of_p50": med([r["arm"]["ctrl_track_pos_mm"]["p50"] for r in valid]),
        "ctrl_track_pos_mm_median_of_p95": med([r["arm"]["ctrl_track_pos_mm"]["p95"] for r in valid]),
        "ctrl_track_rot_deg_median_of_p50": med([r["arm"]["ctrl_track_rot_deg"]["p50"] for r in valid]),
        "ctrl_track_rot_deg_median_of_p95": med([r["arm"]["ctrl_track_rot_deg"]["p95"] for r in valid]),
        "cmd_divergence_mm_median_of_max": med([r["arm"]["cmd_divergence"]["max_mm"] for r in valid]),
        "pedestal_min_clearance_mm": min([r["arm"]["pedestal_min_clearance_mm"] for r in valid
                                          if r["arm"]["pedestal_min_clearance_mm"] is not None], default=None),
        # Task 25: the collision gate on the measured joints (not terminating) and the actual
        # self / body collisions (failure `arm_collision`)
        "gate_violation_seeds": [r["seed"] for r in valid if r["arm"].get("gate", {}).get("violation_frames")],
        "gate_violation_kinds": _kind_counts(valid),
        "arm_collision_seeds": [r["seed"] for r in valid if r["reason"] == "arm_collision"],
        "gate_min_gap_mm_median": med([r["arm"]["gate"]["min_gap_mm"] for r in valid
                                       if r["arm"].get("gate", {}).get("min_gap_mm") is not None]),
    }}


def _kind_counts(results: list[dict]) -> dict:
    """{kind: episodes with a gate violation of that kind}."""
    out: dict = {}
    for r in results:
        for k in r["arm"].get("gate", {}).get("violation_frames", {}):
            out[k] = out.get(k, 0) + 1
    return out

"""Closed-loop evaluation in the simgen environment (Task 16, `simgen eval`).

The environment of an eval seed is exactly the one `simgen generate` builds for that seed
(runner.sample_episode: scene, look, light rig, distractors, camera mount), with the floating
Grabette driven by the agent's actions instead of a scripted plan, the wrist fisheye rendered
as in generation, the task's success predicates and the generation's failure checks.

Contract (= the training data's, read from the checkpoint or the dataset; DECISIONS 1):
* action (8,) `[x, y, z, ax, ay, az, g0, g1]`: the dataset pose frame (writer.dataset_poses:
  the rig's pose origin, not the scene root) RE-ANCHORED, frame 0 = `[0,0,0,-1.209,1.209,
  -1.209]` = `T_anchor . T0^-1 . T_t`. So a world pose is `T0 . T_anchor^-1 . A`, with T0 the
  episode's MEASURED frame-0 pose (the anchor; frame 0 = the hand settled at the start pose,
  SimEvalEnv `start`); the mocap target is that pose times the inverse of the frame-0 weld
  offset (actions are measured poses, the weld sags under gravity), moved to the scene root
  (frames.root_from_pose). A chunk-relative policy's offsets are composed onto the
  COMMANDED pose at the chunk start (= evaluate.py's integrator target, where its deltas
  cancel the reference) before that.
  Gripper (g0, g1): raw real angles (proximal, distal, rad; commanded with no lead, unlike
  generation's track mode, TRACK_LEAD_S ahead: raw replays lag the demo fingers ~2 frames),
  or with a grasp projection
  (strategy, closure) decoded by grabette_dataset_tools' GraspProjection (the converter's
  code); then writer.real_grip_to_sim, clipped to the joint ranges (generation's close
  limits), through the eval's provisional servo model: command slew EVAL_FINGER_SPEED_RAD_S,
  finger actuators capped at EVAL_GRIP_CAP_NM (eval only; generation keeps its own ramps and
  GRIP_TORQUE_CAP).
* observation: `observation.images.cam0` = the 960x720 render resized to the contract size
  with swscale lanczos (the dataset conversion's `ffmpeg scale=W:H:flags=lanczos`);
  `observation.state` = the finger angles, sim -> real, with the generation's sensor noise
  (runner.GRIP_NOISE_RAD), encoded like grasp_projection_convert when projected.
* action frame (Task 28, meta/simgen.json "action_frame"): the pose actions above are of P, or
  of the wrist camera ("camera", frames.camera_rows_from_pose_rows); a camera-frame action is
  mapped to P on entry (SimEvalEnv.pose_action) and everything downstream is unchanged.
* control at 30 Hz (the dataset fps): one action per frame; frame k = the state after the
  action of step k was applied for 1/30 s (generation's timing, FloatingGripette.execute).
"""
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from . import names
from .embodiments.floating import FPS, IMG_SIZE, _pos_quat
from .frames import (ACTION_FRAMES, R_ANCHOR, T_to_pose, camera_in_pose_frame, pose_from_root,
                     pose_rows_from_camera_rows, pose_to_T, root_from_pose)
from .predicates import evaluate_success
from .runner import (GRIP_NOISE_RAD, LEAD_TRIM_S, LIFT_CHECK_H, MAX_TABLE_PENETRATION, MAX_TRACK_ROT_DEG,
                     REST_V, plan_episode,
                     SETTLE_S, TABLETOP_GEOM, _gripper_mesh_verts, _lowest_z, sample_episode)
from .scene import build_scene
from .writer import real_grip_to_sim, sim_grip_to_real

# Held-out eval seeds start here: generation / training seeds are 0..~600 (pilot_v12: 0..516).
EVAL_SEED0 = 100_000
TIMEOUT_S = 30.0            # policy episode limit (sim time); generated episodes are ~9 s p50
REPLAY_HOLD_S = 3.0         # replay: the last action is held this long after the record
# Provisional servo model of the Gripette fingers, EVAL ONLY (generation keeps its demo-tracked
# closes, CLOSE_RAMP_S / OPEN_RAMP_S and GRIP_TORQUE_CAP 1.6 N.m; the scene XML is unchanged).
# The real stack sends a decoded grasp-projection closure as a POSITION STEP to the STS3215
# servos (no client ramp, no speed profile) under a torque limit of 0.25-0.5 of the servo
# max, ~0.5-1.5 N.m (stall torque supply-dependent, not measured on the Gripette), and the
# object stops the fingers. The sim position actuators have no speed limit and the finger
# joints a 0.1 kg.m^2 armature: a full close (c = 1) slammed the cube out of the pinch at
# ~4.8 rad/s (projected replay 134/500). Here the finger command moves at most
# EVAL_FINGER_SPEED_RAD_S (the demonstrated closes peak at ~1.0 rad/s, real p50) and the
# actuators are capped at EVAL_GRIP_CAP_NM: projected replay 463/500 (task-16 report).
# To be replaced by an identified actuator model (e.g. Rhoban BAM's STS3215, if available).
EVAL_FINGER_SPEED_RAD_S = 1.0
EVAL_GRIP_CAP_NM = 0.8
# Success = the task's predicates all true for this long (the generation evaluates once,
# after a SETTLE_S open pause).
SUCCESS_HOLD_S = SETTLE_S
OBS_NOISE_STREAM = 0x5E5   # observation finger noise: default_rng([seed, OBS_NOISE_STREAM])
_T_ANCHOR = np.eye(4)
_T_ANCHOR[:3, :3] = R_ANCHOR
ANCHOR_POSE = np.concatenate(T_to_pose(_T_ANCHOR))     # [0,0,0,-1.209,1.209,-1.209]
# Episodes not counted (the scene's start, not the agent): the start already penetrates the
# table, or (OpenArm) no placement of the arm reaches it (nominal placement: its start; per-episode
# placement, Task 24: the seed's planned episode, `unreachable_arm`).
INVALID_STARTS = ("start_penetration", "start_infeasible", "unreachable_arm")


@dataclass(frozen=True)
class Contract:
    """What the agent's numbers mean. image_hw: (h, w) of observation.images.cam0 (None =
    the 960x720 render); projection: a GraspProjection or None (raw angles);
    chunk_relative: pose actions are offsets from the chunk start; action_frame (Task 28):
    the frame of the pose actions, "P" (the dataset pose frame) or "camera" (the wrist
    camera; mapped to P by SimEvalEnv.pose_action before anything else)."""
    image_hw: tuple[int, int] | None
    projection: object | None
    chunk_relative: bool = False
    action_frame: str = "P"


def resolve_action_frame(trained: str | None, requested: str | None, source: str) -> str:
    """The action frame to evaluate with: `trained` (the training / replayed dataset's
    meta/simgen.json, None = unknown) and `requested` (--action-frame, None = not given) must
    agree when both are known (a mismatch is refused). Fail closed (Task 28 review): when the
    data's frame cannot be read, the eval refuses to guess; an explicit `requested` is then the
    only way to run."""
    if trained is not None and requested is not None and trained != requested:
        raise ValueError(f"action frame mismatch: {source} is {trained!r}, --action-frame {requested!r}")
    if trained is None and requested is None:
        raise ValueError(f"action frame of {source} unknown (its meta/simgen.json could not be read): "
                         f"refusing to guess; pass --action-frame P or camera explicitly")
    return requested or trained


def checkpoint_action_frame(ckpt: Path) -> str | None:
    """The action frame of a checkpoint's training dataset: train_config.json's dataset (local
    root, else its Hub repo) meta/simgen.json (writer.action_frame_of); None when it cannot be
    read (no train_config, not a simgen dataset, offline)."""
    from .writer import action_frame_of
    try:
        ds = json.loads((ckpt / "train_config.json").read_text())["dataset"]
        local = Path(ds["root"]) / "meta" / "simgen.json" if ds.get("root") else None
        if local is not None and local.exists():
            path = local
        else:
            from huggingface_hub import hf_hub_download
            path = Path(hf_hub_download(ds["repo_id"], "meta/simgen.json", repo_type="dataset",
                                        revision=ds.get("revision")))
        return action_frame_of(json.loads(path.read_text()))
    except Exception as e:  # noqa: BLE001  (unknown: resolve_action_frame refuses without --action-frame)
        print(f"action frame of the training data unknown ({type(e).__name__}: {e})", flush=True)
        return None


def resize_like_dataset(img: np.ndarray, hw: tuple[int, int] | None) -> np.ndarray:
    """RGB (H,W,3) uint8 -> (h,w,3) with swscale lanczos, the scaler of the dataset
    conversion (resize_dataset_videos.py: ffmpeg scale=w:h:flags=lanczos)."""
    if hw is None or img.shape[:2] == tuple(hw):
        return img
    import av
    f = av.VideoFrame.from_ndarray(np.ascontiguousarray(img), format="rgb24")
    return f.reformat(width=hw[1], height=hw[0], interpolation="LANCZOS").to_ndarray()


def grip_command_real(g, projection) -> np.ndarray:
    """Action gripper pair -> real (proximal, distal) angles (rad)."""
    if projection is None:
        return np.asarray(g, dtype=float)
    return np.asarray(projection.decode(float(g[0]), float(g[1])), dtype=float)


def grip_state(q_real, projection) -> np.ndarray:
    """Real (proximal, distal) angles -> observation.state as in the dataset: raw, or
    encoded like grasp_projection_convert (negatives clamped to 0, then encode)."""
    if projection is None:
        return np.asarray(q_real, dtype=np.float32)
    s, c = projection.encode(max(float(q_real[0]), 0.0), max(float(q_real[1]), 0.0))
    return np.array([s, c], dtype=np.float32)


def world_from_action(T_wP0: np.ndarray, pose6) -> np.ndarray:
    """Re-anchored dataset pose (6,) -> world pose of the dataset pose frame:
    T0 . T_anchor^-1 . A (inverse of frames.reanchor)."""
    return T_wP0 @ np.linalg.inv(_T_ANCHOR) @ pose_to_T(pose6[:3], pose6[3:6])


def action_from_world(T_wP0: np.ndarray, T_wP: np.ndarray) -> np.ndarray:
    """World pose of the dataset pose frame -> re-anchored pose (6,)."""
    return np.concatenate(T_to_pose(_T_ANCHOR @ np.linalg.inv(T_wP0) @ T_wP))


def _rot_deg(Ra, Rb) -> float:
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


class SimEvalEnv:
    """The floating Grabette in a generated scene, stepped one action per frame (30 Hz)."""

    def __init__(self, spec, emb, grounding, contract: Contract, render: bool = True,
                 start: str = "rest"):
        """start="rest" (policy eval): the hand held at the scene's start pose for
        LEAD_TRIM_S (it settles on its weld), frame 0 is that settled state.
        start="record" (replay validation): the generation's own plan is executed up to the
        generated record's first frame (trim_rest's rule: LEAD_TRIM_S, or the first moving
        frame if earlier), so a recorded action stream starts exactly where its frame 0 was.
        The plan's reach starts slowly at t = 0 (below the rest speed), so the record's
        frame 0 is already a few mm and ~2 deg past the start pose.
        render=False: no wrist render (a replay without video)."""
        if start not in ("rest", "record"):
            raise ValueError(f"start must be 'rest' or 'record', got {start!r}")
        self.spec, self.emb, self.g, self.contract = spec, emb, grounding, contract
        self.render, self.start = render, start
        self.rig = emb.rig
        self.off, self.rv = self.rig.pose_origin_offset_m, self.rig.pose_origin_rotvec_deg
        if contract.action_frame not in ACTION_FRAMES:
            raise ValueError(f"unknown action frame {contract.action_frame!r} (known: {ACTION_FRAMES})")
        # Task 28: Y = T_P_cam of this rig for a camera-frame agent (None: P, no mapping)
        self._Y = (camera_in_pose_frame(self.rig.scene_xml, *self.rig.pose_correction)
                   if contract.action_frame == "camera" else None)
        self.sim = None

    # --- episode ---------------------------------------------------------------
    def reset(self, seed: int, third_person: bool = False) -> dict:
        """Build seed's scene (as generate), gripper open, frame 0 per `start`; returns
        the frame-0 obs."""
        self.close()
        scene, rand, style = sample_episode(self.spec, self.g, seed, self.rig)
        model, idx = build_scene(self.spec, self.emb, scene, rand)
        sim = self.emb.make_sim(model, look=rand.look)
        self.emb.reset(sim, scene)
        self.sim, self.idx, self.seed = sim, idx, seed
        m, d = sim.model, sim.data
        self._mid = int(m.body("grabette_mocap").mocapid[0])
        self._root = m.body("grabette_root").id
        self._substeps = round((1.0 / FPS) / m.opt.timestep)
        self._lo = np.array([m.joint(names.PROXIMAL).range[0], m.joint(names.DISTAL).range[0]])
        self._hi = np.array([m.joint(names.PROXIMAL).range[1], m.joint(names.DISTAL).range[1]])
        self._table = m.geom(TABLETOP_GEOM).id
        for a in names.GRIPPER_JOINTS:              # provisional servo torque (see above)
            m.actuator_forcerange[m.actuator(a).id] = [-EVAL_GRIP_CAP_NM, EVAL_GRIP_CAP_NM]
        self._verts = _gripper_mesh_verts(m, idx.gripper_bodies)
        self._picked = [p["object"] for call in self.spec.solver for n, p in call.items()
                        if n == "pick"]
        self._noise = np.random.default_rng([int(seed), OBS_NOISE_STREAM])
        self.grip_cmd = np.zeros(2)             # sim finger command (reset: open)
        n = round(LEAD_TRIM_S * FPS)
        if self.start == "record":
            # FloatingGripette.execute's first frames (mocap on the plan, fingers open),
            # keeping every frame's state; then back to the record's first frame
            plan = plan_episode(self.spec, scene, style, self.rig.scene_xml)
            T_wL = np.asarray(self.emb.T_world_L(scene), dtype=float)
            states, p, pens = [self._state()], [d.xpos[self._root].copy()], [self._penetration()]
            for k in range(1, n + 1):
                d.mocap_pos[self._mid], d.mocap_quat[self._mid] = _pos_quat(T_wL @ plan.sample(k / FPS)[0])
                self._physics_step()
                states.append(self._state())
                p.append(d.xpos[self._root].copy())
                pens.append(self._penetration())
            moving = np.flatnonzero(np.linalg.norm(np.diff(p, axis=0), axis=1) * FPS >= REST_V)
            a = min(int(moving[0]), n) if len(moving) else n
            mujoco.mj_setState(m, d, states[a], mujoco.mjtState.mjSTATE_INTEGRATION)
            mujoco.mj_forward(m, d)
            self.max_pen = max(pens[:a + 1])
        else:
            self.max_pen = self._penetration()
            for _ in range(n):
                self._physics_step()
                self.max_pen = max(self.max_pen, self._penetration())
        T_wP_mocap = pose_from_root(self._T_world_mocap(), self.off, self.rv)
        self.T_wP0 = pose_from_root(self._T_world_root(), self.off, self.rv)   # the anchor
        # Weld offset at frame 0, compensated on every command (feed-forward): an action is
        # where the hand should BE (a measured pose), the mocap target is that pose times
        # sag^-1, sag = mocap^-1 . hand at frame 0. Replay of 50 pilot episodes (start
        # "record"): 48/50 succeed with it, 43/50 without (7 table_penetration; rotation
        # tracking error p50 0.62 vs 1.04 deg).
        # Approximation: a constant BODY-frame offset, while gravity sag is world-frame (it
        # points slightly wrong once the hand has rotated far from its frame-0 attitude); with
        # start "record" it also holds the dynamic lag of the already-moving frame-0 hand.
        self.sag_inv = np.linalg.inv(np.linalg.inv(T_wP_mocap) @ self.T_wP0)
        self.cmd_pose = ANCHOR_POSE.copy()      # commanded re-anchored pose (6,)
        self.k = 0
        self.max_track = 0.0
        self.max_lift = {o: 0.0 for o in self._picked}
        self.pos_err, self.rot_err = [], []
        self._ok_run = 0
        # table contact during the episode (frames > 1 mm deep, deepest, first time): recorded,
        # not terminating (see step)
        self.contact_frames, self.contact_max, self.contact_first_s = 0, 0.0, None
        self.start_penetration = self.max_pen > MAX_TABLE_PENETRATION
        self._ext = self._ext_cam = None
        if third_person:
            self._init_third_person()
        return self._obs()

    def pose_action(self, pose6) -> np.ndarray:
        """A re-anchored pose (6,) in the contract's action frame -> the same pose of the dataset
        pose frame P (frames.pose_rows_from_camera_rows); P: returned as is."""
        if self._Y is None:
            return pose6
        return pose_rows_from_camera_rows(np.asarray(pose6, dtype=float)[None], self._Y)[0]

    def step(self, action) -> tuple[dict, bool, dict]:
        """Apply one 8-D absolute re-anchored action for 1/30 s -> (obs, done, info).
        cmd_pose (what a chunk-relative agent composes onto) stays in the agent's frame."""
        a = np.asarray(action, dtype=float).reshape(8)
        m, d = self.sim.model, self.sim.data
        self.cmd_pose = a[:6].copy()
        T_wP_cmd = world_from_action(self.T_wP0, self.pose_action(a[:6]))
        d.mocap_pos[self._mid], d.mocap_quat[self._mid] = _pos_quat(
            root_from_pose(T_wP_cmd @ self.sag_inv, self.off, self.rv))
        target = np.clip(real_grip_to_sim(grip_command_real(a[6:8], self.contract.projection)[None])[0],
                         self._lo, self._hi)
        dt = 1.0 / FPS
        lim = EVAL_FINGER_SPEED_RAD_S * dt          # provisional servo speed (see above)
        self.grip_cmd = self.grip_cmd + np.clip(target - self.grip_cmd, -lim, lim)
        self._physics_step()
        self.k += 1

        # tracking (hand vs command, dataset pose frame) and the generation's checks
        T_wP = pose_from_root(self._T_world_root(), self.off, self.rv)
        self.pos_err.append(float(np.linalg.norm(T_wP[:3, 3] - T_wP_cmd[:3, 3])))
        rot = _rot_deg(T_wP_cmd[:3, :3], T_wP[:3, :3])
        self.rot_err.append(rot)
        self.max_track = max(self.max_track, rot)
        pen = self._penetration()
        self.max_pen = max(self.max_pen, pen)
        if pen > MAX_TABLE_PENETRATION:
            self.contact_frames += 1
            self.contact_max = max(self.contact_max, pen)
            if self.contact_first_s is None:
                self.contact_first_s = self.k / FPS
        for o in self._picked:
            self.max_lift[o] = max(self.max_lift[o],
                                   float(d.xpos[self.idx.body[o]][2] - self.idx.spawn_z[o]))
        ok, detail = evaluate_success(self.spec, m, d, self.idx)
        self._ok_run = self._ok_run + 1 if ok else 0
        # Table penetration > 1 mm does NOT end a policy episode: generation's gate rejects
        # such episodes to keep the DATA clean, but a 1-2 mm graze says nothing about whether
        # the task gets done. It is recorded (contact_*) and scored separately (summarize:
        # task success with no table contact). gripper_blocked (hand > 30 deg off its command)
        # stays a hard failure: the hand is pinned or twisted by a collision, a crash.
        reason = "gripper_blocked" if self.max_track > MAX_TRACK_ROT_DEG else None
        success = reason is None and self._ok_run >= round(SUCCESS_HOLD_S * FPS)
        done = success or reason is not None
        return self._obs(), done, {"success": success, "reason": reason, "predicates": detail}

    def timeout_reason(self, detail: dict) -> str:
        """Why an episode that ran out of time failed (generation's wording)."""
        dropped = [o for o in self._picked if self.max_lift[o] < LIFT_CHECK_H]
        return "timeout:" + (f"not_lifted:{dropped[0]}" if dropped
                             else "failed:" + "+".join(k for k, v in detail.items() if not v))

    def stats(self) -> dict:
        pe, re_ = np.asarray(self.pos_err) * 1e3, np.asarray(self.rot_err)
        q = (lambda x, p: float(np.percentile(x, p)) if len(x) else 0.0)
        return {"max_table_penetration": self.max_pen, "max_track_rot_deg": self.max_track,
                "table_contact": {"frames": self.contact_frames, "max_depth_mm": 1e3 * self.contact_max,
                                  "first_s": self.contact_first_s},
                "max_lift": self.max_lift,
                "track_pos_mm": {"p50": q(pe, 50), "p95": q(pe, 95), "max": q(pe, 100)},
                "track_rot_deg": {"p50": q(re_, 50), "p95": q(re_, 95), "max": q(re_, 100)}}

    def close(self) -> None:
        """Release the episode's GL contexts now (not at garbage collection)."""
        if self.sim is not None and getattr(self.sim, "full_frame", None) is not None:
            self.sim.full_frame.close()
        if getattr(self, "_ext", None) is not None:
            self._ext.close()
            self._ext = None
        self.sim = None

    # --- internals -------------------------------------------------------------
    def _physics_step(self) -> None:
        """Current mocap + finger commands for 1/30 s (FloatingGripette.execute's tick)."""
        self.sim.set_joint_commands(self.grip_cmd)
        for _ in range(self._substeps):
            self.sim.step()
        mujoco.mj_forward(self.sim.model, self.sim.data)

    def _state(self) -> np.ndarray:
        m, d = self.sim.model, self.sim.data
        s = np.empty(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(m, d, s, mujoco.mjtState.mjSTATE_INTEGRATION)
        return s

    def _T_world_root(self) -> np.ndarray:
        d = self.sim.data
        T = np.eye(4)
        T[:3, :3] = d.xmat[self._root].reshape(3, 3)
        T[:3, 3] = d.xpos[self._root]
        return T

    def _T_world_mocap(self) -> np.ndarray:
        d = self.sim.data
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, d.mocap_quat[self._mid])
        T = np.eye(4)
        T[:3, :3] = R.reshape(3, 3)
        T[:3, 3] = d.mocap_pos[self._mid]
        return T

    def _penetration(self) -> float:
        if not self._verts:
            return 0.0
        m, d = self.sim.model, self.sim.data
        top = float(d.geom_xpos[self._table][2] + m.geom_size[self._table][2])
        return max(0.0, top - _lowest_z(d, self._verts))

    def _obs(self) -> dict:
        q_real = sim_grip_to_real(self.sim.get_joint_positions()[None])[0]
        q_real = q_real + self._noise.normal(0.0, GRIP_NOISE_RAD)
        obs = {"observation.state": grip_state(q_real, self.contract.projection)}
        if self.render:
            full = self.sim.render_camera(out_size=IMG_SIZE)
            obs["full_image"] = full
            obs["observation.images.cam0"] = resize_like_dataset(full, self.contract.image_hw)
        return obs

    def _init_third_person(self, h: int = 360, w: int = 480) -> None:
        m = self.sim.model
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, w)
        m.vis.global_.offheight = max(m.vis.global_.offheight, h)
        self._ext = mujoco.Renderer(m, height=h, width=w)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance, cam.elevation, cam.azimuth = 0.75, -30.0, 150.0   # as the eye checks
        self._ext_cam = cam

    def third_person(self) -> np.ndarray:
        """(360,480,3) view of the scene centred between the picked object and the target."""
        d, b = self.sim.data, self.idx.body
        names = [n for n in ("cube", "tray") if n in b] or list(b)[:1]
        self._ext_cam.lookat[:] = np.mean([d.xpos[b[n]] for n in names], axis=0) + [0, 0, 0.05]
        self._ext.update_scene(d, camera=self._ext_cam)
        return self._ext.render().copy()


# --- agents: obs (+ commanded pose) -> absolute re-anchored 8-D action -------------------

class ReplayAgent:
    """Open-loop replay of recorded `action` streams {seed: (N, 8)}: in the episode of a
    seed, step k commands its action[k] (frame k of the record), then the last action is
    held. Generation's timing: frame k is recorded after the plan's command for t = k/30."""

    def __init__(self, actions: dict):
        self.by_seed = {int(s): np.asarray(a, dtype=float) for s, a in actions.items()}
        self.n_inferences = 0

    def reset(self, seed: int):
        self.actions = self.by_seed[int(seed)]
        self.k = 0

    def act(self, obs, cmd_pose):
        self.k += 1
        return self.actions[min(self.k, len(self.actions) - 1)]


def policy_action_queue(policy):
    """The action deque select_action() drains (copy of evaluate.py's: pi05 has a dead
    `_queues[ACTION]` next to the live `_action_queue`), or None."""
    q = getattr(policy, "_action_queue", None)
    if q is not None:
        return q
    q = getattr(policy, "_queues", None)
    return q.get("action") if isinstance(q, dict) else None


class PolicyAgent:
    """A LeRobot policy with its pre/post processors, sync execution as evaluate.py: one
    `select_action` per frame, the policy re-plans when its queue is empty
    (n_action_steps from the checkpoint), no temporal ensembling."""

    def __init__(self, policy, preprocessor, postprocessor, contract: Contract, device: str,
                 task: str):
        self.policy, self.pre, self.post = policy, preprocessor, postprocessor
        self.contract, self.device, self.task = contract, device, task
        if contract.chunk_relative and policy_action_queue(policy) is None:
            raise ValueError("chunk-relative decoding needs the policy's action queue")
        self.reset()

    def reset(self, seed: int | None = None):
        self.policy.reset()
        self.ref = None
        self.n_inferences = 0

    def act(self, obs, cmd_pose):
        import torch
        q = policy_action_queue(self.policy)
        if q is None or len(q) == 0:            # this call re-plans: a new chunk
            self.n_inferences += 1
            self.ref = np.asarray(cmd_pose, dtype=float).copy()
        img = torch.from_numpy(obs["observation.images.cam0"]).float().permute(2, 0, 1) / 255.0
        batch = {"observation.state": torch.from_numpy(obs["observation.state"]).float()[None].to(self.device),
                 "observation.images.cam0": img[None].contiguous().to(self.device),
                 "task": self.task}
        with torch.no_grad():
            a = self.post(self.policy.select_action(self.pre(batch)))
        a = np.asarray(a.squeeze(0).float().cpu().numpy(), dtype=float)
        if self.contract.chunk_relative:
            from grabette_chunkrel.chunk_relative import from_chunk_relative
            a = from_chunk_relative(a[None], self.ref)[0].astype(float)
        return a

    @classmethod
    def from_checkpoint(cls, checkpoint: str, device: str, task: str,
                        action_frame: str | None = None) -> "PolicyAgent":
        """Load any LeRobot policy (local dir or Hub id) and read its contract (action_frame:
        load_policy's)."""
        policy, pre, post, contract = load_policy(checkpoint, device, action_frame)
        return cls(policy, pre, post, contract, device, task)


def _checkpoint_dir(checkpoint: str) -> Path:
    p = Path(checkpoint)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(checkpoint))


def detect_chunk_relative(ckpt: Path) -> bool:
    """A chunk-relative step registered in the preprocessor (exact; evaluate.py's test)."""
    steps = json.loads((ckpt / "policy_preprocessor.json").read_text()).get("steps", [])
    return any("chunk_relative" in str(s.get("registry_name") or s.get("class") or "")
               for s in steps if isinstance(s, dict))


def detect_grasp_projection(ckpt: Path) -> bool:
    """Projected gripper channels (both in [0, 1]) vs raw angles (reaching ~1.6 rad), from
    the saved normaliser's action.max[-2:] (evaluate.py's heuristic: the checkpoint keeps
    no channel names)."""
    from safetensors.torch import load_file
    files = sorted(ckpt.glob("*normalizer*.safetensors"))
    if not files:
        raise ValueError(f"no normaliser stats in {ckpt}: cannot tell the gripper representation")
    amax = load_file(str(files[0]))["action.max"].flatten()[-2:]
    projected = bool(all(float(v) <= 1.0 + 1e-3 for v in amax))
    print(f"grasp projection detection: action.max[-2:] = {[round(float(v), 4) for v in amax]} -> "
          f"{'projected (strategy, closure)' if projected else 'raw angles'}", flush=True)
    return projected


def load_policy(checkpoint: str, device: str, action_frame: str | None = None):
    """(policy, preprocessor, postprocessor, Contract) of a checkpoint. Loading as
    evaluate.py: compile off, pi0/pi05 in float32, the preprocessor's device overridden,
    the chunk-relative inverse step removed from the postprocessor (offsets are decoded
    here, onto the commanded pose). action_frame (Task 28): the requested one (None = not
    given), checked against the training dataset's (resolve_action_frame)."""
    import torch
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies import get_policy_class, make_pre_post_processors

    ckpt = _checkpoint_dir(checkpoint)
    frame = resolve_action_frame(checkpoint_action_frame(ckpt), action_frame,
                                 f"the training data of {checkpoint}")
    chunk_rel = detect_chunk_relative(ckpt)
    if chunk_rel:
        import grabette_chunkrel.chunk_relative_processor  # noqa: F401  registers the steps
    cfg = PreTrainedConfig.from_pretrained(str(ckpt))
    if hasattr(cfg, "compile_model"):
        cfg.compile_model = False
    # lerobot's from_pretrained loads the weights on cfg.device (the TRAINING device saved in
    # the checkpoint, "cuda" for HF Jobs runs) before any .to(): ask for the eval device here,
    # or --device cpu still puts a big policy on the display GPU first
    cfg.device = str(device)
    policy = get_policy_class(cfg.type).from_pretrained(str(ckpt), config=cfg)
    if cfg.type in ("pi05", "pi0"):
        policy = policy.to(dtype=torch.float32)
    policy.to(device).eval()
    pre, post = make_pre_post_processors(
        policy.config, pretrained_path=str(ckpt),
        preprocessor_overrides={"device_processor": {"device": str(device)}})
    if chunk_rel:
        post.steps = [s for s in post.steps if "AbsoluteFromChunkRelative" not in type(s).__name__]
    if tuple(policy.config.action_feature.shape) != (8,):
        raise ValueError(f"expected 8-D actions, the checkpoint emits {policy.config.action_feature.shape}")
    _c, h, w = policy.config.input_features["observation.images.cam0"].shape
    projection = None
    if detect_grasp_projection(ckpt):
        from grabette_dataset_tools.grasp_projection import GraspProjection
        projection = GraspProjection()
    return policy, pre, post, Contract((int(h), int(w)), projection, chunk_rel, frame)


def dataset_contract(root: Path, action_frame: str | None = None) -> Contract:
    """A dataset's contract: image size from meta/info.json, the grasp projection from its
    sidecar (checked against the converter's limits), the action frame from meta/simgen.json
    (checked against a requested one, resolve_action_frame). Its actions are absolute."""
    from .writer import action_frame_of
    sj = root / "meta/simgen.json"
    frame = resolve_action_frame(action_frame_of(json.loads(sj.read_text())) if sj.exists() else None,
                                 action_frame, str(root))
    info = json.loads((root / "meta/info.json").read_text())
    _c, h, w = info["features"]["observation.images.cam0"]["shape"]
    projection = None
    side = root / "meta/grasp_projection.json"
    if side.exists():
        from grabette_dataset_tools.grasp_projection import GraspProjection
        projection = GraspProjection()
        why = projection.matches_metadata(json.loads(side.read_text()))
        if why:
            raise ValueError(f"{side}: {why}")
    return Contract((int(h), int(w)), projection, False, frame)


def dataset_episodes(root: Path) -> tuple[list[int], list[np.ndarray]]:
    """(seed, action (N,8)) per episode of a simgen-generated dataset (or a conversion of
    one: the seeds are in meta/simgen.json, episode i <-> seeds[i])."""
    import pandas as pd
    seeds = json.loads((root / "meta/simgen.json").read_text())["seeds"]
    df = pd.concat([pd.read_parquet(p, columns=["episode_index", "frame_index", "action"])
                    for p in sorted((root / "data").rglob("*.parquet"))], ignore_index=True)
    df = df.sort_values(["episode_index", "frame_index"])
    acts = [np.stack(g["action"].to_numpy()).astype(float) for _, g in df.groupby("episode_index")]
    if len(acts) != len(seeds):
        raise ValueError(f"{root}: {len(acts)} episodes but {len(seeds)} seeds")
    return seeds, acts


# --- the loop ------------------------------------------------------------------

def run_episode(env: SimEvalEnv, agent, seed: int, timeout_s: float = TIMEOUT_S,
                video: bool = False) -> tuple[dict, list]:
    """One closed-loop episode -> (per-episode result, video frames (wrist | third person))."""
    t0 = time.perf_counter()
    try:
        return _run_episode(env, agent, seed, timeout_s, video, t0)
    finally:
        env.close()                      # GL contexts released now, also on an exception


def _run_episode(env, agent, seed, timeout_s, video, t0):
    obs = env.reset(seed, third_person=video)
    agent.reset(seed)
    frames = []

    def frame(o):
        if video:
            frames.append(np.concatenate([resize_like_dataset(o["full_image"], (360, 480)),
                                          env.third_person()], axis=1))

    if obs is not None:                  # None: no episode (an arm start no placement reaches)
        frame(obs)
    invalid = getattr(env, "invalid_start", None) or ("start_penetration" if env.start_penetration else None)
    if invalid:
        res = {"success": False, "reason": invalid, "predicates": {}}
    else:
        info = {"success": False, "reason": None, "predicates": {}}
        for _ in range(int(round(timeout_s * FPS))):
            obs, done, info = env.step(agent.act(obs, env.cmd_pose))
            frame(obs)
            if done:
                break
        res = dict(info)
        if not info["success"] and info["reason"] is None:
            res["reason"] = env.timeout_reason(info["predicates"])
    res.update(seed=int(seed), steps=env.k, time_s=env.k / FPS, n_inferences=agent.n_inferences,
               wall_s=time.perf_counter() - t0, **env.stats())
    return res, frames


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson score interval of a success rate k/n."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def summarize(results: list[dict]) -> dict:
    """Over valid episodes (a start already penetrating the table is the scene's fault, not
    the agent's: listed, not counted), three scores:
    * task success (95 % Wilson interval): the task predicates, table contact allowed;
    * task success with no table contact > 1 mm (`clean_*`): the generation gate's semantics,
      the metric before table contact stopped ending episodes;
    * table contact: share of episodes with a frame > 1 mm deep, depth p50 / max over them;
    plus failure reasons, times, pose tracking error."""
    valid = [r for r in results if r["reason"] not in INVALID_STARTS]
    k, n = sum(r["success"] for r in valid), len(valid)
    touched = [r for r in valid if r["table_contact"]["frames"] > 0]
    kc = sum(r["success"] and r["table_contact"]["frames"] == 0 for r in valid)
    depth = [r["table_contact"]["max_depth_mm"] for r in touched]
    reasons: dict[str, int] = {}
    for r in valid:
        if not r["success"]:
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    pe = [r["track_pos_mm"]["p50"] for r in valid]
    pe95 = [r["track_pos_mm"]["p95"] for r in valid]
    pemax = [r["track_pos_mm"]["max"] for r in valid]
    re50 = [r["track_rot_deg"]["p50"] for r in valid]
    re95 = [r["track_rot_deg"]["p95"] for r in valid]
    return {
        "episodes": n, "successes": k, "success_rate": k / n if n else 0.0,
        "ci95": wilson(k, n), "failure_reasons": reasons,
        "clean_successes": kc, "clean_success_rate": kc / n if n else 0.0, "clean_ci95": wilson(kc, n),
        "table_contact_episodes": len(touched),
        "table_contact_share": len(touched) / n if n else 0.0,
        "table_contact_depth_mm_p50": float(np.median(depth)) if depth else None,
        "table_contact_depth_mm_max": float(np.max(depth)) if depth else None,
        "table_contact_successes": sum(r["success"] for r in touched),
        "invalid_start_seeds": [r["seed"] for r in results if r["reason"] == "start_penetration"],
        "infeasible_start_seeds": [r["seed"] for r in results if r["reason"] == "start_infeasible"],
        "unreachable_arm_seeds": [r["seed"] for r in results if r["reason"] == "unreachable_arm"],
        "mean_time_s": float(np.mean([r["time_s"] for r in valid])) if n else 0.0,
        "mean_time_success_s": float(np.mean([r["time_s"] for r in valid if r["success"]])) if k else None,
        "mean_wall_s": float(np.mean([r["wall_s"] for r in results])) if results else 0.0,
        "track_pos_mm_median_of_p50": float(np.median(pe)) if n else 0.0,
        "track_pos_mm_median_of_p95": float(np.median(pe95)) if n else 0.0,
        "track_pos_mm_max": float(np.max(pemax)) if n else 0.0,
        "track_rot_deg_median_of_p50": float(np.median(re50)) if n else 0.0,
        "track_rot_deg_median_of_p95": float(np.median(re95)) if n else 0.0,
    }


def write_mp4(path: Path, frames: list, fps: int = FPS) -> None:
    import av
    with av.open(str(path), "w") as c:
        st = c.add_stream("libx264", rate=fps)
        st.width, st.height, st.pix_fmt = frames[0].shape[1], frames[0].shape[0], "yuv420p"
        for f in frames:
            for p in st.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                c.mux(p)
        for p in st.encode():
            c.mux(p)


def evaluate(env: SimEvalEnv, agent, seeds, out: Path, n_video: int = 0,
             timeout_s=TIMEOUT_S, log=print, extra: dict | None = None) -> dict:
    """Run `agent` on `seeds`, write out/episodes/*.json, out/videos/*.mp4 (the first
    n_video episodes) and out/summary.json; returns the summary. timeout_s: seconds, or a
    callable seed -> seconds. extra: fields added to the summary (the replay dataset, the
    replay ceiling a policy score is read against)."""
    out = Path(out)
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    results = []
    for i, seed in enumerate(seeds):
        video = i < n_video
        t_out = timeout_s(seed) if callable(timeout_s) else timeout_s
        res, frames = run_episode(env, agent, seed, t_out, video=video)
        res["episode"] = i
        results.append(res)
        (out / "episodes" / f"ep{i:03d}_seed{seed}.json").write_text(json.dumps(res, indent=1) + "\n")
        if video and frames:
            (out / "videos").mkdir(exist_ok=True)
            write_mp4(out / "videos" / f"ep{i:03d}_seed{seed}.mp4", frames)
        tc = res["table_contact"]
        log(f"seed {seed}: {'ok' if res['success'] else res['reason']} "
            f"({res['time_s']:.1f} s sim, {res['wall_s']:.1f} s wall, "
            f"track p95 {res['track_pos_mm']['p95']:.1f} mm"
            + (f", table contact {tc['frames']} frames, max {tc['max_depth_mm']:.1f} mm "
               f"from {tc['first_s']:.1f} s" if tc["frames"] else "")
            + (f", arm {res['arm']['flags']}" if res.get("arm", {}).get("flags") else "") + ")")
    more = getattr(env, "summary_extra", None)          # embodiment aggregates (OpenArm)
    summary = {**summarize(results), **(more(results) if more else {}), **(extra or {})}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary

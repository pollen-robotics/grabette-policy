"""Scene and skill-style sampling, grounded in real demos (design doc 5.3).

Scenes (`sample_scene`): each attempt bootstraps ONE real episode of the
grounding. `from_grounding` placements take that episode's object / target
pose plus a small Gaussian jitter; the start root (pose-frame) pose and `table_h0` are the
same episode's, so object and start poses stay correlated as in the data.
`fixed` placements are used as is, `uniform` ones drawn from their ranges.
Without a grounding the start pose is a constant default.

Styles (`sample_style`): ONE real episode gives the whole style (grasp
orientation, finger angles, approach, pre-grasp distance, lift / transit
heights, phase timing). The pieces are never mixed across episodes: the grasp
only works in a narrow window and the distal angle is bimodal (34/163 red-cube
demos grasp with the distal near 0), so independently drawn pieces would
create grasps no human made.
"""
import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation

from .skills import SkillStyle, _rz, default_style, gripper_R

# Default start (no grounding): root (pose frame) above the L origin (L's origin is the
# table point below the start camera), looking along +x, pitched 45 deg down.
DEFAULT_TABLE_H0 = 0.25
DEFAULT_START_TILT = math.radians(45.0)

# Style jitter on top of the bootstrapped episode, kept far below the demo
# spread (grasp tilt p10-p90 46-60 deg; distal modes ~0 and ~0.74 rad) so a
# sampled style stays one human's grasp: a rotation of at most STYLE_JITTER_DEG
# (uniform angle, random axis) on the grasp orientation and approach direction,
# and at most +-STYLE_JITTER_Q (uniform) on each finger angle.
STYLE_JITTER_DEG = 1.0
STYLE_JITTER_Q = 0.02
# Shortest lift after the grasp (m). The demo `lift_h` (rise before moving
# 3 cm sideways) is <= 0 for some episodes (the hand drags diagonally); a
# straight non-positive "lift" would push the held cube into the table. The
# clamp applies to 59/163 red-cube episodes (demo lift_h < 2 cm).
MIN_LIFT_H = 0.02


class PlacementError(RuntimeError):
    """No scene met the placement constraints within `max_attempts`.
    `constraint` = the last constraint that failed ("min_distance" or "feasible")."""

    def __init__(self, constraint: str, detail: str = ""):
        self.constraint = constraint
        super().__init__(f"scene sampling: constraint '{constraint}' still unmet after the last "
                         f"attempt{f' ({detail})' if detail else ''}")


@dataclass
class SceneSample:
    """One sampled scene, everything expressed in the level frame L.

    poses: object name -> (x, y, yaw) in L (yaw in radians); objects rest on
        the table (z = 0 in L).
    start_T_L: (4,4) start root (pose-frame) pose in L.
    table_h0: start root height above the table, metres.
    cam0_mount_deg: wrist-camera mount rotvec (deg) of a REAL episode's unit
        (`replay.scene_from_episode`), applied by `scene.build_scene`; None =
        nominal mount (generated scenes: their mount noise is in the
        RandomizationSample instead).
    """
    poses: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    start_T_L: np.ndarray = field(default_factory=lambda: np.eye(4))
    table_h0: float = 0.2
    cam0_mount_deg: tuple[float, float, float] | None = None


def default_start_T_L(table_h0: float = DEFAULT_TABLE_H0) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = gripper_R(0.0, DEFAULT_START_TILT)
    T[2, 3] = table_h0
    return T


# grounding placement source -> episode key
_POSE_KEY = {"object_pose": "object_pose_L", "target_pose": "target_pose_L"}


def _violated(spec, poses) -> tuple[str, str] | None:
    """(constraint name, detail) of the first unmet placement constraint, else None."""
    for name, p in spec.placement.items():
        for other, dmin in p.min_distance.items():
            d = math.dist(poses[name][:2], poses[other][:2])
            if d < dmin:
                return "min_distance", f"{name}-{other} {d:.3f} < {dmin} m"
    return None


def _stat_pose(e: dict, key: str, spec) -> list[float]:
    """Episode pose `key` as used for the jitter statistics. A release-point fallback
    target pose (no tray localization) keeps the hand heading as its yaw, unbounded:
    wrapped, as the vision tray yaws are, into [-period/2, period/2) of the tray's yaw
    symmetry (localize.tray_period)."""
    x, y, yaw = e[key]
    if key == "target_pose_L" and e.get("target_pose_source") == "release_point":
        from .grounding import grounded_target
        from .localize import tray_period
        per = tray_period(grounded_target(spec)[1])
        yaw = (yaw + per / 2) % per - per / 2
    return [x, y, yaw]


def sample_scene(spec, grounding, rng: np.random.Generator,
                 feasible: Callable[[SceneSample], bool] = lambda s: True,
                 max_attempts: int = 200) -> SceneSample:
    """Draw a scene meeting the spec's placement constraints and `feasible`.

    Each attempt bootstraps one real episode (if a grounding is given): its
    start pose and table_h0, and for `from_grounding` placements its pose plus
    Gaussian jitter of std (inflate - 1) x the per-axis (x, y, yaw) std of that
    pose over all episodes. Raises PlacementError after `max_attempts`.
    """
    if grounding is None and any(p.from_grounding for p in spec.placement.values()):
        raise ValueError("from_grounding placements need a grounding (spec `grounding:` file)")
    E = grounding.episodes if grounding is not None else None
    std = {k: np.std([_stat_pose(e, k, spec) for e in E], axis=0) for k in _POSE_KEY.values()} if E else {}
    failed = None
    for _ in range(max_attempts):
        ep = E[int(rng.integers(len(E)))] if E else None
        poses = {}
        for name in spec.objects:
            p = spec.placement[name]
            if p.from_grounding is not None:
                key = _POSE_KEY[p.from_grounding]
                pose = np.asarray(ep[key], dtype=float) + rng.normal(0.0, (p.inflate - 1.0) * std[key])
                poses[name] = tuple(float(v) for v in pose)
            elif p.fixed is not None:
                f = p.fixed
                poses[name] = (f.x, f.y, math.radians(f.yaw_deg))
            else:
                u = p.uniform
                poses[name] = (float(rng.uniform(*u.x)), float(rng.uniform(*u.y)),
                               math.radians(float(rng.uniform(*u.yaw_deg))))
        if ep is not None:
            scene = SceneSample(poses=poses, start_T_L=np.array(ep["start_T_L"], dtype=float),
                                table_h0=float(ep["table_h0"]))
        else:
            scene = SceneSample(poses=poses, start_T_L=default_start_T_L(),
                                table_h0=DEFAULT_TABLE_H0)
        failed = _violated(spec, poses)
        if failed is None and not feasible(scene):
            failed = ("feasible", "")
        if failed is None:
            return scene
    raise PlacementError(*failed)


def _small_rotation(rng: np.random.Generator, max_deg: float) -> np.ndarray:
    """Rotation of a uniform angle in [0, max_deg] about a random axis."""
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    return Rotation.from_rotvec(axis * math.radians(rng.uniform(0.0, max_deg))).as_matrix()


def sample_style(grounding, rng: np.random.Generator) -> SkillStyle:
    """The style of ONE bootstrapped real episode (+ tiny jitter, see STYLE_JITTER_*).

    Draws from `grounding.style_pool` (episode indices whose style succeeds in
    sim, see grounding.load_grounding) when set, else from all episodes.
    Orientation and approach are re-expressed in the episode's object yaw frame
    (as skills.default_style). Phase timing: the move-time budgets of the pick
    approach, the carry and the retreat are the episode's grasp / carry /
    retreat durations minus the sim's fixed pauses (settle, grip), see
    SkillStyle.
    """
    pool = grounding.style_pool
    idx = pool if pool is not None else range(len(grounding.episodes))
    e = grounding.episodes[idx[int(rng.integers(len(idx)))]]
    reach = (grounding.reach_profiles or {}).get(e["episode"])     # Task 10e, from the pool file
    return episode_style(e, J=_small_rotation(rng, STYLE_JITTER_DEG),
                         dq=rng.uniform(-STYLE_JITTER_Q, STYLE_JITTER_Q, 2), reach=reach)


def episode_style(e: dict, J: np.ndarray | None = None, dq=None, reach: dict | None = None) -> SkillStyle:
    """The style of grounding episode `e`; J (3,3) rotation jitter applied in the
    object yaw frame and dq (2,) finger jitter (None = no jitter). reach: the episode's
    reach timing and profiles {"reach_idle_s", "reach_motion_s", "push_s", "reach_rot",
    "reach_trans"} (style_pool.reach_profiles; None = no wait, linear, approach_s timing)."""
    J = np.eye(3) if J is None else J
    yaw = float(e["object_pose_L"][2])
    Ry = _rz(-yaw)                                               # L -> object yaw frame
    dq = np.zeros(2) if dq is None else np.asarray(dq, dtype=float)
    q = np.asarray(e["grasp_q_real"], dtype=float) + dq
    # demo grasp pose in the object frame, the rotation jitter applied about the object centre
    T_obj = np.asarray(e["grasp_T_obj"], dtype=float).copy()
    T_obj[:3, :] = J @ T_obj[:3, :]
    traj = np.asarray(e["grip_traj_real"], dtype=float).copy()
    traj[:, 1:] += dq                                            # same finger jitter
    s = default_style()                                          # place_release_h, speed, pauses
    return SkillStyle(
        grasp_T_obj=T_obj,
        obj_yaw_demo=yaw,
        grip_traj_real=traj,
        grasp_q_real=q,
        approach_dir_L=J @ Ry @ np.asarray(e["approach_dir_L"], dtype=float),
        pregrasp_dist=float(e["pregrasp_dist"]),
        lift_h=max(float(e["lift_h"]), MIN_LIFT_H),
        transit_h=float(e["transit_h"]),
        place_release_h=s.place_release_h,
        speed=s.speed,
        settle_s=s.settle_s,
        grip_s=s.grip_s,
        # demo durations minus the sim's fixed parts: the pick's track starts settle_s
        # after arriving, -traj[0, 0] before the demo contact frame, and ends traj[-1, 0]
        # after it; the demo carry runs from the grasp frame, before the contact
        approach_s=float(e["t_contact_s"]) + traj[0, 0] - s.settle_s,
        carry_s=float(e["t_carry_s"]) - (float(e["t_contact_s"]) - float(e["t_grasp_s"]))
        - traj[-1, 0] - s.settle_s,
        retreat_s=float(e["t_retreat_s"]) - s.grip_s,
        # the demo's own reach timing (Task 10e fix 1); None = approach_s timing
        reach_idle_s=None if reach is None else float(reach["reach_idle_s"]),
        reach_motion_s=None if reach is None else float(reach["reach_motion_s"]),
        push_s=None if reach is None else float(reach["push_s"]),
        reach_rot=s.reach_rot if reach is None else np.asarray(reach["reach_rot"], dtype=float),
        reach_trans=s.reach_trans if reach is None else np.asarray(reach["reach_trans"], dtype=float),
    )

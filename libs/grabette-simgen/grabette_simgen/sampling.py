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
create grasps no human made. The style episode also gives its own hand path
(Task 10f, warped by the skills), and is drawn among the demos whose scene
geometry is nearest the sampled scene's (`nearest_styles`).
"""
import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation

from .skills import DemoPath, SkillStyle, _rz, default_style, gripper_R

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
# Style-scene pairing (Task 10f): the style is drawn among the PAIR_K pool demos whose
# geometry is nearest the scene's (`nearest_styles`); relative yaws weigh PAIR_YAW_M
# metres per radian (10 deg ~ 1.7 cm).
PAIR_K = 5
PAIR_YAW_M = 0.1
# Demo path glitch (Task 14b): a rotation step larger than this between consecutive
# path samples (15 Hz) is a tracking jump of the real recording, not hand motion. Pool
# paths: per-path max step p99 11.7 deg; the one outlier, grounding episode 76, jumps
# 116 deg (and 71 mm) in one sample 0.4 s before its end, in the retreat. Warped as is,
# the sim hand turned up to 58 deg per 30 fps frame there (4/500 pilot episodes).
DEMO_MAX_STEP_DEG = 30.0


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


def _wrap(a: float, period: float) -> float:
    return (a + period / 2) % period - period / 2


def _geometry(start_T_L, obj_pose, tgt_pose, obj_period: float | None, tgt_period: float):
    """Scene geometry used to pair a style with a scene (Task 10f): (start -> object
    vector (3,), object -> target xy vector (2,), object yaw and target yaw relative to
    the start heading (rad; the object's taken modulo its yaw period, None = any)).
    tgt_pose None (no grounded target): the two target terms are None."""
    S = np.asarray(start_T_L, dtype=float)
    heading = math.atan2(S[1, 2], S[0, 2])                      # optical axis on the table
    v1 = np.array([obj_pose[0], obj_pose[1], 0.0]) - S[:3, 3]
    if tgt_pose is None:
        return v1, None, None if obj_period is None else obj_pose[2] - heading, None
    v2 = np.subtract(tgt_pose[:2], obj_pose[:2])
    return v1, v2, None if obj_period is None else obj_pose[2] - heading, tgt_pose[2] - heading


def _pairing(spec):
    """(geometry of a scene, geometry of a grounding episode, squared distance) used to pair
    styles and scenes, or None when the spec grounds no object. Distance: start -> object,
    object -> target, relative yaws weighted PAIR_YAW_M m per rad and wrapped modulo the
    object / target yaw periods; the target terms are dropped when no target is grounded
    (a pick-only task, e.g. grab_coke_can: the style then still matches the object's side)."""
    from .grounding import grounded_object, grounded_target
    from .localize import tray_period
    from .skills import _yaw_symmetry
    oname, ospec = grounded_object(spec)
    tname, tspec = grounded_target(spec)
    if oname is None:                              # nothing grounded to compare
        return None
    op = _yaw_symmetry(ospec)
    tp = None if tname is None else tray_period(tspec)

    def of_scene(scene):
        return _geometry(scene.start_T_L, scene.poses[oname],
                         None if tname is None else scene.poses[tname], op, tp)

    def of_episode(e):
        return _geometry(e["start_T_L"], e["object_pose_L"],
                         None if tname is None else e["target_pose_L"], op, tp)

    def dist(a, b):
        d2 = np.sum((a[0] - b[0]) ** 2)              # (terms in the pre-pick-only order)
        if tp is not None:
            d2 = d2 + np.sum((a[1] - b[1]) ** 2)
        if op is not None:
            d2 += (PAIR_YAW_M * _wrap(a[2] - b[2], op)) ** 2
        if tp is not None:
            d2 += (PAIR_YAW_M * _wrap(a[3] - b[3], tp)) ** 2
        return d2

    return of_scene, of_episode, dist


def nearest_styles(grounding, idx, scene, spec, k: int = PAIR_K) -> list[int]:
    """The k positions of `idx` (grounding episodes) whose demo geometry (`_pairing`) is
    nearest the scene's; all of `idx` when the spec grounds no object."""
    p = _pairing(spec)
    if p is None:
        return list(idx)
    of_scene, of_episode, dist = p
    ref = of_scene(scene)
    return sorted(idx, key=lambda i: dist(of_episode(grounding.episodes[i]), ref))[:k]


def nearest_scenes(e: dict, scenes: dict, spec) -> list:
    """The keys of `scenes` ({seed: SceneSample}) sorted by how near their geometry is to
    grounding episode e's (`_pairing`, ties by key): the scenes `nearest_styles` would pair
    with e's style (the style-pool sweep tests each style there). Unsorted keys when the
    spec grounds no object."""
    p = _pairing(spec)
    if p is None:
        return sorted(scenes)
    of_scene, of_episode, dist = p
    ref = of_episode(e)
    return sorted(scenes, key=lambda s: (dist(of_scene(scenes[s]), ref), s))


def sample_style(grounding, rng: np.random.Generator, scene: SceneSample | None = None,
                 spec=None) -> SkillStyle:
    """The style of ONE bootstrapped real episode (+ tiny jitter, see STYLE_JITTER_*).

    Draws from `grounding.style_pool` (episode indices whose style succeeds in
    sim, see grounding.load_grounding) when set, else from all episodes; with a
    `scene` (and its spec), only among the PAIR_K of them whose demo geometry is
    nearest the scene's (`nearest_styles`, Task 10f: keeps the warp corrections
    small). Orientation and approach are re-expressed in the episode's object yaw
    frame (as skills.default_style). The episode's hand path comes from the pool
    file (`grounding.demo_paths`), see episode_style.
    """
    pool = grounding.style_pool
    idx = list(pool if pool is not None else range(len(grounding.episodes)))
    if scene is not None and spec is not None:
        idx = nearest_styles(grounding, idx, scene, spec)
    e = grounding.episodes[idx[int(rng.integers(len(idx)))]]
    path = (grounding.demo_paths or {}).get(e["episode"])          # Task 10f, from the pool file
    return episode_style(e, J=_small_rotation(rng, STYLE_JITTER_DEG),
                         dq=rng.uniform(-STYLE_JITTER_Q, STYLE_JITTER_Q, 2), path=path)


def demo_path(p: dict, e: dict) -> DemoPath | None:
    """DemoPath of grounding episode e from its pool entry p (style_pool.demo_paths:
    {"t", "pose": rows (x, y, z, rotvec), "t_onset", "t_pregrasp", "t_contact",
    "t_liftoff", "t_release"}); its tray pose only when localized in the images (vision).
    A path with a tracking glitch (a step > DEMO_MAX_STEP_DEG) is cut just before it when
    that is at or after the release onset (the retreat ends there); None (fallback motion)
    when the glitch comes earlier."""
    X = np.asarray(p["pose"], dtype=float)
    t = np.asarray(p["t"], dtype=float)
    T = np.tile(np.eye(4), (len(X), 1, 1))
    T[:, :3, 3], T[:, :3, :3] = X[:, :3], Rotation.from_rotvec(X[:, 3:]).as_matrix()
    step = np.degrees((Rotation.from_matrix(T[:-1, :3, :3]).inv() * Rotation.from_matrix(T[1:, :3, :3])).magnitude())
    bad = np.flatnonzero(step > DEMO_MAX_STEP_DEG)
    if len(bad):
        k = int(bad[0])                          # last good sample: k (the jump is k -> k + 1)
        if t[k] < float(p["t_release"]):
            return None
        t, T = t[:k + 1], T[:k + 1]
    tray = tuple(e["target_pose_L"]) if e.get("target_pose_source") == "vision" else None
    return DemoPath(t=t, T=T, t_onset=float(p["t_onset"]),
                    t_pregrasp=float(p["t_pregrasp"]), t_contact=float(p["t_contact"]),
                    t_release=float(p["t_release"]), tray_pose=tray,
                    t_liftoff=float(p["t_liftoff"]))


def episode_style(e: dict, J: np.ndarray | None = None, dq=None, path: dict | None = None) -> SkillStyle:
    """The style of grounding episode `e`; J (3,3) rotation jitter applied in the
    object yaw frame and dq (2,) finger jitter (None = no jitter). path: the episode's
    hand path entry of the pool file (style_pool.demo_paths; None = no DemoPath, every
    phase uses the minimum-jerk fallback)."""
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
    D = None if path is None else demo_path(path, e)
    # the closing onset relative to the contact, in traj rows (1 / fps apart)
    onset_s = (int(e["grip_onset_frame"]) - int(e["grip_contact_frame"])) * (traj[1, 0] - traj[0, 0])
    # fallback phase budgets: the demo's motion onset -> contact (else frame 0 -> contact),
    # contact -> release onset, release onset -> end
    t_contact = float(e["t_contact_s"])
    return SkillStyle(
        grasp_T_obj=T_obj,
        obj_yaw_demo=yaw,
        grip_traj_real=traj,
        grip_onset_s=float(onset_s),
        grasp_q_real=q,
        approach_dir_L=J @ Ry @ np.asarray(e["approach_dir_L"], dtype=float),
        pregrasp_dist=float(e["pregrasp_dist"]),
        lift_h=max(float(e["lift_h"]), MIN_LIFT_H),
        transit_h=float(e["transit_h"]),
        place_release_h=s.place_release_h,
        speed=s.speed,
        settle_s=s.settle_s,
        grip_s=s.grip_s,
        approach_s=t_contact if D is None else D.t_contact - D.t_onset,
        # the demo carry (t_carry_s) runs from the grasp frame, before the contact
        carry_s=float(e["t_carry_s"]) - (t_contact - float(e["t_grasp_s"])),
        retreat_s=float(e["t_retreat_s"]),
        reach_idle_s=None if D is None else D.t_onset,
        demo=D,
    )

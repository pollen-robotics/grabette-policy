"""Solver skills and the timed waypoint plan they produce.

A skill maps the current `SceneState` (object poses in the level frame L and
where the gripper is) to a list of timed gripper waypoints (root pose in L +
grip command; root = the rig's pose frame, dcam_left / oak_l). Skills know
nothing about the embodiment beyond its gripper scene (`SceneState.scene_xml`):
the runner chains them and the embodiment executes the resulting `Plan`.

Grasp geometry (Gripette = fixed thumb + one closing finger, both in the root
x-z plane, the finger closing along -x toward the thumb). The grasp copies one
real demo grasp (see `default_style`), a FINGERTIP pinch:
* Orientation: `grasp_R_obj` is the root orientation in the object's yaw frame
  (L rotated by the object yaw). The grasp yaw psi is the object yaw snapped,
  modulo the object's symmetry (90 deg for a square box), to the equivalent yaw
  closest to 0 (L forward, the start heading); root = Rz(psi) @ grasp_R_obj.
* Position: the fingertip midpoint (`frames.fingertip_point_in_root` at the
  close target `grasp_q_real`) goes on the object centre + `grasp_offset_obj`
  (object yaw frame psi). If that would put any gripper mesh vertex, visual
  meshes included (open or at the close target), less than TABLE_CLEARANCE
  above the table, the pose is raised along L's z just enough: the real pads
  are compliant, the sim gripper must not visibly go through the table.
* Approach: straight along `approach_dir_L` (also in the object yaw frame)
  from `pregrasp_dist` back.
"""
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .frames import fingertip_point_in_root, mesh_points_in_root
from .registry import register_skill

# Gripper points kept TABLE_CLEARANCE above the table at the grasp: every mesh
# vertex, visual ones included (the runner's table-penetration check sees them
# all). Module-level so tests can swap it.
table_points_in_root = mesh_points_in_root

Grip = Literal["open", "close", "hold"]

# Rotation speed used to time a segment (rad/s), alongside `style.speed`.
ROT_SPEED = 1.5
# Shortest segment (s): keeps tiny moves from becoming velocity spikes.
MIN_SEGMENT_S = 0.2


@dataclass
class Waypoint:
    """Timed gripper target. `T_L` is the (4,4) root pose in the level frame L;
    `grip` is the gripper command from this waypoint on ("hold" = keep the previous one).
    `close_q_real` (only for "close"): finger target, REAL convention (0 = open,
    + = closing); None = close to the joint limits."""
    t: float
    T_L: np.ndarray
    grip: Grip
    close_q_real: np.ndarray | None = None


@dataclass
class Plan:
    """Waypoints sorted by time. Pose is interpolated (lerp + slerp), grip is a step function."""
    waypoints: list[Waypoint]

    @property
    def duration(self) -> float:
        return self.waypoints[-1].t

    def _index(self, t: float) -> int:
        """Index of the waypoint whose grip applies at t (last one with w.t <= t, clamped)."""
        i = int(np.searchsorted([w.t for w in self.waypoints], t, side="right")) - 1
        return min(max(i, 0), len(self.waypoints) - 1)

    def close_q_real(self, t: float) -> np.ndarray | None:
        """`close_q_real` of the waypoint whose grip applies at t."""
        return self.waypoints[self._index(t)].close_q_real

    def sample(self, t: float) -> tuple[np.ndarray, Grip]:
        """(T_L (4,4), grip) at time t; clamped to the first / last waypoint outside the plan."""
        wps = self.waypoints
        if t <= wps[0].t:
            return np.array(wps[0].T_L, dtype=float), wps[0].grip
        if t >= wps[-1].t:
            return np.array(wps[-1].T_L, dtype=float), wps[-1].grip
        i = self._index(t)
        a, b = wps[i], wps[i + 1]
        s = (t - a.t) / (b.t - a.t)
        Ta, Tb = np.asarray(a.T_L, dtype=float), np.asarray(b.T_L, dtype=float)
        T = np.eye(4)
        T[:3, 3] = (1 - s) * Ta[:3, 3] + s * Tb[:3, 3]
        rots = Rotation.from_matrix(np.stack([Ta[:3, :3], Tb[:3, :3]]))
        T[:3, :3] = Slerp([0.0, 1.0], rots)(s).as_matrix()
        return T, a.grip


# --- style -------------------------------------------------------------------

# Default grasp = ONE real demo grasp, the medoid of the red-cube grounding
# (tasks/red_cube_green_tray/grounding.json): the kept episode whose
# standardized (grasp tilt, grasp proximal, grasp distal) is closest to their
# joint median. Kept index 146 = clean episode 158 (raw/orig episode 160):
# tilt 54.6 deg (demo p10/p50/p90 46.5/53.8/60.3), q_real (0.931, 0.728)
# (p50 0.939, 0.696). Per-channel medians are not used: the grasp distal is
# bimodal (34/163 grasps near 0, 129 around 0.74), so medians could mix two
# grasps no human made; the medoid is in the main (distal ~0.74) mode.
# Rotations / directions are re-expressed in the object yaw frame (L rotated by
# the episode's object yaw; -43.9 deg = the grasp heading with fingertip object
# poses, -17.3 deg = the cube's measured yaw with vision ones, see below).
# tests/test_skills.py re-derives them from grounding.json.
# Task 10a (poses = dcam_left, not oak_l): same medoid and grasp_R_obj; the
# approach / pre-grasp of the (moved) fingertip point were re-derived.
# Task 10a-fix (per-device pose-origin offset + vision object pose): same medoid,
# but its object yaw is now the cube's measured yaw (vision, mod 90 deg: -17.3 deg)
# instead of the grasp heading (-43.9 deg), so grasp_R_obj / approach are
# re-expressed in the cube's own frame; pre-grasp re-derived (was 0.10251).
# Task 10a-fix2 (measured rig correction with rotation dR + cam0 time offset): the
# rotation changes every grasp tilt, so the medoid is now episode 155 (vision yaw
# -27.8 deg); all four constants re-derived from it (10a-fix: episode 158).
# Task 10a-mount (per-unit cam0 mount in vision): same medoid, its vision yaw is now
# -26.1 deg, so grasp_R_obj / approach turn by 1.7 deg about z (q, pre-grasp unchanged).
GRASP_R_OBJ = ((0.6797018881, -0.003713936, 0.7334790726),
               (-0.419820289, -0.821960995, 0.3848779646),
               (0.6014617762, -0.5695316755, -0.5602476259))
GRASP_Q_REAL = (0.9503011107444763, 0.6773292422294617)       # (proximal, distal), real
APPROACH_DIR_OBJ = (0.7136803599, 0.0921174695, -0.6943880153)  # 44.0 deg below horizontal
PREGRASP_DIST = 0.0928398388529768
# Same medoid episode: the fingertip midpoint (= object centre) is 60.2 mm above
# the table at the release (demo p10/p50/p90 19/57/113 mm). For the red cube
# (half-height 12.5 mm) in the tray (2 mm floor) that is a 45.7 mm gap: the cube
# is let go above the 30 mm rim, as the demos do. A lower release (Task 6: 20 mm)
# makes the opening finger hit the tray wall. (Regrounded in dcam_left, Task 10a,
# the medoid's release point is 70.0 mm; the value is kept, see the 10a report.
# With the pose-origin offset, Task 10a-fix, it is 52.1 mm; still kept. Task
# 10a-fix2's medoid, episode 155, releases at 18.0 mm; still kept.)
PLACE_RELEASE_H = 0.0602 - 0.0125 - 0.002
# Minimum height of the whole gripper (every mesh vertex) above the table at the
# grasp (m). The runner fails an episode whose gripper geometry goes more than
# 1 mm below the table top; this keeps the plan clear of it with margin for the
# compliant weld.
TABLE_CLEARANCE = 0.002


@dataclass
class SkillStyle:
    """How a skill moves. Lengths in metres, times in seconds; frames: L.

    grasp_R_obj: (3,3) root orientation at the grasp, in the object yaw frame.
    grasp_q_real: (2,) finger close target (proximal, distal), real convention.
    approach_dir_L: unit approach direction, in the object yaw frame (= in L
        for an object at yaw 0; re-yawed with the grasp, see module doc).
    pregrasp_dist: the pre-grasp sits this far back along the approach direction.
    grasp_offset_obj: fingertip midpoint relative to the object centre, in the
        object yaw frame (see module doc). Zero by default: the grounding
        defines the object position AS the fingertip midpoint at the grasp.
    lift_h: straight lift of the held object after the grasp.
    transit_h: height of the held object's centre above the table in transit.
    place_release_h: gap between the object bottom and the support at release.
    speed: Cartesian speed (m/s).
    settle_s: pause at the grasp / release pose before the gripper acts.
    grip_s: time given to the gripper to close or open. Not in the brief's list:
        added because a torque-capped close is slower than the command ramp
        (1.0 s keeps margin for ramps 0.2-0.8 s; see embodiments/floating.py).
    approach_s, carry_s, retreat_s: phase timing (demo durations, see
        sampling.sample_style), the minimum total duration of the moves of the
        pick approach (start -> pre-grasp -> grasp), of the carry (lift ->
        transit -> release pose) and of the retreat. The phase's moves are
        slowed down uniformly to fill it, never sped up past `speed` /
        ROT_SPEED. None = moves at `speed` only.
    """
    grasp_R_obj: np.ndarray = field(default_factory=lambda: np.array(GRASP_R_OBJ))
    grasp_q_real: np.ndarray = field(default_factory=lambda: np.array(GRASP_Q_REAL))
    approach_dir_L: np.ndarray = field(default_factory=lambda: np.array(APPROACH_DIR_OBJ))
    pregrasp_dist: float = PREGRASP_DIST
    grasp_offset_obj: np.ndarray = field(default_factory=lambda: np.zeros(3))
    lift_h: float = 0.10
    transit_h: float = 0.15
    place_release_h: float = PLACE_RELEASE_H
    speed: float = 0.25
    settle_s: float = 0.4
    grip_s: float = 1.0
    approach_s: float | None = None
    carry_s: float | None = None
    retreat_s: float | None = None


def default_style() -> SkillStyle:
    return SkillStyle()


# --- scene state -------------------------------------------------------------

@dataclass
class SceneState:
    """What a skill sees. poses: name -> (x, y, yaw) in L (objects rest on the
    table); objects: name -> ObjectSpec; T_L: current root pose in L at time t;
    scene_xml: the executing embodiment's floating scene (its rig's), whose gripper
    geometry the grasp is planned with (None = rig.default_rig()'s)."""
    poses: dict[str, tuple[float, float, float]]
    objects: dict
    T_L: np.ndarray
    t: float = 0.0
    scene_xml: Path | None = None


# --- geometry helpers --------------------------------------------------------

# Shapes are dispatched on `ospec.shape` (spec.py imports this module, so no
# spec classes here).

def _half_height(ospec) -> float:
    """Height of the object's centre above its footprint (the body origin)."""
    if ospec.shape == "box":
        return ospec.size[2] / 2
    if ospec.shape == "cylinder":
        return ospec.height / 2
    if ospec.shape == "sphere":
        return ospec.radius
    raise NotImplementedError(f"pick/place: shape '{ospec.shape}' not supported yet")


def _support_top(ospec) -> float:
    """Height, above the target's footprint, of the surface an object is placed on."""
    if ospec.shape == "tray":
        return ospec.wall                       # tray floor
    if ospec.shape == "box":
        return ospec.size[2]                    # on top of the box
    if ospec.shape == "cylinder":
        return ospec.height
    raise NotImplementedError(f"place: target shape '{ospec.shape}' not supported yet")


def _yaw_symmetry(ospec) -> float | None:
    """Yaw period of the object's footprint (None = any yaw)."""
    if ospec.shape == "box":
        return math.pi / 2 if math.isclose(ospec.size[0], ospec.size[1]) else math.pi
    if ospec.shape in ("cylinder", "sphere"):
        return None
    return 2 * math.pi


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def gripper_R(heading: float, tilt: float) -> np.ndarray:
    """Root (pose-frame) orientation in L: finger axis (z) `tilt` off straight down toward
    `heading`, jaw axis (x) horizontal, camera up (y has a downward component)."""
    c, s = math.cos(tilt), math.sin(tilt)
    R0 = np.array([[0.0, -c, s],                # columns: x, y, z for heading 0
                   [-1.0, 0.0, 0.0],
                   [0.0, -s, -c]])
    return _rz(heading) @ R0


def _grasp(state: SceneState, obj: str, style: SkillStyle):
    """(T_L of the root at the grasp, object centre in L, unit approach direction in L)."""
    from .writer import real_grip_to_sim         # lazy: writer -> spec -> skills
    x, y, yaw = state.poses[obj]
    ospec = state.objects[obj]
    period = _yaw_symmetry(ospec)
    # grasp yaw: the object yaw, modulo its symmetry, closest to 0 (L forward)
    psi = 0.0 if period is None else yaw - period * round(yaw / period)
    Rpsi = _rz(psi)
    R = Rpsi @ Rotation.from_matrix(np.asarray(style.grasp_R_obj, dtype=float)).as_matrix()
    a = Rpsi @ np.asarray(style.approach_dir_L, dtype=float)
    q_sim = real_grip_to_sim(np.asarray(style.grasp_q_real, dtype=float)[None])[0]
    centre = np.array([x, y, _half_height(ospec)])
    tip = centre + Rpsi @ np.asarray(style.grasp_offset_obj, dtype=float)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = tip - R @ fingertip_point_in_root(*q_sim, state.scene_xml)[:3, 3]
    # raise if any gripper geometry, visual meshes included (open, or at the close
    # target) would come within TABLE_CLEARANCE of the table
    low = min(float((T[:3, 3] + table_points_in_root(*q, state.scene_xml) @ R.T)[:, 2].min())
              for q in ((0.0, 0.0), q_sim))
    T[2, 3] += max(0.0, TABLE_CLEARANCE - low)
    return T, centre, a / np.linalg.norm(a)


def _moved(T: np.ndarray, d) -> np.ndarray:
    out = np.array(T, dtype=float)
    out[:3, 3] += d
    return out


def _seg_time(Ta: np.ndarray, Tb: np.ndarray, style: SkillStyle) -> float:
    dist = float(np.linalg.norm(Tb[:3, 3] - Ta[:3, 3]))
    ang = float(np.linalg.norm(Rotation.from_matrix(Ta[:3, :3].T @ Tb[:3, :3]).as_rotvec()))
    return max(dist / style.speed, ang / ROT_SPEED, MIN_SEGMENT_S)


class _Chain:
    """Builds a waypoint list from the current pose and time."""

    def __init__(self, T: np.ndarray, t: float, style: SkillStyle):
        self.T, self.t, self.style, self.wps = np.array(T, dtype=float), t, style, []

    def move(self, T: np.ndarray, grip: Grip = "hold") -> None:
        self.t += _seg_time(self.T, T, self.style)
        self.T = np.array(T, dtype=float)
        self.wps.append(Waypoint(self.t, self.T.copy(), grip))

    def wait(self, dt: float, grip: Grip = "hold") -> None:
        self.t += dt
        self.wps.append(Waypoint(self.t, self.T.copy(), grip))

    def stretch(self, i0: int, t0: float, budget: float | None) -> None:
        """Slow the segments of wps[i0:] (starting at time t0) down uniformly so they
        last at least `budget` seconds; never faster than planned. None = no-op."""
        total = self.t - t0
        if budget is None or budget <= total:
            return
        k = budget / total
        for w in self.wps[i0:]:
            w.t = t0 + k * (w.t - t0)
        self.t = self.wps[-1].t


# --- skills ------------------------------------------------------------------

@register_skill("pick")
def pick(scene_state: SceneState, object: str, style: SkillStyle) -> list[Waypoint]:
    """Move to the pre-grasp (open), push in along the approach direction, settle,
    close. Ends at the grasp pose with the gripper closed on the object."""
    T_grasp, _, a = _grasp(scene_state, object, style)
    ch = _Chain(scene_state.T_L, scene_state.t, style)
    ch.move(_moved(T_grasp, -style.pregrasp_dist * a), "open")
    ch.move(T_grasp, "open")
    ch.stretch(0, scene_state.t, style.approach_s)
    ch.wait(style.settle_s, "close")             # closing starts here
    ch.wps[-1].close_q_real = np.array(style.grasp_q_real, dtype=float)
    ch.wait(style.grip_s, "hold")
    return ch.wps


@register_skill("place")
def place(scene_state: SceneState, object: str, target: str, style: SkillStyle) -> list[Waypoint]:
    """Lift the held object, carry it over the target at transit height, lower it
    to `place_release_h` above the target's support, open, back out and up.

    Assumes the object is held as `pick` grasped it (same gripper-object pose):
    the gripper keeps its orientation, so the object moves by pure translation.
    """
    T_grasp, c_pick, a = _grasp(scene_state, object, style)
    tx, ty, _ = scene_state.poses[target]
    z_release = _support_top(scene_state.objects[target]) + \
        _half_height(scene_state.objects[object]) + style.place_release_h
    T = scene_state.T_L

    def gripper_for(c):                          # gripper pose putting the object centre at c
        return _moved(T_grasp, np.asarray(c) - c_pick)

    ch = _Chain(T, scene_state.t, style)
    ch.move(_moved(T, [0.0, 0.0, style.lift_h]))
    ch.move(gripper_for([tx, ty, style.transit_h]))
    T_release = gripper_for([tx, ty, z_release])
    ch.move(T_release)
    ch.stretch(0, scene_state.t, style.carry_s)
    ch.wait(style.settle_s, "open")              # release
    ch.wait(style.grip_s, "hold")
    i0, t0 = len(ch.wps), ch.t
    ch.move(_moved(T_release, -style.pregrasp_dist * a))
    ch.move(_moved(ch.T, [0.0, 0.0, style.lift_h]))
    ch.stretch(i0, t0, style.retreat_s)
    return ch.wps

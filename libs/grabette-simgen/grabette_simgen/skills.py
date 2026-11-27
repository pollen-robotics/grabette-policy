"""Solver skills and the timed waypoint plan they produce.

A skill maps the current `SceneState` (object poses in the level frame L and
where the gripper is) to a list of timed gripper waypoints (oak_l pose in L +
grip command). Skills know nothing about the embodiment: the runner chains
them and the embodiment executes the resulting `Plan`.

Grasp geometry (Gripette = fixed thumb + one closing finger, both in the oak_l
x-z plane, the finger closing along -x toward the thumb):
* The gripper points along `approach_dir_L` (oak_l z = finger axis = approach
  direction) with its jaw axis (oak_l x) horizontal, i.e. the wrist camera
  stays upright and the fingers pinch sideways, as a human holds the Grabette.
* The heading (yaw of the approach direction) snaps to the object yaw modulo
  the object's symmetry (90 deg for a square box), choosing the symmetric yaw
  closest to the nominal heading of `approach_dir_L`.
* `grasp_offset_obj` is where `gripper_center` goes relative to the object's
  centre, expressed in the object frame re-yawed to that grasp heading (an
  equivalent object frame under its symmetry).
"""
import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .frames import grasp_point_in_oak
from .registry import register_skill

Grip = Literal["open", "close", "hold"]

# Rotation speed used to time a segment (rad/s), alongside `style.speed`.
ROT_SPEED = 1.5
# Shortest segment (s): keeps tiny moves from becoming velocity spikes.
MIN_SEGMENT_S = 0.2


@dataclass
class Waypoint:
    """Timed gripper target. `T_L` is the (4,4) oak_l pose in the level frame L;
    `grip` is the gripper command from this waypoint on ("hold" = keep the previous one)."""
    t: float
    T_L: np.ndarray
    grip: Grip


@dataclass
class Plan:
    """Waypoints sorted by time. Pose is interpolated (lerp + slerp), grip is a step function."""
    waypoints: list[Waypoint]

    @property
    def duration(self) -> float:
        return self.waypoints[-1].t

    def sample(self, t: float) -> tuple[np.ndarray, Grip]:
        """(T_L (4,4), grip) at time t; clamped to the first / last waypoint outside the plan."""
        wps = self.waypoints
        if t <= wps[0].t:
            return np.array(wps[0].T_L, dtype=float), wps[0].grip
        if t >= wps[-1].t:
            return np.array(wps[-1].T_L, dtype=float), wps[-1].grip
        i = int(np.searchsorted([w.t for w in wps], t, side="right")) - 1
        a, b = wps[i], wps[i + 1]
        s = (t - a.t) / (b.t - a.t)
        Ta, Tb = np.asarray(a.T_L, dtype=float), np.asarray(b.T_L, dtype=float)
        T = np.eye(4)
        T[:3, 3] = (1 - s) * Ta[:3, 3] + s * Tb[:3, 3]
        rots = Rotation.from_matrix(np.stack([Ta[:3, :3], Tb[:3, :3]]))
        T[:3, :3] = Slerp([0.0, 1.0], rots)(s).as_matrix()
        return T, a.grip


# --- style -------------------------------------------------------------------

# Default grasp, tuned for the 25 mm red cube on the floating Gripette (task-6
# report has the sweeps). Approach 75 deg off vertical (15 deg below
# horizontal), heading +x of L (reaching forward, away from the start pose),
# jaw horizontal. The default offset puts the cube centre ~5 mm toward the
# finger and ~2.5 cm deep in the jaw, low enough that the pads (46 mm wide
# along oak_l y) rest ~5 mm "into" the table plane, i.e. lightly on the table
# through the compliant mocap weld, so the cube sits mid-pad instead of at the
# pad's lower edge (where it tips out). Working window, 20/20 solves each:
# tilt 70-75 deg, offset z 13-18 mm (the most sensitive axis), offset x -9..-15 mm,
# offset y 0-10 mm, speed 0.15-0.35 m/s.
_DEFAULT_TILT = math.radians(75.0)


@dataclass
class SkillStyle:
    """How a skill moves. Lengths in metres, times in seconds; frames: L.

    approach_dir_L: unit approach direction = gripper finger axis at the grasp.
    pregrasp_dist: the pre-grasp sits this far back along the approach direction.
    grasp_offset_obj: gripper_center relative to the object centre, in the
        object frame yawed to the grasp heading (see module doc).
    lift_h: straight lift of the held object after the grasp.
    transit_h: height of the held object's centre above the table in transit.
    place_release_h: gap between the object bottom and the support at release.
    speed: Cartesian speed (m/s).
    settle_s: pause at the grasp / release pose before the gripper acts.
    grip_s: time given to the gripper to close or open. Not in the brief's list:
        added because a torque-capped close is slower than the command ramp
        (1.0 s keeps margin for caps 0.5-1.3 N.m and ramps 0.2-0.8 s).
    """
    approach_dir_L: np.ndarray = field(default_factory=lambda: np.array(
        [math.sin(_DEFAULT_TILT), 0.0, -math.cos(_DEFAULT_TILT)]))
    pregrasp_dist: float = 0.10
    grasp_offset_obj: np.ndarray = field(default_factory=lambda: np.array([-0.012, 0.005, 0.016]))
    lift_h: float = 0.10
    transit_h: float = 0.15
    place_release_h: float = 0.02
    speed: float = 0.25
    settle_s: float = 0.4
    grip_s: float = 1.0


def default_style() -> SkillStyle:
    return SkillStyle()


# --- scene state -------------------------------------------------------------

@dataclass
class SceneState:
    """What a skill sees. poses: name -> (x, y, yaw) in L (objects rest on the
    table); objects: name -> ObjectSpec; T_L: current oak_l pose in L at time t."""
    poses: dict[str, tuple[float, float, float]]
    objects: dict
    T_L: np.ndarray
    t: float = 0.0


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
    """oak_l orientation in L: finger axis (z) `tilt` off straight down toward
    `heading`, jaw axis (x) horizontal, camera up (y has a downward component)."""
    c, s = math.cos(tilt), math.sin(tilt)
    R0 = np.array([[0.0, -c, s],                # columns: x, y, z for heading 0
                   [-1.0, 0.0, 0.0],
                   [0.0, -s, -c]])
    return _rz(heading) @ R0


def _grasp(state: SceneState, obj: str, style: SkillStyle):
    """(T_L of oak_l at the grasp, object centre in L, gripper orientation)."""
    x, y, yaw = state.poses[obj]
    ospec = state.objects[obj]
    a = np.asarray(style.approach_dir_L, dtype=float)
    a = a / np.linalg.norm(a)
    tilt = math.acos(float(np.clip(-a[2], -1.0, 1.0)))
    nominal = math.atan2(a[1], a[0]) if math.hypot(a[0], a[1]) > 1e-9 else 0.0
    period = _yaw_symmetry(ospec)
    if period is None:
        heading = nominal
    else:                                        # symmetric yaw closest to the nominal heading
        heading = yaw + period * round((nominal - yaw) / period)
    R = gripper_R(heading, tilt)
    centre = np.array([x, y, _half_height(ospec)])
    gc = centre + _rz(heading) @ np.asarray(style.grasp_offset_obj, dtype=float)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = gc - R @ grasp_point_in_oak()[:3, 3]
    return T, centre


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


# --- skills ------------------------------------------------------------------

@register_skill("pick")
def pick(scene_state: SceneState, object: str, style: SkillStyle) -> list[Waypoint]:
    """Move to the pre-grasp (open), push in along the approach direction, settle,
    close. Ends at the grasp pose with the gripper closed on the object."""
    T_grasp, _ = _grasp(scene_state, object, style)
    a = T_grasp[:3, 2]                           # approach direction = finger axis
    ch = _Chain(scene_state.T_L, scene_state.t, style)
    ch.move(_moved(T_grasp, -style.pregrasp_dist * a), "open")
    ch.move(T_grasp, "open")
    ch.wait(style.settle_s, "close")             # closing starts here
    ch.wait(style.grip_s, "hold")
    return ch.wps


@register_skill("place")
def place(scene_state: SceneState, object: str, target: str, style: SkillStyle) -> list[Waypoint]:
    """Lift the held object, carry it over the target at transit height, lower it
    to `place_release_h` above the target's support, open, back out and up.

    Assumes the object is held as `pick` grasped it (same gripper-object pose):
    the gripper keeps its orientation, so the object moves by pure translation.
    """
    T_grasp, c_pick = _grasp(scene_state, object, style)
    tx, ty, _ = scene_state.poses[target]
    z_release = _support_top(scene_state.objects[target]) + \
        _half_height(scene_state.objects[object]) + style.place_release_h
    T = scene_state.T_L
    a = T[:3, 2]

    def gripper_for(c):                          # gripper pose putting the object centre at c
        return _moved(T_grasp, np.asarray(c) - c_pick)

    ch = _Chain(T, scene_state.t, style)
    ch.move(_moved(T, [0.0, 0.0, style.lift_h]))
    ch.move(gripper_for([tx, ty, style.transit_h]))
    T_release = gripper_for([tx, ty, z_release])
    ch.move(T_release)
    ch.wait(style.settle_s, "open")              # release
    ch.wait(style.grip_s, "hold")
    ch.move(_moved(T_release, -style.pregrasp_dist * a))
    ch.move(_moved(ch.T, [0.0, 0.0, style.lift_h]))
    return ch.wps

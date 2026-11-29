"""Solver skills and the timed waypoint plan they produce.

A skill maps the current `SceneState` (object poses in the level frame L and
where the gripper is) to a list of timed gripper waypoints (root pose in L +
grip command; root = the rig's pose frame, dcam_left / oak_l). Skills know
nothing about the embodiment beyond its gripper scene (`SceneState.scene_xml`):
the runner chains them and the embodiment executes the resulting `Plan`.

Grasp geometry (Gripette = fixed thumb + one closing finger, both in the root
x-z plane, the finger closing along -x toward the thumb). The grasp copies one
real demo grasp (see `default_style`), a FINGERTIP pinch:
* Pose (Task 10c): root = T_L_obj(psi) @ `grasp_T_obj`, the demo's real root
  pose at the finger contact frame (grounding.contact_frame; Task 10c fix 2, was
  the grasp frame, 0.28 s earlier with the hand still moving in) expressed in its
  object frame (object centre, object yaw; grounding.py). The object frame's yaw psi is the object yaw snapped,
  modulo the object's symmetry (90 deg for a square box), to the equivalent yaw
  closest to the style demo's object yaw (`obj_yaw_demo`), so the grasp heading
  in L stays the demo's (any yaw: psi = obj_yaw_demo). If the pose would put any
  gripper mesh vertex, visual meshes included (open or at the close target
  `grasp_q_real`), less than TABLE_CLEARANCE above the table, it is raised along
  L's z just enough: the real pads are compliant, the sim gripper must not
  visibly go through the table.
* Reach (Task 10e): start -> pre-grasp as the style demo's: a wait at the start
  pose (`reach_idle_s`, the demo's idle start), then REACH_KNOTS - 1 segments that
  follow the demo's rotation and translation progress over its motion
  (`reach_rot`, `reach_trans`, see style_pool.reach_profiles), in the demo's own
  motion time (`reach_motion_s`), then the push in the demo's pre-grasp -> contact
  time (`push_s`, never faster than the segment-time rule). Each knot is
  raised, like the grasp, if the open gripper would come within TABLE_CLEARANCE
  of the table (a demo translating before it turns carries the unturned gripper low).
* Approach: straight along `approach_dir_L` (also in the object yaw frame)
  from `pregrasp_dist` back.
* Fingers (Task 10c): around the grasp the plan commands the demo's own real
  finger angles (`grip_traj_real`, grip mode "track"), see `pick`. Two departures
  from the demo: the approach is flown with the fingers at sim open (0), wider than
  the real "open" (0.4-0.7 rad), and the hand is stationary at the grasp pose while
  the fingers close, whereas the demo hand is still moving in after the closing onset.
"""
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .frames import mesh_points_in_root
from .registry import register_skill

# Gripper points kept TABLE_CLEARANCE above the table at the grasp: every mesh
# vertex, visual ones included (the runner's table-penetration check sees them
# all). Module-level so tests can swap it.
table_points_in_root = mesh_points_in_root

Grip = Literal["open", "close", "hold", "track"]

# Rotation speed used to time a segment (rad/s), alongside `style.speed`.
ROT_SPEED = 1.5
# Shortest segment (s): keeps tiny moves from becoming velocity spikes.
MIN_SEGMENT_S = 0.2
# Knots of the reach progress profiles (Task 10e), at evenly spaced normalized times
# tau = linspace(0, 1, REACH_KNOTS) of the start -> pre-grasp move.
REACH_KNOTS = 16


@dataclass
class Waypoint:
    """Timed gripper target. `T_L` is the (4,4) root pose in the level frame L;
    `grip` is the gripper command from this waypoint on ("hold" = keep the previous one).
    `close_q_real` (only for "close"): finger target, REAL convention (0 = open,
    + = closing); None = close to the joint limits.
    `q_real` (only for "track"): the finger angles (real convention) at time t; the
    embodiment follows their linear interpolation across the plan's track waypoints."""
    t: float
    T_L: np.ndarray
    grip: Grip
    close_q_real: np.ndarray | None = None
    q_real: np.ndarray | None = None


@dataclass
class Plan:
    """Waypoints sorted by time. Pose is interpolated (lerp + slerp), grip is a step function."""
    waypoints: list[Waypoint]

    @property
    def duration(self) -> float:
        return self.waypoints[-1].t

    def track_q_real(self, t: float) -> np.ndarray:
        """(2,) real finger angles at t, linearly interpolated over the waypoints that
        carry `q_real` (clamped to the first / last of them)."""
        tw = [w for w in self.waypoints if w.q_real is not None]
        ts = np.array([w.t for w in tw])
        Q = np.array([w.q_real for w in tw], dtype=float)
        return np.array([np.interp(t, ts, Q[:, j]) for j in range(2)])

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
# Task 10c: same medoid (episode 155, grabette-35ed8c08). grasp_R_obj and the
# fingertip pinning are replaced by its grounded `grasp_T_obj` (rotation = the old
# GRASP_R_OBJ), plus its vision object yaw (`obj_yaw_demo`, -26.1 deg) and its real
# finger angles around the grasp (`grip_traj_real`, grounding.grip_traj: 30 rows,
# -0.367 s to +0.6 s). Task 10c fix 2 (grasp_T_obj and the traj origin at the finger
# contact frame): for this medoid the contact frame IS its grasp frame (65), so the
# constants are unchanged (re-derived, identical).
GRASP_T_OBJ = ((0.6797018881, -0.003713936, 0.7334790726, -0.06375129959),
               (-0.419820289, -0.821960995, 0.3848779646, 0.02079654884),
               (0.6014617762, -0.5695316755, -0.5602476259, 0.07700310476),
               (0.0, 0.0, 0.0, 1.0))
OBJ_YAW_DEMO = -0.45584973845566207
GRIP_TRAJ_REAL = (                     # (t - t_grasp (s), proximal, distal), real
    (-0.3666666667, 0.7505860329, 0.06548894197),
    (-0.3333333333, 0.7582241297, 0.1064649746),
    (-0.3, 0.7656834722, 0.1657713652),
    (-0.2666666667, 0.7697441578, 0.2238250971),
    (-0.2333333333, 0.771592319, 0.2632803619),
    (-0.2, 0.7746219635, 0.3050513566),
    (-0.1666666667, 0.7859700322, 0.359786123),
    (-0.1333333333, 0.8043567538, 0.4008986652),
    (-0.1, 0.8267956972, 0.4671205878),
    (-0.06666666667, 0.8553424478, 0.5211594701),
    (-0.03333333333, 0.8893159032, 0.5920475721),
    (0.0, 0.9332742095, 0.6413857937),
    (0.03333333333, 0.9464661479, 0.670439899),
    (0.06666666667, 0.9449321628, 0.678275466),
    (0.1, 0.9464661479, 0.6818132997),
    (0.1333333333, 0.9464661479, 0.6849991083),
    (0.1666666667, 0.9464661479, 0.6851917505),
    (0.2, 0.9464661479, 0.6849991083),
    (0.2333333333, 0.948000133, 0.6849991083),
    (0.2666666667, 0.948000133, 0.6849991083),
    (0.3, 0.948000133, 0.6849991083),
    (0.3333333333, 0.948000133, 0.6849991083),
    (0.3666666667, 0.948000133, 0.6849991083),
    (0.4, 0.948000133, 0.6849991083),
    (0.4333333333, 0.948000133, 0.6834651232),
    (0.4666666667, 0.948000133, 0.6834651232),
    (0.5, 0.948000133, 0.681931138),
    (0.5333333333, 0.9487795234, 0.6803972125),
    (0.5666666667, 0.9495341182, 0.6788632274),
    (0.6, 0.9495341182, 0.6788632274),
)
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
# 10a-fix2's medoid, episode 155, releases at 18.0 mm; still kept. Task 10d's estimated
# green tray, 48 mm rim and 3 mm floor: the cube's bottom is let go ~1 mm above the rim;
# kept, the solve tests pass.)
PLACE_RELEASE_H = 0.0602 - 0.0125 - 0.002
# Minimum height of the whole gripper (every mesh vertex) above the table at the
# grasp (m). The runner fails an episode whose gripper geometry goes more than
# 1 mm below the table top; this keeps the plan clear of it with margin for the
# compliant weld.
TABLE_CLEARANCE = 0.002


@dataclass
class SkillStyle:
    """How a skill moves. Lengths in metres, times in seconds; frames: L.

    grasp_T_obj: (4,4) root pose at the grasp in the object frame (object centre,
        object yaw; see module doc), the demo's real grasp pose.
    obj_yaw_demo: the style demo's object yaw in L (rad): picks the grasp heading
        among the object's symmetric yaws (see module doc).
    grip_traj_real: (M,3) rows (t relative to the demo's contact frame (s), proximal,
        distal (real convention)): the demo's finger angles over [closing onset
        - 0.2 s, contact + 0.6 s] (grounding.grip_traj), commanded by `pick`.
    grasp_q_real: (2,) finger angles at the hold (proximal, distal), real
        convention: the table-clearance check's closed fingers.
    approach_dir_L: unit approach direction, in the object yaw frame (= in L
        for an object at yaw 0; re-yawed with the grasp, see module doc).
    pregrasp_dist: the pre-grasp sits this far back along the approach direction.
    lift_h: straight lift of the held object after the grasp.
    transit_h: height of the held object's centre above the table in transit.
    place_release_h: gap between the object bottom and the support at release.
    speed: Cartesian speed (m/s).
    settle_s: pause at the grasp / release pose before the gripper acts (at the
        grasp, the fingers go from open to the first `grip_traj_real` angles).
    grip_s: time given to the gripper to open at the release. Not in the brief's
        list: added because a torque-capped move is slower than the command ramp
        (1.0 s keeps margin for ramps 0.2-0.8 s; see embodiments/floating.py).
    approach_s, carry_s, retreat_s: phase timing (demo durations, see
        sampling.sample_style), the minimum total duration of the moves of the
        pick approach (start -> pre-grasp -> grasp), of the carry (lift ->
        transit -> release pose) and of the retreat. The phase's moves are
        slowed down uniformly to fill it, never sped up past `speed` /
        ROT_SPEED. None = moves at `speed` only. With demo reach durations
        (`reach_motion_s` set) the pick approach is timed by those instead and
        approach_s is not used.
    reach_idle_s, reach_motion_s, push_s: the style demo's own reach timing (s,
        style_pool.reach_profiles): the wait at the start pose before its motion
        onset, the motion onset -> pre-grasp, and the pre-grasp -> contact push
        (floored at the segment-time rule). None (the default) = today's timing:
        no wait, segment-time moves stretched to approach_s.
    reach_rot, reach_trans: (REACH_KNOTS,) rotation / translation progress (0 -> 1,
        non-decreasing) of the motion after that wait, at the normalized motion times
        linspace(0, 1, REACH_KNOTS): the style demo's own (style_pool.reach_profiles);
        linear (the default) = the plain lerp + slerp of a single segment.
    """
    grasp_T_obj: np.ndarray = field(default_factory=lambda: np.array(GRASP_T_OBJ))
    obj_yaw_demo: float = OBJ_YAW_DEMO
    grip_traj_real: np.ndarray = field(default_factory=lambda: np.array(GRIP_TRAJ_REAL))
    grasp_q_real: np.ndarray = field(default_factory=lambda: np.array(GRASP_Q_REAL))
    approach_dir_L: np.ndarray = field(default_factory=lambda: np.array(APPROACH_DIR_OBJ))
    pregrasp_dist: float = PREGRASP_DIST
    lift_h: float = 0.10
    transit_h: float = 0.15
    place_release_h: float = PLACE_RELEASE_H
    speed: float = 0.25
    settle_s: float = 0.4
    grip_s: float = 1.0
    approach_s: float | None = None
    carry_s: float | None = None
    retreat_s: float | None = None
    reach_idle_s: float | None = None
    reach_motion_s: float | None = None
    push_s: float | None = None
    reach_rot: np.ndarray = field(default_factory=lambda: np.linspace(0.0, 1.0, REACH_KNOTS))
    reach_trans: np.ndarray = field(default_factory=lambda: np.linspace(0.0, 1.0, REACH_KNOTS))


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
    # object-frame yaw: the object yaw, modulo its symmetry, closest to the style
    # demo's object yaw (so the grasp heading in L stays the demo's)
    ref = style.obj_yaw_demo
    psi = ref if period is None else yaw + period * round((ref - yaw) / period)
    Rpsi = _rz(psi)
    a = Rpsi @ np.asarray(style.approach_dir_L, dtype=float)
    q_sim = real_grip_to_sim(np.asarray(style.grasp_q_real, dtype=float)[None])[0]
    centre = np.array([x, y, _half_height(ospec)])
    T_L_obj = np.eye(4)
    T_L_obj[:3, :3], T_L_obj[:3, 3] = Rpsi, centre
    T = T_L_obj @ np.asarray(style.grasp_T_obj, dtype=float)
    # raise if any gripper geometry, visual meshes included (open, or at the close
    # target) would come within TABLE_CLEARANCE of the table
    _clear_table(T, [table_points_in_root(*q, state.scene_xml) for q in ((0.0, 0.0), q_sim)])
    return T, centre, a / np.linalg.norm(a)


def _clear_table(T: np.ndarray, point_sets) -> None:
    """Raise root pose T (in place, along L's z) just enough that every point of each
    (N,3) root-frame set (gripper mesh vertices, `table_points_in_root`) is
    TABLE_CLEARANCE above the table."""
    low = min(float((T[:3, 3] + P @ T[:3, :3].T)[:, 2].min()) for P in point_sets)
    T[2, 3] += max(0.0, TABLE_CLEARANCE - low)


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

    def move(self, T: np.ndarray, grip: Grip = "hold", min_dt: float = 0.0) -> None:
        """Move to T in the segment time (`_seg_time`), at least min_dt."""
        self.t += max(_seg_time(self.T, T, self.style), min_dt)
        self.T = np.array(T, dtype=float)
        self.wps.append(Waypoint(self.t, self.T.copy(), grip))

    def profiled_move(self, T: np.ndarray, rot, trans, grip: Grip = "hold", clear=None,
                      idle_s: float | None = None, motion_s: float | None = None) -> None:
        """Move to T: hold the current pose for idle_s (a waypoint, if > 0), then one
        waypoint per profile knot k >= 1 over motion_s: at time idle_s + tau_k x motion_s
        (tau = linspace(0, 1, len(rot))), position = lerp(start, T, trans[k]), rotation =
        slerp(start, T, rot[k]). motion_s None = no wait, the segment time (`move`);
        motion_s is floored at the segment time (as `move`'s min_dt): a demo motion time
        drawn with another scene can be too short for this start -> T distance / angle.
        `clear` (optional) is applied to each intermediate knot pose (in place); the
        path between knots is not checked (the runner's penetration check is the gate).
        Linear profiles, no wait = `move`."""
        T0, t0 = self.T, self.t
        seg = _seg_time(T0, T, self.style)
        idle_s, motion_s = idle_s or 0.0, seg if motion_s is None else max(motion_s, seg)
        if idle_s > 0:
            self.wps.append(Waypoint(t0 + idle_s, T0.copy(), grip))
        slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([T0[:3, :3], T[:3, :3]])))
        tau = np.linspace(0.0, 1.0, len(rot))
        for k in range(1, len(tau)):
            Tk = np.array(T, dtype=float)          # last knot: exactly T (profiles end at 1)
            if k < len(tau) - 1:
                Tk[:3, :3] = slerp(rot[k]).as_matrix()
                Tk[:3, 3] = (1 - trans[k]) * T0[:3, 3] + trans[k] * Tk[:3, 3]
                if clear is not None:
                    clear(Tk)
            self.wps.append(Waypoint(t0 + idle_s + tau[k] * motion_s, Tk, grip))
        self.t, self.T = t0 + idle_s + motion_s, np.array(T, dtype=float)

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
    """Move to the pre-grasp (open) along the style demo's reach progress profiles,
    push in along the approach direction, then, hand
    still at the grasp pose, "track": over settle_s the fingers go from open to the first
    `grip_traj_real` angles, then follow the demo's own angles to contact + 0.6 s. Ends at
    the grasp pose holding the last demo angles (a later "hold" keeps them)."""
    T_grasp, _, a = _grasp(scene_state, object, style)
    ch = _Chain(scene_state.T_L, scene_state.t, style)
    # reach (Task 10e): start -> pre-grasp as the style demo's: its idle wait, then its
    # rotation and translation progress (REACH_KNOTS - 1 waypoints) over its motion
    # time (never faster than the segment-time rule), each knot kept TABLE_CLEARANCE
    # above the table with the fingers open (clearance enforced at the knots only;
    # the runner's 1 mm table-penetration check on the executed episode is the gate)
    open_pts = [table_points_in_root(0.0, 0.0, scene_state.scene_xml)]
    ch.profiled_move(_moved(T_grasp, -style.pregrasp_dist * a), style.reach_rot, style.reach_trans,
                     "open", clear=lambda Tk: _clear_table(Tk, open_pts),
                     idle_s=style.reach_idle_s, motion_s=style.reach_motion_s)
    if style.reach_motion_s is None:             # no demo reach timing: as before Task 10e
        ch.move(T_grasp, "open")
        ch.stretch(0, scene_state.t, style.approach_s)
    else:                                        # the demo's push time, never faster than the rule
        ch.move(T_grasp, "open", min_dt=style.push_s or 0.0)
    # "track" from here: the fingers are open (command 0) on arrival and move, over
    # settle_s, to the first demo angles, then follow the demo's own finger angles
    # (grip_traj_real, its time origin = the demo contact frame), hand at the grasp
    traj = np.asarray(style.grip_traj_real, dtype=float)
    ch.wps[-1].grip, ch.wps[-1].q_real = "track", np.zeros(2)
    t0 = ch.t + style.settle_s - traj[0, 0]      # plan time of the demo contact frame
    for t, *q in traj:
        ch.wps.append(Waypoint(t0 + t, T_grasp.copy(), "track", q_real=np.array(q)))
    ch.t = ch.wps[-1].t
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

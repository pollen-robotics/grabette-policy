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
* Motion (Task 10f, design task-10f-design.md): each free-space phase reuses the
  style demo's own 6-DoF hand path (`SkillStyle.demo`, a `DemoPath`), anchored to
  the sim objects, so its speed profile, curvature and rotations are human:
  - reach + push (demo frame 0 -> contact): the path re-anchored so its contact pose
    lands on the sim grasp (= the demo path in the demo object frame, attached to the
    sim object). A start correction (sim start vs the anchored demo frame 0) is
    applied fully until the demo motion onset (the idle keeps the demo's own drift),
    then fades with a minimum-jerk weight to 0 at the demo pre-grasp frame: the final
    approach is the exact object-relative human approach.
  - carry (lift-off -> release onset): the path in the demo tray frame mapped onto the
    sim tray. It starts at the demo's lift-off (`DemoPath.t_liftoff`, the first frame
    after contact where the hand has left its contact pose), not at contact: the sim's
    own close (pause, ramp, settle at rest) replaces the demo's contact -> lift-off
    segment, where the hand drifts while the fingers close (dragging the weakly held sim
    cube over the table there lost it: Task 10f fix round 1). The path is mapped onto
    the sim tray (its yaw representative closest to the demo's) and raised if the held
    cube would end below the `z_release` rule; a start correction (sim grasp vs the
    mapped demo lift-off pose) fades to 0 at the release.
  - retreat (release -> demo end): the same tray-frame path, rigidly attached.
  Corrections are translation + scaled rotation vector (`_corrected`). Each moving
  part keeps the demo's time stamps, scaled by the warped / demo path length (or, if
  larger, rotation) ratio bounded to WARP_TIME_SCALE, never faster than the segment-time rule (`_seg_time`
  of its chord). The warped phases are emitted as one waypoint per demo sample,
  except near their ends that adjoin a still hand (Task 10g, `_eased`): there the
  timing is eased so the hand starts / stops from rest on the same path.
* Fallback (A): a phase uses the straight waypoints (reach: start -> pre-grasp along
  `approach_dir_L` -> grasp; carry: lift, transit, release; retreat: back out, up),
  each segment with quintic minimum-jerk timing (rest at every waypoint), emitted
  every SAMPLE_DT, when the style has no demo path, the correction is too large
  (WARP_MAX_TRANS_FRAC of the phase chord, WARP_MAX_ROT_DEG), the warped samples
  would need more than WARP_MAX_RAISE of z raise to keep the gripper TABLE_CLEARANCE
  above the table (smaller raises are applied, as for the grasp), the carry puts the
  held cube into the tray walls, or (carry / retreat) the demo tray was not localized
  in its images. The retreat falls back
  with the carry (it starts at the warped release pose).
* Fingers (Task 10f, sequential close): the hand comes to rest at the grasp pose
  with the fingers at sim open (0, wider than the real "open"), pauses
  PRE_CLOSE_PAUSE_S, then the fingers ("track") go from 0 to the demo's angles at its
  closing onset over OPEN_TO_ONSET_S and follow the demo's own closing ramp to its
  contact frame, then move to the demo's squeeze (its last `grip_traj_real` angles,
  contact + 0.6 s) over GRIP_SETTLE_S, hand still, and hold it GRIP_HOLD_S (Task 10g);
  the carry starts after. (Ending at
  the hold median `grasp_q_real` instead loses low-distal grasps: in sim the finger
  reaches that command unblocked, so nothing squeezes the cube.) The real human closes while
  still moving in (onset ~0.8 s before contact); the sim closes at rest (accepted
  mismatch, see the design). The release is sequential too: rest at the release
  pose, settle_s, open, grip_s, then the retreat.
"""
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation, Slerp

from .frames import mesh_points_in_root
from .registry import register_skill

# Gripper points kept TABLE_CLEARANCE above the table at the grasp: every mesh
# vertex, visual ones included (the runner's table-penetration check sees them
# all). Module-level so tests can swap it.
table_points_in_root = mesh_points_in_root

Grip = Literal["open", "close", "hold", "track"]

# Rotation speed used to time a segment (rad/s, mean over the segment), alongside
# `style.speed`. A quintic minimum-jerk segment peaks at 1.875 x its mean speed: 1.25 rad/s
# peaks at 2.34 rad/s = 4.5 deg per 30 fps frame, under chunkrel's 5 deg/frame rotation-jump
# cap (Task 11a fix round 1; 1.5 peaked at 5.4 deg/frame on fallback reaches).
ROT_SPEED = 1.25
# Shortest segment (s): keeps tiny moves from becoming velocity spikes.
MIN_SEGMENT_S = 0.2
# Sequential close (Task 10f, design option b): hand at rest at the grasp pose with
# the fingers open for PRE_CLOSE_PAUSE_S; then open (0) -> the demo's closing-onset
# angles over OPEN_TO_ONSET_S, the demo's closing ramp to contact, and its squeeze (last
# grip_traj_real angles) reached GRIP_SETTLE_S later (design start value), before the carry.
# OPEN_TO_ONSET_S = 0.4 s, the old settle ramp's time (and CLOSE_RAMP_S): with 0.2 s the
# finger strikes the cube and the reaction pushes the gripper up to 2.9 mm into the
# table (style pool 145/163, styles 0, 8, 11, 18, 24, 28, 64 at 0/5); 0.4 s: 5/5 each.
PRE_CLOSE_PAUSE_S = 0.3
OPEN_TO_ONSET_S = 0.4
GRIP_SETTLE_S = 0.2
# Still hold at the squeeze before the lift (Task 10g; the design's hold after the ramp).
GRIP_HOLD_S = 0.1
# Warp fallback thresholds (Task 10f): translation correction > WARP_MAX_TRANS_FRAC x
# the phase chord, or rotation correction > WARP_MAX_ROT_DEG. Design start values 0.4 /
# 45 deg; set from the measured distribution (task-10f report, 400 mixed draws, plans
# only): reach translation p50 / p90 / p95 0.26 / 0.55 / 0.66, rotation p95 30 deg;
# carry 0.16 / 0.35 / 0.43, p95 34 deg. 0.4 -> reach fallback 32%; 0.6 -> 13% (carry 6%).
WARP_MAX_TRANS_FRAC = 0.6
WARP_MAX_ROT_DEG = 45.0
# Warped samples are raised (z only) to keep the gripper TABLE_CLEARANCE above the
# table, as the grasp is (the demo hand presses its compliant pads on the table just
# after contact); a phase needing more than this falls back.
WARP_MAX_RAISE = 0.005
# Bounds of a warped phase's time scale (warped / demo path length or rotation, `_scaled_dur`).
WARP_TIME_SCALE = (0.7, 1.5)
# Waypoint spacing of the minimum-jerk fallback (s); the demo paths are 15 Hz too.
SAMPLE_DT = 1.0 / 15.0
# Ease of a warped phase's end that adjoins a still hand (Task 10g, `_eased`): the last /
# first EASE_S of demo time is retimed so the hand speed goes to 0 there; waypoints every
# EASE_DT inside the eased windows.
EASE_S = 0.2
EASE_DT = 0.01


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
# Its closing onset (grip_onset_frame) relative to its contact frame (s): the first
# GRIP_TRAJ_REAL row is GRIP_PRE_S (0.2 s) before it.
GRIP_ONSET_S = -0.1666666667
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
class DemoPath:
    """The style demo's own hand path (Task 10f, style_pool.demo_paths): root poses in
    the demo's L at 15 Hz from its frame 0 to its end, key frames included.

    t: (N,) sample times (s from the demo's frame 0); T: (N,4,4) root poses.
    t_onset, t_pregrasp, t_contact, t_release: times (each one of t) of its motion
        onset (style_pool.motion_onset), pre-grasp frame (style_pool.reach_end),
        finger contact frame and release onset (grounding).
    t_liftoff: time (one of t) the carry starts from (style_pool.carry_start: the hand
        leaves its contact pose); None = t_contact.
    tray_pose: the demo's tray (x, y, yaw) in L when localized in its images
        (target_pose_source "vision"), else None (carry and retreat fall back).
    """
    t: np.ndarray
    T: np.ndarray
    t_onset: float
    t_pregrasp: float
    t_contact: float
    t_release: float
    tray_pose: tuple[float, float, float] | None = None
    t_liftoff: float | None = None

    @property
    def t_carry(self) -> float:
        """Start of the warped carry: the lift-off, else the contact."""
        return self.t_contact if self.t_liftoff is None else self.t_liftoff

    def index(self, t: float) -> int:
        """Index of the sample at time t (a key frame time)."""
        return int(np.argmin(np.abs(np.asarray(self.t) - t)))


@dataclass
class SkillStyle:
    """How a skill moves. Lengths in metres, times in seconds; frames: L.

    grasp_T_obj: (4,4) root pose at the grasp in the object frame (object centre,
        object yaw; see module doc), the demo's real grasp pose.
    obj_yaw_demo: the style demo's object yaw in L (rad): picks the grasp heading
        among the object's symmetric yaws (see module doc).
    grip_traj_real: (M,3) rows (t relative to the demo's contact frame (s), proximal,
        distal (real convention)): the demo's finger angles over [closing onset
        - 0.2 s, contact + 0.6 s] (grounding.grip_traj); `pick` commands its rows
        from the closing onset to contact.
    grip_onset_s: the demo's closing onset (grip_onset_frame) relative to its contact
        frame (s, < 0).
    grasp_q_real: (2,) finger angles at the hold (proximal, distal), real
        convention: the table-clearance check's closed fingers.
    approach_dir_L: unit approach direction, in the object yaw frame (= in L
        for an object at yaw 0; re-yawed with the grasp, see module doc).
    pregrasp_dist: the pre-grasp sits this far back along the approach direction.
    lift_h: straight lift of the held object after the grasp.
    transit_h: height of the held object's centre above the table in transit.
    place_release_h: gap between the object bottom and the support at release.
    speed: Cartesian speed (m/s).
    settle_s: pause at the release pose before the fingers open.
    grip_s: time given to the gripper to open at the release. Not in the brief's
        list: added because a torque-capped move is slower than the command ramp
        (1.0 s keeps margin for ramps 0.2-0.8 s; see embodiments/floating.py).
    approach_s, carry_s, retreat_s: fallback phase timing (demo durations, see
        sampling.episode_style), the minimum total duration of the moves of the
        pick approach (start -> pre-grasp -> grasp), of the carry (lift ->
        transit -> release pose) and of the retreat. The phase's moves are
        slowed down uniformly to fill it, never sped up past `speed` /
        ROT_SPEED. None = moves at `speed` only.
    reach_idle_s: fallback reach: wait at the start pose first (the demo's idle
        before its motion onset); None = no wait.
    demo: the style demo's own hand path (Task 10f), warped by the skills; None =
        fallback motion for every phase.
    """
    grasp_T_obj: np.ndarray = field(default_factory=lambda: np.array(GRASP_T_OBJ))
    obj_yaw_demo: float = OBJ_YAW_DEMO
    grip_traj_real: np.ndarray = field(default_factory=lambda: np.array(GRIP_TRAJ_REAL))
    grip_onset_s: float = GRIP_ONSET_S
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
    demo: DemoPath | None = None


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


def _grasp(state: SceneState, obj: str, style: SkillStyle, roll_deg: float | None = None):
    """(T_L of the root at the grasp, object centre in L, unit approach direction in L);
    roll_deg: the straightened grasp's approach roll (Task 20, `_grasp_straight`)."""
    return _grasp_straight(state, obj, style, roll_deg)[:3]


def _grasp_straight(state: SceneState, obj: str, style: SkillStyle, roll_deg: float | None = None,
                    roll_cap_deg: float | None = None):
    """`_grasp` + the straightening angle (rad) it applied: (T, centre, a, theta).
    roll_deg and roll_cap_deg None: the demo grasp (theta 0). Else the demo grasp is rolled
    about its own approach axis through the object centre (`_body_roll`) by theta, so that
    its `approach_roll` is the target of `_roll_target`: roll_deg (Task 20), or the demo roll
    capped to +-roll_cap_deg (Task 22; theta 0 within the cap); its pitch, heading and the
    object centre's place between the fingers are kept. The table-clearance raise comes
    after, on the final pose."""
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
    theta = 0.0
    roll = approach_roll(T[:3, :3])
    target = _roll_target(roll, roll_deg, roll_cap_deg)
    if target is not None:
        theta = _wrap_pi(target - roll)
        T = _body_roll(T, (np.linalg.inv(T) @ np.r_[centre, 1.0])[:3], theta)
    # raise if any gripper geometry, visual meshes included (open, or at the close
    # target) would come within TABLE_CLEARANCE of the table
    _clear_table(T, [table_points_in_root(*q, state.scene_xml) for q in ((0.0, 0.0), q_sim)])
    return T, centre, a / np.linalg.norm(a), theta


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


def _interp(Ta: np.ndarray, Tb: np.ndarray, s: float) -> np.ndarray:
    """lerp + slerp between two poses at s in [0, 1] (as Plan.sample)."""
    T = np.eye(4)
    T[:3, 3] = (1 - s) * Ta[:3, 3] + s * Tb[:3, 3]
    T[:3, :3] = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([Ta[:3, :3], Tb[:3, :3]])))(s).as_matrix()
    return T


def _minjerk(s):
    """Quintic minimum-jerk time scaling of s (clipped to [0, 1]): 0 -> 1 with zero
    velocity and acceleration at both ends."""
    s = np.clip(s, 0.0, 1.0)
    return s ** 3 * (10.0 - 15.0 * s + 6.0 * s ** 2)


# --- approach roll straightening (Task 20) ----------------------------------------
# The demos approach the cube "crooked": rolled about the approach axis by -36 deg at the
# contact (p10/p50/p90 -54/-36/-25 deg over 163 grounding episodes) and -49 deg at the
# release, so that the pinch line (thumb -> finger, 34 deg off the jaw axis toward the
# approach axis) is near horizontal. The OpenArm wrist roll saturates at its 37 deg IK limit
# on such poses (task-20 report). With `approach_roll_deg` set on the pick / place skill
# calls (task.yaml), the grasp / release poses are rolled about their own approach axis
# (root z) through the object centre to that roll; along the warped paths the roll
# correction is blended in with a minimum-jerk weight: over the demo's motion onset ->
# pre-grasp for the reach (the window the start correction fades out in), over its
# lift-off -> release for the carry (from the grasp's correction to the release's); the
# retreat keeps the release's correction.
# Task 22 (user ruling 2026-12-01): a CAP instead of a constant target. Rolling to 0 breaks
# the pinch (Task 20: solve 0/20), so `approach_roll_cap_deg` (pick / place skill parameter,
# task.yaml; red_cube_green_tray: 30) keeps every grasp / release whose demo roll is within
# +-cap exactly as it was and brings the larger ones back to sign(roll) x cap, with the same
# blends (a pose within the cap gets a 0 correction: an episode whose grasp and release are
# both within it is the unstraightened plan, bit for bit).


def _roll_target(roll: float, roll_deg: float | None, cap_deg: float | None) -> float | None:
    """Target approach roll (rad) of a pose whose roll is `roll` (rad), or None (keep it):
    roll_deg (Task 20) -> that roll; cap_deg (Task 22) -> sign(roll) x cap when |roll| > cap,
    else None. At most one of the two may be given."""
    if roll_deg is not None and cap_deg is not None:
        raise ValueError("give approach_roll_deg or approach_roll_cap_deg, not both")
    if roll_deg is not None:
        return math.radians(roll_deg)
    if cap_deg is not None and abs(roll) > math.radians(cap_deg):
        return math.copysign(math.radians(cap_deg), roll)
    return None


def approach_roll(R: np.ndarray) -> float:
    """Approach roll (rad) of a root rotation R (3,3) in L: the signed angle, right-handed
    about the approach axis z, from the "straight" jaw axis x_ref = unit(z x up) to the jaw
    axis x. Roll 0 = the jaw axis horizontal, i.e. the gripper only pitches and yaws (as
    `gripper_R`). Undefined for a vertical z (the demo grasps pitch 30-49 deg below the horizon)."""
    R = np.asarray(R, dtype=float)
    x, z = R[:, 0], R[:, 2]
    xr = np.cross(z, [0.0, 0.0, 1.0])
    xr /= np.linalg.norm(xr)
    return float(math.atan2(np.dot(np.cross(xr, x), z), np.dot(xr, x)))


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _body_roll(T: np.ndarray, o: np.ndarray, theta: float) -> np.ndarray:
    """Root pose T (4,4) rotated by theta (rad) about its own z axis through the root-frame
    point o (3,): T . [Rz(theta) | o - Rz(theta) o]. Keeps z (pitch, heading) and the point o."""
    D = np.eye(4)
    D[:3, :3] = _rz(theta)
    D[:3, 3] = np.asarray(o, dtype=float) - D[:3, :3] @ np.asarray(o, dtype=float)
    return np.asarray(T, dtype=float) @ D


class _Chain:
    """Builds a waypoint list from the current pose and time."""

    def __init__(self, T: np.ndarray, t: float, style: SkillStyle):
        self.T, self.t, self.style, self.wps = np.array(T, dtype=float), t, style, []

    def wait(self, dt: float, grip: Grip = "hold") -> None:
        self.t += dt
        self.wps.append(Waypoint(self.t, self.T.copy(), grip))

    def follow(self, dts: np.ndarray, poses: np.ndarray, grip: Grip = "hold") -> None:
        """One waypoint per pose of `poses` (n,4,4), at the current time + dts (n,), increasing."""
        for dt, T in zip(dts, poses):
            self.wps.append(Waypoint(self.t + float(dt), np.array(T, dtype=float), grip))
        self.t, self.T = self.wps[-1].t, self.wps[-1].T_L.copy()

    def minjerk_moves(self, targets, grip: Grip = "hold", budget: float | None = None) -> None:
        """Fallback (A): straight moves (lerp + slerp) to each pose of `targets` in turn,
        each in its segment time (`_seg_time`), all slowed down uniformly to last at least
        `budget` s (None = not stretched; never sped up), each with quintic minimum-jerk
        timing (rest at every target), emitted every SAMPLE_DT (its target included)."""
        durs, T0 = [], self.T
        for T in targets:
            durs.append(_seg_time(T0, T, self.style))
            T0 = T
        k = 1.0 if budget is None else max(1.0, budget / sum(durs))
        for T, d in zip(targets, durs):
            d *= k
            n = max(1, math.ceil(d / SAMPLE_DT - 1e-9))
            for j in range(1, n + 1):
                self.wps.append(Waypoint(self.t + d * j / n, _interp(self.T, T, float(_minjerk(j / n))), grip))
            self.t, self.T = self.t + d, np.array(T, dtype=float)
            self.wps[-1].T_L = self.T.copy()           # exactly the target


# --- warping the style demo's path (Task 10f) ----------------------------------

def _corrected(Ts: np.ndarray, S: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Poses Ts (N,4,4) with the correction that moves Ts[0] onto S applied with weights
    w (N,): translation + scaled rotation vector, p + w (p_S - p_0) and exp(w r) R with
    r = rotvec(R_S R_0^T). Returns (poses, |p_S - p_0| (m), |r| (deg))."""
    dp = S[:3, 3] - Ts[0, :3, 3]
    r = Rotation.from_matrix(S[:3, :3] @ Ts[0, :3, :3].T).as_rotvec()
    out = np.array(Ts, dtype=float)
    out[:, :3, 3] += np.outer(w, dp)
    out[:, :3, :3] = (Rotation.from_rotvec(np.outer(w, r)) * Rotation.from_matrix(Ts[:, :3, :3])).as_matrix()
    return out, float(np.linalg.norm(dp)), math.degrees(float(np.linalg.norm(r)))


def _path_len(Ts: np.ndarray) -> float:
    """Length (m) of the polyline through the poses' positions."""
    return float(np.linalg.norm(np.diff(Ts[:, :3, 3], axis=0), axis=1).sum())


def _raise_clear(Ts: np.ndarray, P: np.ndarray, clearance: float = TABLE_CLEARANCE) -> float:
    """Raise each root pose of Ts (N,4,4) in place, along L's z, just enough that the
    root-frame points P (M,3) (gripper mesh vertices, or the held object's) are
    `clearance` above the table, as `_clear_table` does for the grasp. Returns the
    largest raise (m)."""
    need = np.maximum(0.0, clearance - (Ts[:, 2, 3][:, None] + Ts[:, 2, :3] @ P.T).min(axis=1))
    Ts[:, 2, 3] += need
    return float(need.max())


def _in_tray_walls(C: np.ndarray, tspec) -> bool:
    """Whether box corners C (N,8,3), in the tray frame (one set per pose), cross the
    tray's splayed walls (wall centre lines from base/2 at the floor to top/2 at the rim,
    `wall` thick, see shapes._add_tray): per pose, the corners below the rim must be all
    inside the inner wall faces or all outside the outer ones. Corner test only."""
    z = C[..., 2]
    f = np.clip(z / tspec.height, 0.0, 1.0)
    half = [(b + (tp - b) * f) / 2 for b, tp in zip(tspec.base, tspec.top)]   # centre lines at z
    ax, ay, w = np.abs(C[..., 0]), np.abs(C[..., 1]), tspec.wall / 2
    inside = (ax < half[0] - w) & (ay < half[1] - w)
    outside = (ax > half[0] + w) | (ay > half[1] + w)
    below = z < tspec.height + w
    mixed = (below & inside).any(-1) & (below & outside).any(-1)
    return bool((below & ~inside & ~outside).any() or mixed.any())


def _pose_T(x: float, y: float, yaw: float, z: float = 0.0) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = _rz(yaw), [x, y, z]
    return T


def _tray_map(sim_pose, demo_pose, period: float) -> np.ndarray:
    """(4,4) L transform taking the demo tray frame onto the sim tray frame; the sim tray
    yaw is taken modulo its yaw period (localize.tray_period) as the representative
    closest to the demo tray yaw (smallest rotation correction)."""
    x, y, a = sim_pose
    b = demo_pose[2]
    a = a + period * round((b - a) / period)
    return _pose_T(x, y, a) @ np.linalg.inv(_pose_T(*demo_pose))


def _rot_steps(Ts: np.ndarray) -> np.ndarray:
    """Angles (rad) between consecutive poses."""
    if len(Ts) < 2:
        return np.zeros(1)
    R = Rotation.from_matrix(np.asarray(Ts)[:, :3, :3])
    return (R[:-1].inv() * R[1:]).magnitude()


def _scaled_dur(W: np.ndarray, demo: np.ndarray, demo_s: float, floor_s: float) -> float:
    """Duration of a warped moving part: the demo's, scaled by the largest of the warped /
    demo ratios of path length, total rotation and peak rotation step (W and demo have one
    pose per demo sample), bounded to WARP_TIME_SCALE, at least floor_s (the segment-time
    rule). The rotation ratios (Task 11a fix round 1): a warp that adds rotation, in total
    or locally, on a path of about the demo's length otherwise turned the hand faster than
    the demo did (seed 5 reach: rotation ratio 1.39 at length ratio 0.95, 5.6 deg per 30 fps
    frame vs the demo's 4.1; chunkrel splices steps above 5 deg as rotation jumps)."""
    rw, rd = _rot_steps(W), _rot_steps(demo)
    ratio = max(_path_len(W) / max(_path_len(demo), 1e-9), rw.sum() / max(rd.sum(), 1e-9),
                rw.max() / max(rd.max(), 1e-9))
    scale = np.clip(ratio, *WARP_TIME_SCALE)
    return max(float(scale) * demo_s, floor_s)


def _fallback_reason(dp: float, chord: float, dr: float, lift: float) -> str | None:
    """The warp fallback criterion shared by the reach and the carry: "correction" (translation
    dp > WARP_MAX_TRANS_FRAC x the chord, or rotation dr (deg) > WARP_MAX_ROT_DEG), else
    "clearance" (z raise lift > WARP_MAX_RAISE), else None."""
    if dp > WARP_MAX_TRANS_FRAC * chord or dr > WARP_MAX_ROT_DEG:
        return "correction"
    return "clearance" if lift > WARP_MAX_RAISE else None


def _ease_g(s):
    """Normalized ease time map g(s) = s^3 - s^4 / 2 on [0, 1]: g(0) = g'(0) = g''(0) = 0,
    g(1) = 1/2, g'(1) = 1, g''(1) = 0 (g' = 3 s^2 - 2 s^3, a smoothstep)."""
    return s ** 3 - 0.5 * s ** 4


def _eased(T0: np.ndarray, d: np.ndarray, off: np.ndarray, W: np.ndarray,
           ease_in: bool, ease_out: bool):
    """Retime a warped phase so it starts (ease_in) and / or ends (ease_out) at rest, on the
    same path (Task 10g). The phase: poses [T0, *W] at plan offsets [0, *off] (n+1,), whose
    demo sample times are d (n+1,).

    Math: u = old phase time, tau = new one. The path P(u) is the lerp + slerp between the
    samples (as Plan.sample) and the new plan visits P(h(tau)). The eased start window is the
    first w of demo time (w = EASE_S, or half the phase's demo time if that is shorter), U of
    old time. There h(tau) = 2U g(tau / 2U) for tau in [0, 2U] (`_ease_g`):
      h(0) = 0, h'(0) = 0: speed 0 at the boundary, linear and angular alike (only time changes);
      h(2U) = U, h'(2U) = 1, h''(2U) = 0: the old timing continues with continuous velocity
      (and acceleration).
    The window lasts 2U instead of U. The end window mirrors it; in between tau = u + U_in.
    The duration grows by exactly U_in + U_out (each = w x the plan / demo time rate there).

    Returns (offsets (m,), poses (m,4,4)) from T0's time: the old samples (exact poses), plus
    one pose on the path every EASE_DT inside the windows."""
    u = np.r_[0.0, np.asarray(off, dtype=float)]
    P = np.concatenate([np.asarray(T0, dtype=float)[None], np.asarray(W, dtype=float)])
    d = np.asarray(d, dtype=float)
    L = float(u[-1])
    w = min(EASE_S, (d[-1] - d[0]) / 2)
    Ui = float(np.interp(d[0] + w, d, u)) if ease_in else 0.0
    Uo = L - float(np.interp(d[-1] - w, d, u)) if ease_out else 0.0
    end = L + Ui + Uo                              # new duration

    def old_t(tau):                                # h: new time -> old time
        if tau < 2 * Ui:
            return 2 * Ui * _ease_g(tau / (2 * Ui))
        if tau > end - 2 * Uo:
            return L - 2 * Uo * _ease_g((end - tau) / (2 * Uo))
        return tau - Ui

    def new_t(x):                                  # its inverse (h is increasing)
        if x < Ui:
            return 2 * Ui * brentq(lambda s: _ease_g(s) - x / (2 * Ui), 0.0, 1.0)
        if x > L - Uo:
            return end - 2 * Uo * brentq(lambda s: _ease_g(s) - (L - x) / (2 * Uo), 0.0, 1.0)
        return x + Ui

    taus = np.array([new_t(x) for x in u[1:]])
    poses = list(P[1:])
    dense = np.r_[np.arange(EASE_DT, 2 * Ui, EASE_DT), end - np.arange(EASE_DT, 2 * Uo, EASE_DT)]
    dense = [tau for tau in dense if np.abs(taus - tau).min() > 1e-6]     # old samples kept as is
    for tau in dense:
        x = old_t(tau)
        i = min(int(np.searchsorted(u, x, side="right")) - 1, len(u) - 2)
        poses.append(_interp(P[i], P[i + 1], (x - u[i]) / (u[i + 1] - u[i])))
    taus = np.r_[taus, dense]
    order = np.argsort(taus)
    return taus[order], np.array(poses)[order]


def _reach_warp(state: SceneState, style: SkillStyle, T_grasp: np.ndarray, roll_theta: float = 0.0,
                pivot: np.ndarray | None = None):
    """Warped reach + push (module doc): ((offsets from state.t (n,), poses (n,4,4))
    of the demo samples after its frame 0 up to its contact, the last = T_grasp) or
    None (fallback), and info {"reason": None | "no_demo" | "no_motion" | "correction"
    | "clearance", "trans_frac": correction / chord, "rot_deg", "clearance_raise_m": the
    largest z raise keeping the open gripper TABLE_CLEARANCE above the table}.
    roll_theta (rad), pivot (3,): T_grasp is a grasp straightened by roll_theta about its
    approach axis through the root-frame point pivot (Task 20, `_grasp_straight`): the
    path is anchored on the unstraightened grasp and the roll blended in over the demo's
    onset -> pre-grasp (minimum-jerk), so it still ends exactly at T_grasp."""
    D = style.demo
    if D is None:
        return None, {"reason": "no_demo"}
    if D.t_pregrasp <= D.t_onset:                  # no motion before the pre-grasp
        return None, {"reason": "no_motion"}
    ic, i0 = D.index(D.t_contact), D.index(D.t_onset)
    t = np.asarray(D.t[:ic + 1], dtype=float)
    # the demo path in its object frame attached to the sim object: re-anchored so its
    # contact pose is the sim grasp (grasp_T_obj = that demo pose in its object frame)
    T_anchor = T_grasp if not roll_theta else _body_roll(T_grasp, pivot, -roll_theta)
    P = T_anchor @ np.linalg.inv(D.T[ic]) @ D.T[:ic + 1]
    # start correction: full until the motion onset, fading to 0 at the pre-grasp
    w = 1.0 - _minjerk((t - D.t_onset) / (D.t_pregrasp - D.t_onset))
    if roll_theta:                                 # straightening: 0 until the onset, full at the pre-grasp
        P = np.array([_body_roll(T, pivot, (1.0 - wi) * roll_theta) for T, wi in zip(P, w)])
    S = np.asarray(state.T_L, dtype=float)
    W, dp, dr = _corrected(P, S, w)
    chord = max(float(np.linalg.norm(T_grasp[:3, 3] - S[:3, 3])), 1e-9)
    lift = _raise_clear(W, table_points_in_root(0.0, 0.0, state.scene_xml))
    W[-1] = T_grasp                                # w = 0, already clear: equal up to rounding
    info = {"trans_frac": dp / chord, "rot_deg": dr, "clearance_raise_m": lift}
    # fallback: correction too large, or the open gripper would need more than
    # WARP_MAX_RAISE of z raise to stay clear of the table
    info["reason"] = _fallback_reason(dp, chord, dr, lift)
    if info["reason"] is not None:
        return None, info
    # timing: the idle (frame 0 -> onset) as the demo's; the motion (onset -> contact) scaled
    dur = _scaled_dur(W[i0:], D.T[i0:ic + 1], D.t_contact - D.t_onset, _seg_time(W[i0], T_grasp, style))
    off = np.where(t <= D.t_onset, t - t[0],
                   D.t_onset - t[0] + (t - D.t_onset) * dur / (D.t_contact - D.t_onset))
    return (off[1:], W[1:]), info


def _carry_warp(state: SceneState, obj: str, target: str, style: SkillStyle, z_release: float,
                roll_deg: float | None = None, roll_cap_deg: float | None = None):
    """Warped carry and retreat (module doc), from state.T_L (the grasp pose):
    ((carry offsets, poses), (retreat offsets, poses) or None) or None (fallback), offsets
    from the start of each part (the retreat starts at the release pose, the carry's
    last); info {"reason": None | "no_demo" | "no_vision" | "no_motion" | "correction" |
    "clearance" | "tray_wall", "trans_frac" (the correction before the release raise, over
    the chord), "rot_deg", "clearance_raise_m", "release_raise_m"}.
    roll_deg (Task 20): the release pose's approach roll; the mapped demo path is rolled
    about its approach axis through the held object's centre, from the grasp's roll
    difference at the lift-off to roll_deg at the release (minimum-jerk), the retreat with
    the release's correction. None: the demo's own rolls.
    roll_cap_deg (Task 22, instead of roll_deg): the same blend, from the roll correction the
    held grasp carries (T0 vs the demo grasp, 0 for a grasp within the cap) at the lift-off to the release
    pose's (its demo roll capped to +-roll_cap_deg, 0 within the cap); both 0: unchanged."""
    from .localize import tray_period
    from .writer import real_grip_to_sim         # lazy: writer -> spec -> skills
    D = style.demo
    if D is None:
        return None, {"reason": "no_demo"}
    if D.tray_pose is None:
        return None, {"reason": "no_vision"}
    if D.t_release <= D.t_carry:
        return None, {"reason": "no_motion"}
    ospec, tspec = state.objects[obj], state.objects[target]
    T0 = np.asarray(state.T_L, dtype=float)
    ic, ir = D.index(D.t_carry), D.index(D.t_release)     # ic: the lift-off sample
    k = ir - ic                                    # release index in the carry + retreat samples
    t = np.asarray(D.t[ic:], dtype=float)
    P = _tray_map(state.poses[target], D.tray_pose, tray_period(tspec)) @ D.T[ic:]
    # held object in the root frame, as `pick` grasped it (it rests on the table there)
    O = np.linalg.inv(T0) @ _pose_T(*state.poses[obj], z=_half_height(ospec))
    th0 = th1 = 0.0
    if roll_deg is not None:                       # straightening (Task 20), about the held object's centre
        th0 = _wrap_pi(approach_roll(T0[:3, :3]) - approach_roll(P[0, :3, :3]))
        th1 = _wrap_pi(math.radians(roll_deg) - approach_roll(P[k, :3, :3]))
    elif roll_cap_deg is not None:                 # roll cap (Task 22): corrections only beyond the cap
        # the roll pick actually applied: the held pose T0 vs the demo grasp (a roll about the
        # approach axis, so the roll difference is that angle; 0 for an uncapped pick)
        th0 = _wrap_pi(approach_roll(T0[:3, :3]) - approach_roll(_grasp(state, obj, style)[0][:3, :3]))
        r1 = approach_roll(P[k, :3, :3])
        r1_target = _roll_target(r1, None, roll_cap_deg)
        th1 = 0.0 if r1_target is None else _wrap_pi(r1_target - r1)
    if roll_deg is not None or th0 or th1:
        s = _minjerk((t - D.t_carry) / (D.t_release - D.t_carry))      # 1 from the release on
        P = np.array([_body_roll(T, O[:3, 3], th0 + (th1 - th0) * si) for T, si in zip(P, s)])
    # scene mismatch (the fallback criterion): the grasp vs the mapped demo lift-off pose,
    # before the release raise (a rule, not a mismatch)
    dp = float(np.linalg.norm(T0[:3, 3] - P[0, :3, 3]))
    # never release the object lower than the z_release rule: raise the tray-frame path
    # (the start correction then fades the raise in along the carry)
    raise_h = max(0.0, z_release - float((P[k] @ O)[2, 3]))
    P[:, 2, 3] += raise_h
    w = 1.0 - _minjerk((t - D.t_carry) / (D.t_release - D.t_carry))   # 0 from the release on
    W, _, dr = _corrected(P, T0, w)
    chord = max(float(np.linalg.norm(P[k, :3, 3] - T0[:3, 3])), 1e-9)
    q_sim = real_grip_to_sim(np.asarray(style.grasp_q_real, dtype=float)[None])[0]
    # held object points (object frame, homogeneous): a box's corners, else its bottom centre
    if ospec.shape == "box":
        corners = np.array([[sx, sy, sz, 1.0] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        corners[:, :3] *= np.asarray(ospec.size) / 2
    else:
        corners = np.array([[0.0, 0.0, -_half_height(ospec), 1.0]])
    Wc, Wr = W[:k + 1].copy(), W[k:].copy()        # raised separately: closed / open fingers
    z0 = W[:, 2, 3].copy()
    _raise_clear(Wc, table_points_in_root(*q_sim, state.scene_xml))
    # the held object never goes below the table either (a demo hand pressing down just
    # after contact would push the cube out of the sim fingers, whose grip is weaker)
    _raise_clear(Wc, (O @ corners.T)[:3].T, 0.0)
    _raise_clear(Wr, table_points_in_root(0.0, 0.0, state.scene_xml))
    W = np.concatenate([Wc, Wr[1:]])
    W[k, 2, 3] = max(Wc[-1, 2, 3], Wr[0, 2, 3])    # the release pose: clear with both
    lift = float((W[:, 2, 3] - z0).max())
    info = {"trans_frac": dp / chord, "rot_deg": dr, "clearance_raise_m": lift, "release_raise_m": raise_h}
    reason = _fallback_reason(dp, chord, dr, lift)
    if reason is None and ospec.shape == "box":   # the held box vs the tray walls (carry)
        C = np.linalg.inv(_pose_T(*state.poses[target])) @ W[:k + 1] @ O @ corners.T   # (k+1,4,8)
        reason = "tray_wall" if _in_tray_walls(np.swapaxes(C[:, :3], 1, 2), tspec) else None
    info["reason"] = reason
    if reason is not None:
        return None, info
    dur = _scaled_dur(W[:k + 1], D.T[ic:ir + 1], D.t_release - D.t_carry, _seg_time(T0, W[k], style))
    carry = ((t[1:k + 1] - t[0]) * dur / (D.t_release - D.t_carry), W[1:k + 1])
    retreat = (t[k + 1:] - t[k], W[k + 1:]) if len(t) > k + 1 else None
    return (carry, retreat), info


# --- skills ------------------------------------------------------------------

@register_skill("pick")
def pick(scene_state: SceneState, object: str, style: SkillStyle,
         approach_roll_deg: float | None = None,
         approach_roll_cap_deg: float | None = None) -> list[Waypoint]:
    """Reach the grasp pose, fingers open, along the style demo's warped hand path
    (fallback: start -> pre-grasp -> grasp, minimum-jerk), come to rest, pause
    PRE_CLOSE_PAUSE_S, then close with the hand still ("track": open -> the demo's
    closing-onset angles over OPEN_TO_ONSET_S, its closing ramp to contact, its
    squeeze (the last grip_traj_real angles) GRIP_SETTLE_S later). Ends at the grasp
    pose holding that squeeze (a later "hold" keeps it).
    approach_roll_deg (Task 20, task.yaml): straighten the grasp to this approach roll
    (`_grasp_straight`, blended in along the reach); None = the demo's roll.
    approach_roll_cap_deg (Task 22, task.yaml; instead of approach_roll_deg): cap the
    grasp's approach roll to +-this, the same way (a grasp within the cap is unchanged)."""
    T_grasp, centre, a, theta = _grasp_straight(scene_state, object, style, approach_roll_deg,
                                                approach_roll_cap_deg)
    ch = _Chain(scene_state.T_L, scene_state.t, style)
    warped, _ = _reach_warp(scene_state, style, T_grasp, theta,
                            (np.linalg.inv(T_grasp) @ np.r_[centre, 1.0])[:3])
    if warped is not None:
        # ends at rest at the grasp: eased (Task 10g). Its start is not: the demo hand is
        # ~still at frame 0 (step there p50 0.014 m/s over 100 mixed draws, under 0.02)
        D = style.demo
        ch.follow(*_eased(ch.T, D.t[:D.index(D.t_contact) + 1], *warped, False, True), "open")
    else:                                        # fallback (A)
        if style.reach_idle_s:
            ch.wait(style.reach_idle_s, "open")
        ch.minjerk_moves([_moved(T_grasp, -style.pregrasp_dist * a), T_grasp], "open", style.approach_s)
    # sequential close, hand at rest at the grasp pose: pause (fingers open), then "track"
    traj = np.asarray(style.grip_traj_real, dtype=float)
    rows = traj[(traj[:, 0] >= style.grip_onset_s - 1e-6) & (traj[:, 0] <= 1e-6)]   # onset .. contact
    t_close = ch.t + PRE_CLOSE_PAUSE_S
    ch.wps.append(Waypoint(t_close, T_grasp.copy(), "track", q_real=np.zeros(2)))
    t_contact = t_close + OPEN_TO_ONSET_S - style.grip_onset_s     # plan time of the demo contact
    for t, *q in rows:
        ch.wps.append(Waypoint(t_contact + t, T_grasp.copy(), "track", q_real=np.array(q)))
    ch.wps.append(Waypoint(t_contact + GRIP_SETTLE_S, T_grasp.copy(), "track", q_real=traj[-1, 1:].copy()))
    ch.t, ch.T = ch.wps[-1].t, T_grasp.copy()
    ch.wait(GRIP_HOLD_S)                         # still hold at the squeeze before the lift
    return ch.wps


@register_skill("place")
def place(scene_state: SceneState, object: str, target: str, style: SkillStyle,
          approach_roll_deg: float | None = None,
          approach_roll_cap_deg: float | None = None) -> list[Waypoint]:
    """Carry the held object along the style demo's warped carry (fallback: lift, carry
    over the target at transit height, lower it to `place_release_h` above the
    target's support, minimum-jerk), rest, open (settle_s, then grip_s), then retreat
    along the demo's tray-frame path (fallback: back out, up).
    approach_roll_deg (Task 20, task.yaml): the warped release pose's approach roll
    (`_carry_warp`); None = the demo's roll.
    approach_roll_cap_deg (Task 22, task.yaml; instead of approach_roll_deg): the warped
    carry goes from the capped grasp's correction to the release pose's demo roll capped to
    +-this (`_carry_warp`); the carry starts from whatever roll the pick applied.

    Assumes the object is held as `pick` grasped it (same gripper-object pose: the
    current pose `scene_state.T_L`); the fallback carry keeps the gripper orientation, so
    the object moves by pure translation.
    """
    if approach_roll_deg is not None and approach_roll_cap_deg is not None:
        raise ValueError("give approach_roll_deg or approach_roll_cap_deg, not both")
    _, c_pick, a = _grasp(scene_state, object, style)
    tx, ty, _ = scene_state.poses[target]
    z_release = _support_top(scene_state.objects[target]) + \
        _half_height(scene_state.objects[object]) + style.place_release_h
    T = scene_state.T_L

    def gripper_for(c):                          # gripper pose putting the object centre at c
        return _moved(T, np.asarray(c) - c_pick)

    ch = _Chain(T, scene_state.t, style)
    warped, _ = _carry_warp(scene_state, object, target, style, z_release, approach_roll_deg,
                            approach_roll_cap_deg)
    if warped is not None:                       # from rest at the grasp to rest at the release:
        D = style.demo                           # both ends eased (Task 10g)
        ic, ir = D.index(D.t_carry), D.index(D.t_release)
        ch.follow(*_eased(ch.T, D.t[ic:ir + 1], *warped[0], True, True), "hold")
    else:                                        # fallback (A)
        ch.minjerk_moves([_moved(T, [0.0, 0.0, style.lift_h]), gripper_for([tx, ty, style.transit_h]),
                          gripper_for([tx, ty, z_release])], "hold", style.carry_s)
    T_release = ch.T
    ch.wait(style.settle_s, "open")              # release
    ch.wait(style.grip_s, "hold")
    if warped is not None and warped[1] is not None:
        # from rest at the release to rest at the episode end (the demo end still moves:
        # step p50 0.030 m/s over 100 mixed draws): both ends eased
        ch.follow(*_eased(ch.T, D.t[ir:], *warped[1], True, True), "hold")
    else:                                        # fallback (A), also after a warped carry with no retreat
        back = _moved(T_release, -style.pregrasp_dist * a)
        ch.minjerk_moves([back, _moved(back, [0.0, 0.0, style.lift_h])], "hold", style.retreat_s)
    return ch.wps

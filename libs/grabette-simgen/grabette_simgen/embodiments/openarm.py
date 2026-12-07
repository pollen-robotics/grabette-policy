"""OpenArm + Gripette: the real deployment robot, for policy EVALUATION (Task 19).

Generation with the arm (plan Task 12) is not implemented: `execute` raises.

Scene: `openarm_gripette_simu`'s table_grasp.xml (the arm, its pedestal column and the
non-physical `pedestal_box` proxy the clearance checks use), its table and cube stripped. The
world is the floating embodiment's (L at the origin, table top at TABLE_TOP_Z, L axes = world
axes): the table, objects, look, light rig and distractors of a seed are then bit-identical to
the floating eval's. The ROBOT moves instead: its base (root body + pedestal proxy) is put
where the retargeting `Placement` says (`place`), before build_scene (edit_spec).

Frames (#42 S1). The arm's CONTROL_FRAME is P: the kinematics serves P (`names.control_frame`,
the virtual `r_control` = the model's r_dcam_left composed with the calibrated offset of
openarm_gripette_model.control_frame, applied there and only there; before #42 it was the
OAK-era `oak_l` site and this module re-applied X = T_oakl_P, found by matching the wrist
cameras). A dataset pose is in its RIG's pose frame, converted to P by the one per-rig constant
rig.P_in_pose_frame (identity for dcam_left, whose pose frame is P; N2's cad_oak_l -> P for
oak_l; unknown or assumed rigs refused): T_L_P = T_L_rigpose . self.T_rig_P. On MuJoCo (no
virtual frame), `control_in_world` composes the r_dcam_left site with the kinematics' offset.
Placements (named and searched) keep their pre-#42 anchor, the CAD oak_l
(openarm_placements.anchor_in_control): placement only, the arm is commanded in P. The Grabette and the Gripette share the dcam_left -> camera
geometry: the arm's wrist camera at a pose of P is the floating Grabette's at that pose to
0.03 mm (the CAD eye-height difference between the two Gripette/Grabette Orbbec eyes;
tests/test_openarm_eval.py), so the images match.

Placement (openarm_gripette_simu.retarget, as convert_to_jointspace): the anchor control
frame (frame 0) at (x, y, table_z + h0) in the robot base frame, its level frame turned by psi
about +z; table_z = shoulder pitch axis - the placement's table depth below it. One NOMINAL
placement (PLACEMENTS: "t23" by default, "t19" = the plan Task 12 setup) for every seed; a seed whose start is infeasible there (IK, joint margin, pedestal,
link-above-table checks of `Retargeter.chain`) gets the smallest bounded correction
(`Retargeter.choose_delta` / `select_delta`), or is reported infeasible.
PER_EPISODE (Task 24, the eval default): no nominal; each seed's base is where arm_reach.py's
search over the seed's planned episode put it (driver-aware IK, Task 23's box), never corrected
on top; a seed no placement reaches is reported (`unreachable_arm`).
"""
import contextlib
import functools
import io
import itertools
from dataclasses import dataclass

import mujoco
import numpy as np
from gripette_sim.camera import FisheyeCamera
from gripette_sim.simulation import Simulation

from openarm_gripette_model import names as arm_names

from .. import names
from ..frames import pose_from_root
from ..rig import P_in_pose_frame, Rig, default_rig
from ..sampling import SceneSample
from .floating import CAMERA_MODULE_MESH, FPS, HIDDEN_GEOM_GROUP, IMG_SIZE, TABLE_TOP_Z, WRIST_NEAR_M
from .openarm_placements import (DEFAULT_PLACEMENT, NOMINAL_XY_PSI, PER_EPISODE,  # noqa: F401  (re-exported)
                                 PLACEMENT_CHOICES, PLACEMENTS, TABLE_BELOW_SHOULDER, anchor_in_control)

# Nominal placements (named; the plan Task 12 real setup is "t19"): openarm_placements.py.
# Per-episode corrections of the nominal: within +-0.05 m / +-15 deg on a 5-point grid per axis,
# preferred joint margin 0.1 rad (URDF-limit IK). Pending user decision (Task 23 review): a fixed
# real pedestal cannot be moved per episode; make this driver-aware or off by default.
CORRECTION_DXY, CORRECTION_DPSI, CORRECTION_GRID, MARGIN_TARGET = 0.05, 15.0, 5, 0.1

ROBOT_ROOT_BODY = arm_names.BASE_LINK      # the arm's root (pedestal column), at the base frame
PEDESTAL_BOX = "pedestal_box"               # non-physical column proxy (world geom of the scene)
GRIPPER_BODY = arm_names.link(names.SIDE, "link7")   # wrist-pitch link = the Gripette (camera, fingers)


def control_in_world(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """(4,4) the arm's control frame P in the world of a compiled arm model (kinematics done):
    the r_dcam_left site composed with the kinematics' own CONTROL_OFFSET (the one calibrated
    offset; MuJoCo has no virtual frame)."""
    from openarm_gripette_simu.kinematics import CONTROL_OFFSET, DEPTH_CAMERA_FRAME
    s = model.site(DEPTH_CAMERA_FRAME).id
    return _T(data.site_xmat[s].reshape(3, 3), data.site_xpos[s]) @ np.array(CONTROL_OFFSET)


def _quiet():
    """Placo prints the model's neutral-pose self collisions on load."""
    return contextlib.redirect_stdout(io.StringIO())


@functools.lru_cache(maxsize=1)
def _arm_tools():
    """(Kinematics() as the retargeting uses it, the retarget model with the pedestal proxy,
    the base-frame height of the shoulder pitch axis)."""
    with _quiet():
        from openarm_gripette_simu.kinematics import Kinematics
        from openarm_gripette_simu.retarget import load_retarget_model
        kin, model = Kinematics(), load_retarget_model()
    d = mujoco.MjData(model)
    mujoco.mj_kinematics(model, d)
    shoulder = d.xanchor[model.joint(arm_names.arm_joints(names.SIDE)[0]).id]   # shoulder pitch
    return kin, model, float(shoulder[2])


def _T(R, p) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


@dataclass
class ArmPlacement:
    """A seed's arm placement. delta: (dx, dy, dpsi_deg) applied to the nominal one (zeros =
    nominal), None = infeasible (reasons: the Counter of every candidate's failure); q0: the
    start joints (IK of the anchor control pose); T_world_base: the robot base in the world;
    chain: the retarget ChainResult of the start; reach: the per-episode placement search
    (arm_reach.ArmReach.to_json) in PER_EPISODE mode."""
    delta: tuple | None
    q0: np.ndarray | None
    T_world_base: np.ndarray | None
    chain: object | None
    reasons: dict
    reach: dict | None = None

    @property
    def feasible(self) -> bool:
        return self.delta is not None

    @property
    def corrected(self) -> bool:
        return self.feasible and bool(np.any(np.abs(self.delta) > 0))


class OpenArmEmbodiment:
    name = "openarm"
    fps = FPS
    strip_bodies = ("table", "red_cube")
    gripper_root_body = GRIPPER_BODY
    finger_tip_geoms = ("grip_soft_tip_r_collision", "distal_soft_tip_collision")

    def __init__(self, rig: Rig | None = None, placement: str = DEFAULT_PLACEMENT):
        """placement: PER_EPISODE (the default: a placement searched per episode, `place`'s
        `reach`) or a PLACEMENTS name (one nominal robot placement for every seed)."""
        from openarm_gripette_simu.retarget import DEFAULT_SCENE
        if placement not in PLACEMENT_CHOICES:
            raise ValueError(f"unknown placement {placement!r} (known: {sorted(PLACEMENT_CHOICES)})")
        self.rig = default_rig() if rig is None else rig
        self.base_scene = DEFAULT_SCENE
        self.placement_name = placement
        self.per_episode = placement == PER_EPISODE
        if self.per_episode:                # set per episode by place()
            self.table_below_shoulder, self.nominal_xy_psi = None, None
        else:
            tb, *xy_psi = PLACEMENTS[placement]
            self.table_below_shoulder = float(tb)
            self.nominal_xy_psi = tuple(float(v) for v in xy_psi)
        self.T_rig_P = P_in_pose_frame(self.rig)          # rig pose frame -> P (refuses unknown rigs)
        self.placement: ArmPlacement | None = None          # set by place()
        self._retargeter = None

    # --- placement ----------------------------------------------------------
    def T_world_L(self, scene: SceneSample | None) -> np.ndarray:
        """As the floating embodiment: L at the world origin, z = 0 at TABLE_TOP_Z."""
        T = np.eye(4)
        T[2, 3] = TABLE_TOP_Z
        return T

    def start_T_world(self, scene: SceneSample) -> np.ndarray:
        """The scene's start ROOT pose (floating scene root D) in the world, as floating."""
        return self.T_world_L(scene) @ scene.start_T_L

    def nominal(self):
        from openarm_gripette_simu.retarget import Placement
        if self.per_episode:
            raise ValueError("per_episode placement: no nominal placement")
        return Placement(self.table_z, *self.nominal_xy_psi)

    @property
    def table_z(self) -> float:
        """Table top height in the robot base frame (PER_EPISODE: of the last placed episode)."""
        if self.table_below_shoulder is None:
            raise ValueError("per_episode placement: no episode placed yet")
        return _arm_tools()[2] - self.table_below_shoulder

    def place(self, scene: SceneSample, T_L_P0: np.ndarray | None = None, reach=None) -> ArmPlacement:
        """Place the robot for this episode: the anchor = the control frame at the start pose
        of P (default: the scene's start, `scene.start_T_L` moved root -> pose frame), on the
        nominal placement or the smallest feasible bounded correction; in PER_EPISODE mode, at
        the base of `reach` (arm_reach.ArmReach of the episode's plan; infeasible -> reasons
        {"unreachable_arm": 1}), the start joints from the driver-aware IK there, no
        correction. Stores and returns it; build_scene (edit_spec) then puts the base there."""
        from openarm_gripette_simu.retarget import Limits, Retargeter, world_poses
        if T_L_P0 is None:
            T_L_P0 = pose_from_root(scene.start_T_L, *self.rig.pose_correction)
        T_L_C0 = T_L_P0 @ self.T_rig_P                      # the rig's pose frame -> P (control)
        if self.per_episode:
            self.placement = self._place_per_episode(scene, T_L_C0, reach)
            return self.placement
        kin, model, _ = _arm_tools()
        if self._retargeter is None:
            self._retargeter = Retargeter(kin, model, Limits())
        T_L_A0 = T_L_C0 @ anchor_in_control()                # the placement anchor (CAD oak_l)
        n = T_L_A0[:3, :3].T @ np.array([0.0, 0.0, 1.0])     # table normal in the anchor frame
        h0 = float(T_L_A0[2, 3])                             # anchor height above the table
        axis = np.linspace(-1.0, 1.0, CORRECTION_GRID)
        deltas = [(float(a * CORRECTION_DXY), float(b * CORRECTION_DXY), float(c * CORRECTION_DPSI))
                  for a, b, c in itertools.product(axis, axis, axis)]
        t0, R0 = np.zeros((1, 3)), np.eye(3)[None]
        nominal = self.nominal()
        with _quiet():
            delta, res, reasons = self._retargeter.choose_delta(
                t0, R0, n, h0, nominal, deltas, MARGIN_TARGET, (CORRECTION_DXY, CORRECTION_DPSI),
                anchor_to_control=np.linalg.inv(anchor_in_control()))
        if delta is None:
            self.placement = ArmPlacement(None, None, None, None, dict(reasons))
            return self.placement
        T_B_A0 = world_poses(t0, R0, n, h0, nominal.shifted(*delta))[0]
        T_wB = self.T_world_L(scene) @ T_L_A0 @ np.linalg.inv(T_B_A0)
        self.placement = ArmPlacement(tuple(delta), np.asarray(res.q[0], dtype=float), T_wB, res, {})
        return self.placement

    def _place_per_episode(self, scene: SceneSample, T_L_C0: np.ndarray, reach) -> ArmPlacement:
        """PER_EPISODE: the base where `reach` put it (never moved by the nominal mode's
        correction), the start joints = the driver-aware IK of the anchor control frame there
        (arm_reach.ReachSearch.chain_at_base; it fails -> reasons {"start": ...})."""
        from ..arm_reach import searcher
        if reach is None:
            raise ValueError("per_episode placement: place() needs the episode's ArmReach")
        rj = reach.to_json()
        if not reach.feasible:
            return ArmPlacement(None, None, None, None, {"unreachable_arm": 1}, rj)
        self.table_below_shoulder = float(reach.placement[0])
        res = searcher().chain_at_base(T_L_C0[None], reach.T_L_base, self.table_below_shoulder)
        if not res.ok:
            return ArmPlacement(None, None, None, None, {"start": res.reason}, rj)
        T_wB = self.T_world_L(scene) @ reach.T_L_base
        return ArmPlacement((0.0, 0.0, 0.0), np.asarray(res.q[0], dtype=float), T_wB, res, {}, rj)

    # --- scene --------------------------------------------------------------
    def edit_spec(self, ms: mujoco.MjSpec) -> None:
        """The robot base at the episode's placement; finger-tip collision geoms named; the
        wrist camera's own module hidden from the render (as floating)."""
        if self.placement is None or not self.placement.feasible:
            raise RuntimeError("OpenArmEmbodiment: place(scene) a feasible episode before build_scene")
        T = self.placement.T_world_base
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.ascontiguousarray(T[:3, :3]).ravel())
        root = ms.body(ROBOT_ROOT_BODY)
        if np.any(root.pos) or not np.allclose(root.quat, [1, 0, 0, 0]):
            raise ValueError(f"{ROBOT_ROOT_BODY} is not at the base frame in {self.base_scene}")
        root.pos, root.quat = T[:3, 3].tolist(), q.tolist()
        box = ms.geom(PEDESTAL_BOX)
        box.pos = (T[:3, :3] @ np.asarray(box.pos) + T[:3, 3]).tolist()
        box.quat = q.tolist()
        for g in ms.geoms:                      # visual and collision copies of the module
            if g.meshname == CAMERA_MODULE_MESH and g.contype == 0:
                g.group = HIDDEN_GEOM_GROUP
        for name in self.finger_tip_geoms:
            mesh = name.removesuffix("_collision")
            hits = [g for g in ms.geoms if g.meshname == mesh and g.contype != 0]
            if len(hits) != 1:
                raise ValueError(f"expected one collision geom on mesh '{mesh}', got {len(hits)}")
            hits[0].name = name

    def make_sim(self, model: mujoco.MjModel, look: dict | None = None) -> Simulation:
        """As FloatingGripette.make_sim (rig intrinsics, near plane, full-frame fisheye with
        the look's gain and blur), with the arm's 7 joints and the registry's finger / camera names."""
        from openarm_gripette_simu.kinematics import ARM_JOINT_NAMES
        model.vis.map.znear = WRIST_NEAR_M / model.stat.extent
        sim = Simulation.from_model(model, arm_joint_names=list(ARM_JOINT_NAMES),
                                    gripper_joint_names=list(names.GRIPPER_JOINTS), camera_name=names.WRIST_CAMERA)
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

    def camera_jitter_rotation(self) -> np.ndarray:
        """R such that R @ j, in the arm camera's parent body, is the floating scene's jitter j
        (given in ITS camera parent body, the Grabette grip): randomize.apply_to_model adds the same
        vector to cam_pos in both, so the arm's must be rotated to land the camera at the same
        place on the gripper. From the nominal (unmounted) camera orientations."""
        flt = mujoco.MjModel.from_xml_path(str(self.rig.scene_xml))
        R = []
        for m in (_arm_tools()[1], flt):
            r = np.zeros(9)
            mujoco.mju_quat2Mat(r, m.cam_quat[m.camera(names.WRIST_CAMERA).id])
            R.append(r.reshape(3, 3))
        return R[0] @ R[1].T

    # --- run ----------------------------------------------------------------
    def reset(self, sim: Simulation, scene: SceneSample) -> None:
        """Fresh state: the arm at the placement's start joints (commands = them), fingers
        open."""
        if self.placement is None or not self.placement.feasible:
            raise RuntimeError("OpenArmEmbodiment.reset: no feasible placement")
        mujoco.mj_resetData(sim.model, sim.data)
        sim.reset_joints(np.concatenate([self.placement.q0, np.zeros(2)]))

    def execute(self, *args, **kwargs):
        raise NotImplementedError("generation with the OpenArm (plan Task 12) is not implemented; "
                                  "the arm is an eval embodiment (simgen eval --embodiment openarm)")

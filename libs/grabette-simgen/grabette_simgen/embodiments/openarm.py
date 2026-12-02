"""OpenArm + Gripette: the real deployment robot, for policy EVALUATION (Task 19).

Generation with the arm (plan Task 12) is not implemented: `execute` raises.

Scene: `openarm_gripette_simu`'s table_grasp.xml (the arm, its pedestal column and the
non-physical `pedestal_box` proxy the clearance checks use), its table and cube stripped. The
world is the floating embodiment's (L at the origin, table top at TABLE_TOP_Z, L axes = world
axes): the table, objects, look, light rig and distractors of a seed are then bit-identical to
the floating eval's. The ROBOT moves instead: its base (root body + pedestal proxy) is put
where the retargeting `Placement` says (`place`), before build_scene (edit_spec).

Frames (Task 19 report, `control_from_pose_frame`). The dataset pose frame P (the rig's
dcam_left + hand-eye correction) and the arm's CONTROL_FRAME (the Gripette URDF's `oak_l`
site) are both rigid on the same gripper geometry: the arm's camera site, gripper_center and
finger tips sit at exactly the Grabette's poses relative to the old OAK `oak_l` (0.0 mm). So
P on the arm is X = T_oakl_P, a constant transform, and the wrist camera of the arm at a pose
of P IS the floating Grabette's camera at that pose (same images). With the default rig
X = t (-12.05, -5.98, -11.45) mm, rotvec (-1.16, -0.59, -0.87) deg.

Placement (openarm_gripette_simu.retarget, as convert_to_jointspace): the anchor control
frame (frame 0) at (x, y, table_z + h0) in the robot base frame, its level frame turned by psi
about +z; table_z = shoulder pitch axis - the placement's table depth below it. One NOMINAL
placement (PLACEMENTS: "t23" by default, "t19" = the plan Task 12 setup) for every seed; a seed whose start is infeasible there (IK, joint margin, pedestal,
link-above-table checks of `Retargeter.chain`) gets the smallest bounded correction
(`Retargeter.choose_delta` / `select_delta`), or is reported infeasible.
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

from ..frames import _T_pose_root, pose_from_root
from ..rig import Rig, default_rig
from ..sampling import SceneSample
from .floating import CAMERA_MODULE_MESH, FPS, HIDDEN_GEOM_GROUP, IMG_SIZE, TABLE_TOP_Z, WRIST_NEAR_M

# The real setup (plan Task 12: /home/steve/grabette-work/put_red_cube_green_box/pipeline/
# jointspace/meta/retarget.json, the joint-space conversion of the red-cube data): table top
# 0.34 m below the shoulder pitch axis, nominal anchor (x, y, psi) = (0.1375 m, -0.2 m, 15 deg)
# in the robot base frame, per-episode corrections within +-0.05 m / +-15 deg on a 5-point grid
# per axis, preferred joint margin 0.1 rad.
TABLE_BELOW_SHOULDER = 0.34
NOMINAL_XY_PSI = (0.1375, -0.2, 15.0)
# Named nominal placements: (table top below the shoulder pitch axis m, anchor x m, y m, psi deg).
# "t19": the real setup above (Task 19). "t23": Task 23's re-search (convert_to_jointspace.
# search_nominal with driver-aware IK: RIGHT_DEFAULT_JOINTS_LIMITS - 3 deg incl. r_arm_roll, wrist
# roll ROLL_IK_LIMIT; over the roll-capped episodes + pilot_v12; table depth searched too):
# reachable end to end 143/200 vs 65/200 for "t19". "t23_table034": the same search with the
# table kept 0.34 m below the shoulder (106/200). See task-23-pedestal-report.md.
PLACEMENTS = {"t23": (0.42, 0.05, -0.2875, -11.25),
              "t23_table034": (0.34, 0.125, -0.30, -3.75),
              "t19": (TABLE_BELOW_SHOULDER, *NOMINAL_XY_PSI)}
DEFAULT_PLACEMENT = "t23"
CORRECTION_DXY, CORRECTION_DPSI, CORRECTION_GRID, MARGIN_TARGET = 0.05, 15.0, 5, 0.1

ROBOT_ROOT_BODY = "hfsb6_6060_750_1_step"   # the arm's root (pedestal column), at the base frame
PEDESTAL_BOX = "pedestal_box"               # non-physical column proxy (world geom of the scene)
GRIPPER_BODY = "j8_a_2_step"                # wrist-pitch link = the Gripette (camera, fingers)
WRIST_MIMIC = {"r_wrist_roll": "r_wrist_roll_mimic"}
_F_OPT = np.diag([1.0, -1.0, -1.0])         # MuJoCo camera -> optical frame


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
    shoulder = d.xanchor[model.joint("r_arm_pitch").id]
    return kin, model, float(shoulder[2])


def _T(R, p) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


@functools.lru_cache(maxsize=4)
def _camera_in(scene_xml: str, frame: str, kind: str) -> np.ndarray:
    """(4,4) optical frame of the wrist camera in `frame`: kind "body" = a floating scene's
    root body, "site" = an arm model's site (its `camera` site is the optical frame)."""
    if kind == "body":
        m = mujoco.MjModel.from_xml_path(scene_xml)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        c, b = m.camera("gripette_cam").id, m.body(frame).id
        T_wc = _T(d.cam_xmat[c].reshape(3, 3) @ _F_OPT, d.cam_xpos[c])
        T_wf = _T(d.xmat[b].reshape(3, 3), d.xpos[b])
    else:
        _, m, _ = _arm_tools()
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        s, f = m.site("camera").id, m.site(frame).id
        T_wc = _T(d.site_xmat[s].reshape(3, 3), d.site_xpos[s])
        T_wf = _T(d.site_xmat[f].reshape(3, 3), d.site_xpos[f])
    return np.linalg.inv(T_wf) @ T_wc


def control_from_pose_frame(rig: Rig) -> np.ndarray:
    """X = T_C_P: the dataset pose frame P of `rig` in the arm's CONTROL_FRAME (oak_l), by
    matching the wrist camera (the gripper geometry around it is identical, see the module
    doc): X = T_C_cam . T_D_cam^-1 . T_D_P, D = the floating scene root."""
    from openarm_gripette_simu.kinematics import CONTROL_FRAME
    T_C_cam = _camera_in("", CONTROL_FRAME, "site")
    T_D_cam = _camera_in(str(rig.scene_xml), "grabette_root", "body")
    return T_C_cam @ np.linalg.inv(T_D_cam) @ np.linalg.inv(_T_pose_root(*rig.pose_correction))


@dataclass
class ArmPlacement:
    """A seed's arm placement. delta: (dx, dy, dpsi_deg) applied to the nominal one (zeros =
    nominal), None = infeasible (reasons: the Counter of every candidate's failure); q0: the
    start joints (IK of the anchor control pose); T_world_base: the robot base in the world;
    chain: the retarget ChainResult of the start."""
    delta: tuple | None
    q0: np.ndarray | None
    T_world_base: np.ndarray | None
    chain: object | None
    reasons: dict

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
        """placement: a PLACEMENTS name (the nominal robot placement)."""
        from openarm_gripette_simu.retarget import DEFAULT_SCENE
        if placement not in PLACEMENTS:
            raise ValueError(f"unknown placement {placement!r} (known: {sorted(PLACEMENTS)})")
        self.rig = default_rig() if rig is None else rig
        self.base_scene = DEFAULT_SCENE
        self.placement_name = placement
        tb, *xy_psi = PLACEMENTS[placement]
        self.table_below_shoulder = float(tb)
        self.nominal_xy_psi = tuple(float(v) for v in xy_psi)
        self.X = control_from_pose_frame(self.rig)          # T_C_P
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
        return Placement(self.table_z, *self.nominal_xy_psi)

    @property
    def table_z(self) -> float:
        """Table top height in the robot base frame."""
        return _arm_tools()[2] - self.table_below_shoulder

    def place(self, scene: SceneSample, T_L_P0: np.ndarray | None = None) -> ArmPlacement:
        """Place the robot for this episode: the anchor = the control frame at the start pose
        of P (default: the scene's start, `scene.start_T_L` moved root -> pose frame), on the
        nominal placement or the smallest feasible bounded correction. Stores and returns it;
        build_scene (edit_spec) then puts the base there."""
        from openarm_gripette_simu.retarget import Limits, Retargeter, world_poses
        kin, model, _ = _arm_tools()
        if self._retargeter is None:
            self._retargeter = Retargeter(kin, model, Limits())
        if T_L_P0 is None:
            T_L_P0 = pose_from_root(scene.start_T_L, *self.rig.pose_correction)
        T_L_C0 = T_L_P0 @ np.linalg.inv(self.X)
        n = T_L_C0[:3, :3].T @ np.array([0.0, 0.0, 1.0])     # table normal in the anchor frame
        h0 = float(T_L_C0[2, 3])                             # anchor height above the table
        axis = np.linspace(-1.0, 1.0, CORRECTION_GRID)
        deltas = [(float(a * CORRECTION_DXY), float(b * CORRECTION_DXY), float(c * CORRECTION_DPSI))
                  for a, b, c in itertools.product(axis, axis, axis)]
        t0, R0 = np.zeros((1, 3)), np.eye(3)[None]
        nominal = self.nominal()
        with _quiet():
            delta, res, reasons = self._retargeter.choose_delta(
                t0, R0, n, h0, nominal, deltas, MARGIN_TARGET, (CORRECTION_DXY, CORRECTION_DPSI))
        if delta is None:
            self.placement = ArmPlacement(None, None, None, None, dict(reasons))
            return self.placement
        T_B_C0 = world_poses(t0, R0, n, h0, nominal.shifted(*delta))[0]
        T_wB = self.T_world_L(scene) @ T_L_C0 @ np.linalg.inv(T_B_C0)
        self.placement = ArmPlacement(tuple(delta), np.asarray(res.q[0], dtype=float), T_wB, res, {})
        return self.placement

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
        the look's gain and blur), with the arm's 7 joints and its wrist-roll mimic."""
        from openarm_gripette_simu.kinematics import ARM_JOINT_NAMES
        model.vis.map.znear = WRIST_NEAR_M / model.stat.extent
        sim = Simulation.from_model(model, arm_joint_names=list(ARM_JOINT_NAMES), mimic_joints=WRIST_MIMIC)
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
        (given in ITS camera parent body, grip_r): randomize.apply_to_model adds the same
        vector to cam_pos in both, so the arm's must be rotated to land the camera at the same
        place on the gripper. From the nominal (unmounted) camera orientations."""
        flt = mujoco.MjModel.from_xml_path(str(self.rig.scene_xml))
        R = []
        for m in (_arm_tools()[1], flt):
            r = np.zeros(9)
            mujoco.mju_quat2Mat(r, m.cam_quat[m.camera("gripette_cam").id])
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

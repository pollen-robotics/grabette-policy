"""MuJoCo simulation wrapper for a Gripette-equipped arm.

Handles physics stepping, joint control, state readback, and camera rendering.
Joint behavior (gains, damping, friction) is tuned in the MuJoCo XML model.

This was OpenArm's, and everything OpenArm about it was two values: the default
scene path and the arm's joint names. Both are now constructor arguments, so a
second arm reuses the XML surgery in `_load_model` rather than reimplementing
it - and two arms that share a gripper calibration go on rendering through the
same camera code instead of two copies that drift.

Bind the arm's values once in a subclass; see `gripette_sim.ArmSimulation` for
the two-line shape of that.
"""

from pathlib import Path
import re
import tempfile
import cv2
import numpy as np
import mujoco
import mujoco.viewer
from .camera import FisheyeCamera

# The gripper's own actuated joints, in the unprefixed spelling (reBot, the
# free-floating Grabette scene). The arm's joints are prepended to these. A
# model that spells them differently (OpenArm: side-prefixed, issue #42)
# passes `gripper_joint_names`.
GRIPPER_JOINT_NAMES = ["proximal", "distal"]

# Default name of the MuJoCo <camera> rendered as the Gripette camera
# (unprefixed: the reBot, the free-floating Grabette scene). Injected at load
# time (see _load_model), or defined by the scene itself. A model that spells
# it differently (OpenArm: side-prefixed) passes `camera_name`.
GRIPETTE_CAM = "gripette_cam"

# Default name of the calibrated camera SITE the camera is injected at.
CAMERA_SITE = "camera"

_INCLUDE_RE = re.compile(r'<include\s+file="([^"]*)"\s*/>')


def camera_id(model: mujoco.MjModel, camera_name: str) -> int:
    """Id of the named camera, or raise. Never -1: MuJoCo renders camera -1 as
    the free camera, which would silently record the wrong images."""
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    if cid < 0:
        cams = [model.camera(i).name for i in range(model.ncam)]
        raise ValueError(
            f"camera {camera_name!r} not in the scene (cameras: {cams}). Pass "
            "the scene's own camera name (camera_name=...) and, for an "
            "injected camera, the model's camera site (camera_site=...).")
    return cid


def inline_scene_xml(scene_xml: Path, camera_site: str = CAMERA_SITE,
                     camera_name: str = GRIPETTE_CAM) -> str:
    """Scene XML with the robot include inlined (and the Gripette camera injected).

    Returns the XML string; meshdir is absolute so it can be compiled from any
    directory. A scene without an <include> is returned unchanged.

    MuJoCo ignores `meshdir` from <include>d files and resolves their bare
    mesh filenames relative to the included file's own directory — missing
    the `assets/` subdir the export uses (robot.xml has meshdir="assets").
    So we inline the robot file in place of the <include>, with its meshdir
    rewritten to an absolute path. Derived from the robot file itself, this
    works for both the `assets/` layout and the older flat layout.

    `camera_site` is the model's name for the camera site the Gripette
    camera is injected at, `camera_name` the name the injected <camera> gets
    (defaults "camera" / "gripette_cam"). Nothing is injected when the scene
    already defines `camera_name` or has no such site.
    """
    xml = scene_xml.read_text()
    inc = _INCLUDE_RE.search(xml)
    if inc is None:
        return xml

    robot_path = (scene_xml.parent / inc.group(1)).resolve()
    robot_xml = robot_path.read_text()

    # Make the robot's meshdir absolute (it is relative to the robot file dir).
    md = re.search(r'meshdir="([^"]*)"', robot_xml)
    abs_meshdir = (robot_path.parent / (md.group(1) if md else ".")).resolve()
    if md:
        robot_xml = robot_xml.replace(md.group(0), f'meshdir="{abs_meshdir}"')

    # Inline the robot file's body where the <include> was.
    inner = re.search(r'<mujoco[^>]*>(.*)</mujoco>', robot_xml, re.S).group(1)
    xml = xml.replace(inc.group(0), inner)

    # The export gives the gripper a camera SITE (the calibrated frame) but no
    # MuJoCo <camera>, so render_camera() would fall back to the free camera.
    # Inject a camera_name camera at that site unless the scene already defines
    # one (the free-floating scene generates its own). MuJoCo cameras look along -z
    # while the site's optical axis is +z, so rotate 180° about x — matching the
    # free-floating scene generator's convention.
    if f'name="{camera_name}"' not in xml:
        site_m = re.search(rf'<site\b[^>]*\bname="{re.escape(camera_site)}"[^>]*/>', xml)
        if site_m:
            site_el = site_m.group(0)
            pos_m = re.search(r'pos="([^"]*)"', site_el)
            quat_m = re.search(r'quat="([^"]*)"', site_el)
            pos = pos_m.group(1) if pos_m else "0 0 0"
            sq = (np.array([float(v) for v in quat_m.group(1).split()])
                  if quat_m else np.array([1.0, 0.0, 0.0, 0.0]))
            cq = np.zeros(4)
            mujoco.mju_mulQuat(cq, sq, np.array([0.0, 1.0, 0.0, 0.0]))
            cam_el = (f'<camera name="{camera_name}" pos="{pos}" '
                      f'quat="{cq[0]:.7g} {cq[1]:.7g} {cq[2]:.7g} {cq[3]:.7g}" '
                      f'fovy="130"/>')
            xml = xml.replace(site_el, site_el + cam_el)

    return xml


def _load_model(scene_xml: Path, camera_site: str = CAMERA_SITE,
                camera_name: str = GRIPETTE_CAM) -> mujoco.MjModel:
    """Load a MuJoCo model, via `inline_scene_xml` when the scene has an include."""
    if _INCLUDE_RE.search(scene_xml.read_text()) is None:
        return mujoco.MjModel.from_xml_path(str(scene_xml))
    xml = inline_scene_xml(scene_xml, camera_site=camera_site, camera_name=camera_name)
    # Temp file lives in the scene dir so relative asset paths resolve.
    with tempfile.NamedTemporaryFile(
        mode='w', suffix='.xml', dir=scene_xml.parent, delete=False
    ) as f:
        f.write(xml)
        tmp_path = Path(f.name)
    try:
        return mujoco.MjModel.from_xml_path(str(tmp_path))
    finally:
        tmp_path.unlink()

    return mujoco.MjModel.from_xml_path(str(scene_xml))


class Simulation:
    """MuJoCo simulation of a Gripette-equipped arm.

    `arm_joint_names` is the arm's own joints in ArmSpec order; the gripper's
    two are appended to form the actuator list. `default_scene` is used when
    no scene is given. `mimic_joints` maps a driven joint to the joint that
    must follow it NEGATED when teleporting - the OpenArm's wrist roll has one
    and the reBot has none, so it is empty by default rather than hardcoded.
    `gripper_joint_names`, `camera_site` and `camera_name` are the scene's
    spelling of the Gripette finger joints, camera site and rendered camera
    (defaults: the unprefixed ones). A missing camera raises at construction
    instead of silently rendering from the free camera.
    """

    def __init__(self, scene_xml: str | Path | None = None, *,
                 arm_joint_names: list[str],
                 default_scene: str | Path | None = None,
                 mimic_joints: dict[str, str] | None = None,
                 gripper_joint_names: list[str] | None = None,
                 camera_site: str = CAMERA_SITE,
                 camera_name: str = GRIPETTE_CAM):
        if scene_xml is None and default_scene is None:
            raise ValueError(
                "Simulation needs a scene: pass scene_xml, or bind a "
                "default_scene in the arm's subclass.")
        scene_xml = Path(scene_xml).resolve() if scene_xml else Path(default_scene)
        self._setup(_load_model(scene_xml, camera_site=camera_site, camera_name=camera_name),
                    arm_joint_names, mimic_joints, gripper_joint_names, camera_name)

    @classmethod
    def from_model(cls, model: mujoco.MjModel, *, arm_joint_names: list[str],
                   mimic_joints: dict[str, str] | None = None,
                   gripper_joint_names: list[str] | None = None,
                   camera_name: str = GRIPETTE_CAM) -> "Simulation":
        """Simulation over an already-compiled model (e.g. built with MjSpec).

        Same setup as the path constructor, minus the XML loading — so model
        fields changed after compile (lights, camera jitter, ...) are kept.
        """
        sim = cls.__new__(cls)
        sim._setup(model, arm_joint_names, mimic_joints, gripper_joint_names, camera_name)
        return sim

    def _setup(self, model: mujoco.MjModel, arm_joint_names: list[str],
               mimic_joints: dict[str, str] | None,
               gripper_joint_names: list[str] | None, camera_name: str):
        """Model-dependent setup shared by __init__ and from_model."""
        self.arm_joint_names = list(arm_joint_names)
        self.gripper_joint_names = list(gripper_joint_names or GRIPPER_JOINT_NAMES)
        self.actuator_names = [*self.arm_joint_names, *self.gripper_joint_names]
        self._mimic_joints = dict(mimic_joints or {})
        self.camera_name = camera_name
        self.model = model
        self.data = mujoco.MjData(self.model)

        # Actuator name -> index mapping
        self._actuator_ids = {
            self.model.actuator(i).name: i for i in range(self.model.nu)
        }

        # Pristine actuator gains, so set_arm_actuators_enabled can restore a
        # per-joint tuning rather than overwrite it with a constant.
        self._actuator_gainprm0 = self.model.actuator_gainprm.copy()
        self._actuator_biasprm0 = self.model.actuator_biasprm.copy()

        # Fisheye camera model (precomputes remap tables)
        self._fisheye = FisheyeCamera()
        self._cam_id = camera_id(self.model, camera_name)

        # Render option for the camera: hide ALL site groups so reference frames
        # (thumb_tip / finger_tip / gripper_center) never appear in the recorded
        # images. Sites are frames-only, never part of the policy observation.
        self._cam_opt = mujoco.MjvOption()
        self._cam_opt.sitegroup[:] = 0

        # Create the offscreen renderer eagerly so its GL context is
        # initialized before the viewer (avoids GLX threading conflicts)
        self._renderer = mujoco.Renderer(
            self.model,
            height=self._fisheye.pinhole_height,
            width=self._fisheye.pinhole_width,
        )

    def reset_joints(self, positions: np.ndarray, joint_names: list[str] | None = None):
        """Teleport joints to the given positions (no physics stepping).

        Sets qpos directly, updates actuator targets to match, and
        recomputes all derived quantities. No collision with the environment.
        """
        if joint_names is None:
            joint_names = self.actuator_names
        for name, pos in zip(joint_names, positions):
            self.data.joint(name).qpos[0] = pos
        # A mimic joint follows its driver negated. Declared per arm rather
        # than hardcoded: the OpenArm's wrist roll has one, the reBot has none.
        for driver, follower in self._mimic_joints.items():
            if driver in joint_names:
                idx = list(joint_names).index(driver)
                self.data.joint(follower).qpos[0] = -positions[idx]
        # Zero velocities
        self.data.qvel[:] = 0
        # Set actuator targets to match so the arm holds position
        self.set_joint_commands(positions, joint_names)
        # Recompute all derived quantities (positions, contacts, etc.)
        mujoco.mj_forward(self.model, self.data)

    def reset_arm(self, positions: np.ndarray):
        """Teleport the arm joints to the given positions."""
        self.reset_joints(positions, self.arm_joint_names)

    def step(self):
        """Advance the simulation by one timestep."""
        mujoco.mj_step(self.model, self.data)

    def set_joint_commands(self, commands: np.ndarray, joint_names: list[str] | None = None):
        """Set position commands for the actuators."""
        if joint_names is None:
            joint_names = self.actuator_names
        for name, cmd in zip(joint_names, commands):
            self.data.ctrl[self._actuator_ids[name]] = cmd

    def set_arm_commands(self, commands: np.ndarray):
        """Set position commands for the arm joints only."""
        self.set_joint_commands(commands, self.arm_joint_names)

    def set_arm_actuators_enabled(self, enable: bool,
                                  joint_names: list[str] | None = None):
        """Enable or disable the named position actuators.

        Disabling zeroes their gains, so they stop producing force and the arm
        falls under gravity — which is what cutting torque does on real
        hardware. The gains are restored from the values captured at load, not
        from a constant, so a model that tunes them per joint keeps its tuning.

        A simulation that kept holding position through a torque-off would be
        the one place a policy could learn that releasing torque is harmless.
        """
        if joint_names is None:
            joint_names = self.arm_joint_names
        for name in joint_names:
            i = self._actuator_ids[name]
            self.model.actuator_gainprm[i] = (
                self._actuator_gainprm0[i] if enable else 0.0)
            self.model.actuator_biasprm[i] = (
                self._actuator_biasprm0[i] if enable else 0.0)

    def get_joint_positions(self, joint_names: list[str] | None = None) -> np.ndarray:
        """Read current joint positions from the simulation."""
        if joint_names is None:
            joint_names = self.actuator_names
        return np.array([self.data.joint(name).qpos[0] for name in joint_names])

    def get_arm_positions(self) -> np.ndarray:
        """Read current arm joint positions, in ArmSpec order."""
        return self.get_joint_positions(self.arm_joint_names)

    def get_actuator_ctrl(self, joint_names: list[str] | None = None) -> np.ndarray:
        """Read the current actuator position COMMANDS (data.ctrl, not qpos)."""
        if joint_names is None:
            joint_names = self.actuator_names
        return np.array([self.data.ctrl[self._actuator_ids[name]] for name in joint_names])

    def get_actuator_force(self, joint_names: list[str] | None = None) -> np.ndarray:
        """Read the actuator force each named actuator is applying
        (data.actuator_force). This is the sim ANALOG of the real servo's
        present_load: for a position actuator it is the effort to reach/hold
        the commanded angle, so it stays HIGH when a finger is blocked by an
        object (persistent position error) and drops LOW once the finger
        reaches its goal freely — the blocked-vs-reached signal grip-assist
        keys on. NOTE: physics units (N·m-ish), NOT the real device's
        0-1000 PWM proxy, so thresholds do not transfer numerically between
        sim and hardware — only the qualitative behavior does."""
        if joint_names is None:
            joint_names = self.actuator_names
        return np.array([self.data.actuator_force[self._actuator_ids[name]]
                         for name in joint_names])

    def render_camera(self, out_size: tuple[int, int] | None = None) -> np.ndarray:
        """Render an image from the Gripette camera with fisheye distortion.

        Args:
            out_size: optional (width, height) to downscale the distorted image
                to (INTER_AREA). The fisheye distortion is always applied at the
                calibration resolution (1296x972) first; this only shrinks the
                result — used to match the real Grabette stream (960x720). The
                resolutions are all 4:3, so the uniform downscale keeps the KB8
                calibration valid. Default None returns native 972x1296.

        Returns:
            RGB uint8 array of shape (out_h, out_w, 3), or (972, 1296, 3).
        """
        self._renderer.update_scene(self.data, camera=self._cam_id,
                                    scene_option=self._cam_opt)
        img = self._fisheye.distort(self._renderer.render())
        if out_size is not None and (img.shape[1], img.shape[0]) != out_size:
            img = cv2.resize(img, out_size, interpolation=cv2.INTER_AREA)
        return img

    def launch_viewer(self):
        """Launch the interactive MuJoCo viewer (blocking)."""
        mujoco.viewer.launch(self.model, self.data)

    def launch_passive_viewer(self, show_left_ui: bool = False, show_right_ui: bool = False):
        """Launch a passive MuJoCo viewer (non-blocking).

        Side panels are hidden by default — most scripted demos don't need
        them and the extra screen real estate is more useful. Pass
        `show_left_ui=True` / `show_right_ui=True` to restore them.

        Returns the viewer handle. Call viewer.sync() after each step.
        """
        return mujoco.viewer.launch_passive(
            self.model, self.data,
            show_left_ui=show_left_ui,
            show_right_ui=show_right_ui,
        )

"""Shared MuJoCo pieces for Gripette-equipped arms.

The split from `gripette-core` is deliberate and load-bearing: core is
imported by the real-hardware drivers and therefore refuses mujoco and opencv,
which all three modules here need. See the README.

An arm binds its two values once:

    class MySimulation(ArmSimulation):
        ARM_JOINT_NAMES = [...]
        DEFAULT_SCENE = MY_SCENE
"""

from gripette_sim.camera import FisheyeCamera
from gripette_sim.gripper_service import GripperServicer
from gripette_sim.lift_tracker import LIFT_SUCCESS_THRESHOLD, LiftTracker
from gripette_sim.simulation import (
    CAMERA_SITE,
    GRIPETTE_CAM,
    GRIPPER_JOINT_NAMES,
    Simulation,
    camera_id,
)

__all__ = [
    "ArmSimulation",
    "CAMERA_SITE",
    "FisheyeCamera",
    "GRIPETTE_CAM",
    "GRIPPER_JOINT_NAMES",
    "GripperServicer",
    "LIFT_SUCCESS_THRESHOLD",
    "LiftTracker",
    "Simulation",
    "camera_id",
]


class ArmSimulation(Simulation):
    """A `Simulation` with one arm's joint names and default scene bound.

    Exists so each arm's binding is two class attributes rather than a
    forwarded constructor. Subclasses keep `Simulation(scene_xml)`'s original
    one-positional-argument signature, which is how every existing call site
    spells it.
    """

    ARM_JOINT_NAMES: list[str] = []
    DEFAULT_SCENE = None
    MIMIC_JOINTS: dict[str, str] = {}
    # The model's spelling of the Gripette names (defaults: unprefixed).
    GRIPPER_JOINT_NAMES: list[str] = GRIPPER_JOINT_NAMES
    CAMERA_SITE: str = CAMERA_SITE
    CAMERA_NAME: str = GRIPETTE_CAM

    def __init__(self, scene_xml=None, *, camera_name: str | None = None):
        """`camera_name` overrides CAMERA_NAME for a scene that defines its
        own camera (e.g. the OpenArm class on the free-floating Grabette
        scene, whose camera is the unprefixed gripette_cam)."""
        if not self.ARM_JOINT_NAMES:
            raise TypeError(
                f"{type(self).__name__} must set ARM_JOINT_NAMES; without it "
                "the actuator list is just the gripper's two joints and the "
                "arm would silently never be commanded.")
        super().__init__(
            scene_xml,
            arm_joint_names=self.ARM_JOINT_NAMES,
            default_scene=self.DEFAULT_SCENE,
            mimic_joints=self.MIMIC_JOINTS,
            gripper_joint_names=self.GRIPPER_JOINT_NAMES,
            camera_site=self.CAMERA_SITE,
            camera_name=camera_name or self.CAMERA_NAME,
        )

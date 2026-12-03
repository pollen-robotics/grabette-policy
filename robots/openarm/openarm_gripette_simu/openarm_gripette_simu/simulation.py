"""OpenArm's binding of the shared MuJoCo wrapper.

The wrapper itself is `gripette_sim.simulation`. Everything that was OpenArm
about it was the values bound below (names from `openarm_gripette_model.names`);
the XML surgery, the camera injection and the fisheye render are the same work
for any arm from the same export toolchain, so they live in one place now.

NOTE: this class is also used with the free-floating GRABETTE scene
(scenes/grabette_grasp.xml), whose names are the Grabette's own, unprefixed
ones. Callers on that scene pass their joint names explicitly and construct
with `camera_name=GRABETTE_SCENE_CAM` (the scene defines its own camera).
"""

from pathlib import Path

from gripette_sim import ArmSimulation
from gripette_sim.simulation import _load_model as _gs_load_model

# The free-floating Grabette scene's camera (its own, unprefixed name). The
# old re-export `GRIPETTE_CAM` is gone on purpose: it named the arm camera
# too, and nothing imported it.
from gripette_sim.simulation import GRIPETTE_CAM as GRABETTE_SCENE_CAM  # noqa: F401  (re-exported)
from openarm_gripette_model import OPENARM_RIGHT_SCENE
from openarm_gripette_model import names

from .kinematics import ARM_JOINT_NAMES, SIDE, WRIST_ROLL, WRIST_ROLL_MIMIC

# The Gripette finger joints (= actuators), OpenArm spelling.
GRIPPER_JOINT_NAMES = list(names.gripper_joints(SIDE))
# All actuated joints in MuJoCo ordering. Kept at module scope because callers
# and tests import it from here.
ACTUATOR_NAMES = [*ARM_JOINT_NAMES, *GRIPPER_JOINT_NAMES]
# The rendered arm camera, and the calibrated camera site it is injected at.
CAMERA_NAME = names.gripette_camera(SIDE)
CAMERA_SITE = names.camera_frame(SIDE)


def _load_model(scene_xml: Path):
    """`gripette_sim`'s loader with the OpenArm camera site and name bound."""
    return _gs_load_model(scene_xml, camera_site=CAMERA_SITE, camera_name=CAMERA_NAME)


class Simulation(ArmSimulation):
    """MuJoCo simulation of the OpenArm + Gripette."""

    ARM_JOINT_NAMES = ARM_JOINT_NAMES
    DEFAULT_SCENE = OPENARM_RIGHT_SCENE
    # The OpenArm's wrist roll drives a mimic joint that follows it negated.
    MIMIC_JOINTS = {WRIST_ROLL: WRIST_ROLL_MIMIC}
    GRIPPER_JOINT_NAMES = GRIPPER_JOINT_NAMES
    CAMERA_SITE = CAMERA_SITE
    CAMERA_NAME = CAMERA_NAME

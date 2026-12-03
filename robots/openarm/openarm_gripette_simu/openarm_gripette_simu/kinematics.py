"""OpenArm right arm kinematics — the OpenArm binding of `gripette_core`.

The solver itself now lives in `gripette_core.kinematics`, shared with the
other Gripette-equipped arms. This module supplies the OpenArm's `ArmSpec` and
keeps the historical import surface (`Kinematics`, `ARM_JOINT_NAMES`, the frame
constants) working unchanged, so no caller had to move.

All names come from `openarm_gripette_model.names` (issue #42): the frame
constants below are the OpenArm's side-prefixed spelling, NOT gripette_core's
unprefixed defaults.
"""

import numpy as np
from gripette_core.kinematics import ArmSpec
from gripette_core.kinematics import Kinematics as _Kinematics
from openarm_gripette_model import OPENARM_RIGHT_DIR
from openarm_gripette_model import names

SIDE = "r"

# Gripette frames, OpenArm spelling. OAKL_FRAME keeps its historical name: it
# is the SLAM / control frame (the left depth camera, `r_dcam_left`).
CAMERA_FRAME = names.camera_frame(SIDE)
GRIPPER_FRAME = names.gripper_frame(SIDE)
OAKL_FRAME = names.control_frame(SIDE)
CONTROL_FRAME = OAKL_FRAME

# The 7 arm joints in MuJoCo ordering (excludes gripper and mimic joints).
# A list, not the spec's tuple: callers index and iterate it, and one of them
# (examples/joint_control.py) imports it directly.
ARM_JOINT_NAMES = list(names.arm_joints(SIDE))
WRIST_ROLL = names.wrist_roll(SIDE)
WRIST_ROLL_MIMIC = names.wrist_roll_mimic(SIDE)

# Hard roll limit used by IK (rad). The real driver clips joint_6 (= wrist roll)
# to +/-40 deg (RIGHT_DEFAULT_JOINTS_LIMITS in openarm_gripette's
# config_openarm7_follower.py), tighter than the URDF's +/-44.9 deg. IK must stay
# inside the DRIVER range, else the driver silently clips the command and the arm
# is not where IK thinks it is. 3 deg margin so IK never parks on the stop.
ROLL_IK_LIMIT = float(np.radians(40.0 - 3.0))

OPENARM_SPEC = ArmSpec(
    model_dir=str(OPENARM_RIGHT_DIR),
    joint_names=tuple(ARM_JOINT_NAMES),
    # Gripper fingers: present in the URDF, but the IK must not drive them or
    # it would "reach" by closing the hand.
    masked_dofs=names.gripper_joints(SIDE),
    # In the URDF, the wrist roll's own child is a side branch; the joint that
    # carries the wrist pitch and the whole gripper/camera chain is the
    # wrist-roll mimic (<mimic multiplier="-1"/>). MuJoCo ties them with an
    # equality, mimic = -roll. Masking the mimic instead (the old setup) made
    # FK blind to the wrist roll and IK never moved it (SIM-1).
    mimic_joints=((WRIST_ROLL_MIMIC, WRIST_ROLL, -1.0),),
    joint_limits=((WRIST_ROLL, -ROLL_IK_LIMIT, ROLL_IK_LIMIT),),
    camera_frame=CAMERA_FRAME,
    gripper_frame=GRIPPER_FRAME,
    control_frame=CONTROL_FRAME,
)


class Kinematics(_Kinematics):
    """`gripette_core.Kinematics` pre-bound to the OpenArm right arm.

    Signature is unchanged from before the core split, so `Kinematics()`,
    `Kinematics(orientation_weight=10.0)` and `Kinematics(model_dir=...)` all
    behave exactly as they did.
    """

    def __init__(self, model_dir=None, position_weight: float = 100.0,
                 orientation_weight: float = 1.0):
        super().__init__(
            OPENARM_SPEC,
            model_dir=model_dir,
            position_weight=position_weight,
            orientation_weight=orientation_weight,
        )

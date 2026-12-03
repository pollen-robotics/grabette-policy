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
from openarm_gripette_model import control_frame, names

SIDE = "r"

# Gripette frames, OpenArm spelling. OAKL_FRAME keeps its historical name: it
# is the SLAM / control frame (the left depth camera, `r_dcam_left`).
# Kinematics applies CONTROL_OFFSET on top of it (see OPENARM_SPEC), so
# forward()/inverse() on CONTROL_FRAME mean the data pose frame P.
CAMERA_FRAME = names.camera_frame(SIDE)
GRIPPER_FRAME = names.gripper_frame(SIDE)
OAKL_FRAME = names.control_frame(SIDE)
CONTROL_FRAME = OAKL_FRAME
# T_dcamleft_P: the ONE calibrated offset (openarm_gripette_model.control_frame).
CONTROL_OFFSET = tuple(tuple(row) for row in control_frame.offset_matrix(SIDE))

# The 7 arm joints in MuJoCo ordering (excludes the gripper joints).
# A list, not the spec's tuple: callers index and iterate it, and one of them
# (examples/joint_control.py) imports it directly.
ARM_JOINT_NAMES = list(names.arm_joints(SIDE))
WRIST_ROLL = names.wrist_roll(SIDE)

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
    # No mimic joint since the 2026-12-03 export: the wrist roll itself
    # carries the wrist pitch and the gripper/camera chain (the old export
    # hung the chain off a mimic = -roll joint, SIM-1).
    joint_limits=((WRIST_ROLL, -ROLL_IK_LIMIT, ROLL_IK_LIMIT),),
    camera_frame=CAMERA_FRAME,
    gripper_frame=GRIPPER_FRAME,
    control_frame=CONTROL_FRAME,
    control_offset=CONTROL_OFFSET,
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

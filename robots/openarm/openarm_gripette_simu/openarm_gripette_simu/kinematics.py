"""OpenArm right arm kinematics — the OpenArm binding of `gripette_core`.

The solver itself now lives in `gripette_core.kinematics`, shared with the
other Gripette-equipped arms. This module supplies the OpenArm's `ArmSpec` and
keeps the historical import surface (`Kinematics`, `ARM_JOINT_NAMES`, the frame
constants) working unchanged, so no caller had to move.
"""

import numpy as np
from gripette_core.kinematics import (  # noqa: F401  (re-exported)
    CAMERA_FRAME,
    CONTROL_FRAME,
    GRIPPER_FRAME,
    OAKL_FRAME,
    ArmSpec,
)
from gripette_core.kinematics import Kinematics as _Kinematics
from openarm_gripette_model import OPENARM_RIGHT_DIR

# The 7 arm joints in MuJoCo ordering (excludes gripper and mimic joints).
# A list, not the spec's tuple: callers index and iterate it, and one of them
# (examples/joint_control.py) imports it directly.
ARM_JOINT_NAMES = [
    "r_arm_pitch",
    "r_arm_roll",
    "r_arm_yaw",
    "r_elbow",
    "r_wrist_yaw",
    "r_wrist_roll",
    "r_wrist_pitch",
]

# Hard roll limit used by IK (rad). The real driver clips joint_6 (= r_wrist_roll)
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
    masked_dofs=("proximal", "distal"),
    # In the URDF, r_wrist_roll's own child is a side branch; the joint that
    # carries the wrist pitch and the whole gripper/camera chain is
    # r_wrist_roll_mimic (<mimic multiplier="-1"/>). MuJoCo ties them with an
    # equality, mimic = -roll. Masking the mimic instead (the old setup) made
    # FK blind to r_wrist_roll and IK never moved it (SIM-1).
    mimic_joints=(("r_wrist_roll_mimic", "r_wrist_roll", -1.0),),
    joint_limits=(("r_wrist_roll", -ROLL_IK_LIMIT, ROLL_IK_LIMIT),),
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


class MirroredKinematics(Kinematics):
    """The right-arm model driving a LEFT OpenArm, its mirror image.

    The left arm is the right one reflected across the robot's sagittal (xz)
    plane, so T_left(q) = M @ T_right(S * q) @ F: M = diag(1, -1, 1) in the base
    frame, F the same reflection along the gripper's lateral axis in the frame
    itself, which keeps the frame right-handed. With the roll/yaw joints at zero
    the right model stays in a plane parallel to xz (to 0.3 mm), so the lateral
    axis is read off the zero pose.

    S is each joint's sign on the left arm relative to the right, for mirrored
    poses. It follows the motor mounting, not a symmetry rule (the elbow reads
    the same value, shoulder and wrist pitch the opposite), so it is measured on
    the robot rather than assumed here.
    """

    def __init__(self, joint_signs, **kwargs):
        super().__init__(**kwargs)
        self._signs = np.asarray(joint_signs, dtype=float)
        if self._signs.shape != (len(self.joint_names),) or not np.all(np.abs(self._signs) == 1):
            raise ValueError(f"joint_signs must be {len(self.joint_names)} values of +1/-1, "
                             f"got {joint_signs}")
        self._M = np.diag([1.0, -1.0, 1.0, 1.0])
        q0 = np.zeros(len(self.joint_names))
        self._F = {}
        for frame in (CAMERA_FRAME, GRIPPER_FRAME, OAKL_FRAME):
            n = super().forward(q0, frame)[:3, :3].T @ np.array([0.0, 1.0, 0.0])
            F = np.eye(4)
            F[:3, :3] -= 2.0 * np.outer(n, n)
            self._F[frame] = F

    def forward(self, joint_positions, frame=CONTROL_FRAME):
        return self._M @ super().forward(self._signs * np.asarray(joint_positions), frame) @ self._F[frame]

    def inverse(self, target_pose, current_joint_positions=None, n_iter=500, frame=CONTROL_FRAME):
        seed = (None if current_joint_positions is None
                else self._signs * np.asarray(current_joint_positions))
        # The parent returns get_arm_joints(), already mapped back to left signs.
        return super().inverse(self._M @ target_pose @ self._F[frame], seed, n_iter, frame)

    def get_arm_joints(self):
        return self._signs * super().get_arm_joints()

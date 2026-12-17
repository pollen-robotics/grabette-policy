"""OpenArm kinematics (right arm by default; arm_spec(side) for either) — the OpenArm binding of `gripette_core`.

The solver itself now lives in `gripette_core.kinematics`, shared with the
other Gripette-equipped arms. This module supplies the OpenArm's `ArmSpec` and
keeps the historical import surface (`Kinematics`, `ARM_JOINT_NAMES`, the frame
constants) working unchanged, so no caller had to move.

All names come from `openarm_gripette_model.names` (issue #42): the frame
constants below are the OpenArm's side-prefixed spelling, NOT gripette_core's
unprefixed defaults.
"""

from dataclasses import replace

import numpy as np
from gripette_core.kinematics import ArmSpec
from gripette_core.kinematics import Kinematics as _Kinematics
from openarm_gripette_model import OPENARM_LEFT_DIR, OPENARM_RIGHT_DIR
from openarm_gripette_model import control_frame, names

SIDE = "r"

# Gripette frames, OpenArm spelling. CONTROL_FRAME is the VIRTUAL control
# frame P (`r_control`, not in the URDF): DEPTH_CAMERA_FRAME (`r_dcam_left`,
# the Orbbec left eye, a model frame) composed with CONTROL_OFFSET, resolved
# by gripette_core (see OPENARM_SPEC). forward()/inverse() on CONTROL_FRAME
# mean P; forward() on DEPTH_CAMERA_FRAME is the raw eye. OAKL_FRAME keeps its
# historical name as an alias of the control frame.
CAMERA_FRAME = names.camera_frame(SIDE)
GRIPPER_FRAME = names.gripper_frame(SIDE)
DEPTH_CAMERA_FRAME = names.depth_camera_frame(SIDE)
CONTROL_FRAME = names.control_frame(SIDE)
OAKL_FRAME = CONTROL_FRAME
# T_dcamleft_P: the default control offset (control_frame.DEFAULT_OFFSET, both sides)
# (openarm_gripette_model.control_frame; Kinematics(camera_calib=...) overrides).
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

# Model directory per side (the left arm runs l_openarm; verified on the real
# left arm with examples/mirror_arm.py, 2026-12-07).
MODEL_DIRS = {"r": OPENARM_RIGHT_DIR, "l": OPENARM_LEFT_DIR}


def arm_spec(side: str, camera_calib=None) -> ArmSpec:
    """The ArmSpec of one OpenArm side: its model, joint names and control frame.

    camera_calib: as Kinematics (None = control_frame.DEFAULT_OFFSET, the same on
    both sides; "none" = identity, one warning). The wrist roll IK limit is
    the same on both sides (the driver clips joint_6 to +/-40 deg on both)."""
    roll = names.wrist_roll(side)
    return ArmSpec(
        model_dir=str(MODEL_DIRS[side]),
        joint_names=names.arm_joints(side),
        # Gripper fingers: present in the URDF, but the IK must not drive them or
        # it would "reach" by closing the hand.
        masked_dofs=names.gripper_joints(side),
        # No mimic joint since the 2026-12-03 export: the wrist roll itself
        # carries the wrist pitch and the gripper/camera chain (the old export
        # hung the chain off a mimic = -roll joint, SIM-1).
        joint_limits=((roll, -ROLL_IK_LIMIT, ROLL_IK_LIMIT),),
        camera_frame=names.camera_frame(side),
        gripper_frame=names.gripper_frame(side),
        control_frame=names.control_frame(side),
        control_base_frame=names.depth_camera_frame(side),
        control_offset=tuple(tuple(row) for row in control_frame.offset_matrix(side, camera_calib)),
    )


OPENARM_SPEC = arm_spec(SIDE)


def driver_ik_limits(driver_limits_deg, margin_deg: float = 3.0,
                     side: str = SIDE) -> tuple[tuple[str, float, float], ...]:
    """IK joint limits (rad) that keep every joint inside a driver's command range.

    driver_limits_deg: 7 (lo, hi) pairs in degrees, in the side's ArmSpec order
    (names.arm_joints(side): the driver's joint_1..joint_7, e.g. RIGHT_DEFAULT_JOINTS_LIMITS
    of openarm_gripette's config_openarm7_follower.py). Each joint gets the URDF range
    intersected with the driver range shrunk by margin_deg (so IK never parks on the
    driver's stop); the wrist roll also stays within ROLL_IK_LIMIT. Pass the result as
    `Kinematics(joint_limits=...)`: placo's limit overrides REPLACE the URDF ones,
    hence the explicit intersection here. side: "r" (default) or "l" (l_openarm's URDF
    and l_ joint names).
    """
    joints = names.arm_joints(side)
    if len(driver_limits_deg) != len(joints):
        raise ValueError(f"expected {len(joints)} (lo, hi) pairs, got {len(driver_limits_deg)}")
    urdf = _Kinematics(replace(arm_spec(side), joint_limits=())).robot      # the URDF ranges
    out = []
    for name, (lo_d, hi_d) in zip(joints, driver_limits_deg):
        i = urdf.get_joint_offset(name)
        lo = max(float(urdf.model.lowerPositionLimit[i]), float(np.radians(lo_d + margin_deg)))
        hi = min(float(urdf.model.upperPositionLimit[i]), float(np.radians(hi_d - margin_deg)))
        if name == names.wrist_roll(side):
            lo, hi = max(lo, -ROLL_IK_LIMIT), min(hi, ROLL_IK_LIMIT)
        if lo >= hi:
            raise ValueError(f"{name}: empty IK range ({np.degrees(lo):.1f}, {np.degrees(hi):.1f}) deg")
        out.append((name, lo, hi))
    return tuple(out)


class Kinematics(_Kinematics):
    """`gripette_core.Kinematics` pre-bound to an OpenArm side (default: right).

    Signature is unchanged from before the core split, so `Kinematics()`,
    `Kinematics(orientation_weight=10.0)` and `Kinematics(model_dir=...)` all
    behave exactly as they did. joint_limits: IK limit overrides (joint, lo, hi)
    in rad replacing OPENARM_SPEC's (default None = OPENARM_SPEC's: the wrist roll
    at ROLL_IK_LIMIT), e.g. `driver_ik_limits(...)`.

    camera_calib: None = the default offset (control_frame.DEFAULT_OFFSET; OPENARM_SPEC,
    CONTROL_OFFSET); a path = that per-device file; "none" = identity (the
    control frame is the bare depth-corrected r_dcam_left).
    side: "r" (default, OPENARM_SPEC) or "l" (l_openarm, its l_ names and l_control;
    camera_calib None = the same DEFAULT_OFFSET in l_dcam_left).
    """

    def __init__(self, model_dir=None, position_weight: float = 100.0,
                 orientation_weight: float = 1.0, joint_limits=None, camera_calib=None,
                 side: str = SIDE):
        # The default right arm keeps THE spec object (bit-identical path).
        spec = (OPENARM_SPEC if side == SIDE and camera_calib is None
                else arm_spec(side, camera_calib))
        if joint_limits is not None:
            spec = replace(spec, joint_limits=tuple(joint_limits))
        super().__init__(
            spec,
            model_dir=model_dir,
            position_weight=position_weight,
            orientation_weight=orientation_weight,
        )

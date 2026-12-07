"""Driver motor -> model joint: THE mapping of the real OpenArm driver.

Driver `joint_i` (lerobot / Damiao, 1-based) is model arm joint i-1 of
`openarm_gripette_model.names.arm_joints(side)` (registry order), on both
sides. Verified on hardware with examples/mirror_arm.py: right arm (r_openarm)
and left arm (l_openarm, 2026-12-07; directions incl. joint_3 arm_yaw and
joint_6 wrist_roll). The real server (grpc_server_real) and mirror_arm.py both
use this function; the per-motor joint_signs stay in the driver
(OpenArm7Follower), default +1.
"""

from openarm_gripette_model import names


def model_to_driver(side: str) -> dict[str, str]:
    """{model arm joint: driver motor name}, in registry order ("r" / "l")."""
    return {j: f"joint_{i + 1}" for i, j in enumerate(names.arm_joints(side))}

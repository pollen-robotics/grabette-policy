"""THE registry of OpenArm joint, frame and link names (issue #42).

Convention: every name that belongs to ONE arm carries the side prefix
(`r_` / `l_`); the single root `BASE_LINK` (the pedestal) is unprefixed and
shared. A bimanual model is exactly the union of the two single-arm models. Code never spells an
OpenArm name literally: it asks this module (a guard test enforces it).

Three models ship (2026-12-03 exports, dcam eyes moved -13.240 mm along their
optical axis on 2026-12-07 by dcam_depth.py): openarm_right (`r`), openarm_left
(`l`) and openarm_bimanual (`r` and `l` on the shared BASE_LINK).

The real driver's own names (`joint_1`..`joint_7`, motor ids) are NOT here:
they belong to the driver and are mapped onto `arm_joints(side)` in
openarm_gripette/joint_map.py (used by grpc_server_real.py and mirror_arm.py).
"""

SIDES = ("r", "l")

# Arm joints in MuJoCo / ArmSpec order: this order is the wire contract of the
# arm servicers (joint vectors are positional).
_ARM_JOINTS = ("arm_pitch", "arm_roll", "arm_yaw", "elbow",
               "wrist_yaw", "wrist_roll", "wrist_pitch")
# Gripette finger joints (actuated).
_GRIPPER_JOINTS = ("proximal", "distal")
# Gripette frames (URDF frame links / MJCF sites), each attached by a fixed
# joint named `<frame>_frame` in the URDF.
_FRAMES = ("camera", "gripper_base", "dcam_left", "dcam_right",
           "gripper_center", "thumb_tip", "finger_tip")
# THE root: the pedestal (6060 column + shoulder motor). There is only one
# root, so it is NOT side-prefixed: the same `base_link` in the right, left
# and bimanual models (in the bimanual export the pedestal is a single shared
# link). Not part of links(side).
BASE_LINK = "base_link"

# Per-arm bodies, root to tip (below BASE_LINK). The wrist roll is a single
# joint (r_link5 -> r_link6) since the 2026-12-03 export: the former mimic
# joint and its side branch (`link6_roll_branch`, J7_E now merged into link5)
# are gone. The Gripette is fused into `link7` (no separate `gripette` link).
_LINKS = ("link1", "link2", "link3", "link4", "link5",
          "link6", "link7", "cross_bar", "distal_part")


def _check(side: str) -> str:
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, got {side!r}")
    return side


def _p(side, base):
    return f"{_check(side)}_{base}"


def arm_joints(side: str) -> tuple[str, ...]:
    """The 7 actuated arm joints, in ArmSpec / MuJoCo order."""
    return tuple(_p(side, b) for b in _ARM_JOINTS)


def wrist_roll(side: str) -> str:
    """The wrist roll joint (real driver joint_6)."""
    return _p(side, "wrist_roll")


def gripper_joints(side: str) -> tuple[str, ...]:
    """The Gripette's two actuated finger joints: (proximal, distal)."""
    return tuple(_p(side, b) for b in _GRIPPER_JOINTS)


def joints(side: str) -> tuple[str, ...]:
    """Every movable joint: arm, fingers."""
    return (*arm_joints(side), *gripper_joints(side))


def frames(side: str) -> tuple[str, ...]:
    """Gripette frames (URDF frame links, MJCF sites)."""
    return tuple(_p(side, b) for b in _FRAMES)


def frame_joints(side: str) -> tuple[str, ...]:
    """URDF fixed joints attaching each frame: `<frame>_frame`."""
    return tuple(f"{f}_frame" for f in frames(side))


def links(side: str) -> tuple[str, ...]:
    """One arm's bodies (URDF links with geometry, MJCF bodies), excluding
    the shared root BASE_LINK."""
    return tuple(_p(side, b) for b in _LINKS)


def cameras(side: str) -> tuple[str, ...]:
    """MuJoCo <camera> elements of the arm: the rendered Gripette camera.
    Not an Onshape name: postprocess_mujoco.py inserts it at the `camera`
    site (gripette_sim's loader would inject the same one if absent)."""
    return (_p(side, "gripette_cam"),)


def gripette_camera(side: str) -> str:
    """The rendered Gripette camera (the policy's image source in sim)."""
    return _p(side, "gripette_cam")


# Role accessors, so callers name what they mean, not a spelling.
def camera_frame(side: str) -> str:
    """Calibrated Gripette camera frame (IK always tasks this one)."""
    return _p(side, "camera")


def depth_camera_frame(side: str) -> str:
    """The Orbbec left eye (`<side>_dcam_left`), a MODEL frame (URDF frame
    link, MJCF site). FK/IK on it are raw: no offset."""
    return _p(side, "dcam_left")


def control_frame(side: str) -> str:
    """THE control frame P (SLAM / policy / IK target): a VIRTUAL frame,
    `<side>_control`, NOT in the URDF/MJCF. It is depth_camera_frame(side)
    composed with the calibrated offset of `control_frame.py`; gripette_core
    resolves it (ArmSpec.control_base_frame + control_offset). A distinct
    name, so a raw dcam_left pose and P can never be confused (a caller that
    applied the offset to an already-offset pose would be off by ~3.6 mm / 1.6 deg)."""
    return _p(side, "control")


def gripper_frame(side: str) -> str:
    """Palm point between the fingers."""
    return _p(side, "gripper_center")


def tip_frames(side: str) -> tuple[str, str]:
    """(finger_tip, thumb_tip)."""
    return _p(side, "finger_tip"), _p(side, "thumb_tip")


def link(side: str, base: str) -> str:
    """One link by its functional name, e.g. link("r", "link7")."""
    if base not in _LINKS:
        raise ValueError(f"unknown link {base!r}; known: {_LINKS}")
    return _p(side, base)


# Names the #42 rename introduced and the 2026-12-03 export retired (single
# wrist-roll joint): no model has them any more. Kept so the historical alias
# map below stays checkable and so a leftover literal is caught by the guard.
RETIRED_NAMES = tuple(f"{s}_{b}" for s in SIDES
                      for b in ("wrist_roll_mimic", "link6_roll_branch"))

# Old (pre-#42) right-arm name -> new name: the HISTORICAL map of the rename
# (= openarm_right/rename_map.json), for the rename script and the rename
# guards. No runtime caller needs an alias (no dataset, checkpoint or external
# client stores these names). Two targets are RETIRED_NAMES since N2.
RIGHT_ALIASES = {
    # finger joints (+ their MuJoCo actuators)
    "proximal": "r_proximal",
    "distal": "r_distal",
    # frames and the fixed joints that attach them
    "camera": "r_camera",
    "gripper_base": "r_gripper_base",
    "oak_l": "r_dcam_left",
    "oak_r": "r_dcam_right",
    "gripper_center": "r_gripper_center",
    "thumb_tip": "r_thumb_tip",
    "finger_tip": "r_finger_tip",
    "camera_frame": "r_camera_frame",
    "gripper_base_frame": "r_gripper_base_frame",
    "oak_l_frame": "r_dcam_left_frame",
    "oak_r_frame": "r_dcam_right_frame",
    "gripper_center_frame": "r_gripper_center_frame",
    "thumb_tip_frame": "r_thumb_tip_frame",
    "finger_tip_frame": "r_finger_tip_frame",
    # sim camera, injected at load (not an Onshape name)
    "gripette_cam": "r_gripette_cam",
    # links (onshape-to-robot CAD part names -> functional names)
    "hfsb6_6060_750_1_step": BASE_LINK,   # the single, unprefixed root
    "dm_j8009p_2_step_1": "r_link1",
    "j2_b_2_step": "r_link2",
    "dm_j4340_2_step": "r_link3",
    "dm_j4310_1_2_step": "r_link4",
    "j6_a_3_step": "r_link5",
    "j7_e_2_step": "r_link6_roll_branch",   # retired (N2): J7_E merged into r_link5
    "dm_j4310_1_2_step_2": "r_link6",
    "j8_a_2_step": "r_link7",
    "feetech_sts3215__configuration_default": "r_cross_bar",
    "distal_soft_tip": "r_distal_part",
}

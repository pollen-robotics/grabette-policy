"""THE model names simgen uses (issue #42): one spelling for the floating Grabette scene and the
OpenArm + Gripette.

The Grabette (r_grabette / l_grabette exports, 2026-12-03) and the OpenArm's Gripette share the
Gripette's side-prefixed frame, finger-joint and camera names; they come from the OpenArm registry
(`openarm_gripette_model.names`), never spelled here or elsewhere. The floating scene
(gen_floating_scene.py) is generated with exactly these names, so simgen code looks up one name
whatever the embodiment. Only the Grabette's own LINKS (bodies of the floating scene) are
Grabette-specific: they are the grabette repo registry's (`grabette/names.py`: root link
`<side>_grip`, `<side>_proximal_bend`, `<side>_distal`).

Sides (bottle M1, Task 1). `for_side(side)` gives every name below for one hand ("r" / "l") as a
`SideNames`. The module-level constants are `for_side("r")`: simgen's single-hand code (red cube:
skills, grounding, writer, replay, eval) models the right hand only and reads them unchanged.

Scene-own names that are not model names stay unprefixed on the right hand: `grabette_root` /
`grabette_mocap` / `grabette_freejoint` (the floating scene's root, mocap and free joint); the
left hand's carry a side suffix (`grabette_root_l`, ...), so the right scene is unchanged and a
two-hand scene has no clash.

Rig ids (`rig.Rig.pose_frame`: "dcam_left", "oak_l") are STREAM / recording ids, stored in every
grounding.json meta and as the rig_corrections.json key: they are not renamed. RIG_MODEL_FRAME maps
a rig id to the model frame of its depth-camera eye (the stream's own eye, near the data pose frame
P); SCENE_ROOT_IN_GRIP gives the fixed pose its floating scene is ROOTED at (below).
"""
from dataclasses import dataclass
from typing import Literal

from openarm_gripette_model import names as _arm

SIDES = ("r", "l")

# THE floating scene root per side and rig id: a FIXED pose (pos, quat w x y z) in the side's
# root link `<side>_grip`.
#
# Right hand. THE floating scene root per rig id (#42 S1 ruling): the welded body `grabette_root`, the mocap
# drive point and the planning pivot (skills interpolate and rotate root poses), whose poses the
# grounding / style pool store and to which the rig correction (rig_corrections.json) is
# relative. For "dcam_left" it is the PHYSICAL r_dcam_right eye: the point the pre-#42 URDF
# labelled "dcam_left" (on a right Grabette the Orbbec is upside down, so that label sat on the
# camera's right eye; G1). It was kept there on purpose: the soft weld acts at this point, so
# moving it changes the physics (and the planned paths), and every stored root pose, correction
# and dataset stays valid as is (generation and replay bit-identical across the model update).
# Planning / driving about P instead is a separate, deliberate change (not done).
#
# Since #42 D1 (2026-12-07) the model's eyes sit at the hand-eye-measured optical depth: both
# moved 13.240 mm back along their own z (openarm_gripette_model/dcam_depth.py). The root did NOT
# move with them (that would change physics): it is no longer a model frame but this FIXED pose
# in the root link GRIP, verbatim the 2026-12-03 export's r_dcam_right site (pos, quat w x y z),
# = the depth-corrected r_dcam_right . Trans(0, 0, +13.240 mm) (tests/test_model_update.py).
# (Until D1 this was SCENE_ROOT_FRAME = {"dcam_left": r_dcam_right}, resolved in the model: kept
# the point, dropped the name, so no code can re-derive the root from a moved frame.)
#
# Left hand (bottle M1). Derived the same way, from the l_ model (l_grabette export 2026-12-07):
# the l_dcam_right eye at its pre-D1 depth, = the depth-corrected l_dcam_right . Trans(0, 0,
# +13.240 mm) in l_grip (l_dcam_right: pos (0.0678486, -0.0371121, 0.0322514), quat (0.707107,
# -0.707107, 0, 0); its +z is l_grip's +y, so y -0.0371121 + 0.013240). The l_ model is the r_
# model mirrored across the grip's x = 0 plane (its eye frames keep the right's orientation), and
# l_dcam_right is the mirror of r_dcam_right: this root is the right root with x negated, up to the
# 0.026 mm CAD height difference of the two Orbbec eyes (G1). Pinned against the l_ model's FK in
# tests/test_names_side.py. No left recording, rig correction or stored pose is relative to it
# yet: the bimanual replay drives the left scene from gripper_center poses.
_SCENE_ROOT_IN_GRIP = {
    "r": {"dcam_left": ((-0.0678486, -0.0238721, 0.0322771), (0.707107, -0.707107, -0.0, 0.0))},
    "l": {"dcam_left": ((0.0678486, -0.0238721, 0.0322514), (0.707107, -0.707107, -0.0, 0.0))},
}


@dataclass(frozen=True)
class SideNames:
    """Every simgen model / scene name of ONE hand (field = the lower-case module constant)."""
    side: str
    # Gripette, shared by both embodiments
    proximal: str                 # finger joints (+ their actuators)
    distal: str
    gripper_joints: tuple[str, str]
    wrist_camera: str             # the rendered wrist camera
    camera_site: str              # its calibrated frame (optical, +z ahead)
    gripper_center: str
    finger_tip: str
    thumb_tip: str
    dcam_left: str                # the Orbbec left eye (raw model frame)
    dcam_right: str               # its right eye
    # Grabette links (grabette repo grabette/names.py)
    grip: str                     # body / thumb side: camera, thumb pad, Orbbec
    proximal_bend: str            # proximal finger link
    distal_link: str              # distal finger link (MJCF bodies and joints are separate
                                  # namespaces: same spelling as the joint)
    grabette_links: tuple[str, str, str]
    # Floating scene's own names
    root_body: str
    mocap_body: str
    freejoint: str
    rig_model_frame: dict         # rig id -> model frame of its depth-camera eye (the stream's own eye)
    scene_root_in_grip: dict      # rig id -> the scene root's fixed pose in `grip` (_SCENE_ROOT_IN_GRIP)
    scene_root_doc: dict          # rig id -> what that root is (scene header, provenance)


def for_side(side: Literal["r", "l"]) -> SideNames:
    """The names of the `side` hand ("r" / "l"); ValueError for another side."""
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, got {side!r}")
    proximal, distal = _arm.gripper_joints(side)
    finger_tip, thumb_tip = _arm.tip_frames(side)
    dcam_right = next(f for f in _arm.frames(side) if f.endswith("_dcam_right"))
    grip, proximal_bend, distal_link = f"{side}_grip", f"{side}_proximal_bend", f"{side}_distal"
    own = "" if side == "r" else f"_{side}"          # scene-own names: unchanged on the right
    if side == "r":
        root_doc = (f"fixed pose in {grip}: the 2026-12-03 export's {dcam_right} eye "
                    f"(pre-D1 depth; = {dcam_right} . Trans(0, 0, +13.240 mm))")
    else:
        root_doc = (f"fixed pose in {grip}: the {dcam_right} eye at its pre-D1 depth "
                    f"(= {dcam_right} . Trans(0, 0, +13.240 mm); the right root mirrored)")
    return SideNames(
        side=side, proximal=proximal, distal=distal, gripper_joints=(proximal, distal),
        wrist_camera=_arm.gripette_camera(side), camera_site=_arm.camera_frame(side),
        gripper_center=_arm.gripper_frame(side), finger_tip=finger_tip, thumb_tip=thumb_tip,
        dcam_left=_arm.depth_camera_frame(side), dcam_right=dcam_right,
        grip=grip, proximal_bend=proximal_bend, distal_link=distal_link,
        grabette_links=(grip, proximal_bend, distal_link),
        root_body=f"grabette_root{own}", mocap_body=f"grabette_mocap{own}", freejoint=f"grabette_freejoint{own}",
        rig_model_frame={"dcam_left": _arm.depth_camera_frame(side)},
        scene_root_in_grip=dict(_SCENE_ROOT_IN_GRIP[side]),
        scene_root_doc={"dcam_left": root_doc},
    )


# --- the right hand: simgen's single-hand constants ----------------------------------------
_R = for_side("r")
SIDE = _R.side                               # simgen's single-hand code models the right hand

# Gripette, shared by both embodiments
PROXIMAL, DISTAL = _R.proximal, _R.distal    # finger joints (+ their actuators)
GRIPPER_JOINTS = _R.gripper_joints
WRIST_CAMERA = _R.wrist_camera               # the rendered wrist camera
CAMERA_SITE = _R.camera_site                 # its calibrated frame (optical, +z ahead)
GRIPPER_CENTER = _R.gripper_center
FINGER_TIP, THUMB_TIP = _R.finger_tip, _R.thumb_tip
DCAM_LEFT = _R.dcam_left                     # the Orbbec left eye (raw model frame)
DCAM_RIGHT = _R.dcam_right                   # its right eye

# Grabette links (grabette repo grabette/names.py)
GRIP = _R.grip                               # body / thumb side: camera, thumb pad, Orbbec
PROXIMAL_BEND = _R.proximal_bend             # proximal finger link
DISTAL_LINK = _R.distal_link                 # distal finger link
GRABETTE_LINKS = _R.grabette_links

# Floating scene's own names
ROOT_BODY = _R.root_body
MOCAP_BODY = _R.mocap_body
FREEJOINT = _R.freejoint

# rig id -> model frame of its depth-camera eye (the stream's own eye)
RIG_MODEL_FRAME = _R.rig_model_frame

# THE floating scene root per rig id (see _SCENE_ROOT_IN_GRIP above)
SCENE_ROOT_IN_GRIP = _R.scene_root_in_grip
SCENE_ROOT_DOC = _R.scene_root_doc

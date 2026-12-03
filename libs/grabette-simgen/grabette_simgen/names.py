"""THE model names simgen uses (issue #42): one spelling for the floating Grabette scene and the
OpenArm + Gripette.

The Grabette (r_grabette export, 2026-12-03) and the OpenArm's Gripette share the Gripette's
side-prefixed frame, finger-joint and camera names; they come from the OpenArm registry
(`openarm_gripette_model.names`), never spelled here or elsewhere. The floating scene
(gen_floating_scene.py) is generated with exactly these names, so simgen code looks up one name
whatever the embodiment. Only the Grabette's own LINKS (bodies of the floating scene) are
Grabette-specific: they are the grabette repo registry's (`grabette/names.py`: root link
`<side>_grip`, `<side>_proximal_bend`, `<side>_distal`).

Scene-own names that are not model names stay unprefixed: `grabette_root` / `grabette_mocap` /
`grabette_freejoint` (the floating scene's root, mocap and free joint).

Rig ids (`rig.Rig.pose_frame`: "dcam_left", "oak_l") are STREAM / recording ids, stored in every
grounding.json meta and as the rig_corrections.json key: they are not renamed. `RIG_MODEL_FRAME`
maps a rig id to the model frame its scene is rooted at.
"""
from openarm_gripette_model import names as _arm

SIDE = "r"                                   # simgen models the right hand only

# Gripette, shared by both embodiments
PROXIMAL, DISTAL = _arm.gripper_joints(SIDE)            # finger joints (+ their actuators)
GRIPPER_JOINTS = (PROXIMAL, DISTAL)
WRIST_CAMERA = _arm.gripette_camera(SIDE)               # the rendered wrist camera
CAMERA_SITE = _arm.camera_frame(SIDE)                   # its calibrated frame (optical, +z ahead)
GRIPPER_CENTER = _arm.gripper_frame(SIDE)
FINGER_TIP, THUMB_TIP = _arm.tip_frames(SIDE)
DCAM_LEFT = _arm.depth_camera_frame(SIDE)               # the Orbbec left eye (raw model frame)

# Grabette links (grabette repo grabette/names.py)
GRIP = f"{SIDE}_grip"                        # body / thumb side: camera, thumb pad, Orbbec
PROXIMAL_BEND = f"{SIDE}_proximal_bend"      # proximal finger link
DISTAL_LINK = f"{SIDE}_distal"               # distal finger link (MJCF bodies and joints are
                                             # separate namespaces: same spelling as the joint)
GRABETTE_LINKS = (GRIP, PROXIMAL_BEND, DISTAL_LINK)

# Floating scene's own names
ROOT_BODY = "grabette_root"
MOCAP_BODY = "grabette_mocap"

# rig id -> model frame of the Grabette its floating scene is rooted at
RIG_MODEL_FRAME = {"dcam_left": DCAM_LEFT}

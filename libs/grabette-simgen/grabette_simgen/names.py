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
grounding.json meta and as the rig_corrections.json key: they are not renamed. RIG_MODEL_FRAME maps
a rig id to the model frame of its depth-camera eye (the stream's own eye, near the data pose frame
P); SCENE_ROOT_FRAME to the model frame its floating scene is ROOTED at (below).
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
DCAM_RIGHT = next(f for f in _arm.frames(SIDE) if f.endswith("_dcam_right"))   # its right eye

# Grabette links (grabette repo grabette/names.py)
GRIP = f"{SIDE}_grip"                        # body / thumb side: camera, thumb pad, Orbbec
PROXIMAL_BEND = f"{SIDE}_proximal_bend"      # proximal finger link
DISTAL_LINK = f"{SIDE}_distal"               # distal finger link (MJCF bodies and joints are
                                             # separate namespaces: same spelling as the joint)
GRABETTE_LINKS = (GRIP, PROXIMAL_BEND, DISTAL_LINK)

# Floating scene's own names
ROOT_BODY = "grabette_root"
MOCAP_BODY = "grabette_mocap"

# rig id -> model frame of its depth-camera eye (the stream's own eye)
RIG_MODEL_FRAME = {"dcam_left": DCAM_LEFT}

# THE floating scene root per rig id (#42 S1 ruling): the welded body `grabette_root`, the mocap
# drive point and the planning pivot (skills interpolate and rotate root poses), whose poses the
# grounding / style pool store and to which the rig correction (rig_corrections.json) is
# relative. For "dcam_left" it is the PHYSICAL r_dcam_right eye: the point the pre-#42 URDF
# labelled "dcam_left" (on a right Grabette the Orbbec is upside down, so that label sat on the
# camera's right eye; G1). It was kept there on purpose: the soft weld acts at this point, so
# moving it changes the physics (and the planned paths), and every stored root pose, correction
# and dataset stays valid as is (generation and replay bit-identical across the model update).
# Planning / driving about P instead is a separate, deliberate change (not done).
SCENE_ROOT_FRAME = {"dcam_left": DCAM_RIGHT}

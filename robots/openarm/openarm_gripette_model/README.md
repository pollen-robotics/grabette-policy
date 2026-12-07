# OpenArm-Gripette model

URDF + MuJoCo (MJCF) description and mesh assets for the OpenArm with the Gripette gripper as end-effector: right arm, left arm and the bimanual robot (both arms on one shared `base_link`), generated from Onshape via [onshape-to-robot](https://github.com/Rhoban/onshape-to-robot) (exports of 2026-12-03). Consumed as a workspace package by [`openarm_gripette_simu`](../openarm_gripette_simu) (and, for shared kinematics, `openarm_gripette`). Every joint, frame and link name comes from `openarm_gripette_model/names.py` (side prefixes `r_` / `l_`). The left arm has not been checked against the real left arm yet.

## Contents

```
openarm_gripette_model/openarm_{right,left,bimanual}/
├── robot.urdf          # URDF (config output_format = urdf)
├── robot.xml           # MuJoCo MJCF (post-processed — see below)
├── scene.xml           # MuJoCo scene wrapper (offscreen render size 1296×972)
├── assets/             # STL meshes (simplify_stls = true)
├── config.json         # onshape-to-robot config: Onshape doc URL, robot_name, output_format, simplify_stls
├── config.json.urdf    # the same, URDF export
└── config.json.mujoco  # MJCF export with the sim tuning baked in (gains, finger kp, collision classes)
```

## Regenerating from Onshape

Requires `onshape-to-robot` with valid Onshape API credentials (see its docs). From this package directory:

```bash
uv run onshape-to-robot-mujoco openarm_right   # pull CAD from Onshape → robot.urdf / robot.xml / assets
uv run python postprocess_mujoco.py            # REQUIRED after every generation (see below)
```

**dcam depth (hand edit, until it is in Onshape).** dcam frames moved 13.240 mm back along the optical axis by hand (2026-12-07, hand-eye; both eyes, both sides, the left uncalibrated with the same value); re-apply with `dcam_depth.py` after an Onshape re-export, or move into Onshape. Run it on a copy of the raw export before the copy into this package (`python dcam_depth.py EXPORT_DIR`, see `onshape_exports/2026-12-07-dcam-depth/README.md`); it refuses a file it already moved and a model with a missing eye. The committed models are the `2026-12-07-dcam-depth` export (`tests/reference/export_2026-12-07-dcam-depth/`).

`postprocess_mujoco.py` (all three models, or the ones named on the command line) re-applies patches that the raw Onshape export does **not** produce, so the model works in the sim. It is idempotent. It edits:

- **robot.xml** — removes any body that carries its own free joint other than the root (onshape-to-robot turns an empty mate group into a free body); sets `contype`/`conaffinity` on the collision geom class (no self-collision between adjacent links); raises armature (0.005 → 0.1) and arm actuator gains (kp 50 → 500), finger actuators kp 120; adds `<side>_gripette_cam` at each side's camera site (site rotated 180° about x, `fovy=130`, identical to what `gripette_sim` injects at load). `meshdir="assets"` is kept: the sim loader makes it absolute.
- **scene.xml** — adds `offwidth="1296" offheight="972"` to `<global>` for offscreen rendering.

The control frame is NOT a model frame: it is `<side>_dcam_left` (the Orbbec left eye) plus an optional per-device hand-eye calibration file, read by `openarm_gripette_model/control_frame.py` and applied by the kinematics (`ArmSpec.control_offset`). Default = the one measured Grabette (`calibration/hand_eye_grabette-6867809a_2026-11-28.json`: lateral part and rotation, the depth is in the model), assumed for the Gripette; left: no file, identity (warning). Measure each Gripette on the arm (ChArUco) and pass `--camera_calib PATH` to `grpc_server_real` (`none` = identity; an explicit path that is missing or invalid fails).
> A re-export can silently regress collision classes, gains, axes, and joint ranges. After regenerating, verify the model in the sim (a `cartesian_square` run + a grasp episode) before trusting it — don't assume the export is drop-in.

## Attribution

The arm description is derived from **OpenArm** (Enactic, Inc., Apache-2.0) —
<https://github.com/enactic/openarm> — adapted to carry the Gripette end-effector
and generated via [onshape-to-robot](https://github.com/Rhoban/onshape-to-robot)
(MIT). See the repository-root [`THIRD_PARTY_NOTICES.md`](../../../THIRD_PARTY_NOTICES.md).

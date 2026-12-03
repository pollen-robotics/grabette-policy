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

`postprocess_mujoco.py` (all three models, or the ones named on the command line) re-applies patches that the raw Onshape export does **not** produce, so the model works in the sim. It is idempotent. It edits:

- **robot.xml** — removes any body that carries its own free joint other than the root (onshape-to-robot turns an empty mate group into a free body); sets `contype`/`conaffinity` on the collision geom class (no self-collision between adjacent links); raises armature (0.005 → 0.1) and arm actuator gains (kp 50 → 500), finger actuators kp 120; adds `<side>_gripette_cam` at each side's camera site (site rotated 180° about x, `fovy=130`, identical to what `gripette_sim` injects at load). `meshdir="assets"` is kept: the sim loader makes it absolute.
- **scene.xml** — adds `offwidth="1296" offheight="972"` to `<global>` for offscreen rendering.

The control frame is NOT a model frame: it is `<side>_dcam_left` (the Orbbec left eye) plus the calibrated offset in `openarm_gripette_model/control_frame.py` (right: rig hand-eye 2026-11-28; left: identity, not calibrated), applied by the kinematics (`ArmSpec.control_offset`).
> A re-export can silently regress collision classes, gains, axes, and joint ranges. After regenerating, verify the model in the sim (a `cartesian_square` run + a grasp episode) before trusting it — don't assume the export is drop-in.

## Attribution

The arm description is derived from **OpenArm** (Enactic, Inc., Apache-2.0) —
<https://github.com/enactic/openarm> — adapted to carry the Gripette end-effector
and generated via [onshape-to-robot](https://github.com/Rhoban/onshape-to-robot)
(MIT). See the repository-root [`THIRD_PARTY_NOTICES.md`](../../../THIRD_PARTY_NOTICES.md).

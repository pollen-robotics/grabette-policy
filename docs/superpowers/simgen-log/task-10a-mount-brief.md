# Task 10a-mount: per-unit cam0 mount rotation + camera pose noise in generation

## Why
Task 10a-cam0 (measurement, report: task-10a-cam0-report.md, numbers: /tmp/claude-1000/cam0_mount/results.txt)
found that the RPi wrist camera (cam0) mount differs per Grabette unit: unit 35ed8c08 is rotated by about 4.1 deg
relative to 14aafbf5 (about 21 px). The sim uses a single URDF mount. The user wants the real2sim system to
accommodate this, and wants a little camera-pose noise in generation (robustness to unit-to-unit variation).

## Values (use verbatim)
Rotation vectors in degrees, in the NOMINAL cam0 optical frame (x right, y down, z forward).
Convention: true camera = nominal camera rotated by R, i.e. R_root_cam_true = R_root_cam_nominal @ Rot(rotvec).
- grabette-14aafbf5: [-0.47, -2.07, -0.75]
  (direct fit vs URDF, chamfer 4.07 -> 0.20 px, 4/5 episodes within 0.1 deg)
- grabette-35ed8c08: [-3.99, -0.06, -1.03]
  (14aafbf5 fit composed with the real-vs-real unit rotation [-3.54, 1.99, -0.21], 5/5 episodes;
  the direct fit [-3.62, -0.49, -1.53] agrees within 0.6 deg but is the weaker one, 2/5 episodes)
- any other device: [0, 0, 0] (nominal), with one log warning per unknown device.
Translation: none (not identifiable).
Generation noise defaults for the red_cube_green_tray task:
- camera_rot_jitter_deg = 1.0 (uniform in [-1, 1] deg per axis, optical frame, per episode);
- camera_jitter_m (existing position jitter): keep its current value if > 0; if it is 0, set 0.002.

## Requirements
1. **Vendored asset** `grabette_simgen/assets/cam0_mounts.json`: `{device_id: {rotvec_deg: [...], _provenance: "..."}}`
   plus a `_doc` stating the convention above. Provenance cites Task 10a-cam0, date 2026-11-28, and the source
   files above.
2. **Rig**: the rig carries the per-device mounts (`cam0_mount_rotvec_deg: dict`, loaded from the asset in
   `rig_for_dataset` / `make_rig`, stored in `to_meta`, read back in `rig_from_meta`; missing key = no mounts,
   for old groundings) and a method `cam0_mount(device_id) -> tuple[float, float, float]`.
3. **One helper** that applies a mount rotation to the compiled MjModel camera `gripette_cam` (edit `cam_quat`;
   take care of MuJoCo camera axes (x right, y up, -z forward) vs the optical frame (diag(1, -1, -1)), and of
   cam_quat being relative to the camera's parent body).
4. **Use it everywhere the wrist camera is used**, per episode device:
   - floating embodiment rendering for replay / kinematic rendering of a real episode (the device is the
     grounding episode's `device_id`; decide how it reaches `make_sim`/`reset`, for example an optional
     field on the scene sample filled by `replay.scene_from_episode`);
   - `localize.wrist_camera_in_root` and the gripper occlusion mask (both currently assume the nominal mount);
   - grounding extraction passes each episode's device to the localizer.
5. **Generation noise** (generated episodes only, never replay): `RandomizeSpec.camera_rot_jitter_deg`;
   per episode, the base mount is drawn uniformly from the rig's measured unit mounts (nominal if none), then
   the uniform jitter is added. Record the applied rotvec in `RandomizationSample` (for reproducibility).
   Deterministic in the rng. Set the defaults above in the red_cube_green_tray task spec.
6. **Re-run grounding** for red_cube_green_tray with the new mounts (same command as Task 10a-fix2; check
   `skills.py`/cli and the 10a-fix2 report for it), and update the vendored grounding/style pool through the
   existing commands, keeping their sha checks consistent.

## Tests
- Math: after applying rotvec r, `wrist_camera_in_root` rotation == nominal @ Rot(r) (atol 1e-9), and the
  MjModel camera (cam_xmat after mj_forward, converted to the optical frame) matches it.
- Render: put a small bright sphere 0.3 m in front of the camera along the ray that `rig.camera().project`
  maps to a pixel ~200 px off-centre for the 35ed8c08 mount; render with that mount; the sphere centroid is
  within 2 px of the projected pixel. Nominal mount: the sphere is about 20 px away from it (sanity).
- Unknown device -> nominal, warning logged.
- Randomization: the same rng gives the same rotvec; jitter bounded by camera_rot_jitter_deg around one of
  the measured mounts; replay never applies jitter.
- Meta round trip of the rig mounts; old meta without the key loads.
- Full test suite passes (existing xfails stay as they are).

## Verification artefacts (in /tmp/claude-1000/task10a-mount/)
- Localize check: per device, vision-vs-fingertip offset statistics (median, spread) before and after the
  mount, same metric as Task 10a-fix2. The 35ed8c08 bias is expected to drop.
- Kinematic re-render of episodes 0 and 130 with the per-device mount (the scratchpad script
  /tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/kinematic_blend.py
  is a template; copy it, do not edit it) -> kinematic_ep0.mp4, kinematic_ep130.mp4, plus one still frame of
  each as png.

## Constraints
- Worktree: /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.claude/worktrees/simgen,
  branch feat/simgen. Run with `uv run --project <WT>/libs/grabette-simgen ...`.
- Never modify gripette-core, openarm_gripette_simu or grabette-postprocess. The user handles the URDF.
- Do not loosen predicates, the 1 mm penetration threshold, or the 0.8 replay gate.
- At most 8 CPU workers. Never Read grounding.json, style_pool.json, parquet or imu_data.json into context.
- Bash: absolute paths, no cd, no redirection, no heredocs, no pipes to grep; write scripts to files.
- Do not dispatch subagents. Commit on feat/simgen with conventional messages; do not push.
- Clear, commented, minimal code; match the existing style.
- If something blocks (for example the grounding command needs data you cannot reach), stop and report
  NEEDS_CONTEXT rather than guessing.

## Report
Write the full report to
/home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.superpowers/sdd/2026-11-27-grabette-simgen/task-10a-mount-report.md
and return only: status, commits, one-line test summary, the before/after localize numbers per device, concerns.

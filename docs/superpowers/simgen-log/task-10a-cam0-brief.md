# Task 10a-cam0: per-device cam0 mount + finger angle mapping (MEASUREMENT ONLY)

## Why
The RPi wrist camera (cam0) sees its own gripper body at different image positions on the
two red-cube units (14aafbf5 and 35ed8c08). The gripper is rigid w.r.t. cam0, so the
cam0 mount differs per unit. The sim (one URDF mount) matches 14aafbf5 roughly and 35ed8c08
clearly worse (~20-30 px). Evidence: /tmp/claude-1000/simgen_two_device.png. Also the
real finger angles at rest vary a lot (proximal 0.65..1.52 at episode start) -> the
real->sim finger mapping or encoder zero may differ per unit.

## Requirements (no repo commits; scripts + results only)
1. **Real gripper evidence per unit.** Persistent edges are the best evidence: per frame Canny,
   keep pixels that are edges in >= ~60 % of frames (gripper body is static, background
   moves). Use ~20 episodes per unit (`device_id` per episode in
   `load_grounding(...).episodes`). Mask out the fisheye image-circle border and the finger
   region (fingers move). Show the persistent-edge map per unit.
2. **Fit a per-unit cam0 mount correction.** Render the sim gripper BODY only (fingers hidden),
   unlit flat color, through the real rig fisheye (see `body_mask` in silhouette.py). Perturb
   the wrist camera pose in the MjModel (find which camera `sim.render_camera` uses; edit
   `model.cam_quat`/`cam_pos`), minimize the chamfer distance (distance transform of the real
   persistent edges) from the sim body edge pixels. Rotation 3 DoF first; add translation only
   if residual stays high, and report whether it is identifiable.
   - Report per unit: rotation (deg, in the camera frame: x right, y down, z forward),
     translation if fitted, chamfer residual before/after (px), and per-episode spread
     (fit ~5 episodes individually).
   - Sanity check: also fit the third unit, 6867809a, from the ChArUco clips
     (/home/steve/grabette-work/charuco_check/*/raw_video.mp4, raw fisheye, same 1296x972?
     check). That unit has a hand-eye measurement, so its mount is a useful reference.
   - State whether a mount rotation explains the mismatch, or whether the residual pattern
     points to intrinsics (radial error growing toward the border) instead.
3. **Finger angle mapping check per unit.** With the corrected mount, compare sim finger edges
   (fingers set via `real_grip_to_sim(actions[ep][k, 6:8])`) to real image edges on frames
   with fingers static (open at start, closed while holding). Fit a constant per-unit
   offset on proximal and on distal (1-D searches). Report the distribution of the
   start-of-episode open angles per unit. Optional: if a per-frame image-based finger angle
   is robust, estimate the lag between it and the obs.state angle.
4. **Outputs** in /tmp/claude-1000/cam0_mount/:
   - results.txt and results.json;
   - per-unit before/after overlay sheets: real median frame + sim body outline, and real
     persistent edges + sim edges;
   - a finger check sheet.

## How (existing helpers)
- Run: `uv run --project <WT>/libs/grabette-simgen python <script>`, with
  WT = /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.claude/worktrees/simgen
- Helper scripts to reuse, in /tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/:
  - `silhouette.py`: `body_mask`, plus a real mask whose temporal-std approach FAILED (too noisy), so don't reuse that part;
  - `kinematic_blend.py`: exact pose + finger replay;
  - `two_device_overlay.py`.
- Real frames: `grabette_simgen.localize.decode_frames(CLEAN, ep, lo, hi)`, with
  CLEAN = /home/steve/grabette-work/put_red_cube_green_box/pipeline/clean.
- `actions, fps = grabette_simgen.replay._clean(CLEAN)`; columns 6, 7 are the real proximal and distal angles.

## Constraints
- Measurement only: no commits, and do not change the worktree code.
- Never modify gripette-core, openarm_gripette_simu or grabette-postprocess.
- At most 8 CPU workers (shared machine).
- Never Read grounding.json, style_pool.json, parquet or imu_data.json into context.
- Bash: absolute paths, no cd, no redirection, no heredocs; write scripts to files.
- Do not dispatch subagents.

## Report
Write the full report to
/home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.superpowers/sdd/2026-11-27-grabette-simgen/task-10a-cam0-report.md
and return only: status, the per-unit numbers (one line each), and concerns.

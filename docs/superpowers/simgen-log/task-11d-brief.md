# Task 11d: wrist camera sees the inside of the Grabette model

## Why
Since the full-frame fisheye (Task 11a) the sim wrist image shows the edges of the Grabette body. The user spotted
(2026-11-30) that some episodes show the model's interior at the bottom of the frame. Example: pilot_v7 ep00 (seed 0,
s3 look): fingers look smaller/farther, a large navy shape fills the bottom left. A smaller navy patch shows in the
bottom-left corner of every episode (also in the old 130 deg pinhole look), where the real frames show the white
housing. Frames: /tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/glitch/frames.png
Likely cause: per-episode camera position jitter `camera_jitter_m: 0.01` (+-1 cm, task.yaml) moves the camera into
or behind the housing; the camera is rigidly mounted, so that is not physical.
User ruling (2026-11-30): position jitter 1-2 mm and rotation jitter 1 deg are plausible; 1 cm is too much. Check
whether the interior of the model is seen.

## Requirements
1. **Confirm the cause:** report seed 0's drawn camera offset/rotation (and the distribution over seeds 0-199);
   render seed 0's first frame with and without the position jitter.
2. **Jitter:** set the position jitter to 2 mm max per axis (state the distribution) and keep the 1 deg rotation
   jitter and the measured unit mounts (`Rig.cam0_mount_rotvec_deg`).
3. **Interior check (automated, a test):** detect whether the wrist camera sees the inside of any Grabette geom, over
   the full jitter range (nominal, the corners of the +-2 mm box x +-1 deg, x every measured mount). Choose a robust
   method and justify it, e.g. camera origin inside a geom (point-in-mesh), fisheye rays (mj_ray or a segmentation
   render) hitting a gripper geom's back faces / from inside, or a geom-id segmentation render compared with what
   the real camera sees. The test must fail on the old +-1 cm setting for at least one case if the hypothesis holds.
4. **Real vs sim gripper outline:** the Grabette body is static in every real wrist frame. Extract its mask from the
   real green-box frames (e.g. pixels with low variance / stable colour over many frames and episodes, 480x360 and
   960x720) and compare with the sim gripper-geom mask at the nominal camera (segmentation render). Report the IoU
   and where they differ (overlay image). Find what the navy bottom-left part is (geom/mesh name, material) and
   whether it exists on the real device at that place; fix the model/material in simgen if it is wrong there
   (simgen-side model edits only; do not modify gripette-sim/gripette-core/openarm_gripette_simu; if the fix needs
   one of those, report it). The finger opening differs between real and sim (accepted, user ruling): compare the
   body/housing outline, not the fingers' open angle.
5. **Eye check:** regenerate the 10-episode eye check (seed0 0) to
   /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/sim_data/pilot_v9_eye10_raw (+ _480, _graspproj,
   _graspproj_chunkrel); artefacts in /tmp/claude-1000/pilot_v9_eye10/ (contact sheet, a real vs sim gripper-outline
   overlay, first frames of all 10 episodes side by side with the matching v7/v8 frames).

## Tests
- The interior-check test; jitter range test. Pool >= 156/163 and solve 1000 >= 18/20, 2000 >= 19/20 if anything
  they depend on changed (the camera does not affect physics, but check style-pool/solve still pass if the spec hash
  or random streams change). Full suite once at the end, sequentially.

## Constraints
- Worktree /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.claude/worktrees/simgen, branch
  feat/simgen, base = HEAD after Task 11c. `uv run --project <WT>/libs/grabette-simgen ...`.
- SAFETY (hard): before any heavy job, `printenv MUJOCO_GL` must print egl and `printenv __EGL_VENDOR_LIBRARY_FILENAMES`
  the NVIDIA file. Never unset them. At most WORKERS_DEFAULT workers, 1 thread each, nice 10. ONE heavy job at a
  time. Stop and report on EGL errors, display freezes, OOM.
- Never modify gripette-core, gripette-sim, openarm_gripette_simu, grabette-postprocess, grabette-dataset-tools or
  grabette-chunkrel. Do not loosen predicates, the 1 mm penetration threshold, the 0.8 replay gate or solve gates.
  Numbers stated must be true.
- Never Read grounding*.json, style_pool.json, parquet or imu_data.json into context. No Hub upload, no training, no
  robot, no subagents, no downloads.
- Bash: absolute paths, no cd, no redirection, no heredocs, no pipes to grep; scripts in
  /tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/t11d/.
  Do not leave background waiter loops running.
- Commit on feat/simgen (conventional messages), do NOT push. Minimal, commented code in the existing style.

## Report
Full report: /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.superpowers/sdd/2026-11-27-grabette-simgen/task-11d-report.md
Return only: status, commits, test summary, cause confirmed or not (seed 0 offset), new jitter, interior-check method
and results (old vs new setting), gripper outline IoU real vs sim + what the navy part is + fix, pool/solve if run,
artefact paths, concerns.

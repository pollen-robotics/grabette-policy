# Task 10d: vision localization of the tray (place target)

## Why
The grounding never localizes the tray. `grounding.py` sets `target_pose_L = pose_xy_yaw(release)`: the
hand-fixed hold point at the release frame, with the HAND heading as yaw. So the sim tray sits roughly at the
right place but shifted by how off-centre the operator dropped the cube, and its yaw is the gripper heading,
not the tray's. The user sees the sim tray never aligned with the real one in the replay blends, and in episode
35 it is clearly elsewhere (the real path collides with the sim tray).

## Requirements
1. **Tray localizer** in `localize.py`, mirroring the cube localizer (segment, project rays onto a plane,
   fit a pose, aggregate over frames, with the same rig / per-unit cam0 mount / cam0 time offset handling):
   - segment the green tray (colour from the task spec's tray rgba, robust to real lighting; reuse the
     segmentation approach used for the red cube, including the gripper occlusion mask);
   - project the pixels onto the plane of the tray RIM TOP (height from the tray model in the task spec /
     its asset); fit the rim rectangle of known size (from the model) -> x, y, yaw (mod 180 deg). Choose a
     fitting method that is robust to partial views (rim partly out of the fisheye FOV or occluded by the
     gripper/cube), e.g. fitting the known-size rectangle to the projected rim/edge points, not just a
     centroid + PCA of a possibly truncated blob. Justify the choice in the report.
   - frames: those where the tray is well in view, before and around the release (decide the window; the
     cube is carried in the hand then, mask it);
   - per-episode quality: number of frames, spread of x/y/yaw across frames; reject when poorly observed
     and fall back to the current release-point target (record which one was used, like the cube's
     vision/fingertip fallback).
2. **Grounding** uses it for the tray pose (`target_pose_L` or a new field, whichever keeps downstream
   consumers (scene_from_episode / replay, sampling of generated scenes, style pool) correct; check every
   consumer of target_pose_L, and whether any of them actually wanted the release point rather than the tray
   pose; keep the release point available if something needs it).
3. Re-ground; diff vs HEAD (only tray-related fields should change); regenerate the style pool if its inputs
   change; keep sha checks consistent.

## Tests
- Sim: render the wrist camera in a known scene with the tray at a known pose (several poses, incl. partly
  out of view), run the localizer -> within 3 mm / 2 deg (state the achieved numbers).
- Unit: yaw mod 180 handling; fallback when the tray is not seen.
- Real data: for every kept episode the real release point (the hold point at release) falls inside the
  localized tray's inner rim footprint (report the count; investigate any outside). Per-unit frame spread
  p50 reported.
- Full suite at the end, sequentially (including the slow solve tests and replay-real once).

## Verification artefacts (/tmp/claude-1000/task10d/)
- Real/sim blend at the release frame (exact kinematic replay: real pose + real finger angles, no physics)
  for episodes 35, 0, 1, 4, 17, 130, 160 plus 3 random ones: real | sim | blend, sim tray outline drawn.
- Before/after replay-real summary (overall, gate subset of 20, per device, failure types), noting any
  episodes whose failure involved tray contact.
- Re-render replay videos for episodes 0 1 4 5 17 35 130 160 -> /tmp/claude-1000/simgen_replay_v7/.

## Constraints
- Worktree /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.claude/worktrees/simgen, branch
  feat/simgen, base 6686b67. `uv run --project <WT>/libs/grabette-simgen ...`.
- SAFETY (hard; the machine froze twice from GPU load): before any heavy job check `printenv MUJOCO_GL` prints
  egl and `printenv __EGL_VENDOR_LIBRARY_FILENAMES` prints the NVIDIA file; never unset or override them; at
  most 4 CPU workers; ONE heavy job at a time (replay batch, grounding, style-pool, solve tests, rendering), no
  background parallel jobs.
- Never modify gripette-core, openarm_gripette_simu or grabette-postprocess.
- Do not loosen predicates, the 1 mm penetration threshold, or the 0.8 replay gate. Markers must state true numbers.
- Never Read grounding.json, style_pool.json, parquet or imu_data.json into context.
- Bash: absolute paths, no cd, no redirection, no heredocs, no pipes to grep; write scripts to files.
- No subagents. Commit on feat/simgen, conventional message, do not push. Minimal, commented code in the existing style.
- If the tray cannot be localized reliably on real data, stop and report NEEDS_CONTEXT with the evidence.

## Controller amendment 1 (user has no tray measurements: estimate the tray shape from the data)
The spec tray is the wrong (blue) tray. The user cannot measure the green one now, so ESTIMATE it from the
real videos:
- **Joint fit across episodes**: tray dimensions are shared by all episodes; per-episode tray pose (x, y, yaw)
  is free. Fit outer rim L x W and rim height H (rim-top plane above the table) jointly over many well-observed
  episodes (both units), with the same rig / cam0 mount / time-offset handling. Use edge/rim points (outer rim
  edge, and the table contact line of the base if visible, which gives the wall taper). Fit the inner rim edge
  too if it is clearly visible (gives wall thickness); otherwise use a plausible default (3 mm) and say so.
  Use a robust loss; hold out a few episodes to check the fitted size generalizes.
- Report: fitted values with uncertainty (bootstrap over episodes, or per-unit / per-subset spread), number
  of episodes and frames used, residuals. If the estimate is unstable (e.g. L/W spread > 5 mm, or H spread > 5 mm),
  stop and report NEEDS_CONTEXT with the evidence.
- Use the fitted shape in task.yaml (mark it in a comment as ESTIMATED from video, with date and the fit command,
  so a later measured value can replace it in one place), update the "inside" predicate geometry and the tray
  tests that hard-code the old size, the spec hash and the style pool. Keep the fit reproducible (a CLI
  command or script in the package, not /tmp only).
- The non-square size should resolve the 90 deg yaw ambiguity; report how many episodes remain ambiguous.
- Then continue the original plan: release-inside-rim check over all kept episodes, fallback counts, per-unit
  spread; fix release detection to use the moment the fingers start opening (not the 35% crossing; ep35 drops
  ~f140 but is detected at f178), count affected episodes and update t_carry_s / t_retreat_s /
  release_point_z; re-ground, replay before/after, blends, videos to /tmp/claude-1000/simgen_replay_v7/.
- Lower the hard-coded workers=8 in `test_real_vision_grounding` to 4. When skipping it, use
  `-k "not real_vision"`.

## Report
Full report: /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.superpowers/sdd/2026-11-27-grabette-simgen/task-10d-tray-report.md
Return only: status, commits, test summary, sim accuracy, real-data checks (release inside rim count, spread,
fallbacks), replay before/after, concerns.

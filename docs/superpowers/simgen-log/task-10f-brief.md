# Task 10f: warp the demo's own hand path (B), minimum jerk fallback (A), sequential close (b)

## Requirements
The approved design is your requirements:
/home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.superpowers/sdd/2026-11-27-grabette-simgen/task-10f-design.md
Evidence for its numbers: motion-stats-report.md in the same directory (script /tmp/claude-1000/motion_stats/stats.py
shows how demo poses, contact / onset / release frames and tray poses are loaded).

## What exists (read before coding)
- skills.py: `Plan.sample` lerps/slerps between waypoints (dense waypoints = smooth path; do NOT change Plan).
  `pick` = idle + Task 10e `profiled_move` reach + push + "track" (settle_s + demo finger angles to contact+0.6 s,
  hand still). `place` = lift, straight transit at fixed orientation, lower to z_release, open, retreat.
- sampling.py `sample_style` / `episode_style` (style independent of scene today); runner.py `_style`,
  `plan_episode`. style_pool.py writes style_pool.json (per-style sim success; Task 10e profiles + durations).
- grounding episodes carry object_pose_L, target_pose_L (+ target_pose_source), target_pose_release_L,
  grip_onset_frame, grip_contact_frame, release_frame, release_cross_frame, start_T_L; demo poses via
  grounding.root_poses_L(actions, start_T_L, *rig.pose_correction).
- localize.tray_period: tray yaw period (90 deg for the square ESTIMATED tray). When mapping a demo tray frame
  onto the sim tray, pick the sim tray yaw representative (mod period) that minimises the rotation correction.

## Implementation guidance (controller decisions)
- Demo path data needed at plan time goes in the style pool entry (downsample, e.g. 15 Hz; keep style_pool.json
  under ~5 MB). Planning must not need the clean dataset.
- Warped phases are emitted as dense waypoints; the fallback emits dense waypoints with quintic min-jerk timing.
- Release end pose: the demo release hand pose in the demo tray frame mapped to the sim tray; if it would put the
  held cube lower than today's z_release rule, raise it to that height (report how often).
- Style-scene pairing (k = 5 nearest) needs the scene in style sampling: change the call path minimally
  (runner `_style`, sampling). default_style() and the no-grounding path keep working via fallback A.
- Remove what this change orphans (Task 10e reach profiles, `profiled_move`, their pool fields/tests) unless the
  fallback still uses them. Keep the Task 10e demo durations only if still used.
- Fallback thresholds start at 40% chord / 45 deg; print the correction distribution over mixed draws and set
  them from it (report the fallback rate per phase, target < 20%).

## Tests
- Unit: identity warp (sim scene == demo scene -> plan reproduces the demo path within 1 mm / 0.5 deg at the
  sampled times); endpoints hit the sim start / grasp / release poses; correction weight is 0 from the pre-grasp
  on (reach) and at release (carry); fallback triggers on a large correction and on a non-vision style; pause and
  close order (hand at rest during PRE_CLOSE_PAUSE_S and the closing ramp, lift only after GRIP_SETTLE_S).
- Pool regenerated: kept >= 156/163.
- Solve tests (slow, once, sequentially): 1000 >= 18/20, 2000 20/20.
- Close-onset check: on >= 20 generated episodes, run the grasp-projection converter's onset detection
  (grabette_dataset_tools; read how convert_episode finds `ev.onset`) on the recorded finger angles; report the
  gap between hand-at-rest (speed < 1 cm/s) and the detected onset; it must be >= 0 for all.
- Stats on 100 mixed draws vs demo: peak linear/angular speed ratio, bell correlation, path bulge, carry
  rotation, still time at the grasp (p50). Full suite once at the end, sequentially.

## Verification artefacts (/tmp/claude-1000/simgen_demo_v7/)
- Renders seeds 0, 1, 2 with /tmp/claude-1000/task10c/demo_video.py (OUT dir as argv[1]); seed 1 strip with
  /tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/strip.py VIDEO OUT.png 12
  (adapt demo_video.py only if the style call signature changes; say so).
- Profile plot: run
  /tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/profile_compare.py /tmp/claude-1000/simgen_demo_v7/profile_compare.png
  with `uv run --with matplotlib --project ...` (copy and adapt if signatures change; its sim "contact" marker is
  the first track/close waypoint, update it to the new close start).
- Side-by-side: one demo vs its own warped sim path in its own scene (replay.scene_from_episode), video or strip.

## Constraints
- Worktree /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.claude/worktrees/simgen, branch
  feat/simgen, base 10410f1. Use `uv run --project <WT>/libs/grabette-simgen ...`.
- SAFETY (hard): before any heavy job, check that `printenv MUJOCO_GL` prints egl and that
  `printenv __EGL_VENDOR_LIBRARY_FILENAMES` prints the NVIDIA file. Never unset them. Use the package's pool.py
  caps (WORKERS_DEFAULT, 1 thread per worker, nice 10). ONE heavy job at a time, no background parallel jobs.
- Grounding should not change; replay-real does not use pick/place plans (do not re-run it unless its code changes).
- Never modify gripette-core, openarm_gripette_simu, grabette-postprocess or grabette-dataset-tools. Do not loosen
  predicates, the 1 mm penetration threshold, or the 0.8 replay gate. Markers must state true numbers.
- Never Read grounding.json, style_pool.json, parquet or imu_data.json into context.
- Bash: absolute paths, no cd, no redirection, no heredocs, no pipes to grep; write scripts to files.
- No subagents. Commit on feat/simgen with conventional messages; do not push. Minimal, commented code in the
  existing style. If something in the design proves infeasible, stop and report NEEDS_CONTEXT with numbers.

## Report
Full report: /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.superpowers/sdd/2026-11-27-grabette-simgen/task-10f-report.md
Return only: status, commits, test summary, pool count, solve results, fallback rate per phase, close-onset gap
summary, the mixed-draw stats line, still time p50, artefact paths, concerns.

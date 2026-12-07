# Task 14b: pilot fixes (task text, rest trimming, rotation jumps, double closes) + 10 episodes for eye check

## Why
The Task 14 pilot (report: task-14-pilot-report.md, same dir; scripts in scratchpad t14/) showed sim data is
format-identical to the real training data, but:
- the task string differs (real: "put the red cube in the green box");
- sim episodes are rest-heavy: 10.4 s vs real 5.9 s, median hand speed 0.022 vs 0.138 m/s;
- 5/500 episodes have rotation steps > 8.33 deg (real 1/217): user says MUST be fixed;
- 8/500 episodes have multiple closes / sign flips after grasp projection: investigate, may be harmless if the
  task is performed correctly.
User rulings (2026-11-30), do NOT change: open finger angle = 0 in sim is fine (finger detail irrelevant for
pick-and-place); closing at rest (pause -> close -> hold -> lift) is wanted; visual gap is accepted for now.
The user wants to see 10 episodes by eye before any new 500-episode run. Do NOT run 500.

## Requirements
1. **Task string:** sim episodes use exactly the real dataset's task string. Find where it is set (task.yaml or
   writer) and change it at the source, with a test.
2. **Rest trimming:** measure, on the real final dataset (aggregate script, hand speed from action poses as t14
   did), the rest duration at the episode start (before speed first exceeds the threshold) and at the end (after
   the last frame above it); same on the pilot sim data. Then shorten the sim's leading idle and trailing rest
   so their distributions match real (p50 within ~0.2 s). Do NOT shorten PRE_CLOSE_PAUSE_S, the closing ramp,
   the squeeze/GRIP_SETTLE_S or the 0.1 s hold, and don't change the warped motion itself. Report where the
   remaining sim-vs-real length gap comes from (phase breakdown, sim p50 vs real p50) after the fix.
3. **Rotation jumps:** find where the > 8.33 deg per-frame rotation steps come from (raw sim actions vs a
   conversion step; which plan phase; warp, slerp, quaternion/axis-angle sign or 2pi wrap, tray yaw map). Fix the
   cause in simgen (not in the converters). Add a unit/regression test that reproduces it. If the cause is in a
   converter, stop and report NEEDS_CONTEXT with the evidence.
4. **Double closes:** find why grasp projection detects several closes in those 8 episodes (the sim finger angle
   trace around each detected onset; is the task still performed correctly?). Fix in simgen only if it is a sim
   artefact with a cheap fix; otherwise report the cause and whether it is harmful.
   Use the pilot data in /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/sim_data/ (pilot_v1_*) for 3 and 4;
   it is read-only, do not modify it.
5. **10 episodes for the eye check:** after the fixes, generate 10 successful episodes (seed0 0) to
   /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/sim_data/pilot_v2_eye10_raw and convert them with the exact
   t14 command sequence (resize, graspproj, chunkrel, decode check). Make, in /tmp/claude-1000/pilot_v2_eye10/:
   - one mp4 per episode with the wrist camera (from the final dataset) and a third-person render side by side,
     plus the hand speed and closure action as a small strip or overlay if cheap;
   - a contact sheet (one row per episode, ~6 frames);
   - stats for the 10: length, start/end rest, max rotation step, number of closes, success.
   Use the t10f demo_video.py approach for the third-person view if it helps.

## Tests
- Unit tests for the task string, the trimming (durations in range) and the rotation-jump regression.
- Pool count unchanged (>= 156/163) if anything the pool depends on changes. Solve (slow, once each,
  sequentially): 1000 >= 18/20, 2000 20/20. Full suite once at the end, sequentially.

## Constraints
- Worktree /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.claude/worktrees/simgen, branch
  feat/simgen, base e0509f1. Use `uv run --project <WT>/libs/grabette-simgen ...`; converters from their own
  projects as in t14.
- SAFETY (hard): before any heavy job, check that `printenv MUJOCO_GL` prints egl and that
  `printenv __EGL_VENDOR_LIBRARY_FILENAMES` prints the NVIDIA file. Never unset them. 1 worker, 1 thread, nice 10.
  ONE heavy job at a time, no background parallel jobs. Stop and report on EGL errors, freezes, OOM.
- Never modify gripette-core, openarm_gripette_simu, grabette-postprocess, grabette-dataset-tools or
  grabette-chunkrel. Do not loosen predicates, the 1 mm penetration threshold, the 0.8 replay gate or solve gates.
  Numbers stated must be true.
- Never Read grounding.json, style_pool.json, parquet or imu_data.json into context.
- Bash: absolute paths, no cd, no redirection, no heredocs, no pipes to grep; scripts in
  /tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/t14b/.
- No subagents, no Hub upload, no training, no robot. Commit on feat/simgen (conventional messages), do not push.
  Minimal, commented code.

## Report
Full report: /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.superpowers/sdd/2026-11-27-grabette-simgen/task-14b-report.md
Return only: status, commits, test summary, rest start/end real vs sim before/after, length p50 before/after +
remaining gap breakdown, rotation-jump cause and fix, double-close cause and verdict, the 10-episode stats
table, artefact paths, concerns.

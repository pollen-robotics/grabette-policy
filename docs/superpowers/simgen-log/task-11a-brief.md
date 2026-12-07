# Task 11a: realistic look from the demos, in the package (+ speed, + 2 workers)

## Why
The prototype (task-11a-proto-report.md + its addendum, same dir; code in scratchpad t11a/, `realism.py`,
`gen_newlook.py`) builds the sim appearance automatically from the demo wrist frames: a table mosaic, a room
panorama as skybox, a full-frame fisheye (5 cube faces remapped through the rig KB8, plus the real vignette) and
mild randomization. The user approved the look (2026-11-30) and wants it in the package before the 500-episode
pilot v2. Generation with the prototype is 2.6x slower (37.7 vs 14.4 s/episode), unexplained.

## Requirements
1. **Build stage:** `simgen realism build` (or a sub-command consistent with the CLI) writes versioned realism
   assets next to the grounding (table texture + registration, panorama, vignette, provenance: source episodes,
   sessions, parameters, hashes). Deterministic. Large binary assets go where the grounding output lives, not in
   git, unless small (state sizes).
2. **Scene option:** a task.yaml randomization option (e.g. `textures: from_demos`) that applies the assets;
   procedural textures stay available. The red_cube_green_tray task uses the new look by default.
3. **Full-frame fisheye renderer** in simgen (do not modify gripette-sim/gripette-core): same output size and
   KB8 calibration as the rig, a projection unit test (analytic projection of known points within 0.5 px), and
   render only what the lens needs (e.g. partial side faces) if it helps speed. Note the gripette-sim
   (W-1)/2 centre issue in the docstring; do not change gripette-sim.
4. **Speed:** profile generation with the new look vs the old one (cProfile or timers per stage) and remove the
   unexplained overhead. Target <= 1.5x the old look per episode; report the breakdown before/after.
5. **Two workers:** implement `simgen generate --workers N` (currently rejected in cli.py, a test asserts it) with
   N <= pool.py WORKERS_DEFAULT, 1 thread each, nice 10, deterministic per-episode seeds (same episodes as
   --workers 1 for the same seed0, same order in the output dataset), each worker its own EGL context. Update the
   test. Measure 20 episodes with 1 then 2 workers, watch GPU/EGL stability; if anything is unstable, stop and
   report.
6. **Closer to real:**
   - table size (at least the edge near the demos) estimated from the demos (e.g. where the mosaic stops being
     cloth / the table edge seen in the frames) instead of task.yaml's value; keep the hand-set value as a marked
     fallback;
   - brightness/tone matched to real (wrist-frame mean within ~3 levels per channel on the eye-check set);
   - tray and cube colours estimated from the demo frames (masks from grounding), with mild jitter;
   - use the second recording session if its episodes can be grounded with the existing pipeline; if it needs
     more than a re-run of existing grounding, report what it needs instead of doing it.
   - per-episode variety: draw among the per-session assets, plus the mild jitter.
7. **Eye check:** 10 episodes (seed0 0) with the package path, converted with the Task 14 sequence, to
   /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/sim_data/pilot_v4_eye10_raw (+ _480, _graspproj,
   _graspproj_chunkrel); in /tmp/claude-1000/pilot_v4_eye10/: mp4s (wrist from the final dataset + third
   person), contact_sheet.png, real_vs_sim.png (same 4 demo moments as the prototype), stats.csv, stats.json
   (colour stats vs real, s/episode with 1 and 2 workers).

## Tests
- Unit tests: build stage determinism (small fixture), scene option applies textures/skybox, fisheye projection,
  workers determinism (same episodes with 1 and 2 workers on a tiny run, or the equivalent fast check).
- Pool count >= 156/163 if the pool depends on anything changed. Solve (slow, once each, sequentially): 1000 >=
  18/20, 2000 >= 19/20 (user accepted 19/20 with the new gripper_blocked check; seed 2003 is the known distractor
  case). Full suite once at the end, sequentially.

## Constraints
- Worktree /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.claude/worktrees/simgen, branch
  feat/simgen, base c9d8428. Use `uv run --project <WT>/libs/grabette-simgen ...`.
- SAFETY (hard): before any heavy job, check that `printenv MUJOCO_GL` prints egl and that
  `printenv __EGL_VENDOR_LIBRARY_FILENAMES` prints the NVIDIA file. Never unset them. At most WORKERS_DEFAULT
  (<= min(4, ncpu-6)) workers, 1 thread each, nice 10. ONE heavy job at a time, no background parallel jobs
  besides the workers of the one generate run. Stop and report on EGL errors, display freezes, OOM.
- Never modify gripette-core, gripette-sim, openarm_gripette_simu, grabette-postprocess, grabette-dataset-tools or
  grabette-chunkrel. Do not loosen predicates, the 1 mm penetration threshold, the 0.8 replay gate or the solve
  gates (except the accepted 19/20 above). Numbers stated must be true.
- Never Read grounding.json, style_pool.json, parquet or imu_data.json into context.
- Bash: absolute paths, no cd, no redirection, no heredocs, no pipes to grep; scripts in
  /tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/t11a_pkg/.
- No subagents, no Hub upload, no training, no robot. Commit on feat/simgen (conventional messages), do NOT
  push (the user pushes). Minimal, commented code in the existing style.

## Report
Full report: /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.superpowers/sdd/2026-11-27-grabette-simgen/task-11a-report.md
Return only: status, commits, test summary, profile breakdown before/after + s/episode (old look, new look, 1
and 2 workers), table size estimate vs task.yaml, colour stats vs real, second session result, solve results,
artefact paths, concerns.

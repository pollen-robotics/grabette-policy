# Task 10g: ease the warped phases in and out of rest

## Why
Task 10f warps the style demo's own 6-DoF hand path per phase (skills.py `_reach_warp`, `_carry_warp`; design
task-10f-design.md). Each warped phase is a slice of a continuous human motion, but the sim hand is at rest on
the other side of several cuts (pause/close before the carry, open at release, end of episode). So the plan steps
from rest to the demo's speed, or back, in one sample. Measured over the 156 pool paths (task-10f-review.md,
Minor 3): reach end p50 0.051 / p90 0.096 m/s, carry start 0.029 / 0.138, carry end 0.048 / 0.113, retreat start
0.052 / 0.154. The user explicitly objects to hard starts and stops, and the sequential close means the hand
starts and stops from rest. The user approved a short ease at each such boundary.

## Requirements
1. **Which boundaries:** every end of a warped phase that adjoins a still segment of the plan (sim hand at rest).
   At least: reach end (grasp pose), carry start (lift-off), carry end (release), retreat start (release).
   Also measure the retreat end and the reach start (onset after idle); ease them too if their p50 jump is
   > 0.02 m/s. Report the before/after jump for all six.
2. **How:** retime only, never change the path. Over an ease window of EASE_S = 0.2 s of demo time at the
   boundary, remap time so the path speed (linear and angular) goes to 0 at the boundary, with continuous
   velocity where the window meets the demo timing (C1), e.g. a cubic/quintic Hermite time map u = h(t) with
   h'(boundary) = 0 and h' = the demo rate at the window's inner end. Comment the math briefly. If a phase is
   shorter than 2 * EASE_S of demo time, shrink the windows proportionally.
3. The fallback A path is already rest-to-rest (per-segment minimum jerk); leave it alone.
4. **Folded deferred minors from the Task 10f review** (cheap, same code):
   - M1: the design asks for a still hold of GRIP_SETTLE_S after the closing ramp before the lift; the code ramps
     to the demo squeeze over GRIP_SETTLE_S and lifts right away. Add a short still hold after the squeeze
     (0.1 s) unless it measurably hurts the pool or solve; report.
   - M5: fix the garbled module-doc sentence (skills.py:37-39) and the overlong lines (style_pool.py:75-77,
     provenance f-string).
   - M6: comment says 31 deg, report says 30 (skills.py:102): state the true number.
   - M7: one helper for the duplicated fallback criterion (skills.py:616 and 679).
   - M10: check `t_liftoff` in test_committed_pool_has_demo_paths.
   - M11: warn (once) when the loaded pool has no demo paths, so an old pool doesn't silently send everything to
     fallback; remove the dead `"t_liftoff" in p` compatibility branch (sampling.py:240) if it is dead.

## Tests
- Unit: on a synthetic constant-speed demo phase, the eased plan's speed at the boundary is < 1 mm/s and
  < 0.1 deg/s, velocity is continuous at the window's inner end, the poses visited are exactly the unwarped
  ones (same path), and the duration grows by a bounded amount (state the bound). Short-phase window shrink.
- Pool regenerated: kept >= 156/163. Solve (slow, once each, sequentially): 1000 >= 18/20, 2000 20/20.
- Mixed-draw stats (100 draws), same script as Task 10f: peak speed ratios, bell correlation reach/carry, still
  time at the grasp p50, episode duration p50 change.
- Full suite once at the end, sequentially.

## Artefacts (/tmp/claude-1000/simgen_demo_v8/)
- Renders seeds 0, 1, 2 + contact sheet with the scratchpad t10f/ demo_video.py; profile_compare.png with the
  t10f/ profile_compare.py, but align the sim carry start with the demo lift-off in a 4th row or a zoom inset
  (the Task 10f plot misled because sim and demo were aligned at different events).
  Scratchpad: /tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/

## Constraints
- Worktree /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.claude/worktrees/simgen, branch
  feat/simgen, base = the head after Task 10f closes (given in the dispatch). Use
  `uv run --project <WT>/libs/grabette-simgen ...`.
- SAFETY (hard): before any heavy job, check that `printenv MUJOCO_GL` prints egl and that
  `printenv __EGL_VENDOR_LIBRARY_FILENAMES` prints the NVIDIA file. Never unset them. Use pool.py caps
  (WORKERS_DEFAULT, 1 thread per worker, nice 10). ONE heavy job at a time, no background parallel jobs.
- Plan.sample must not change. Grounding must not change.
- Never modify gripette-core, openarm_gripette_simu, grabette-postprocess or grabette-dataset-tools. Do not loosen
  predicates, the 1 mm penetration threshold, or the 0.8 replay gate. Markers must state true numbers.
- Never Read grounding.json, style_pool.json, parquet or imu_data.json into context.
- Bash: absolute paths, no cd, no redirection, no heredocs, no pipes to grep; write scripts to files.
- No subagents. Commit on feat/simgen with conventional messages; do not push. Minimal, commented code.

## Report
Full report: /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.superpowers/sdd/2026-11-27-grabette-simgen/task-10g-report.md
Return only: status, commits, test summary, boundary jumps before/after (six), pool count, solve results,
mixed-draw stats line, still time p50, episode duration change, artefact paths, concerns.

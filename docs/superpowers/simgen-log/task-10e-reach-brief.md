# Task 10e: reach timing from the demo (option C)

## Why
In generated demos the hand goes start -> pre-grasp in ONE waypoint segment (skills.py `pick`: `ch.move(pregrasp)`,
then `ch.move(grasp)`, then `stretch` to `approach_s`). `Plan.sample` lerps position and slerps rotation linearly
over that segment, so the rotation is spread evenly over the whole reach. Real operators turn the hand toward the
cube EARLY and then translate. The user saw this in generated seed 1: "the Grabette should first orient toward the
cube". Option C (chosen by the user): take the style demo's own rotation and translation progress profiles over
its reach and apply them to the sim start -> pre-grasp move.

## Requirements
1. **Profiles from the demo** (per style episode, stored in the style pool):
   - The demo reach window runs from the episode start (same origin the style timing already uses) to the demo
     pre-grasp frame. Define that frame as the last frame before the contact frame where the hand is still
     >= `pregrasp_dist` from its contact-frame position. If it doesn't exist, use the contact frame. Justify the
     choice in the report if you deviate.
   - Rotation progress r(tau) = geodesic angle(R_0, R_tau) / angle(R_0, R_end). Translation progress p(tau) =
     projection of (x_tau - x_0) onto (x_end - x_0), divided by |x_end - x_0|. tau is normalized time in [0, 1].
     Clip both to [0, 1] and make them monotone (running max), so the sim never goes backwards.
   - If the demo's total rotation is < 5 deg (or its translation < 2 cm), that profile is ill-defined: use linear.
   - Resample to K = 16 knots and store the two arrays in the style pool entry. Regenerate the pool; the kept
     count must not drop (156/163 now).
2. **Sim reach** (`pick`): replace the single start -> pre-grasp segment with K waypoints. At knot k
   (time tau_k * reach duration), set position = lerp(start, pregrasp, p_k) and rotation =
   slerp(start, pregrasp, r_k). The reach duration and `stretch` to `approach_s` stay as today. The
   pre-grasp -> grasp push stays a separate segment. `default_style()` keeps linear profiles. Keep it minimal:
   no new interpolation machinery in `Plan`.
3. **Folded review minors from Task 10d:**
   - sampling: wrap the fallback episodes' tray yaw mod the tray period before computing sampling statistics.
     Use the same helper as `localize.tray_period`. Report the yaw std before and after.
   - grounding.py:35: fix the docstring that still says "yaw mod 180 deg".
   - Remove the unused `tray_shape._collect_job`.

## Tests
- Unit tests:
  - profile extraction on a synthetic trajectory with a known early rotation; the profile is reproduced within
    0.05;
  - monotonicity and clipping;
  - the linear fallback;
  - `pick` waypoints follow (p_k, r_k) and still end at pre-grasp then grasp.
- Check over the whole pool: the fraction of rotation done at half the reach time, sim plan vs demo, per style.
  Report the median absolute difference.
- Solve tests (the slow ones, once, sequentially) must not regress: 1000 -> 18/20 or better, 2000 -> 20/20.
- Full suite at the end, once, sequentially.

## Verification artefacts
- Re-render generated demos for seeds 0, 1 and 2 into /tmp/claude-1000/simgen_demo_v6/, the same way v5 was
  rendered. Also render a frame strip of seed 1:
  `uv run ... python /tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/strip.py VIDEO OUT.png 12`
  Write the strip to /tmp/claude-1000/simgen_demo_v6/seed1_strip.png.
- A plot for 3 styles: the rotation and translation progress of the demo vs the sim plan, saved to
  /tmp/claude-1000/simgen_demo_v6/profiles.png.

## Constraints
- Worktree /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.claude/worktrees/simgen, branch
  feat/simgen, base 1af54f5. Use `uv run --project <WT>/libs/grabette-simgen ...`.
- SAFETY (hard): before any heavy job, check that `printenv MUJOCO_GL` prints egl and that
  `printenv __EGL_VENDOR_LIBRARY_FILENAMES` prints the NVIDIA file. Never unset them. Use the package's
  pool.py caps (WORKERS_DEFAULT, 1 thread per worker, nice 10). Run ONE heavy job at a time, with no
  background parallel jobs.
- Replay-real does not use pick plans; do not re-run it unless the code it uses changes.
  Grounding should not change.
- Never modify gripette-core, openarm_gripette_simu or grabette-postprocess. Do not loosen predicates, the 1 mm
  penetration threshold, or the 0.8 replay gate. Markers must state true numbers.
- Never Read grounding.json, style_pool.json, parquet or imu_data.json into context.
- Bash: absolute paths, no cd, no redirection, no heredocs, no pipes to grep; write scripts to files.
- No subagents. Commit on feat/simgen with a conventional message; do not push. Minimal, commented code in the
  existing style.

## Report
Full report: /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.superpowers/sdd/2026-11-27-grabette-simgen/task-10e-reach-report.md
Return only: status, commits, test summary, the profile-match number, solve results, the tray-yaw std
before/after, artefact paths, concerns.

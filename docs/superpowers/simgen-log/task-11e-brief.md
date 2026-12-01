# Task 11e: randomized lighting (light rig, bounce fill, ambient, specular, varying shadows)

## Why
The sim Grabette housing seen by the wrist camera is much darker than real (bottom-left shell: sim grey ~55-96,
real ~165). The model is right (checked 2026-11-30, user agreed): it is lighting. Today (realism.py LOOK_LIGHT,
randomize.py, task.yaml `lighting: {intensity: [0.85, 1.15], dir_jitter_deg: 15}`): one directional key light from
above (+-15 deg), a camera headlight (ambient 0.30, diffuse 0.25), no specular. The housing faces seen by the camera
point down/sideways, the key light barely reaches them, and MuJoCo has no bounce light (in the real room the table
bounces light onto the white plastic). Shadows barely vary.
User ruling (2026-11-30): randomize the light conditions: ambient, specular, sources, their positions; shadows must
vary across the randomization. Approach chosen (option 1): a randomized MuJoCo light rig.

## Requirements
1. **Light rig:** a fixed number of lights compiled into the scene (nlight is fixed after compile; e.g. 3 rig lights
   + 1 bounce fill; unused ones switched off per episode, e.g. `light_active` or zero intensity). Per episode, from
   the episode's own RNG stream (do not shift the existing streams: physics, distractors, style pool must stay
   identical):
   - each rig light: on/off (at least one on), directional or spot, position/direction on a hemisphere over the
     workspace including low elevations (side light, long shadows), diffuse, specular, colour temperature (warm to
     cool white), castshadow;
   - a bounce fill light from below/the table side, tinted by the look's table mean colour, random strength
     (stand-in for the light the table reflects onto the gripper);
   - ambient level (headlight ambient and/or light ambient) random.
   Ranges in task.yaml (`lighting:` spec in spec.py), documented. Choose ranges so the outcomes in 3 hold; state
   them.
2. **Cost cap:** at most 2 shadow-casting lights per episode. Measure s/episode (1 worker, same command as Task 11c's
   speed measure) before and after; report. If the slowdown is more than ~25 %, report options before going further
   (e.g. shadow map size, fewer shadow casters).
3. **Calibration against real (the success criteria):**
   - Housing brightness: measure the real housing grey per episode from real green-box frames over the static body
     mask (pixels both real and sim see as body: Task 11d outline, see Pointers), e.g. 40+ episodes; measure the
     same region in sim over the eye-check episodes and over a larger cheap sample (e.g. 100 sampled lightings,
     first frame only). The sim distribution must cover the real one (report both: median, 5-95 %), not sit at
     55-96.
   - Overall exposure: the episode mean image brightness/colour stats (the existing eye-check real-vs-sim stats)
     must stay within the real range; the looks' table/room tone was calibrated under the old fixed light, so keep
     the overall exposure in range (e.g. normalize the total light, or adjust the look's nominal light). Report
     before/after.
   - Shadows vary: contact sheet of first frames over ~16 lightings where shadow direction/length visibly changes.
4. **Physics untouched:** lights do not affect physics. Pool >= 156/163 and solve 1000 >= 18/20, 2000 >= 19/20 only
   if the spec hash or random streams change (if the style pool must be regenerated because the spec hash changes,
   regenerate it and confirm the same styles).
5. **Eye check:** 10-episode eye check (seed0 0) to
   /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/sim_data/pilot_v10_eye10_raw (+ _480, _graspproj,
   _graspproj_chunkrel; the Task 14 conversion as in v9; clean = 1 close each, 0 jumps); artefacts in
   /tmp/claude-1000/pilot_v10_eye10/ (contact sheet, real vs sim, first frames v9 vs v10 side by side, the housing
   brightness histogram real vs sim, the 16-lighting shadow sheet).

## Tests
- Unit tests: lighting sample determinism (same seed -> same lights), ranges respected, >= 1 light on, <= 2 shadow
  casters, existing streams unchanged (a sample of physics/distractor draws identical to before for fixed seeds).
- test_wrist_view and the existing suite still pass. Full suite once at the end, sequentially.

## Pointers
- Lighting today: realism.py (LOOK_LIGHT, apply_to_model), randomize.py (sample, apply, light_dir), spec.py
  (LightingSpec), task.yaml, scene XML assets/grabette_right_dcam_left/grabette_grasp.xml (main_light, headlight),
  fisheye.py (5 cube faces + GPU remap; shadows render per face).
- Real static body mask (Task 11d): /tmp/claude-1000/pilot_v9_eye10/outline_masks/ (simbody_*_{480,960}.npy, valid_*,
  overlay_*), real stability/mode maps:
  /tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/t11d/real/
  (stab_*, mode_*; note: stability wrongly marks a dark textureless room corner at the bottom right as static, so
  use the pixels where real AND sim agree on body, i.e. simbody & stable). Real frame loading example:
  .../scratchpad/t11d/real_mask.py (clean green-box dataset /home/steve/grabette-work/put_red_cube_green_box/pipeline/clean).
- Previous eye check: /tmp/claude-1000/pilot_v9_eye10/, sim_data/pilot_v9_eye10_*.

## Constraints
- Worktree /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.claude/worktrees/simgen, branch
  feat/simgen, base = 46ca2b6. `uv run --project <WT>/libs/grabette-simgen ...`.
- SAFETY (hard): before any heavy job, `printenv MUJOCO_GL` must print egl and `printenv __EGL_VENDOR_LIBRARY_FILENAMES`
  the NVIDIA file (/usr/share/glvnd/egl_vendor.d/10_nvidia.json). Never unset them. At most WORKERS_DEFAULT workers,
  1 thread each, nice 10. ONE heavy job at a time. Stop and report on EGL errors, display freezes, OOM.
- Never modify gripette-core, gripette-sim, openarm_gripette_simu, grabette-postprocess, grabette-dataset-tools or
  grabette-chunkrel. Do not loosen predicates, the 1 mm penetration threshold, the 0.8 replay gate or solve gates.
  Numbers stated must be true.
- Never Read grounding*.json, style_pool.json, parquet or imu_data.json into context. No Hub upload, no training, no
  robot, no subagents, no downloads.
- Disk: keep >= 40 GB free.
- Bash: absolute paths, no cd, no redirection, no heredocs, no pipes to grep; scripts in
  /tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/t11e/.
  Do not leave background waiter loops running (pgrep -f patterns match their own command line).
- Commit on feat/simgen (conventional messages), do NOT push. Minimal, commented code in the existing style.

## Report
Full report: /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.superpowers/sdd/2026-11-27-grabette-simgen/task-11e-report.md
Return only: status, commits, test summary, light rig design + ranges, housing brightness real vs sim (median,
5-95 %), exposure before/after, s/episode before/after, pool/solve if run, artefact paths, concerns.

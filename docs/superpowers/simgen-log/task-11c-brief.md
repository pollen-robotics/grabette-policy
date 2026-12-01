# Task 11c: faster wrist render and video encoding

## Why
Generation is ~4.0 s/episode with 1 worker (~285 frames per episode). Breakdown after Task 11a: wrist render ~3.0 s
(7.9 ms/frame), video encode ~2.5 s, physics/plan/setup ~1.5 s. The scene is simple and the final dataset is 480x360,
so the render should be far cheaper. The user (2026-11-30) approved this optimisation. Unmeasured hypotheses:
5 cube faces at 800x800 (~3.2 MP) per frame for a 0.17 MP final image; 5 synchronous GPU->CPU readbacks; CPU remap +
vignette + (since 11b fix) lens blur at full size; per-render Python/mjv_updateScene overhead; AV1 (or whatever
LeRobot uses) encode on 1 CPU thread at 960x720.

## Requirements
1. **Measure first:** per-frame timers for scene update, draw, readback, remap, vignette/blur, and per-episode for
   physics, planning, encode, writer overhead. Report the breakdown (median over >= 3 episodes, same seeds) before
   any change. Check what the GPU is and which hardware encoders ffmpeg/PyAV expose on this machine.
2. **Render:** make it cheaper without changing what the final 480x360 dataset sees:
   - face resolution set from what the fisheye at the generated output size needs (state the sampling argument);
   - render only the parts of side faces the lens sees (viewport/scissor or narrower side cameras), if it helps;
   - fewer readbacks / one buffer if MuJoCo allows; do remap/vignette/blur efficiently (e.g. precomputed maps,
     cv2.remap with fixed-point maps, blur folded into the remap or done at the smaller size if equivalent).
   Keep the projection unit test (<= 0.5 px) and the sharpness/colour match (Task 11b numbers: sim sharpness within
   the real p10-p90 band, colour per source within ~1 level of the pre-change render on the same seeds).
3. **Encode:** evaluate (a) generating directly at the final 480x360 (skipping the resize step) vs the current
   960x720 + resize path: compare images of the same seed after the full Task 14 conversion (mean abs diff,
   sharpness, colour) and keep the Task 14 pipeline valid for both; (b) a hardware encoder if available, with output
   format/metadata identical to LeRobot's (codec, pix_fmt, fps, g/crf-equivalent quality, timestamps), decode check
   clean. Adopt only what keeps the dataset format identical to the real training data and the images equivalent;
   if (a) changes images measurably, report and do not adopt it without a ruling.
4. **Result:** report s/episode with 1 and 2 workers before/after (20 episodes, same seeds), and the per-stage
   breakdown after. Target: >= 2x faster per worker; report honestly if not reached and why.
5. **Check:** regenerate the 10-episode eye check (seed0 0) to
   /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/sim_data/pilot_v8_eye10_raw (+ _480, _graspproj,
   _graspproj_chunkrel), artefacts in /tmp/claude-1000/pilot_v8_eye10/ (contact sheet, a before/after image diff on
   the same frames vs pilot_v7, stats.json with colour/sharpness per source, s/episode).

## Tests
- Projection test unchanged and passing; a test that the cheaper render matches the previous render on a fixed
  scene within a stated tolerance; writer format test if the encode path changes.
- Pool >= 156/163 and solve 1000 >= 18/20, 2000 >= 19/20 only if anything they depend on changed. Full suite once at
  the end, sequentially.

## Constraints
- Worktree /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.claude/worktrees/simgen, branch
  feat/simgen, base ce448d0. `uv run --project <WT>/libs/grabette-simgen ...`.
- SAFETY (hard): before any heavy job, `printenv MUJOCO_GL` must print egl and `printenv __EGL_VENDOR_LIBRARY_FILENAMES`
  the NVIDIA file. Never unset them. At most WORKERS_DEFAULT workers, 1 thread each, nice 10. ONE heavy job at a
  time. Stop and report on EGL errors, display freezes, OOM. Timing runs on an otherwise idle machine; report the
  load average with each timing.
- Never modify gripette-core, gripette-sim, openarm_gripette_simu, grabette-postprocess, grabette-dataset-tools or
  grabette-chunkrel. Do not loosen predicates, the 1 mm penetration threshold, the 0.8 replay gate or solve gates.
  Numbers stated must be true.
- Never Read grounding*.json, style_pool.json, parquet or imu_data.json into context. No Hub upload, no training, no
  robot, no subagents, no new downloads.
- Bash: absolute paths, no cd, no redirection, no heredocs, no pipes to grep; scripts in
  /tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/t11c/.
  Do not leave background waiter loops running.
- Commit on feat/simgen (conventional messages), do NOT push. Minimal, commented code in the existing style.

## Report
Full report: /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.superpowers/sdd/2026-11-27-grabette-simgen/task-11c-report.md
Return only: status, commits, test summary, GPU + encoders found, breakdown before/after, s/episode 1 and 2 workers
before/after, what was adopted and rejected (with image-equivalence numbers), pool/solve if run, artefact paths,
concerns.

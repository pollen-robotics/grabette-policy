# Task 14: pilot sim dataset (≈500 episodes) + conversion + statistics check against the real dataset

## Why
The user agreed (2026-11-29) to test whether sim data helps BEFORE more realism work (Tasks 11/12): first a pilot
co-training, real only vs real + sim. This task produces the sim side and proves it is format-compatible with the
real training data. Training itself is NOT part of this task (it needs the user's go and, on HF Jobs, a cost
estimate).

The real training dataset is `SteveNguyen/put_red_cube_green_box_merged_graspproj_chunkrel`: raw recordings ->
grasp projection (libs/grabette-dataset-tools, grasp_projection_convert) -> chunk-relative actions
(libs/grabette-chunkrel). The sim dataset must go through exactly the same converters, in the same order, with
the same calibration, and end up with the same features, shapes, names, fps and conventions.

## Requirements
1. **Find the real pipeline** before generating: how the real `_graspproj_chunkrel` dataset was produced
   (READMEs in libs/grabette-dataset-tools, libs/grabette-chunkrel, policies/*; the dataset's meta/
   grasp_projection.json sidecar and card on the Hub; policies/DiffusionPolicy/run_pipeline.sh). Write the exact
   command sequence in the report. Read-only access to the Hub dataset is fine (metadata + a few episodes; do not
   download the whole dataset unless it is small, state its size first).
2. **Throughput probe:** `simgen generate` 20 episodes with --workers 1, then 20 with --workers 2. Watch GPU and
   system stability (MuJoCo EGL rendering on the NVIDIA device; see constraints). Report s/episode and the
   success rate. Use --workers 2 for the pilot only if the probe ran cleanly; never more than pool.py's
   WORKERS_DEFAULT.
3. **Generate** 500 successful episodes (floating embodiment, red_cube_green_tray task, seed0 0) to
   /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/sim_data/pilot_v1_raw (create it; outside the repo). Report
   the attempts, success rate, failure reasons, wall time, disk size.
4. **Convert** with the real pipeline's exact commands to pilot_v1_graspproj and pilot_v1_graspproj_chunkrel
   (same parent dir). Never in place. Do not modify the converters; if one fails on sim data, stop and report
   NEEDS_CONTEXT with the error.
5. **Compare** sim vs real on the final (graspproj_chunkrel) datasets with an aggregate script (never Read
   parquet into context). Print and save a JSON + a figure:
   - schema: feature names, dtypes, shapes, fps, camera keys and image size, task strings, sidecar calibration
     (must be identical; list any difference);
   - per-dimension action and state distributions (min / p1 / p50 / p99 / max, plus histograms in the figure);
   - closure step: fraction of frames with closure = 1, time of the step relative to episode start and to the
     hand coming to rest (sim) / to contact (real if available), strategy channel distribution;
   - hand speed (linear/angular) distributions, episode length distribution;
   - one wrist image per dataset side by side (visual gap check, no action needed).
   Flag anything outside the real range or with a different meaning.
6. **Do not upload anything to the Hub** and do not start any training.

## Tests
- If any glue code is needed in the package (e.g. a CLI flag), it gets a unit test; otherwise no package change.
- The existing test_writer.py::test_grasp_projection_runs must still pass if anything in the writer is touched.

## Artefacts
- /tmp/claude-1000/pilot_v1/compare.json, /tmp/claude-1000/pilot_v1/compare.png, /tmp/claude-1000/pilot_v1/wrist_side_by_side.png
- The command sequence (generate + convert) in the report, ready to rerun at a larger scale.

## Constraints
- Worktree /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.claude/worktrees/simgen, branch
  feat/simgen, base given in the dispatch. Use `uv run --project <WT>/libs/grabette-simgen ...`; the converters
  run from their own packages' projects (libs/grabette-dataset-tools, libs/grabette-chunkrel) as the real
  pipeline does.
- SAFETY (hard): before any heavy job, check that `printenv MUJOCO_GL` prints egl and that
  `printenv __EGL_VENDOR_LIBRARY_FILENAMES` prints the NVIDIA file. Never unset them. CPU: at most WORKERS_DEFAULT
  workers, 1 thread each, nice 10. ONE heavy job at a time, no background parallel jobs. If the machine shows
  signs of trouble (EGL errors, display freeze symptoms, OOM), stop and report.
- Never modify gripette-core, openarm_gripette_simu, grabette-postprocess, grabette-dataset-tools or
  grabette-chunkrel. Do not loosen predicates or gates. Numbers stated must be true.
- Never Read grounding.json, style_pool.json, parquet or imu_data.json into context.
- Bash: absolute paths, no cd, no redirection, no heredocs, no pipes to grep; write scripts to files in the
  scratchpad /tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/t14/.
- No subagents. No Hub uploads, no training, no robot. Commit only package changes (if any); do not push.

## Report
Full report: /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.superpowers/sdd/2026-11-27-grabette-simgen/task-14-pilot-report.md
Return only: status, the real pipeline command sequence (one line each), throughput (s/episode, workers),
generation result (successes/attempts, wall time, size), conversion result, the schema verdict (identical or
the differences), the top distribution mismatches, artefact paths, concerns.

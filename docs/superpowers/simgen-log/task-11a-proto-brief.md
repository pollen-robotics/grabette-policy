# Task 11a prototype: realistic table, room background and full fisheye frame from the demos

## Why
Sim wrist images use saturated random textures, MuJoCo's default sky and black edges where the real lens sees
more than gripette-sim's 130 deg pinhole. The user (2026-11-30) approved building realism automatically from the
demos themselves (fits the automated real2sim goal): no photos taken by hand. This is a PROTOTYPE to show the user
results: scripts in the scratchpad, no package change, no commit. Quality of the pictures matters more than code.

## Requirements
1. **Find the inputs** (read how grounding.py / localize.py / replay.py load them): the demo wrist videos (raw
   or clean dataset), per-frame camera poses (SLAM, in the grounding L frame), the KB8 intrinsics
   (rig.py, assets/rpi_camera_intrinsics.json), the table plane (L frame z=0 / table top in task spec). Find out
   whether the demos come from one place or several recording sessions (dates, backgrounds); report it.
2. **Table texture:** project wrist frames onto the table plane (undistort through KB8, ray-plane intersection
   with the SLAM pose) and blend into an orthographic mosaic covering the sim table (e.g. 2 mm/px). Use frames
   where the table is seen at a reasonable angle; mask the gripper and fingers (fixed region in the wrist image)
   and the cube/tray where possible (e.g. median over many frames/episodes removes moving objects). Report
   coverage (% of table area filled) and the holes' fill.
3. **Room background:** equirectangular panorama from the wrist frames using camera rotations only (points at
   infinity), median blend, unseen parts filled with a mean colour or blurred extension. Use it as the MuJoCo
   skybox (texture type skybox from an image).
4. **Full fisheye frame:** make the sim wrist image fill the frame like the real one, inside simgen-side
   prototype code (e.g. render a wider view or two/several pinhole views or a cubemap and remap with the same
   KB8 model). Do NOT modify gripette-sim / gripette-core; a subclass or a separate remap in the prototype is
   fine. Check the geometry: same calibration, a straight edge/the cube lands on the same pixel as before in the
   central region.
5. **Mild randomization:** brightness/contrast/hue jitter on the table texture and panorama, light intensity and
   direction jitter, muted plausible distractor colours. Show 3 variants of one scene.
6. **Show results** in /tmp/claude-1000/realism_proto/:
   - table_mosaic.png, panorama.png (with coverage mask);
   - real_vs_sim.png: for 4 demo episodes, real wrist frame vs sim wrist frame at the same time, old look vs new
     look (replay.scene_from_episode places objects as in the demo; use the demo camera pose);
   - variants.png: 3 randomization variants of one frame;
   - one short mp4 of a generated episode with the new look (wrist + third person);
   - colour stats (mean/std per channel, real vs old sim vs new sim) in stats.json.
   Report render time per frame old vs new.

## Constraints
- Worktree /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.claude/worktrees/simgen, branch
  feat/simgen (HEAD c9d8428). Use `uv run --project <WT>/libs/grabette-simgen ...` (add packages with
  `--with`, e.g. opencv, if missing). Prototype code in
  /tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/t11a/.
  No package change, no commit.
- SAFETY (hard): before any rendering job, check that `printenv MUJOCO_GL` prints egl and that
  `printenv __EGL_VENDOR_LIBRARY_FILENAMES` prints the NVIDIA file. Never unset them. ONE heavy job at a time, no
  background parallel jobs; CPU work at most 4 processes, nice 10. Stop and report on EGL errors, freezes, OOM.
- Never modify gripette-core, gripette-sim, openarm_gripette_simu, grabette-postprocess, grabette-dataset-tools or
  grabette-chunkrel. Never Read grounding.json, style_pool.json, parquet or imu_data.json into context (scripts
  only). Do not modify the real datasets.
- Bash: absolute paths, no cd, no redirection, no heredocs, no pipes to grep; scripts in files.
- No subagents, no Hub upload, no training, no robot.

## Report
Full report: /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.superpowers/sdd/2026-11-27-grabette-simgen/task-11a-proto-report.md
Return only: status, inputs found (one or several sessions), table coverage, panorama coverage, fisheye fix
method + geometry check, render time old vs new, colour stats summary, artefact paths, what looks wrong /
limits, and what productizing it would take.

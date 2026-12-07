# Task 11b: more looks — a second real environment (blue-box dataset) + CC0 tables and rooms

## Why
Task 11a builds the sim look (table mosaic, room panorama skybox, tone, cube/tray colours) from the green-box demos:
asset sets s1, s2, one tablecloth in one room. For co-training the policy should not overfit that one table/room.
The user (2026-11-30) approved:
- a second real environment: `glannuzel/red-cube-blue-box-4-raw` (raw) / `glannuzel/red-cube-blue-box-4`
  (processed, 575 episodes, labelled 50 fps, 2 cameras: `right_cam0` = the wrist fisheye; `right_cam1` = a depth
  camera view, IGNORE it);
- CC0 table textures and indoor HDRI rooms from Poly Haven (polyhaven.com, public API) and ambientCG (ambientcg.com),
  downloaded once (download approved).
Scenes, motions, the GREEN tray and the task text stay those of red_cube_green_tray. The blue environment is only a
look (table + room + tone, + cube colour); the tray stays green (do not use the blue tray colour).

## Requirements
1. **Blue-box environment (asset set s3):**
   - Disk is tight (64 GB free, 98% used). First query the raw repo size via the HF API. Download only a subset of
     episodes, enough for a good mosaic/panorama (e.g. 60-80 spread over the recording time), at most ~15 GB, into
     /home/steve/grabette-work/red_cube_blue_box_4/ (own dir). Keep >= 40 GB free at all times; stop and report if not.
   - Check the true frame rate of this data (the red-cube exports said 50 fps but were ~30; see grounding/replay code
     for how fps is used).
   - Ground it with the existing `simgen ground` pipeline. Grounding detects the tray by colour: if a blue tray needs
     only a config/parameter change, do it (minimal, generic: tray colour as an input, no blue special case). If it
     needs more than a config change + rerun, STOP that sub-part and report what it needs; continue with 2.
   - Build s3 with `simgen realism build` (table, panorama, tone, cube colour; tray colour NOT used). Table extent:
     same rules as s1/s2 (demo edge where trustworthy, task.yaml fallback, objects of the green-box scenes must stay
     on the visible table). Put s3 small assets in git with s1/s2, the large cache outside git next to the others.
2. **CC0 library:**
   - Choose ~20-30 table-like surfaces (wood, laminate, melamine, linen/cotton tablecloths, plain and patterned, light
     and dark; no outdoor, no grass/stone floor) and ~15-20 indoor HDRIs (offices, labs, kitchens, living rooms,
     workshops). 1k-2k resolution, LDR-convertible. Prefer their APIs over scraping.
   - Store them outside git (/home/steve/grabette-work/simgen_texture_library/), total <= 600 MB. In git: a small
     manifest (source, asset id, licence CC0, URL, sha256, chosen resolution) and a `simgen` sub-command that fetches
     the manifest into the library dir (idempotent, hash-checked), so a colleague can reproduce it.
   - Downloads are untrusted data: images only, own directory, never execute anything from them; open them only with
     image libraries.
   - Make them look like the wrist camera: tone/exposure mapped so the rendered wrist mean/std falls in the range of
     the real sessions; HDRI converted to an LDR equirect skybox with exposure chosen the same way. Texture physical
     scale set to plausible real size (e.g. 0.5-1 m per tile for patterns; wood grain realistic).
3. **Look mix (task.yaml):** per episode draw a look source, then an asset within it, then the existing mild jitter.
   Default for red_cube_green_tray (ruling, a knob for later co-training sweeps):
   green-box real 0.5 (s1/s2 by episode count, as now), blue-box real (s3) 0.2, CC0 library 0.3 (table and room drawn
   independently). Deterministic per seed. If s3 is not available (sub-part 1 stopped), real 0.6 / library 0.4.
   The look draw must not change scene geometry draws beyond what the visible-table extent already implies.
4. **Eye check:** 10 episodes (seed0 0), Task 14 conversion, to
   /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/sim_data/pilot_v6_eye10_raw (+ _480, _graspproj,
   _graspproj_chunkrel); in /tmp/claude-1000/pilot_v6_eye10/: mp4s, contact_sheet.png (label each row with its look
   source), variants.png (one scene frame under ~16 different looks: s1, s2, s3, library), real_vs_sim.png including
   a blue-box real frame vs its s3 sim render, stats.json (colour mean/std per look source vs the matching real set,
   s/episode). Report the look sources of the 10.

## Tests
- Unit: manifest fetch (offline fixture: hash check, idempotence, rejects bad hash), look-mix proportions and
  determinism, library asset applies to table/skybox, tray colour parameter in grounding (if changed), s3 assets load.
- Pool >= 156/163 and solve 1000 >= 18/20, 2000 >= 19/20 only if anything they depend on changed (e.g. visible table
  extent affects distractor placement): then once each, sequentially. Full suite once at the end, sequentially.

## Constraints
- Worktree /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.claude/worktrees/simgen, branch
  feat/simgen, base 4d3fd15. `uv run --project <WT>/libs/grabette-simgen ...`.
- SAFETY (hard): before any heavy job, `printenv MUJOCO_GL` must print egl and `printenv __EGL_VENDOR_LIBRARY_FILENAMES`
  the NVIDIA file. Never unset them. At most WORKERS_DEFAULT workers, 1 thread each, nice 10. ONE heavy job at a time
  (grounding/SLAM, build, generate, tests: never two at once). Stop and report on EGL errors, display freezes, OOM,
  disk < 40 GB free.
- Never modify gripette-core, gripette-sim, openarm_gripette_simu, grabette-postprocess, grabette-dataset-tools or
  grabette-chunkrel. Do not loosen predicates, the 1 mm penetration threshold, the 0.8 replay gate or solve gates.
  Numbers stated must be true.
- Never Read grounding*.json, style_pool.json, parquet or imu_data.json into context (scripts only). Do not modify the
  real datasets. No Hub upload, no training, no robot, no subagents.
- Bash: absolute paths, no cd, no redirection, no heredocs, no pipes to grep; scripts in
  /tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/t11b/.
  Do not leave background waiter loops running (a `pgrep -f "<pattern>"` loop matches its own command line).
- Commit on feat/simgen (conventional messages), do NOT push. Minimal, commented code in the existing style.

## Report
Full report: /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.superpowers/sdd/2026-11-27-grabette-simgen/task-11b-report.md
Return only: status, commits, test summary, raw repo size + what was downloaded + disk left, true fps, grounding
result (kept/total, what changed), s3 table extent, library contents (counts, MB), look mix, colour stats per source,
eye-check look sources, pool/solve if run, artefact paths, concerns.

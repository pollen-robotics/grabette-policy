# Task 11f: lighting calibration (room skybox tone per look, dark-room regime, lamp distance, stronger shadows)

## Why
Task 11e (dd06bb9, 5dbb0d5) brought the sim housing to near real brightness (154 vs real 161) but raised green-box
frame exposure (+7.7 levels in the eye check; 3/6 episodes above the real max 133.3, 30-seed p95 141) and blue_box
got darker (-9..-15). Cause per the 11e report: the looks' room skyboxes are brighter than the real room (top band
+14). The review (task-11e-review.md) shows one global light level cannot fix it: real housing and frame move in
opposite directions across rooms (bright room 145/126, dark room 195/114).
User ruling (2026-12-01): option (d): re-tone each look's room background to the real room, then table_light 1.0;
add a dark-room / near-lamps regime; keep lamps away from the hand path; stronger shadows; the review minors.

## Requirements
1. **Room skybox tone per look:** for each demo-built look (s1, s2, s3), measure the real room brightness (the image
   regions above the table / skybox band, real frames of that session) vs the sim skybox in the same regions, and
   correct the skybox tone (in the look build: `simgen realism build` / realism_build.py, or a per-look gain stored in
   the look, whichever is minimal and keeps the build reproducible). Library rooms: bring their brightness into the
   real rooms' range. Rebuild/refresh the look assets only as needed; report before/after per look. Then set
   `table_light` 1.0 (or state the calibrated value).
2. **Dark-room regime:** a share of episodes (state it, e.g. 15-25 %) with a dimmer room (skybox and ambient lower)
   and nearer/stronger lamps, matching the real dark-room episodes (housing brighter, frame darker: ~195/114). Find
   which real episodes are dark-room from the data (per-episode frame mean / housing, already measured in 11e) and
   calibrate against them.
3. **Lamp distance:** no lamp closer than ~0.40 m to the hand path (start -> cube -> tray, as for distractors) or to
   the workspace centre; report the within-episode brightness swing on the hand path (max/centre light) before/after.
4. **Shadows:** lower the ambient share so shadows are visible in most lightings; a 16-lighting sheet where most
   tiles show a clear gripper/object shadow. Housing must stay in the real range (fill/bounce may need to rise).
5. **Review minors (task-11e-review.md):** fix the task.yaml:62-64 calibration comment (compare like with like);
   LightRigSpec defaults = task.yaml calibrated values (or no misleading defaults); the randomize.py:311 docstring
   draw-count claim; look-build preview (realism_build.py:756) with the rig or a stated reason; procedural path
   headlight specular zeroed; clip light diffuse to [0, 1] where the old code did.
6. **Success criteria (measure as in 11e, same scripts where possible):**
   - Housing per episode: sim covers real (median within ~5 levels, p5-p95 overlapping).
   - Frame exposure per source (green_box s1/s2, blue_box s3): sim per-episode mean grey distribution within the real
     range of that source (median within ~3 levels; report p5-p95 both). Use >= 30 seeds plus the eye check.
   - Real dark-room vs bright-room split reproduced in direction.
   - Speed: report s/episode (11e: 3.59); no more than ~10 % slower than 11e.
7. **Gates:** pool >= 156/163, solve 1000 >= 18/20, 2000 >= 19/20 if the spec hash/streams change (regenerate the pool
   if the hash changes, same styles). Existing random streams unchanged (the 11e test).
8. **Eye check:** pilot_v11 (seed0 0) to /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/sim_data/pilot_v11_eye10_raw
   (+ _480, _graspproj, _graspproj_chunkrel; Task 14 conversion as before); artefacts in /tmp/claude-1000/pilot_v11_eye10/
   (contact sheet, real vs sim, first frames v9/v10/v11, housing + exposure histograms real vs sim per source,
   16-lighting shadow sheet including dark-room tiles).

## Tests
- Update/extend tests/test_light_rig.py: lamp min distance, dark-room share/ranges, determinism, streams unchanged.
- Full suite once at the end, sequentially.

## Constraints
Same as task-11e-brief.md (worktree feat/simgen, base = 5dbb0d5; EGL safety; workers/nice; one heavy job; never modify
gripette-core, gripette-sim, openarm_gripette_simu, grabette-postprocess, grabette-dataset-tools, grabette-chunkrel; no
gate loosening; numbers true; never Read grounding*.json/style_pool.json/parquet/imu_data.json; no Hub/training/robot/
subagents/downloads; disk >= 40 GB free; Bash rules; scripts in
/tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/t11f/;
commit, do NOT push). If a requirement conflicts with another (e.g. housing vs exposure for a source still cannot
both be met), stop and report options with numbers.

## Report
Full report: /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.superpowers/sdd/2026-11-27-grabette-simgen/task-11f-report.md
Return only: status, commits, test summary, per-look skybox before/after, dark-room regime, housing + exposure per
source real vs sim (median, p5-p95), hand-path brightness swing before/after, shadow sheet verdict, s/episode,
pool/solve if run, artefact paths, concerns.

# Task 11b report: a second real environment (blue box, s3) + CC0 tables and rooms

Status: DONE_WITH_CONCERNS (see Concerns: s3 registration is weak and its near table edge falls back to
task.yaml; the s3 grounding ran at the mislabelled 50 fps; dark library woods come out orange).
Worktree `.claude/worktrees/simgen`, branch feat/simgen, base 4d3fd15. Commits (not pushed): see the end.
Safety: `MUJOCO_GL=egl` + `/usr/share/glvnd/egl_vendor.d/10_nvidia.json` checked before every heavy job; one
heavy job at a time (grounding, build, pool, solves, generate, eye check, test runs all sequential); <= 4
workers, 1 thread, nice 10 (pool.py). No EGL error, no freeze, no OOM (generate: 0 error lines, GPU memory
59 MiB before and after). Disk: 64 GB free at start, 206 GB free at the end (space was freed outside this
task meanwhile); this task wrote 2.5 GB (blue box) + 119 MB (library).

## 1. Blue-box environment (asset set s3)

**Repos (HF API, no download first).** `glannuzel/red-cube-blue-box-4-raw` @ eb4756eb: 8079 files, **14.16 GB**,
577 recording dirs (2026-10-12: 226, 10-13: 321, 10-14: 30), per dir 14 files, depth mkv 7.62 GB / raw RPi
video 3.31 GB / dcam_left 3.16 GB in total. `glannuzel/red-cube-blue-box-4` @ f5466934: 1.08 GB, 575
episodes, labelled 50 fps, `right_cam0` (wrist) + `right_cam1` (ignored).

**Downloaded** (into `/home/steve/grabette-work/red_cube_blue_box_4/`, 2.5 GB in all): the processed repo
(1.08 GB, `processed/`); the small JSONs of all 577 raw dirs (metadata, depth / frame timestamps, frames;
`raw_small.json`); depth + calib + mask of the 79 grounded recordings via `HF_HUB_CACHE=.../hf_cache`
(1.1 GB in all). No raw video. Disk never below 64 GB free.

**The environment is not one room.** A contact sheet over the 575 processed episodes shows the white-marble
kitchen table for episodes 0..~428 (sessions 10-12 and 10-13 morning) and then several other tables
(office desks, a wooden round table, a floral tablecloth, a dark table) from ~430 on. One asset set must be
one table (registration across episodes), so **s3 = the white-table kitchen, processed episodes 0..425**.
The other tables are candidate sets s4+ (not built).

**Raw dir <-> processed episode.** 577 dirs vs 575 episodes: a DP alignment of episode length vs depth frame
count (residual 1-4 frames for 568/575) finds the two dirs missing from the processed repo:
`20261013_142653`, `20261013_143151` (processed ~525+). Grounding maps processed index == sorted raw dir
index (convert_to_jointspace.table_planes, rig.episode_devices), which is exact for every episode before
them, so the s3 subset (all <= 425) needs nothing. 8 processed episodes are ambiguous for
`match_episodes` (same length and first action frame: 18, 21, 245, 272, 382, 398 in range) and were left out
(the first try failed on one of them).

**True frame rate: ~28 fps, not 50.** Depth stream (one SLAM pose per depth frame): (n-1)/span p5/p50/p95
27.61 / 28.47 / 29.09 fps; processed frames / depth span 27.14 / 28.15 / 28.92 fps; processed length = depth
frames - 1..4. Same pre-fix mislabel as red-cube-blue-box-2 (memory note). How grounding uses fps: event
debounce, vision / tray windows, grasp / carry times (s) and the cam0 time offset (0.06 s -> 3 frames at
50 instead of 1.7 at 28: a ~1.3 frame = 46 ms camera-pose pairing error). For s3 only the look is used
(camera poses for the mosaic / panorama, object poses for the cloth seed); the windows just get longer.
Not corrected (would need re-timing the clean videos or an fps override in grounding = code); concern 2.

**Data prep (existing tools, own dirs):** `subset/` = 80 episodes spread over 0..425 (lerobot
delete_episodes; scratchpad t11b/subset_s3.py) -> `normalized/` (`grabette_dataset_tools.normalize_raw
--camera right_cam0 --strip_prefix right_`) -> `pipeline/clean/` (`clean_dataset.py --keep_cameras cam0`:
79 kept, 1 lost-tracking reject). Real datasets untouched.

**Grounding: config change + rerun, no code change to the pipeline.** The tray is detected by its spec
colour AND fitted with its spec size, so the input is a grounding task file
`tasks/red_cube_green_tray/realism/ground_s3_task.yaml` (= the task's cube; the tray = rgba [0.05, 0.3, 0.8]
(blue, hue ~110) and the hand-set blue-tray size of the pre-Task-10d task: base 0.165 x 0.100, top 0.180 x
0.120, H 0.030, wall 0.002). `simgen ground .../pipeline/clean --raw-repo glannuzel/red-cube-blue-box-4-raw
--orig-root .../processed --task .../ground_s3_task.yaml --workers 4` -> `realism/grounding_s3_20261013.json`:
**kept 64/79 (81 %)** (no_grasp 6, release_before_grasp 6, no_release 3); object pose vision 51/64 (spread p50
3.2 mm); **tray vision 59/64** (robust spread p50 6.2 mm, yaw 1.0 deg), release-point fallback 5; fingertip
cross-check 0.05 mm. One generic addition: grounding meta now records the objects it localized with
(`task_objects`: shape, size, rgba), which the build reads.

**Build:** `simgen realism build TASK --extra-grounding realism/grounding_s2_20261124.json --extra-grounding
realism/grounding_s3_20261013.json --cache-dir .../put_red_cube_green_box/pipeline/simgen_realism_cache
--preview-dir scratchpad/t11b/preview --workers 4`. s1 / s2 from the cache (0 new collections), their
table.png, panorama.jpg and look.json **byte-identical** to 4d3fd15 (index.json sha256 unchanged). s3: 32
collected (stride 2), new cache key (blue joins the masked colours), 57 MB cache.
Build changes for a session whose object has another colour (generic, from `task_objects`):
* the mosaic masks that session's object colours (COLOUR_RULES red / green / blue; s1 / s2 keep red+green
  and their cache key);
* calibration does not measure the foreign object (s3 look.json object_rgba = cube only; the tray colour
  is NOT used, the sim tray stays green) and masks its silhouettes (session shape and task shape) out of
  the tone means in both images.

**s3 table extent** (L, m): **x0 -0.048 (demos+poses), x1 0.65 (task.yaml), y0 -0.60 (task.yaml), y1 0.642
(demos)**. The near (-y) edge is visible in the frames (~y -0.16) but not found: on 303/461 columns the
6-30 mm beyond the cloth is not "seen and not cloth" (gaps in the mosaic), on 88 the floor is not darker
than 166 (diagnostic scratchpad t11b/s3_edge_diag.py). Rules unchanged, so y0 = fallback; the green-box
object footprints are on the table. s3 stats: registration 10/32 (1 SIFT + 9 ECC), cloth observed 58.4 %,
lattice fill 41.6 %, inpaint 0, v_cloth 165, panorama solid-angle coverage in look.json. Tone 0.927 / 0.925 /
0.918; calibration real 141.0 / 143.3 / 138.0 vs sim after 140.9 / 143.3 / 138.0; cube rgba 0.613 / 0.097 /
0.144. Assets in git: s3 table.png 197 KB, panorama.jpg 112 KB, look.json 6 KB; grounding_s3 511 KB;
ground_s3_task.yaml.

## 2. CC0 library

* `grabette_simgen/texture_library.py` + `assets/texture_library.json` (manifest, 17 KB) + `simgen library
  fetch [--dir D]` (default `$SIMGEN_TEXTURE_LIBRARY`, else `~/grabette-work/simgen_texture_library`).
  Manifest per item: source, id, licence CC0, page, URL, resolution, sha256 (+ member + member_sha256 for an
  ambientCG zip), size_m for tables. Fetch: idempotent (present + hash ok = skipped), download hash-checked
  (mismatch = nothing written, error), zip read in memory and only the colour image written, every file
  decoded once by OpenCV, written atomically. Second run: "47 present, 0 fetched" (before pruning).
* Chosen via the Poly Haven API (`/assets`, `/files`, `/info`: physical dimensions) and the ambientCG v2 API.
  After an eye check of a contact sheet I dropped 4 (red quatrefoil, red Fabric026: hide the red cube; green
  check fabric_pattern_07: tray colour; moon_lab: lunar floor). **Library: 26 tables + 17 rooms = 119 MB** in
  `/home/steve/grabette-work/simgen_texture_library/` (tables 1k JPG, rooms 2k Radiance HDR).
  Tables: Poly Haven wood_table, wood_table_001, wood_table_worn, kitchen_wood, oak_veneer_01, white_oak_veneer,
  black_walnut_veneer_01, cherry_veneer, grey_oak_veneer_01, ash_veneer, white_maple_veneer,
  lacquered_cherry_wood, plywood, coated_pine, fine_grained_wood, stained_pine, gingham_check, rough_linen,
  waffle_pique_cotton, fabric_pattern_05, floral_jacquard; ambientCG Plastic006 / 010 / 013A (black / grey /
  white laminate-melamine), Fabric045, Fabric061. Rooms: unfinished_office, small_empty_room_1 / _3,
  white_home_studio, lythwood_lounge, lythwood_room, hotel_room, comfy_cafe, newman_cafeteria, reading_room,
  university_workshop, small_workshop, artist_workshop, vintage_measuring_lab, empty_workshop,
  hospital_room, old_room.
* Physical scale: Poly Haven's own dimensions (veneers 1 m, planks 0.5-1.8 m, fabrics 0.25-0.5 m);
  ambientCG by hand (plain plastic 1 m, fabric 0.5 m). The tile repeats over task.yaml's table (mesh texture
  coordinates > 1; test checks the repeat through the camera).
* Brightness: per library look a table level and a room level are drawn uniformly in the range of the real
  sets (`realism.real_ranges`: table.png mean grey min..max over s1-s3, max std; panorama band
  -60..+30 deg cos-weighted mean grey). Table: gain to the level (keeps channel ratios; a first version
  with an offset turned dark wood pink), contrast capped at the real max std. Room: Reinhard x exposure +
  gamma 2.2, exposure solved (bisection) so the band mean = the level, random azimuth. Library looks use
  tone 1 and the vignette of s1.

## 3. Look mix (task.yaml knob)

`environment.randomize.look_mix: {name: {weight, sets: [...] | library: true}}` (spec.LookSourceSpec,
validated; unset = Task 11a behaviour and spec hash). red_cube_green_tray: **green_box 0.5 (s1, s2 by real
episodes 163 / 44), blue_box 0.2 (s3), library 0.3 (table and room independent)**; the comment gives the
no-s3 fallback (0.6 / 0.4). Per episode: source by weight, then asset, then the existing jitter; objects a
set has no colour for (library, s3's tray) borrow a green-box set's (drawn by real episodes). All from the
look's child stream.
**Change found necessary:** the distractors' rejection sampling inside the look's table extent consumed the
parent stream, so the look changed the runner's later draws (the style): solve seed 1016 drew another style
under s3 and failed `not_lifted:cube` (it failed also with distractors removed and the extent clipped to
task.yaml's; it succeeds under s1), solve 1000 = 17/20. Distractors now draw from a third child stream
(only with a from_demos look; procedural tasks unchanged): the parent stream is independent of the look
(test). Then pool / solves as below.

## Tests

* New `tests/test_texture_library.py` (10): fetch hash-check + idempotence + damaged-file refetch, rejects a
  bad hash and a non-image, in-git manifest sanity (CC0, counts, sizes); look-mix proportions over 3000 draws
  (+-0.03), s1:s2 = 2:1 by real episodes, determinism, library targets inside the real range, table x room
  pairs independent, unknown set rejected; look does not shift the parent stream; room exposure hits its
  level (+-1.5); a library look through the wrist camera (coded tile repeating every 0.25 m: median
  wrapped-uv error < 0.01; skybox data = tone-mapped room); task asset sets s1-s3 load and match index.json
  sha256, s3 without a tray colour; blue colour class / mask (red / green unchanged).
* Updated `test_realism.py` (new look fields; tests pinned to look_mix None).
* Pool **156/163** (same 156 styles as 4d3fd15). Solve **seed0 1000: 18/20** (1002, 1017: the known frame-0
  table_penetration), **seed0 2000: 20/20** (after the stream fix; before it 17/20, see 3).
* Full suite once at the end (sequential, 13.4 min): **232 passed, 2 failed, 2 xfailed**. Both failures were
  seed-pinned runner tests whose seed draws another style after the distractor-stream change:
  `test_pilot_rotation_jump_plan_fixed` (seed 3 no longer draws episode 76: now takes seed 3's scene and
  episode 76's style directly) and `test_gripper_blocked_fails_episode` (seed 1001 now passes beside the
  test's box, track error 3.2 deg; re-pinned to seed 1000: gripper_blocked, 50.7 deg). Re-run: 2 passed.
  Ruff clean.

## 4. Eye check (pilot_v6, seed0 0, 10 episodes, 2 workers)

`sim_data/pilot_v6_eye10_raw` (+ `_480`, `_graspproj`, `_graspproj_chunkrel`). Generate 10/10 in 10
attempts, 0 error lines; 108.6 s = 10.9 s/episode under a machine load of ~16-22 from other processes (the
same run 15 min earlier, before the final tile change: 41.6 s = 4.16 s/episode; Task 11a v5: 41.5 s).
Conversion: resize OK; graspproj exactly one close 10/10, median labelled close 44 %; chunkrel 62 chunks,
3100 frames, jumps spliced 0, rotation jumps spliced 0; decode check clean. Re-simulation success 10/10;
lengths 8.0-12.5 s; max rotation step 2.8-4.6 deg/frame.

**Look sources of the 10:** ep0 blue_box s3, ep1 green s1, ep2 library wood_table_001 / hospital_room, ep3
green s1, ep4 library lacquered_cherry_wood / white_home_studio, ep5 green s1, ep6 blue_box s3, ep7-9 green s1
(green 6 (all s1), blue 2, library 2).

**Colour** (final 480x360 frames; sim every 5th frame per episode; real every 30th frame, per episode):

| source | sim mean RGB (std) | matching real mean RGB (std) | sim - real |
|---|---|---|---|
| green_box (6 ep) | 120.7 / 123.7 / 121.3 (63.0 / 61.0 / 59.6) | real_graspproj_chunkrel, 80 ep: 121.1 / 125.6 / 120.8 (64.8 / 66.2 / 67.0) | -0.4 / -1.9 / +0.5 |
| blue_box (2 ep) | 128.0 / 130.6 / 125.9 (60.5 / 60.8 / 59.1) | s3 clean, 79 ep: 134.7 / 139.3 / 138.3 (63.1 / 63.9 / 60.9) | -6.7 / -8.7 / -12.4 |
| library (2 ep) | 148.5 / 118.2 / 102.1 (75.7 / 50.5 / 44.8) | real per-episode grey range 111.5-150.5, std 59-76 | episode greys 111.2 and 139.6; std 54-60 |

Artefacts in `/tmp/claude-1000/pilot_v6_eye10/`: `ep00_seed0.mp4` ... `ep09_seed9.mp4`, `contact_sheet.png`
(rows labelled with source + asset), `variants.png` (seed-0 scene at its start pose under s1, s2, s3 and 13
library draws), `real_vs_sim.png` (s1 x2, s2 x1, s3 x3: real frame | sim in that set's look, registered as
the calibration does), `stats.json`, `stats.csv`. Build previews `scratchpad/t11b/preview/`, library sheet
`scratchpad/t11b/lib_sheet.jpg`, blue contact sheets `scratchpad/t11b/blue_sheet*.jpg`. Scripts:
`scratchpad/t11b/`.

## Concerns

1. **s3 quality.** Registration 10/32 (marble has few features; the episodes' L frames differ more than in
   the green sessions), so the s3 table is fused from 10 episodes and 41.6 % is lattice-filled (marble is not
   periodic: visible repeated bands); the near edge (y ~ -0.16 in reality) is not found and falls back to
   task.yaml's -0.60, so s3 sims show marble where the real frames show the floor near the hand
   (real_vs_sim.png rows 4-6). The panorama is blurry and has blue tray smear in its lowest rows. Blue-box
   sim frames are 7-12 levels darker than the real blue frames (green-box scenes / motions in that look;
   calibration itself matched to 0.1).
2. **s3 grounded at the labelled 50 fps** (true ~28): time windows longer, cam0 offset pairing off by ~1.3
   frames (~46 ms). Only the look uses s3; fixing needs a dataset re-time or a grounding fps override (code).
3. **Library brightness rule vs dark tables:** mapping every table to the real (light) table range makes dark
   woods orange / saturated (variants.png) and the black laminate grey; the colour is varied, the brightness
   is not. A wider level range or a per-asset cap would keep more dark tables, but would leave the real
   range the brief asks for.
4. The distractor child stream changes every from_demos episode vs 4d3fd15 (distractor draws and,
   through the parent stream, styles); pool kept the same 156 styles; solves pass.
5. Other tables of the blue-box dataset (episodes ~430-574, 5+ environments) are unused; the two raw dirs
   missing from the processed repo would break the index mapping for episodes >= ~525 if grounded later.
6. Generate timing in the eye check is load-dependent (other processes at load ~20); the clean comparison is
   41.6 s / 10 episodes, same as Task 11a v5.

## Commits

8e8bb3d feat(simgen): CC0 table / room library and a look mix for the demo look (code, manifest, tests);
1f15695 feat(simgen): red_cube_green_tray mixes the blue-box look (s3) and the CC0 library (s3 assets,
grounding_s3 + its task file, task.yaml look_mix, style pool). Not pushed.

## Fix round 1 (review task-11b-review.md + controller additions A, B)

Commits (not pushed): c03a6c0 fix(simgen): complete library check, table tone, lens softness, grounding time
base; ce448d0 fix(simgen): s3 regrounded at 28.2 fps, look assets rebuilt. Safety as before (EGL checked,
<= 4 workers, nice 10, one heavy job at a time; generate: 0 error lines, GPU memory 59 MiB before / after).

### I1 library completeness
`texture_library.load_library` now requires EVERY manifest item, each sha256-checked once per process and
file version (`_file_ok`, cached by size + mtime), else `ValueError: texture library ... is incomplete or
altered (...); run simgen library fetch (or set $SIMGEN_TEXTURE_LIBRARY)`. `load_grounding` calls it when the
look mix has a library source, i.e. at generate / solve / style-pool / check start. Manifest kind / id are
validated (m1). Room HDRs cached at 1536x768 (the real panoramas' size), at most 8 per process (m2).
gingham_check and waffle_pique_cotton dropped (m5): **24 tables + 17 rooms**.

### I2 table brightness
Per library episode an exposure e in TABLE_EXPOSURE [1.3, 2.4]; tile mean grey = clip(native x e, TABLE_LEVEL
[100, 210]) (dark tables stay darker than light ones), applied as a gain with a highlight shoulder (the
brightest channel rolls off above 200 instead of clipping; channel ratios kept), contrast cap kept.
**Rendered wrist-frame range** (480x360 mean grey, every library table at both exposure ends, 3 scenes x 2
heights at the start pose; scratchpad t11b/lib_frame_range.py): **97.1-158.3** (p10 101.9, p50 140.4, p90
147.1) vs the real per-episode range 111.5-150.5 (green 111.5-133.3, blue 126.5-150.5). Dark tables
(lacquered_cherry 97, wood_table_001 100, fine_grained 102-112, worn 102-114, Plastic006 104) fall below the
real minimum by design (widened downwards); light tables 136-158. A first try with TABLE_LEVEL [60, 210] put
the two darkest tables at whole-episode means of 67 / 84, so the floor was raised to 100.
variants.png (v7) shows 5 dark tables (Plastic006, lacquered_cherry, wood_table_001, stained_pine,
wood_table_worn), mid and light ones; no orange clipping (they read as brown woods), black laminate dark grey.
Tests: `test_dark_tables_stay_dark_without_clipping` (level = native x e in range, darker than a light tile,
no channel >= 255, channel ratio kept, shoulder), `test_library_refuses_partial_or_altered`.

### I3 time base
`simgen ground --fps F` (extract_grounding `fps`): every seconds <-> frames conversion uses F, meta records
`fps` and `fps_labelled`; video seeking keeps the label (localize.decode_frames untouched); the clean
dataset's info.json is not edited. realism_build `Session.fps` = grounding meta fps. Test
`test_fps_override_is_the_time_base` (same events in frames, times x2 at half the rate, cam0 pairing at
k + dt x F). s3 re-grounded with `--fps 28.2`: kept **64/79**, cube vision **57/64** (was 51), tray vision
**61/64** (was 59).
**s3 registration: before 10/32 (1 SIFT + 9 ECC), after 8/32 (1 SIFT + 7 ECC).** The time base is not the
cause; the featureless marble is. Proposal (not done, not cheap): register the s3 episodes by their room
panoramas first (circular cross-correlation in azimuth gives the yaw between episode L frames), then the
mosaics by ECC from a small grid of translations; or anchor on the grounded object / start positions.

### A sharpness
Measure: variance of the Laplacian of the grey 480x360 final frame, central 70 % (scratchpad
t11b/sharpness.py), p50 over sampled frames.

| source | pilot_v6 | pilot_v7 |
|---|---|---|
| real green_box (60 ep) | 106.3 | 106.3 |
| real blue_box (79 ep) | 109.9 | 109.9 |
| sim green_box | 242.7 | 97.4 |
| sim blue_box (s3) | 191.2 | 77.6 |
| sim library | 347.4 | 79.6 |

Fix: one shared lens softness in the full-frame fisheye render, `realism.LENS_BLUR_PX` = 1.1 px (960x720;
from an offline sweep on the v6 frames: the green-box look at the real level), plus library assets softened
(tiles 1 mm physical, rooms 0.25 deg). All sims now within the real p10-p90 (56-194); s3 and library are
somewhat softer than real at p50 (78-80 vs 106-110).

### B s3 tone and banding
Tone calibration now uses every 15th frame of each calibration episode as well as the 4 demo moments (object
colours still from the demo moments only: with all frames s1's cube moved 0.62 -> 0.78 R, so that was not
kept). s3 tone 0.927 / 0.925 / 0.918 -> **0.953 / 0.948 / 0.947**; calibration real 145.6 / 148.2 / 143.0 vs sim
after 145.5 / 148.2 / 143.1. s1 tone 0.974 / 0.977 / 0.999, s2 1.055 / 1.053 / 1.099 (blur + more frames).
Banding: the new s3 mosaic has no second independent lattice period (the build crashed on it), so the build
now fills such a surface's holes smoothly (push-pull) instead of by lattice copies; s3 table: observed 58 %,
smooth fill 42 %, lattice 0 (no bands, a flat pale fill on the near side). A periodicity measure to tell
marble from quilt in general was tried (autocorrelation peak 0.23-0.25 for all three; period vs half-period
difference) and did not separate them, so it was not added. s1 / s2 table.png / panorama.jpg unchanged;
their look.json changed (tone, colours, null instead of NaN, m4).

### Colour per source (pilot_v7, final 480x360; sim every 5th frame, real every 30th)

| source | sim mean RGB (std) | real mean RGB | sim - real |
|---|---|---|---|
| green_box (6 ep, all s1) | 120.4 / 123.5 / 121.3 (62.6 / 60.6 / 59.3) | 121.1 / 125.6 / 120.8 | -0.7 / -2.1 / +0.5 |
| blue_box (2 ep) | 130.5 / 133.5 / 129.1 (60.7 / 61.2 / 59.0) | 134.7 / 139.3 / 138.3 | **-4.2 / -5.8 / -9.2** (v6 -6.7 / -8.7 / -12.4) |
| library (2 ep) | 115.7 / 81.0 / 68.0 (50.5 / 40.7 / 44.8) | per-episode grey 111.5-150.5 | episode greys 80.4, 99.3 |

The two library episodes of seed0 0 happen to be the two darkest tables (wood_table_001 / hospital_room,
lacquered_cherry_wood / white_home_studio); the library-wide range is the table above (97-158 at the start pose;
whole episodes see more table, so ~15-20 lower for dark tables).

### Pool / solve (style pool rerun: s3 table extent and look draws changed)
`simgen style-pool TASK --workers 4` -> **156/163**, the same 156 styles; `simgen solve TASK -n 20 --seed0 1000`
-> **18/20** (1002, 1017 table_penetration); `--seed0 2000` -> **20/20**.

### Eye check pilot_v7 (seed0 0, 10 episodes, 2 workers)
Generate 10/10 in 10 attempts, **40.4 s = 4.04 s/episode on an idle machine** (load 1.4; the v6 10.9 s/episode
was machine load). Conversion: resize OK; graspproj exactly one close 10/10, median labelled close 44 %;
chunkrel 62 chunks, 3100 frames, 0 jumps / 0 rotation jumps spliced; decode check clean. Re-sim success 10/10.
Look sources (same draws as v6): ep0 s3, ep1 s1, ep2 library wood_table_001 / hospital_room, ep3 s1, ep4
library lacquered_cherry_wood / white_home_studio, ep5 s1, ep6 s3, ep7-9 s1.
Artefacts: `sim_data/pilot_v7_eye10_raw` (+ `_480`, `_graspproj`, `_graspproj_chunkrel`), v6 kept;
`/tmp/claude-1000/pilot_v7_eye10/`: ep00-09 mp4s, contact_sheet.png, variants.png (s1, s2, s3 + 13 library
tables incl. 5 dark), real_vs_sim.png, stats.json, stats.csv, sharpness.json. Build previews
`scratchpad/t11b/preview_fr1/`.

### Tests (commands and output)
- `pytest tests/test_texture_library.py tests/test_realism.py tests/test_realism_build.py tests/test_fisheye.py`
  (before the rebuild): 20 passed.
- `pytest tests/test_grounding.py -k "fps_override or time_shifted or roundtrip"`: 3 passed.
- `pytest tests/test_texture_library.py tests/test_realism_build.py tests/test_realism.py tests/test_grounding.py
  tests/test_fisheye.py` (after the rebuild): **41 passed** (168 s).
- Full suite once (sequential, 13.4 min): **236 passed, 1 failed, 2 xfailed**. The failure:
  `test_library_look_on_table_and_sky`, whose coded tile (mean grey 96) fell below the new TABLE_LEVEL floor
  of 100 (raised after the covering run), so exposure 1 no longer kept its values. The tile was recoded
  (40 + 150 u, mean grey 116); `pytest tests/test_texture_library.py`: **11 passed**. Ruff clean.

### Concerns (fix round 1)
1. s3 registration stays poor (8/32); proposal above. The s3 near edge still falls back to task.yaml (-0.60),
   now filled with a flat pale surface instead of bands.
2. Dark library tables give wrist frames below the real range (whole-episode greys 80-99 for the two darkest);
   that is the widened range the fix asked for, but it is a choice (TABLE_LEVEL floor 100) for review.
3. s3 / library frames are softer than real at p50 (78-80 vs 106-110) with one shared lens blur; a per-source
   blur would need its own calibration.
4. blue_box sim is still 4-9 levels darker than the real blue frames over whole episodes (green-box motions in
   the s3 look see more of the near table / room than the real blue demos; calibration itself matches to 0.2).
5. Minor m6 (seed-pinned gripper_blocked test) not changed.

# Task 11e report: randomized lighting (light rig, bounce fill, ambient, specular, varying shadows)

Status: DONE_WITH_CONCERNS. The rig works and is tested. The housing now matches the real one (per episode 79 -> ~150-154,
real 161), shadows vary, and the slowdown is +19 %. Concern: the green-box frame mean rose by ~+7 grey levels in the
10-episode eye check (+4 in the 30-episode sample), and blue_box fell by ~5 more. With the current physics, the housing
and the frame-mean criteria pull against each other; options are listed in Concerns.

Worktree `.claude/worktrees/simgen`, branch feat/simgen, base 46ca2b6. Commits (not pushed):
- dd06bb9 feat(simgen): randomized light rig (key, side lights, table bounce, ambient, varying shadows)
- 5dbb0d5 chore(simgen): style pool for the new spec hash (156/163, same styles)

Safety: before each heavy job I checked `MUJOCO_GL=egl` and `__EGL_VENDOR_LIBRARY_FILENAMES=.../10_nvidia.json`. I ran one heavy job at a time: style pool 4 workers, eye-check generate 2 workers, everything else 1 process, all at nice 10. There were no EGL errors, freezes or OOM. GPU memory was 18 MiB before and after each generate.

## 1. Light rig design (randomize.py, spec.LightRigSpec, task.yaml `lighting.rig`)
- **Compiled lights:** the rig adds 4 lights in `apply_to_spec`: `simgen_light_key`, `simgen_light_side0`,
  `simgen_light_side1` and `simgen_light_bounce`. The scene's own lights (main_light) are switched off (`active=false`).
  MuJoCo fixes the light count at compile; a light that is off this episode gets `active=false` and zero diffuse.
- **Draws:** `sample_light_rig` draws from a new child stream, `rng.spawn(1)`, spawned after every existing spawn.
  - Spawning does not advance the parent stream, and earlier children keep their index.
  - So scene, distractor, camera, look and style draws are identical with and without the rig (tested). The old
    `intensity` and `light_dir` draws still happen.
  - `intensity` [0.85, 1.15] becomes the episode's exposure factor; `light_dir` is unused.
- **Per rig light:**
  - azimuth uniform 360 deg;
  - elevation: key 50-88 deg; sides 10-60 deg (side light, long shadows);
  - on/off: key always on; each side on with p 0.5, so 1-3 lights are on;
  - type: directional, or a spot lamp with p 0.8. A spot is aimed at the workspace centre (mean of start, cube and tray),
    0.5-1.2 m away, cutoff 30-60 deg, exponent 2, with inverse-square attenuation normalized to 1 at the centre. The
    gripper above the table is nearer the lamp, so it gets more light than the table, as in a real room;
  - colour temperature 4000-6500 K (Helland black-body fit), relative to the mid-range white, luminance 1;
  - specular 0-0.3;
  - castshadow: the key always casts; each on side light casts with p 0.5; hard cap MAX_SHADOW_LIGHTS = 2.
- **Bounce fill:** directional, pointing up within 30 deg of +z, no shadow.
  - diffuse = strength U(0.3, 0.9) x the look's table mean colour x the table's light.
  - It only reaches down-facing surfaces.
- **Ambient:** the headlight ambient is a share U(0.5, 0.95) of the table's light. With the rig, the headlight diffuse
  is 0: it is a light from the camera that reaches the table but hardly the housing.
- **Exposure normalization:** the table top receives
  `table_light (0.95) x intensity x E_nom`, where `E_nom = LOOK_LIGHT head_ambient + key_diffuse + head_diffuse x 0.55`
  (0.55 is the headlight's incidence on the table, measured). This is the light under which the looks' tone was
  calibrated. That total is the ambient plus, for each light that is on, diffuse x sin(elevation).
- **Recorded:** the rig is stored in `RandomizationSample.lights` as JSON in the dataset meta.
- **Spec hash:** an unset rig leaves the spec hash as before (tested: without the rig the task hashes to e54a1c21496e).
  The task's hash is now f6c6c2296f5d.
- **realism.apply_to_model:** new `scene_lights=False` option, which sets the headlight only and leaves the rig's lights
  alone.

Why these ranges: see section 2. The visible housing faces up and forward (single-light probe, optical frame -y), so
the table bounce barely reaches it. MuJoCo has no global illumination, so the housing's light is mostly the ambient
share plus overhead or near lamps.

## 2. Housing brightness, real vs sim
Region: real AND sim static body (t11d `simbody` & real stable body at Otsu & valid, eroded 2 px), at 480x360. The dark
bottom-right room corner is excluded because sim has no body there.
- Real: green-box `cartesian_480`, 60 episodes (30 per unit), every 6th frame (`t11e/real_housing.py`).
- Sim: 960 render -> INTER_AREA 480; mask of the episode's unit (nearest mount).

| set | median | p5-p95 |
|---|---|---|
| real, per episode | **160.7** | 134.6-204.9 |
| real, first frame | **201.8** | 150.6-217.5 |
| sim before (v9 eye10, per episode) | 74.9 | 66.5-83.3 |
| sim before (100 lightings, first frame) | 102.7 | 75.9-138.5 |
| **sim 11e, 30 episodes (seeds 0-29), per episode** | **154.3** | 122.3-200.6 (green 130.1-201.6) |
| **sim 11e, v10 eye10, per episode** | **149.7** | 128.0-197.8 |
| **sim 11e, 100 lightings, first frame** | **174.9** | 124.3-208.8 |
| sim 11e, v10 eye10, first frame | 172.4 | 147.8-209.5 |

- The sim now overlaps the real distribution. It is about 7-11 levels lower at the median, and its p5 is below the
  real p5.
- The real data is bimodal: bright-room episodes have housing ~145 and frame ~126; dark-room (auto-exposure) episodes have
  housing ~195 and frame ~114. Sim covers both modes (see the histogram).
- The first-frame upper tail reaches 209 vs real 218.

## 3. Overall exposure (eye-check stats, eye11c.py; sim - matching real mean RGB)

| source | v9 (before) | v10 (after) |
|---|---|---|
| green_box | +0.5 / -1.3 / -0.1 (episode grey 116.6-129.3) | **+7.7 / +6.4 / +7.7** (episode grey 108.7-141.5) |
| blue_box | -4.2 / -6.1 / -10.4 | **-9.0 / -11.1 / -15.3** |
| library | 114.6 / 80.2 / 67.0 | 105.5 / 82.0 / 71.9 |

- Real green episode grey: 111.5-133.3 (mean 125). In v10, 3 of the 6 green episodes are above 133.3 and 1 is below 111.5.
- 30-seed sample (seeds 0-29, green 22): episode grey median 129.1 (p5-p95 110.1-141.2), vs v9-config 127.3 (117.3-140.9).
- Why it rose: the old fixed light gave a dark housing (~75) and large gripper shadows on the table. The look tone,
  calibrated under that light, compensated with a too-bright room skybox (top band 152 vs real 129). Brightening the
  housing (a large part of the bottom of the image) now lifts the frame mean. `table_light` 0.95 (< 1) partly offsets
  this; the table centre box is 143 vs real 158.5 (v9 168.5).
- Calibration sweep (30 seeds, green):

| table_light / spots / spot dist | housing ep. median | frame grey | table centre |
|---|---|---|---|
| 1.0 / 0.8 / 0.5-1.2 m | 162 | 133.6 | 150.5 |
| **0.95 / 0.8 / 0.5-1.2 m (chosen)** | **154** | **129.1** | **143** |
| 0.93 / 0.8 / 0.4-1.0 m | 152 | 123.6 | 135 |
| 0.9 / 0.6 / 0.5-1.2 m | 147 | 124.3 | — |

## 4. Shadows vary
`/tmp/claude-1000/pilot_v10_eye10/shadow_sheet_16_lightings.png`: one scene (seed 1), 16 rigs; each tile is the wrist first
frame plus a third-person view of the same instant.
- The gripper's shadow on the table changes direction (key azimuths from -163 to 158 deg) and length (elevation 52-87 deg).
- It also changes from crisp (ambient share ~0.5) to faint (~0.9), and some rigs have a second shadow.
- High ambient shares make shadows soft, which matches the real (diffusely lit) frames.

## 5. Cost
Same command as Task 11c: `run_gen.py OUT 20 1 0` (`simgen generate -n 20 --workers 1 --seed0 0`, wall time incl.
start-up), 20/20 successes both times, 0 error lines.

| | s/episode |
|---|---|
| before (46ca2b6) | **3.02** (60.4 s) |
| after (rig, at most 2 shadow casters) | **3.59** (71.7 s), **+19 %** (< 25 %) |

## 6. Physics / pool / solve
- Lights do not touch physics, but the spec hash changed, so I regenerated the pool: `simgen style-pool --workers 4`
  gave **156/163** (low distal 31/34). The style_pool.json diff is only `provenance/spec_hash` (same styles).
- Solve seed0 1000: **18/20** (1002, 1017 table_penetration, as before). Solve seed0 2000: **20/20**.

## 7. Eye check pilot_v10 (seed0 0, 10 episodes, 2 workers)
- Generate: 10/10 in 10 attempts, 37.6 s, 0 error lines.
- Conversion:
  - resize OK;
  - graspproj: exactly one close 10/10, median labelled close 44 %;
  - chunkrel: 62 chunks, 3100 frames, 0 jumps, 0 rotation jumps;
  - `check_dataset_videos.py`: all segments decode cleanly.
- Re-simulation 10/10 success. Lengths and max rotation steps are identical to v9 (8.0-12.5 s, 2.8-4.6 deg/frame).
- Looks and sources are the same as v9 (unchanged streams).
- `first_frames_v9_v10.png`: the housing is white instead of grey, and the large dark gripper shadows on the table are
  gone or soft. Scene, look, objects and motion are identical.

## Tests
- New `tests/test_light_rig.py` (9 tests):
  - determinism;
  - every other stream unchanged (procedural and from_demos, 20 seeds each, plus the parent's next draws);
  - ranges over 300 seeds: key on and casting, 1-3 on, 1-2 casters, elevations, kelvin, specular, cutoff, spot distance,
    aimed at the centre, normalization exact, bounce upward;
  - model wiring in build_scene: scene lights off, flags, diffuse, inverse-square attenuation, bounce tint, headlight;
  - apply_to_model leaves rig lights alone;
  - ambient share validation;
  - spec hash without rig = e54a1c21496e.
- `test_randomize::test_apply_to_model_camera_light` now samples without the rig: it tests the legacy path.
- Ruff clean.
- Full suite once, sequential (on 5dbb0d5): **255 passed, 2 xfailed** (15.2 min). This includes test_wrist_view.

## Artefacts
- Datasets: `/home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/sim_data/pilot_v10_eye10_raw` (+ `_480`,
  `_graspproj`, `_graspproj_chunkrel`), and `pilot_v10_eye10_raw_gen.json`.
- In `/tmp/claude-1000/pilot_v10_eye10/`:
  - `ep00-09` mp4s, `contact_sheet.png`, `stats.json` / `stats.csv` (real vs sim colour);
  - `first_frames_v9_v10.png`;
  - `housing_hist_real_vs_sim.png` and `housing.json`;
  - `shadow_sheet_16_lightings.png`.
- Scripts and raw results in
  `/tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/t11e/`:
  housing.py, real_housing.py (+json), sim_housing.py (sim_before / sim_after json + frames npz), sim_housing_ep.py
  (simep_before, simep_r5-r10 json), probe_dirs.py, shadow_sheet.py, eye_housing.py, pool_diff.py, regions.py,
  speed_before/after (+_gen.json).

## Concerns
1. **Exposure vs housing trade-off (needs a ruling).** The green-box frame mean is +7 in the eye check (+4 over 30 episodes;
   v9 ~0), within or at the edge of the real per-episode range, and blue_box is ~5 darker than in v9. The table centre is
   about 15 below real. Root cause: the looks' room skybox is brighter than the real room (top band +14). Before, the dark
   housing and heavy shadows masked this. Options:
   - (a) keep 0.95 (current);
   - (b) `table_light` 0.9: frame matches the real green mean, housing ~147, table and blue darker;
   - (c) 1.0: housing 162 (= real), frame +9;
   - (d) the proper fix, outside this brief: dim the look's room skybox (or recalibrate its tone under the rig), then
     table_light 1.0. This would match table, housing and frame together, and could add a "dark room / near lamps"
     regime like the real night episodes.
2. The housing median stays 7-11 levels below real. MuJoCo has no global illumination: the housing faces up and
   forward, so its extra light can only come from the ambient share or near lamps. The real first-frame upper tail
   (~218, saturated) is reached only occasionally.
3. Spot lamps with inverse-square falloff make light pools on the table (the periphery is darker). This is a deliberate
   variation; the real table is evenly lit by auto-exposure.
4. `HEADLIGHT_TABLE_COS = 0.55` is a single measured incidence (seed 1's start); the camera looks further down during
   grasps.
5. Real housing was measured on the s1 green-box dataset only. Sim "green_box" includes s1 and s2 looks.

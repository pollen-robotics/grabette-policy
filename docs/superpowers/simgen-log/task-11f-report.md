# Task 11f report: lighting calibration (room tone per look, dark-room regime, lamp distance, shadows)

Status: DONE_WITH_CONCERNS. Housing and frame exposure now match the real data per session for s1 and s2 (within ~4
levels at the median). s3 is slightly outside the targets: housing +7, frame -4. The dark-room split is reproduced in
direction. Concerns are at the end.

Worktree `.claude/worktrees/simgen`, branch feat/simgen, base 5dbb0d5. Commits (not pushed):
- 9f9aaa5 feat(simgen): room tone per look and a dark-room light regime; lamps clear of the hand
- 6748c2c chore(simgen): style pool for the new spec hash (156/163, same styles)

Safety: MUJOCO_GL=egl and the NVIDIA EGL vendor file were checked before every heavy job. One heavy job ran at a time:
pool 4 workers, eye-check generate 2 workers, everything else 1 process at nice 10. No EGL error, freeze or OOM.

## 1. Room skybox tone per look (realism_build.py, `simgen realism room`)
- **Command:** new `simgen realism room TASK`, also run at the end of `simgen realism build`.
  - It writes a `room` block into each set's look.json and refreshes index.json.
  - Table, panorama, tone and object colours are unchanged: the look.json diff is only the new block.
- **Inputs:**
  - one calibration render pass per set, at its stored tone and colours (`_render_pass`, factored out of `calibrate`);
  - the real frames of the session (`room_split`).
- **Room band:** the image band above the table (rows 40-160, cols 240-720 at 960x720 = 480x360 rows 20-80).
- **Dark-room episode** (real): room-band median < 110 AND housing median > 200.
  - Housing = `housing_masks`: pixels static within episodes, covered by the sim gripper, not the black lens corners.
  - s1 split: band 41-107 vs 112-171; housing p5 209 in the dark-band episodes; band/housing correlation -0.73.
  - A darker room band alone (s3's kitchen: band 82-201, housing <= 188) is not a dark room.
- **sky_gain:** real / sim room band over the calibration frames of bright-room episodes. A session with fewer than 3
  such calibration episodes (s2) uses all frames x the real bright / all band medians.
- **dark_sky:** real dark / bright band medians.

| set | sky_gain | dark share | dark_sky | real band median all / bright / dark |
|---|---|---|---|---|
| s1 | 1.004 | 0.463 (82 ep.) | 0.488 | 121.4 / 143.1 / 69.8 |
| s2 | 1.036 | 0.773 (22 ep.) | 0.696 | 93.3 / 116.3 / 81.0 |
| s3 | 0.917 | 0.0 (32 ep.) | none (borrows the median of the others, 0.59) | 106.9 / 106.9 / - |

Room band, sim vs real (30 sim episodes per set, per-episode median):

| set | 11e | 11f | real |
|---|---|---|---|
| s1 | 140.7 | 114.6 | 129.1 |
| s2 | 98.3 | 81.1 | 97.1 |
| s3 | 126.2 | 124.3 | 128.4 |

s1 bright room: sim 145.7 vs real 141.4. s1 dark room: sim 86.8 vs real 83.2.

- **Finding:** the sky was not too bright per se. s1's sky_gain is 1.00: the skybox already shows the real BRIGHT room.
  The 11e "top band +14" came from having no dark-room episodes; the regime fixes that.
- **Library rooms:** `realism.real_ranges` now scales each set's panorama level by its sky_gain, so library rooms are
  drawn within the real bright-room range. A library look gets gain 1, dark share 0.40 (the sets' shares weighted by
  real episodes) and dark_sky 0.59.
- **table_light:** 1.08, calibrated. With 1.0 the bright-room table centre box was ~145 vs real 156 (the lamps' falloff).

## 2. Dark-room regime
- **Draw:** per episode in the rig's own stream, `dark = random < look room dark_share`.
- **Effective share:** green_box 0.53 (s1 0.46, s2 0.77, by real episodes); blue_box 0; library 0.40. The mix-weighted
  overall share is ~0.44. The 30+30+30 calibration sample gave 0.478.
- **Ranges** (`lighting.rig.dark_room`):
  - table_light x1.2 (the real auto-exposure keeps the table at ~160 in the dark room);
  - skybox x dark_sky x sky_scale 0.65 (the sim's band also shows table, which the room light does not dim);
  - ambient share 0.45-0.7;
  - key lamp elevation 25-55 deg (from above, the gripper's own body shadows its housing);
  - lamps only, 0.5-0.8 m.
- Calibrated against the real s1 dark-room episodes (housing ~198, frame ~117, centre ~160, band ~83).

## 3. Housing and exposure per source (sim 30 episodes per set, seeds 0-29, look forced to the set; real per session)
Median (p5-p95), per-episode means of every 6th frame at 480x360. Real: s1 = green-box cartesian_480 (60 episodes,
both units); s2, s3 = clean 960 -> 480 INTER_AREA (40 episodes each). The housing mask is the Task 11e one (real AND sim
static body).

| | real | sim 11e (20 ep.) | **sim 11f** |
|---|---|---|---|
| housing s1 | 160.7 (134.6-204.9) | 151.9 (115.5-202.1) | **164.5 (115.6-201.0)** |
| housing s2 | 184.5 (173.3-193.0) | 156.1 (119.3-201.3) | **184.8 (142.0-208.7)** |
| housing s3 | 131.8 (122.1-142.3) | 160.3 (120.8-215.6) | **138.7 (101.7-188.6)** |
| frame s1 | 124.9 (115.5-130.4) | 126.8 (104.1-142.9) | **123.0 (101.0-140.7)** |
| frame s2 | 119.8 (115.2-123.1) | 110.9 (96.9-130.3) | **117.7 (101.5-138.8)** |
| frame s3 | 137.4 (132.5-148.0) | 127.2 (112.0-149.6) | **133.4 (117.7-162.6)** |
| table centre s1 / s2 / s3 | 158.5 / 157.2 / 166.9 | 135.5 / 148.2 / 137.6 | 155.8 / 166.2 / 163.0 |

**Split, s1:**

| room | measure | real | sim |
|---|---|---|---|
| bright | housing | 142.7 | 144.4 |
| bright | frame | 128.3 | 133.9 |
| dark | housing | 197.5 | 180.9 |
| dark | frame | 116.8 | 116.2 |

The direction is reproduced: in sim, the dark room gives a brighter housing (+37) and a darker frame (-18).

**Eye check v11** (`stats.json`, sim minus real mean RGB):

| source | v10 | v11 |
|---|---|---|
| green_box | +7.7 / +6.4 / +7.7 | **+2.3 / +0.8 / +1.3** |
| blue_box | -9.0 / -11.1 / -15.3 | **-0.3 / -1.5 / -5.3** |

- Eye-check housing per episode: median 162.7 (p5-p95 123-190). s1 episodes: dark 179 / 167 / 192, bright 122 / 161 / 152.
- Histograms (real / 11e / 11f / eye10 per source): `housing_exposure_hist_per_source.png`.

## 4. Lamp distance (`lamp_min_dist_m` 0.40)
- A spot lamp is moved out along its own direction in 1 cm steps until it is >= 0.40 m from the hand's way (start pose
  -> cube -> tray, objects at table height) and from the workspace centre. This uses no draws.
- Within-episode swing on the hand's way (`t11f/swing.py`, 500 seeds, every lit spot): max over the way of its light /
  its light at the centre, inverse square x cos^exponent inside the cutoff. The metric's objects are at z 0.03, so the
  nearest distance can read 0.378.

| | lit spots | swing p50 / p90 / p99 / max | nearest to the way, min / p5 / p50 |
|---|---|---|---|
| before (11e) | 799 | 1.38 / 1.88 / 2.79 / 3.46 | 0.27 / 0.39 / 0.70 m |
| after (11f) | 893 | 1.35 / 1.99 / 2.58 / 2.90 | 0.378 / 0.402 / 0.683 m |

The extreme tail is cut. The p90 rises slightly because the spot exponent fell from 2 to 1 and the cutoffs widened, so
the lamps light the hand over a wider cone.

## 5. Shadows (`shadow_sheet_16_lightings.png`, seed 1, set s1; rigs 0-9 bright, 10-15 dark)
- Bright-room ambient share is now 0.3-0.6 (11e: 0.5-0.95).
- In the third-person views, rigs 0-7, 9, 10-13 show a clear gripper shadow on the table (12/16). In the wrist views,
  bright rigs 1-7 and 9 and dark rigs 12-13 show it.
- Faint: rig 8 (ambient 0.53, side key) and dark rigs 14-15 (ambient ~0.5).
- The housing stays in the real range (section 3).

## 6. Review minors
- **task.yaml calibration comment:** rewritten with like-for-like numbers (same subsets, median and p5-p95, sim vs
  real per set, plus the s1 split). The stale 11e claim is removed.
- **LightRigSpec defaults:** now equal the task's calibrated values; tested by `test_spec_defaults_are_the_task_values`.
- **Draw count:** every rig light draws all its values (spot distance unconditional). The docstring now says so.
- **Look-build preview / calibration renders:** these stay under the nominal LOOK_LIGHT. The rig normalizes the table
  top's light to that same nominal light, and the room band is the unlit skybox. Documented in `_render_pass`.
- **Headlight specular:** zeroed on the procedural (non-look) rig path.
- **Light diffuse clipping:**
  - kept on the legacy scene-light path, as the old code did;
  - NOT applied to the rig's lights, deliberately. The dark room's low lamps need diffuse > 1 to deliver the table's
    light budget: clipping cut the dark table to ~110-130 vs 160 (calibration rounds 3-4).
  - OpenGL clamps only the final colour. Documented at the line.

## 7. Speed / pool / solve
- `run_gen.py OUT 20 1 0`: **3.18 s/episode** (63.7 s, 20/20, 0 error lines). 11e: 3.59. Load differs between runs; not
  slower.
- Pool (spec hash f6c6c2296f5d -> 50cb815238fb): **156/163** (low distal 31/34). The diff is only spec_hash and the
  date: same styles.
- Solve seed0 1000: **18/20** (1002, 1017 table_penetration, as before). Seed0 2000: **20/20**.

## 8. Eye check pilot_v11 (seed0 0, 10 episodes, 2 workers)
- Generate: 10/10 in 10 attempts, 40.0 s, 0 error lines.
- Conversion:
  - resize OK;
  - graspproj: exactly one close 10/10, median labelled close 44 %;
  - chunkrel: 62 chunks, 3100 frames, 0 jumps, 0 rotation jumps;
  - `check_dataset_videos.py`: all segments decode cleanly.
- Re-simulation 10/10.
- Regimes: dark in episodes 1, 2, 3, 8.
- Looks and motion are the same as v9/v10 (streams unchanged).

## Tests
- `tests/test_light_rig.py`, 14 tests. New:
  - `test_dark_room_regime`: share 0 / 1 / 0.4, dark ranges, and the regime does not move the other draws;
  - `test_lamps_keep_clear_of_the_hand`: low start pose, near lamps;
  - `test_room_of_fallbacks`;
  - `test_room_tone`: split, gain, the dark-session and band-only cases;
  - `test_spec_defaults_are_the_task_values`.
- Updated: ranges (lamp clearance instead of the drawn-distance bound), headlight specular.
- The 11e tests still pass: determinism, other streams unchanged (procedural and from_demos), normalization exact,
  <= 2 shadow casters, spec hash without the rig = e54a1c21496e.
- Full suite once, sequential (on 6748c2c): **260 passed, 2 xfailed** (15.6 min). Ruff clean.

## Artefacts
- Datasets: `/home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/sim_data/pilot_v11_eye10_raw` (+ `_480`,
  `_graspproj`, `_graspproj_chunkrel`, `pilot_v11_eye10_raw_gen.json`).
- In `/tmp/claude-1000/pilot_v11_eye10/`:
  - `contact_sheet.png`, ep00-09 mp4s, `stats.json` / `stats.csv` (real vs sim colour);
  - `first_frames_v9_v10_v11.png`;
  - `housing_exposure_hist_per_source.png`, `eye_v11_housing.json`;
  - `shadow_sheet_16_lightings.png`.
- Scripts and results in
  `/tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/t11f/`:
  - measurement: real_session.py (+ real_s2/s3.json), sim_eval.py, summ.py, cal.py (rounds c1-c7, base_* = 11e
    package), swing.py (+ json), split_dump.py (+ split.json);
  - artefacts: shadow_sheet.py, hists.py;
  - asset backup: realism_before/.

## Concerns
1. **s3 (blue_box) is outside the targets:** housing 138.7 vs 131.8 (+7), frame 133.4 vs 137.4 (-4). s3's real lighting
   has a darker housing relative to its table than the green-box room, and the rig is one global setting.
   - (a) accept: blue_box is 10 % of the mix, and the eye check gives -0.3 / -1.5 / -5.3;
   - (b) a per-look bright-room ambient or table-light factor in look.json "room", measured like dark_share. This is
     more per-look calibration; it needs a ruling.
2. **Sim spreads are wider than real** (e.g. s2 housing 142-209 vs 173-193; frame 101-139 vs 115-123). This is lighting
   randomization by design, but the p5 tails sit below the real p5 for every source.
3. **The s1 dark-room housing is short:** 181 vs real 198. Raising it (more dark table light) pushes the dark frame and
   table above real.
4. **Bright-room s1 frame is +5.6 (133.9 vs 128.3)** while the housing and table centre match. The rest of the image
   (room band +4, objects) is a little bright.
5. **Assumptions in the dark-room classification:** it uses absolute grey thresholds (band 110, housing 200) on this
   rig's masks; another camera or exposure would need them re-checked.
6. **Calibration-only knobs:** `dark_room.sky_scale` 0.65 and `table_light` 1.08 are calibrated, not physical (the sim
   has no auto-exposure).
7. **No GL test of the skybox dimming:** `realism.apply_to_model`'s sky gain x sky_scale has no GL-level unit test. It
   is verified through the measurements (room band per regime).

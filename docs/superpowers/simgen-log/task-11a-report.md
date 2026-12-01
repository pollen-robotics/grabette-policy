# Task 11a report: realistic look from the demos, in the package (+ speed, + workers)

Status: DONE_WITH_CONCERNS (solve gate seed0 1000 = 17/20 < 18/20, see concerns 1).
Worktree `.claude/worktrees/simgen`, branch feat/simgen, base c9d8428. Commits (not pushed): fd067ea full-frame fisheye,
5ab3848 streaming writer, 5364bab from_demos look + build stage + --workers, 61d7383 task uses the demo look (assets,
session-2 grounding, pool).
Safety: `MUJOCO_GL=egl` + NVIDIA EGL vendor file checked before every heavy job; one heavy job at a time;
≤ 4 workers (pool.WORKERS_DEFAULT on this 16-core machine), 1 thread each, nice 10. No EGL error, no freeze,
no OOM in any run (generate runs: 0 error lines, GPU memory 59 MiB before and after).

## What was built

| piece | file | notes |
|---|---|---|
| full-frame fisheye | `grabette_simgen/fisheye.py` | up to 5 cube faces rendered as **partial tiles** (side faces are strips: only the part of each face the lens needs, off-centre frusta) into ONE offscreen atlas (own GL + Mjr context, 1 readPixels), ONE `cv2.remap` straight to 960x720 with the rig KB8 scaled as `Rig.camera(960, 720)` (no 1296x972 image, no resize); ~1 face px per output px at the centre; optional per-pixel gain (vignette x tone). Docstring notes the gripette-sim (W-1)/2 pinhole centre offset (~0.8 px), gripette-sim untouched. Installed lazily on the Simulation instance (no GL context for render=False runs), closure without a sim reference cycle. |
| look runtime | `grabette_simgen/realism.py` | asset catalog, per-episode draw (`sample_look`: set drawn in proportion to its real episodes, mild jitter of table texture / panorama, object colours ± HSV jitter), scene geometry (textured quad mesh with explicit UVs over the look's table extent + visual slab for the sides, skybox from the panorama with exact face matrices SKY_M, floor hidden), lights (prototype LOOK_LIGHT x intensity), texture data written into `model.tex_data`, `camera_gain` (vignette beyond 70 deg x tone). |
| scene option | `spec.py`, `randomize.py`, `scene.py`, `grounding.py`, `runner.py`, `embodiments/*`, `cli.py check` | `textures: {table: from_demos, floor: from_demos}` (floor from_demos = hidden, needs table from_demos); procedural textures unchanged. Look drawn from a 2nd child rng stream (camera mount child unchanged, test). `RandomizationSample.look` (JSON, in dataset meta). `Grounding.realism` loaded by `load_grounding` when the spec uses it. Distractors muted and bounded by the look's table extent. |
| build stage | `grabette_simgen/realism_build.py`, `simgen realism build TASK [--extra-grounding G ...] [--cache-dir D] [--preview-dir P] [--workers N]` | per session: gripper masks, vignette, per-episode mosaic + panorama (pool), registration / fusion / cloth / table extent / lattice fill, panorama fusion, calibration renders (tone, object colours) + check render. Writes `tasks/red_cube_green_tray/realism/{index.json, s1/, s2/}` (table.png, panorama.jpg, look.json with provenance: grounding path + sha256, clean root, raw repo, episodes, devices, parameters; index.json has the sha256 of every file). Per-episode collections optionally cached (`--cache-dir`, used: `/home/steve/grabette-work/put_red_cube_green_box/pipeline/simgen_realism_cache`, 240 MB, not in git). |
| writer speed | `writer.py` | LeRobot `streaming_encoding=True` (queue sized so no frame is ever dropped) instead of the PNG round trip. |
| workers | `runner.run_seeds`, `runner.episode_job`, `cli.generate --workers N` | 1 ≤ N ≤ WORKERS_DEFAULT, spawn pool (pool.single_thread_pool: 1 thread, nice 10, own EGL context per worker), ≤ N+1 seeds ahead, results consumed in seed order, pool terminated after N successes. |
| task | `task.yaml` | `textures: {table: from_demos, floor: from_demos}`, lighting [0.85, 1.15] / 15 deg (prototype); `table.size` kept and marked as the FALLBACK. |

Assets in git (state sizes): realism/ = 1004 KB total: s1 table.png 244 KB, panorama.jpg 97 KB, look.json 12 KB; s2 table.png 199 KB,
panorama.jpg 106 KB, look.json 8 KB; `grounding_s2_20261124.json` 302 KB (second session's grounding, build input). style_pool.json regenerated.

## Speed: profile before / after (per-stage timers, seeds 0-2, 3 episodes each; `scratchpad/t11a_pkg/timing.py`)

s/episode (cProfile of 2 episodes first, `prof_proto.py`, located the cost; table = timers without profiler):

| stage (s/episode) | before old look | before prototype look | after old look | after package look |
|---|---|---|---|---|
| scene build | 0.07 | 0.15 | 0.07 | 0.11 |
| sim setup (make_sim) | 0.37 | 1.07 | 0.38 | 0.35 |
| wrist render | 2.77 (8.6 ms/frame) | 7.72 (24.1 ms/frame) | 2.78 (8.7) | 3.01 (7.9 ms/frame) |
| rest of episode (plan, physics, checks) | 0.85 | 0.86 | 0.86 | 0.99 |
| dataset writer | 10.32 | 15.62 | 2.03 | 2.53 |
| **total** | **14.38** | **25.41** | **6.11** | **6.98** |
| frames | 961 | 961 | 961 | 1141 |

- The unexplained prototype overhead was mostly the WRITER: LeRobot writes each frame as PNG and decodes it again to
  encode the video; zlib time grows with image detail (cloth + room vs flat procedural colours): +5.3 s/episode. The
  rest: the renderer (5 full 800² faces read back separately, a 1296x972 remap, an INTER_AREA resize, a float vignette:
  24 ms/frame) and per-episode setup (KB8 remap tables rebuilt, second GL context).
- After: package look 6.98 s/episode = **1.14x** the old look (6.11) per episode (the package-look episodes are longer:
  1141 vs 961 frames; per frame 18.4 vs 19.1 ms = 0.96x). Target ≤ 1.5x met. Old look itself 2.35x faster.
- Timing configs and the 20-episode runs below were measured before the last change (set draw weighted by real
  episodes instead of uniform: same code path, other draws); the eye check is after it.
- `simgen generate -n 20 --seed0 0` (package look, CLI wall time incl. start-up): **1 worker 121.1 s = 6.06 s/episode;
  2 workers 70.1 s = 3.51 s/episode** (1.73x). Eye check (10 episodes, 2 workers): 38.8 s = 3.88 s/episode.

## Workers determinism

20 episodes, 1 vs 2 workers (`compare_ws.py`): same seeds (22 attempts, same 2 `gripper_blocked` failures), same order,
identical `meta/simgen.json` randomization, identical actions and states (5736 frames). Images: NOT bit-identical —
310/5736 decoded frames differ (mean abs diff 0.034 over those frames). Cause: GPU rasterization is not bit-reproducible
run to run, even in ONE process re-rendering the same state (full-frame: up to 2 levels on ~8 pixels; gripette-sim's
renderer too: 1 level on 1-7 pixels; `render_det.py`), H.264 then spreads the few-pixel differences locally. Pre-existing,
not a worker effect. Unit test: `test_pool.test_run_seeds_same_episodes_with_two_workers` (fake picklable job: same
seeds tried / kept / order with 1 and 2 workers, other processes used). Stability: no EGL error, GPU memory unchanged.

## Closer to real

**Table extent** (L of each set's reference episode; task.yaml fallback = [-0.15, 0.65] x [-0.60, 0.60]):

| set | x0 | x1 | y0 | y1 |
|---|---|---|---|---|
| s1 (session 1) | -0.048 (demos, moved out to keep object footprints + 2 cm) | 0.65 (fallback) | **-0.230 (demos)** | 0.60 (fallback) |
| s2 (session 2) | -0.048 (demos + poses) | 0.54 (demos, likely FALSE, concern 3) | -0.224 (demos + poses) | 0.54 (demos + poses) |

An edge = where the cloth (V ≥ 165 connected to the object-pose hull) stops AND the plane beyond (6-30 mm) is seen and not
cloth on ≥ 40 % of the lines (`estimate_table_rect`, unit tests incl. a synthetic fixture with a known edge). The edge near
the demos (-y, the floor band in the frames) is found in both sessions. The colliding table box keeps the task.yaml
extent (invisible), the camera sees the look's extent (visual slab + textured quad): with the physical box cut to the
demo edge, pool seed 3 failed `table_penetration` for styles 129 / 145 / 163 (the demo hand passes over the real edge
near the cube and sank 1-4 mm below the table plane), pool 153/163; keeping the physics extent gives 156/163.

**Colour / tone** (whole wrist image mean R G B):

| | real | sim |
|---|---|---|
| calibration, matched demo moments, s1 (40 frames, 10 episodes) | 127.0 / 131.9 / 126.6 | before tone 130.1 / 134.7 / 126.6 → after 127.0 / 131.0 / 127.2 |
| calibration, s2 (40 frames) | 116.4 / 121.6 / 115.3 | 109.1 / 114.3 / 103.8 → 116.4 / 119.2 / 115.0 |
| **eye-check set, final 480x360 frames** (sim 555 frames every 5th; real 1322 every 30th) | 119.8 / 124.4 / 119.3, std 67 / 69 / 70 | **120.6 / 123.2 / 120.6 (diff +0.8 / -1.2 / +1.3)**, std 66 / 65 / 64 |
| prototype pilot_v3 / old look pilot_v2 | | diff +11.1 / +10.3 / +4.6 ; +10.0 / -4.8 / -5.7 |

Tone (per-channel camera gain): s1 0.976 / 0.979 / 1.000, s2 1.067 / 1.064 / 1.110. The first eye check (sets drawn
uniformly: 8/10 episodes were s2) was 7-9 levels too dark; the set draw now follows the sessions' share of the real data
(163 / 44 kept episodes), as the real dataset (177 + 40 episodes) does.

**Object colours** (rgba; spec cube 0.85 / 0.15 / 0.10, tray 0.10 / 0.70 / 0.20), median inside the grounded object's
projected silhouette (∩ hue, ∖ gripper mask), real vs sim after:
- s1: cube 0.623 / 0.096 / 0.116 (real 105 / 16 / 20, sim 105 / 17 / 20), tray 0.121 / 0.519 / 0.313 (real 13 / 58 / 36, sim 14 / 58 / 36);
- s2: cube 0.812 / 0.148 / 0.187 (111 / 20 / 27 both), tray 0.111 / 0.313 / 0.188 (real 13 / 38 / 24, sim 14 / 38 / 23).
Per episode ± 3 deg hue, ± 8 % saturation / value.

**Second session**: grounded with the existing pipeline, nothing else needed: `simgen ground
/home/steve/grabette-work/put_red_cube_green_box_pause/pipeline/clean --raw-repo glannuzel/put-red-cube-in-green-box-robot-raw
--orig-root /home/steve/grabette-work/put_red_cube_green_box_pause/raw --out .../realism/grounding_s2_20261124.json --task ...`
→ kept 44/45 (1 release_before_grasp), object pose vision 44/44, tray vision 39/44, fingertip cross-check 0.05 mm. It
builds set s2 (22 episodes collected, all 22 registered). It is used only for the look; scene sampling still uses the
task's grounding. (The `put_red_cube_green_box_pause` dataset = raw repo `...-robot-raw`, 2026-11-24, 50 recordings.)

**Build statistics**: s1 82 episodes collected, 41 registered (SIFT), reg residual p50 3.8 mm, cloth observed 72.7 % of
the table extent, lattice fill 27.3 %, inpaint 0 %, panorama coverage 55.1 %; s2 22/22 registered, 4.2 mm, 71.2 % / 28.8 %
/ 0 %, 54.7 %. Determinism: two full builds (no cache) gave bit-identical table.png and panorama.jpg (same sha256 in
index.json); tone / colours come from GPU renders: identical to 1e-4 (0.9762 vs 0.9761).

## Tests

- New: `test_fisheye.py` (18 rendered markers incl. > 90 deg corners and the face seams vs analytic KB8: all within
  0.5 px; layout covers the frame with strip tiles; gain), `test_realism.py` (coded table texture and coded panorama
  rendered through the floating wrist camera land where the asset layout says: median uv error < 0.004, sky az / el
  < 0.01; look draw determinism, distractors inside the extent, camera child stream unchanged), `test_realism_build.py`
  (synthetic 3-episode fixture: fusion deterministic, registration of all episodes, edges near the truth or fallback;
  extent keeps object footprints), `test_pool` run_seeds 1 vs 2 workers.
- Updated: `test_writer` (--workers out of range rejected; was "--workers 2 rejected"), `test_randomize` (procedural
  variant of the task spec), `test_runner` / `test_localize` / `test_cam0_mount` (pass the look catalog as the runner does).
- Pool: **156/163** (same 156 styles as before). Solve: **seed0 1000: 17/20** (1001 gripper_blocked = distractor, 1002 /
  1017 the known frame-0 start penetrations), **seed0 2000: 20/20**.
- Full suite (once, sequential, 12.7 min): 215 passed, 6 failed, 2 xfailed. Then fixed and re-run individually (13
  passed): 4 `test_style_pool` tests (their task copy lacked the realism/ dir) and `test_gripper_blocked_fails_episode`
  (its pilot seed 29 no longer draws the blocking distractor; now seed 1001, which does). Remaining failure:
  `test_sampling.py::test_solve_grounded[1000]` = the solve gate, 17/20 (concern 1).
- `simgen check`: 50/50 scenes OK. Ruff clean.

## Artefacts

- Eye check datasets: `/home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/sim_data/pilot_v4_eye10_raw` (+ `_480`,
  `_graspproj`, `_graspproj_chunkrel`). Conversion: resize OK; graspproj 10 episodes, exactly one close 9, **no close
  found 1** (episode 0: its closure never reaches 0.9), multiple 0, sign-flipped 0, median labelled close 43 %; chunkrel
  62 chunks, 3100 frames, jumps spliced 0, **rotation jumps spliced 7**; decode check clean. Episode stats: length
  8.13-12.53 s, start rest 0-0.40 s, end rest 0-0.03 s, max rotation step 2.2-5.4 deg, success on re-simulation 10/10,
  sets s1 x8, s2 x2.
- `/tmp/claude-1000/pilot_v4_eye10/`: `ep00_seed0.mp4` … `ep09_seed9.mp4` (final-dataset wrist | third person, speed /
  closure strip), `contact_sheet.png`, `real_vs_sim.png` (episodes 0, 26, 77, 127 at grasp - 20: real | old look |
  package look in the set's reference L), `stats.csv`, `stats.json` (colour vs real, timing JSONs of the 4 timing
  configs and of the 1- / 2-worker and eye runs), `*_gen.json`.
- Build diagnostics: `scratchpad/t11a_pkg/preview/` (s*_table_rect.png: fused cloth, grey = seen not cloth, red = table
  extent; s*_table.png; s*_panorama.jpg). Scripts: `scratchpad/t11a_pkg/` (timing.py, prof_proto.py, run_gen.py,
  compare_ws.py, frame_diff.py, render_det.py, img_det.py, eye10.py, real_vs_sim.py, ep_colour.py, pooldiff.py,
  pool_reasons.py, seed3.py, seed1001.py, session2_*.py).

## Concerns

1. **Solve gate seed0 1000 = 17/20 (gate ≥ 18/20).** New failure seed 1001 `gripper_blocked`: the gripper hits a 7.3 cm
   box distractor at (0.22, -0.09) on its way (without distractors: success, track error 3.4 deg). Same category as the
   accepted seed 2003. Cause: the distractors are now sampled inside the visible (demo) table extent, which is much
   smaller near the demos (y0 -0.23 instead of -0.60), so they sit closer to the work area. Not loosened. Options: accept
   (as 2003), or sample distractors away from the demo hand path / a larger distractor clearance (each needs a pool and
   solve rerun).
2. Physical table vs visual table: the colliding box keeps task.yaml's extent (invisible), so a hand passing over the
   real table edge (styles 129/145/163 on pool seed 3) rests on an invisible table instead of dipping below the edge
   plane. Alternative: cut the physical table too and restrict the penetration check to vertices above the table — a
   change of the check's scope (not its 1 mm threshold), not done without your decision.
3. **s2 far edge x1 = 0.54 is probably false**: session 2 is darker; its far cloth (V < 165) is classified "not cloth", so
   the cloth seems to end there (preview `s2_table_rect.png`: cloth texture visible beyond). In s2 episodes the sim
   table ends 11 cm short at the far side and shows the room there. s1 keeps the fallback 0.65. A brightness-independent
   cloth classifier (the prototype found none reliable) or a shared extent across sessions (cross-session registration)
   would fix it.
4. Rendered images are not bit-reproducible (GPU), so 1- and 2-worker datasets match in everything but ±1-2 levels on a
   few pixels per affected frame (pre-existing with gripette-sim's renderer too).
5. Eye-check kinematics (not the look): episode 0 has no close detected by graspproj, and chunkrel spliced 7 rotation
   jumps (max per-frame rotation step in the final data 5.4 deg; the spliced jumps come from chunkrel's own criterion,
   not inspected further).
6. Spec change → spec hash change: the style pool was regenerated (same 156 styles). The look's per-episode draw comes
   from a child stream, but the distractors (extent, muted colours) and no procedural texture draws change every
   episode's rng stream: seed N is not the same episode as before Task 11a.
7. The look renders the texture in the set's reference L for every scene (the scene's own episode L differs by a few cm
   / deg); the table edge therefore moves by that much relative to the objects vs the real episode.

## Fix round 1 (review task-11a-review.md + user rulings 2026-11-30)

Rulings applied: physical vs visible table left as is; solve 1000 must be fixed (not accepted).

### 1. [Critical] Solve 1000: distractors kept off the hand's way
- `randomize.py`: a distractor must clear the hand's way, the chords start → pick object → place target
  (`_hand_path_xy`, from the solver's `pick` / `place` calls), by its circumscribed radius + `PATH_CLEARANCE` =
  0.12 m. Why 0.12: the warped demo path bulges up to ~24 % of a chord off it (Task 10f motion stats: ~7 cm on a
  0.3 m carry) + about half the gripper's width across its path (~5 cm); same value as CLEARANCE_MARGIN. Seed 1001
  had a 7.3 cm box 13.5 cm off the start → cube chord (needs ≥ 0.052 + 0.12 = 0.172 m now).
- Placement rate (seeds 0-199, task spec): 450 requested, 450 placed (2.25 per episode): nothing dropped.
- Test: `test_randomize.test_distractors_off_hand_path` (200 seeds, every distractor ≥ radius + 0.12 m off the chords).

### 2. [Important] Session 2 far edge
- `realism_build.py`: per session the cloth threshold = min(V_CLOTH 165, seed cloth V p10 − 5), and an edge needs the
  plane beyond it darker than seed cloth V p10 − EDGE_DARKER (10) in median, else that side keeps task.yaml's edge.
  Recorded in look.json stats (`v_cloth_threshold`, `v_edge_beyond_max`) and provenance parameters.
- Rebuilt from the collection cache: `simgen realism build TASK --extra-grounding realism/grounding_s2_20261124.json
  --cache-dir /home/steve/grabette-work/put_red_cube_green_box/pipeline/simgen_realism_cache --preview-dir
  scratchpad/t11a_pkg/preview_fr1 --workers 4` (0 new collections). Threshold s1 165 (unchanged; beyond < 163),
  s2 154 (beyond < 149). (A first try with EDGE_DARKER 15 rejected s2's real near edge as well; 10 keeps it.)

| set | before (x0, x1, y0, y1) | after |
|---|---|---|
| s1 | -0.048 (demos+poses), 0.65 (task.yaml), -0.230 (demos), 0.60 (task.yaml) | -0.048 (demos+poses), 0.65 (task.yaml), **-0.228 (demos)**, 0.60 (task.yaml) |
| s2 | -0.048 (demos+poses), **0.54 (demos, false)**, -0.224 (demos+poses), 0.54 (demos+poses) | -0.048 (demos+poses), **0.65 (task.yaml)**, -0.224 (demos+poses), **0.60 (task.yaml)** |

  s2 cloth now reaches the far side (preview_fr1/s2_table_rect.png). s2 tone after: 0.995 / 0.996 / 1.033 (was 1.067 /
  1.064 / 1.110: the short table showed the dark room); s2 calibration real 116.4 / 121.6 / 115.3 vs sim before tone
  117.0 / 122.1 / 111.6. Table and panorama images unchanged (sha256); only look.json changed.
- Test: `test_realism_build.test_darker_session_edges` (fixture at 0.82 x brightness: threshold < V_CLOTH, the -y edge
  found within 3 cm, other sides at the truth or the fallback; fusion run twice, identical).

### 3. Eye-check episode 0 "no close" and chunkrel rotation jumps (pilot_v4)
- **Episode 0 (seed 0), sim artefact.** Closure ramps 0 → 0.513 by frame ~105, then the finger keeps creeping under
  the torque cap by ~1e-6 rad/frame until the release (0.514 at 190). The sim finger channels were noise-free, so
  graspproj's segmenter estimated a step-noise floor of 5.4e-8 (MAD of steps); the creep counts as motion, the
  closing run is merged (gap ≤ 8 frames) up to frame 184, and its 25-frame hold check then overlaps the release:
  rejected ("no close"). Real data's step noise (MAD sigma per episode, p50 over 177 episodes): proximal 0.00227,
  distal 0.00090 rad (closure 0.0013). Fix in simgen: `runner.add_grip_noise`, white noise GRIP_NOISE_RAD =
  (0.0016, 0.00064) rad (= real / √2) on the RECORDED finger angles only, from its own generator
  default_rng([seed, 0x5E4]). Checked before regenerating: v4 episodes with the noise → exactly one close in 10/10
  (5 draws each; ep 0 had 0); pilot_v1's 8 double-close episodes unchanged (real double closes). Test:
  `test_runner.test_grip_noise_deterministic_record_only`. Converter not touched.
- **7 rotation jumps (episodes 5, 7), sim artefact.** chunkrel's DEFAULT_JUMP_CAP_DEG = 5 deg per frame; the sim
  plans turned 5.0-5.7 deg/frame: (a) warped phases were timed by the path LENGTH ratio only, so a warp that adds
  rotation turned faster than the demo (seed 5 reach: rotation ratio 1.39 at length ratio 0.95, 5.6 deg/frame vs
  the demo's 4.1); (b) quintic fallback segments at ROT_SPEED 1.5 rad/s mean peak at 1.875 x = 5.4 deg/frame.
  Fixes: `skills._scaled_dur` scales by the largest of the length, total-rotation and peak-rotation-step ratios
  (still bounded to WARP_TIME_SCALE); `ROT_SPEED` 1.5 → 1.25 rad/s (peak 4.5 deg/frame). Plans of seeds 0-199 with a
  > 5 deg/frame step: 9 → 3; the 3 left (seeds 19, 176, 184: 5.1-5.7) are the demos' own turning speed (the style's
  demo itself turns 5.1-5.75 deg/frame). Plan duration p50 10.16 → 10.45 s. Test:
  `test_skills.test_warp_time_scale_follows_rotation`.

### Reruns (sequential, EGL checked, ≤ 4 workers, nice 10)
- `simgen style-pool TASK --workers 4` → **kept 156/163** (low distal 31/34), the same 156 styles.
- `simgen solve TASK -n 20 --seed0 1000` → **18/20** (1002, 1017: the known frame-0 table_penetration);
  `--seed0 2000` → **20/20**.
- Eye check pilot_v5 (`run_gen.py ... pilot_v5_eye10_raw 10 2 0`: 41.5 s, 10/10 in 10 attempts, 0 error lines) +
  Task 14 conversion: resize OK; graspproj **exactly one close 10/10**, no close 0, multiple 0, sign-flipped 0,
  median labelled close 44 %; chunkrel 64 chunks, 3200 frames, jumps spliced 0, **rotation jumps spliced 0**;
  decode check clean. Episodes: length 8.87-12.53 s, max rotation step 2.2-4.3 deg, success on re-simulation 10/10,
  sets s1 x8 / s2 x2.
- Colour, final 480x360 frames: pilot_v5 119.6 / 122.2 / 119.7 (std 66 / 65 / 64) vs real 119.8 / 124.4 / 119.3:
  diff **-0.3 / -2.3 / +0.4** (v4 +0.8 / -1.2 / +1.3).
- Artefacts: datasets `sim_data/pilot_v5_eye10_raw` (+ `_480`, `_graspproj`, `_graspproj_chunkrel`); v4 kept;
  `/tmp/claude-1000/pilot_v5_eye10/` (ep00-09 mp4s, contact_sheet.png, real_vs_sim.png, stats.csv, stats.json,
  pilot_v5_eye10_raw_gen.json).
- Scripts: `scratchpad/t11a_pkg/fr1_*.py` (diag, ep0, runs, gripq, gripnoise, noisecheck, rot, rotsweep, distr).

### Review minors addressed
- Minor 2: `generate`'s `successes()` closes the pool in `finally`. Minor 4: build docstring (grounding sha256 is
  in look.json). Minor 5: realism.py docstring on the per-process caches. Minor 1: writer comment on the parent RSS
  with workers. Minor 3 (lighting DR narrowed to the prototype's [0.85, 1.15] / 15 deg): unchanged, stated here for
  the user. Physical vs visible table (Important 3): unchanged per ruling.

### Tests (fix round 1)
- Covering tests: test_randomize, test_realism_build (incl. the darker fixture), test_pool, test_realism,
  test_runner::test_grip_noise_deterministic_record_only, test_skills::test_warp_time_scale_follows_rotation:
  22 passed. Ruff clean.
- Full suite once (sequential, 22.8 min): **224 passed, 1 failed, 2 xfailed**. The failure:
  `test_gripper_blocked_fails_episode`: seed 1001's blocking distractor is no longer drawn (the fix). The test now
  puts a 7.3 cm box on seed 1001's start → cube chord (65 % along, 4 cm aside; track error 41.6 deg) and asserts
  gripper_blocked: passes (re-run with the grip-noise test: 2 passed). `test_solve_grounded[1000]` passes now.

### Commits (fix round 1, not pushed)
e115970 distractors off the hand's way, demo-speed rotation, grip sensor noise; 4d3fd15 per-session cloth
threshold, assets rebuilt, style pool regenerated.

### Concerns (fix round 1)
- The new episodes differ from v4 (distractor draws, slower rotations: plan duration p50 +0.3 s).
- 3/200 plans still exceed 5 deg/frame: their demos themselves turn at 5.1-5.75 deg/frame (real motion; the real
  data gets spliced by chunkrel the same way).
- Grip noise is white Gaussian at the real step-noise level; real channels also have slow tremor (not modelled).
- s1 x0 / s2 x0, y0 are pushed out to keep object footprints ("+poses"); the estimated edge there cut some poses.

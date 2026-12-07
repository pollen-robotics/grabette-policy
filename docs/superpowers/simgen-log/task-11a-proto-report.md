# Task 11a prototype report: demo-built table, room skybox, full fisheye frame

Status: DONE_WITH_CONCERNS. Prototype only: scripts in the scratchpad, no package change, no commit, no Hub upload, no training, no robot.
Safety: `MUJOCO_GL=egl` and `__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json` checked before every render job. One heavy job at a time, CPU work under nice 10 in one process. No freeze and no OOM. At interpreter exit the scripts print harmless `EGLError EGL_NOT_INITIALIZED` messages from `Renderer.__del__`: the GL contexts are destroyed after EGL has shut down. They do not affect the results.

Scratchpad code: `/tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/t11a/`
- `common.py`: demos, camera poses, frames.
- `masks.py`: gripper/vignette exclusion masks for each unit.
- `collect.py`: per-episode table mosaic and panorama.
- `mosaic.py`: registration, fusion, hole fill, panorama.
- `calib.py`: texture mapping calibration.
- `vignette.py`: real-lens vignette.
- `realism.py`: new-look module (full fisheye, textures, scene hooks).
- `compare.py`: real vs sim, geometry, timing, stats, variants.
- `gen_video.py`: mp4 of one generated episode.
- `merged_look.py`, `look_real.py`, `sessions.py`: diagnostics.

## 1. Inputs found
- Grounding (`tasks/red_cube_green_tray/grounding.json`, read only through scripts) points to:
  - clean dataset `/home/steve/grabette-work/put_red_cube_green_box/pipeline/clean` (177 episodes, 960x720 cam0, 30 fps);
  - raw repo `glannuzel/put-red-cube-in-green-box-raw`;
  - original dataset `/home/steve/grabette-work/put_red_cube_green_box/raw`.
- Kept episodes: 163 (14 excluded).
- Camera poses: `grounding.root_poses_L(action, start_T_L, *rig.pose_correction)` gives the root pose in each episode's L. That pose is interpolated at `k + cam0_time_offset_s*fps` (dt = 0.06 s, `grounding.cam0_poses`). The optical frame comes from `localize.wrist_camera_in_root(rig.scene_xml, rig.cam0_mount(device))`.
- Intrinsics: the rig KB8 shipped with the recordings, identical for all 180 raw episodes: fx 512.3, fy 511.0, cx 639.5, cy 495.9, k1..k4 ~ -0.004/-0.006/-0.005/0.002 at 1296x972. These are not gripette-sim's module constants (fx 537.9). The frame corners reach theta = 95 deg.
- Table plane: z = 0 of each episode's L. The sim table is L x [-0.15, 0.65], y [-0.6, 0.6].
- Sessions:
  - The 177 clean episodes are one session. The raw directory names (from the plane caches) run from 20261123_172833 to 20261123_181125, i.e. 2026-11-23, 17:28-18:11.
  - Two units recorded: grabette-35ed8c08 (110 kept episodes) and grabette-14aafbf5 (53 kept).
  - All frames show one room, one table, one tile tablecloth and a white chair back at the far end.
  - The merged training dataset `SteveNguyen/put_red_cube_green_box_merged_graspproj_chunkrel` (local copy `sim_data/real_graspproj_chunkrel`) has 217 episodes. Its first 177 match the clean ones; episode 0 is identical. Episodes 177-216 are not in the grounding and their date is unknown.
  - The frames of the extra 40 episodes (`work/merged_sheet.png`) show the same room, table, cloth and chair, with darker room lighting on one side. Conclusion: one place, probably two sessions (the second not grounded).
  - Within the session the L frames differ by small rigid moves. From the registration below: yaw p10/50/90 = -10.5/-6.6/+1.2 deg, shift 1.4/4.2/7.7 cm.

## 2. Table texture
- Method, per episode (82 episodes, every 2nd kept one):
  - Every 3rd frame is forward-mapped onto a 2 mm/px L grid through the SLAM pose and KB8.
  - Samples are kept only when all of these hold: theta < 75 deg, distance < 0.65 m, incidence < 70 deg; outside the unit's gripper mask (sim occlusion render over the full finger range, plus the bottom 20 % band); outside red/green blobs (cube/tray).
  - For each cell, the best view wins: score = dist^2 / height × a motion-blur penalty. A per-cell median smeared the tiles, because of residual pose error between frames.
- Registration to a reference episode (137):
  - SIFT plus similarity RANSAC on metric coordinates, then a rigid refit. A dense ECC fallback starts from the median transform.
  - 40/82 episodes registered (38 SIFT, 2 ECC), median inlier residual 3.8 mm. The other episodes fail on the repetitive tile pattern; they are simply not used.
  - Fusion: per-cell median over the registered episodes, then the sharpest sample within 35 levels of that median.
- Coverage: observed tablecloth covers **43.6 % of the sim table area**.
  - Cells seen at all reach 64.6 %, but part of that is not cloth: the floor band and chair seen past the real table edge.
  - The real table edge lies inside the sim table rectangle: in the reference L, at y ≈ -0.23 m and x ≈ -0.1 m.
  - Cloth/off-table split: cells brighter than V 165 (after a median blur) that are connected to the hull of all cube and tray poses, then eroded by 11 px.
  - Colour, texture, histogram and multi-view-spread classifiers were tried first. None separated the beige floor band from the far, washed-out cloth.
- Hole fill: **56.4 % lattice fill, 0 % inpaint.**
  - The fill copies real cloth along the cloth's own period (autocorrelation peaks, ~15 cm and ~13-20 cm vectors).
  - The lattice estimate changes with the region used, so the filled area shows faint repetition seams.
- In the sim: a 400x600 2D texture on `simgen_tabletop`, written into `model.tex_data` after compile.
  - The texel → L mapping is calibrated by rendering a coded texture: x = 0.800 s - 0.184, y = -1.200 t + 0.600, residual 1.6 mm p50.
  - For a replay of episode e, the texture is warped into e's L with that episode's registration, so the real tiles sit where they are in the demo.
  - The look correction (unsharp mask, saturation ×1.25) is applied in `load_assets`.

## 3. Room panorama → skybox
- Each episode gets an equirect panorama, 1536x768 (azimuth 0 = +x of L, top = +z). Inputs: every 8th frame, camera rotation only, theta < 80 deg, gripper mask excluded, per-pixel median.
- Panoramas are rotated by the registration yaw and combined by a median over the 40 registered episodes.
- **Coverage 55.0 % of the sphere** (solid-angle weighted, ≥ 2 frames). The rest is filled by a push-pull (pyramid) blurred extension. The never-seen ceiling and behind-the-operator directions fade to the mean colour.
- The skybox is the scene's skybox texture resized to 512 px faces and written into `tex_data`.
  - The face pixel → world direction mapping is calibrated by DLT on renders of a coded sky: errors p95 0.27 deg, face order +x, -x, +z, -z, -y, +y.
  - For episode e the sky is rotated by e's yaw.
- The floor geom is made invisible so that the room shows below the table edge.

## 4. Full fisheye frame
- `realism.FullFisheye` is installed on the Simulation instance (`sim.render_camera` replaced); gripette-sim is untouched.
  - After `update_scene` from `gripette_cam` (including the measured mount and camera jitter), it renders 5 cube faces (front, right, left, down, up), each 90 deg and 800x800 px. It does this by overriding the scene's `mjvGLCamera` forward, up and frustum.
  - A single `cv2.remap` then applies the rig's KB8 (same calibration, theta up to 95.2 deg, so all 5 faces are used).
- A real-lens vignette is applied beyond 70 deg off-axis. It is the measured median grey vs theta of the real frames, normalised at 70 deg: 0.27 at 80 deg, 0.02 at 90 deg. The dark rim therefore matches the real images.
- Geometry check (`stats.json` "geometry", `geometry_check.png`): the same pose rendered through gripette-sim's original 130 deg pinhole + remap and through the new renderer.
  - Phase correlation of 7 patches (centre and ±24-37 deg off-axis), 16 frames each: a uniform shift new - old of **+0.66, +0.73 px** (p95 |shift| 1.25 px), with no radial trend.
  - Cube centroid new - old: (+0.80, +0.83) px.
  - Against the analytic KB8 projection of the cube's top-face centre: old (-1.05, -1.05) px, **new (-0.25, -0.15) px**.
  - So the constant ~0.8 px offset is in the OLD renderer, which is off by half a pinhole pixel. gripette-sim's `_build_fisheye_remap` uses cx_pin = W/2, where the pixel-centre convention gives (W-1)/2: 0.5 pinhole px × 512/227 × 0.74 ≈ 0.8 px at 960x720. The new renderer agrees with the calibration. The gripette-sim offset is worth a ticket; I did not change it.
- Note: the old 130 deg pinhole samples the centre at f = 227 px against the calibration's 512, so it is 2.3× undersampled. The new front face has f = 400 px at 1296, so the image is also sharper.

## 5. Mild randomization (`realism.make_look` with an rng)
- On the table texture and the panorama: brightness ±10 %, contrast ±10 %, hue ±6 deg, saturation ±12 %.
- Lights: intensity [0.85, 1.15], key-light direction within a 15 deg cone. Base values: headlight diffuse 0.25 / ambient 0.30, key diffuse 0.55.
- Distractors keep the generator's placement, with muted colours (HSV s 0.05-0.35, v 0.25-0.85).
- Camera noise is the same as the generator's.
- `variants.png` shows 3 seeds of one frame.

## 6. Results (`/tmp/claude-1000/realism_proto/`)
Files:
- `table_mosaic.png`, plus `table_mosaic_coverage.png`: observed | green = lattice fill | final.
- `panorama.png`, plus `panorama_coverage.png`: magenta = unseen, filled.
- `real_vs_sim.png`: episodes 0, 26, 77, 127; columns real | old look | new look; frame = grasp - 20, demo camera pose, kinematic.
- `variants.png`, `geometry_check.png`, `stats.json`.
- `generated_seed0_newlook.mp4` (wrist | third person; 308 frames; success) and `generated_seed0_strip.png`.
- Intermediate files in `work/`: masks, per-episode npz, `calib.json`, `registration.json`, `vignette.json`, `real_sheet.png`, `merged_sheet.png`.

Render time per frame, `sim.render_camera` → 960x720, median of 48 frames: **old 5.6 ms, new 22.6 ms** (5 faces of 800² plus remap). A full generated episode including physics and the third-person render runs at 22 ms/frame.

Colour stats over 40 frames from 10 episodes, same poses. Mean / std per channel, R G B:

| | whole image mean | whole image std | scene only (gripper mask out) mean |
|---|---|---|---|
| real | 127 / 132 / 127 | 62 / 62 / 63 | 127 / 132 / 126 |
| old sim | 119 / 150 / 159 | 84 / 96 / 93 | 113 / 149 / 160 |
| new sim | 136 / 141 / 130 | 65 / 62 / 60 | 140 / 145 / 134 |

The new look removes the old blue cast and the excess contrast. It is still ~8-13 levels too bright.
A first version that compensated the table's lighting gain (÷0.84) gave a mean of 150; that compensation is now off.

## 7. What looks wrong / limits
1. **Sim table geometry ≠ real table.**
   - The real table edge passes close to the objects: about 9 cm from the nearest cube pose in the reference L, and visible in many real frames (floor and chairs on the right).
   - The sim table is a 0.8x1.2 m slab that extends past that edge, so the new look shows cloth (lattice fill) where the real image shows floor.
   - The real table extent should be estimated from the demos, e.g. the table-edge line in the mosaic. Then size and place the sim table, or let the skybox show it.
2. Texture quality.
   - The fused cloth is softer and busier than a real near view: per-cell best view from 40 registered episodes, 3.8 mm registration noise, and a sharpen pass.
   - The lattice fill shows repetition seams.
   - Only 40/82 episodes register, because of the repetitive pattern.
3. Panorama.
   - It is blurry: a median over episodes with parallax, since the camera moves ~0.3 m and the room is 2-6 m away.
   - It covers only 55 %; the upper and rear half is a smooth fill.
   - It is lit by the room, not by the sim lights, so key-light jitter does not change it (brightness jitter on the texture does).
4. Objects and gripper.
   - The sim tray is brighter green and the cube more saturated than the real ones (rgba from the spec).
   - The real gripper casts a shadow and shows a black finger arc; the sim gripper mesh is grey/white without that.
   - None of this was changed.
5. The second real session (40 episodes) is not used: it is not in the grounding.
6. Cost: 4× render time. Partial side faces (off-centre frusta, half-size) would roughly halve it.

## 8. Productizing
- Make a `simgen realism build <task> <clean>` stage that writes versioned assets next to grounding.json:
  - `table_texture.png` + geo, `panorama.png`, `registration.json` (per-episode L → reference), `vignette.json`, and provenance (episode list, sha of the grounding).
  - Its pieces: collect + register + fuse + fill. It would run once per dataset, ~15 min CPU for 82 episodes.
- Scene: add to `scene.build_scene` / `randomize.py` a `textures: {table: from_demos, sky: from_demos}` option.
  - Write `tex_data` after compile instead of the monkeypatched hooks; the calibrated texture/skybox mappings become constants plus a unit test.
  - The scene must carry its source demo episode (SceneSample) so the texture and sky can be warped into its L.
- Renderer: a full-frame fisheye in gripette-sim (or a simgen `FisheyeRenderer`) with the face renderer and the vignette.
  - Fix the half-pixel pinhole centre (0.8 px) at the same time, and add a test that projects known points.
- Table geometry from the demos (limit 1), and objects' colours/materials from the demos (cube/tray hue, value).
- Robust registration: use the SLAM prior plus dense ECC on all episodes, or register frames straight into one global mosaic.
- Compare a pilot dataset with the new look against the real one (`t14/compare.py`), then run a co-training ablation.

## Addendum: 10-episode eye check with the new look (2026-11-30)
Still a prototype: no package change, no commit. Worktree HEAD is c9d8428 and clean, so this uses that commit's behaviour (trimming, gripper_blocked, task string). EGL was checked before each render job, one heavy job at a time, nice 10.

**Generation**
- Script: `scratchpad/t11a/gen_newlook.py generate <task> -n 10 --workers 1 --seed0 0 --repo-id local/pilot_v3_eye10_newlook_raw --out sim_data/pilot_v3_eye10_newlook_raw`.
- It runs the unchanged `simgen generate` CLI in-process with two patches:
  - `runner.build_scene` becomes `realism.build_scene` with a per-seed look: mild jitter, muted distractors, table texture and sky in the reference L;
  - `FloatingGripette.make_sim` also installs the full-frame fisheye with the vignette.
- Result: 10/10 in 10 attempts (seeds 0-9). The kinematics are the same as pilot_v2_eye10: lengths 8.30-10.37 s, p50 9.20 s.

**Wall time**
- New look: 377 s, i.e. 37.7 s per episode (in-process timer, excludes interpreter start).
- Old look, same command and seeds, run for timing only into `scratchpad/t11a/oldlook_timing`: 144 s, i.e. 14.4 s per episode (shell timer, includes interpreter start).
- So the new look costs about 2.6× per episode. The extra cost is about 23 s per episode, roughly 75 ms per frame. That is more than the render-only difference measured earlier (17 ms per frame), so other per-frame or per-episode costs must contribute. I did not profile this; it needs a profile before any large run.

**Conversion: the Task 14 sequence, all OK**
1. `pilot_v3_eye10_newlook_480` (resize to 480x360).
2. `pilot_v3_eye10_newlook_graspproj`: exactly one close in 10/10, multiple closes 0, sign-flipped 0, median frames labelled close 42%.
3. `pilot_v3_eye10_newlook_graspproj_chunkrel`: 60 chunks, 3000 frames, jumps spliced 0 (rotation jumps 0).
4. Decode check: all 10 episodes decode cleanly.

**Eye-check outputs** (`/tmp/claude-1000/pilot_v3_eye10/`)
- Script: `scratchpad/t11a/eye10_newlook.py`, a copy of t14b/eye10.py whose third-person view is re-simulated with the same per-seed look.
- `ep00_seed0.mp4` to `ep09_seed9.mp4`: wrist from the FINAL dataset, next to the third person, with the speed/closure strip.
- `contact_sheet.png`, `stats.csv`, `stats.json`.

| episode stats | value |
|---|---|
| length | 8.30-10.37 s |
| start rest | 0.00-0.53 s |
| end rest | 0.00-0.03 s |
| max rotation step | 3.35-4.28 deg |
| closes | 1 in every episode |
| success on re-simulation | 10/10 |

**Colour of the final 480x360 wrist frames, mean / std per channel (R, G, B)**

| dataset | frames used | mean | std |
|---|---|---|---|
| new look | 555 (every 5th) | 131 / 135 / 124 | 64 / 60 / 59 |
| old look (pilot_v2_eye10) | 555 | 130 / 120 / 114 | 91 / 79 / 72 |
| real | 1322 (every 30th) | 120 / 124 / 119 | 67 / 69 / 70 |

The new look's spread now matches the real one (std 59-64 vs 67-70; old 72-91). Its mean is about 5-11 levels too bright, mostly in G.

**Anything that looks wrong**
- Same limits as section 7: the sim table runs past the real table edge, and the cloth texture is busier and softer than real with faint fill seams.
- Every generated episode uses the same reference-L texture and sky; there is only mild jitter, so the background has little variety.
- The sim tray is a brighter green than the real one.
- The new look is 2.6× slower than the old one (see wall time above).

# Task 11d report: the wrist camera sees the inside of the Grabette model

Status: DONE_WITH_CONCERNS (fix done and tested; the housing near the lens renders darker than real, and a small real-only body patch remains: see Concerns).
Worktree `.claude/worktrees/simgen`, branch feat/simgen, base fd1d91d. Commits (not pushed):
- 8129fac fix(simgen): wrist camera position jitter +-2 mm (was +-1 cm: camera inside the housing)
- d739bde fix(simgen): wrist render hides the camera module, near plane 5 mm (no housing interior); test_wrist_view
- 6adb121 chore(simgen): style pool for the new spec hash (156/163, same styles)
- 46ca2b6 test(simgen): test_cam0_mount task default camera_jitter_m 0.002

Safety: `MUJOCO_GL=egl` and `__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json` checked
before every heavy job; one heavy job at a time; style-pool 4 workers, generate 2 workers, nice 10. No EGL error, no
freeze, no OOM; generate 0 error lines, GPU memory 18 MiB before and after.

## Summary: two causes, both confirmed
1. **+-1 cm position jitter (the large navy shape of v7/v8 ep00).** It moves the camera behind the housing wall.
2. **MuJoCo's near clipping plane (the small navy patch in every episode, also with the old 130 deg pinhole).**
   - The camera's optical centre lies INSIDE its own module mesh (`arducam_fisheye`; the first surface is 3 mm away
     along every ray). Before, only the near plane hid that mesh: `znear 0.01 x extent 2.075 m = 20.7 mm`.
   - The same plane also cut the white housing shell (`grip_shell_r`, 11.8 mm from the lens at the nominal mount).
     Through the cut, the render showed the shell's inside and the navy part behind it.
   - **The navy part is `orbbec_gemini_305`** (the Orbbec depth camera, material `orbbec_gemini_305_material`, rgba
     0.23 0.38 0.71, body grip_r). It is correct geometry and exists on the real device, but INSIDE / behind the white
     housing. Neither the real camera nor a correct sim render sees it. It is not a material error, so no material was
     changed. (`hmi_material` has the same navy colour; the rays never hit the hmi mesh.)

## 1. Cause confirmed (seed 0 and seeds 0-199)
Probe: `scratchpad/t11d/probe.py` -> `probe.json`. It uses the generation code path (`sample_scene` +
`sample_randomization` with the grounding's looks and rig mounts).

- **Seed 0 (pilot_v7/v8 ep00, blue_box s3):**
  - camera offset **[+6.3, -9.9, +7.1] mm** (camera body frame grip_r, as added to cam_pos), |offset| 13.9 mm;
  - rotation [-4.36, +0.39, -1.78] deg = unit mount 35ed8c08 [-3.99, -0.06, -1.03] + jitter [-0.37, +0.44, -0.75].
- **Seeds 0-199 under the old setting** (uniform +-10 mm per axis):
  - per axis min -10.0 / max +10.0 mm, std 5.8-6.1 mm;
  - |offset| p10 / p50 / p90 / max = 6.4 / 10.1 / 13.1 / 15.9 mm;
  - 90 % of episodes have one axis beyond 5 mm.
  - Mounts: 14aafbf5 113, 35ed8c08 87. Rotation jitter is within +-1.0 deg per axis.
- **Renders of seed 0's first frame** (`/tmp/claude-1000/pilot_v9_eye10/seed0_render/seed0_strip.png`, made at the
  old code):

| variant | what it shows |
|---|---|
| with jitter, old render | the large navy Orbbec, bottom left (= v7 ep00) |
| no position jitter, old render | gone, except a small dark patch at the bottom-left edge |
| with jitter, near 5 mm + module hidden | the camera is behind the lens hole: grey shell all around a circular opening, i.e. inside the housing |
| no jitter, near 5 mm + module hidden | clean; white / grey housing at the bottom left |

- Ray maps (`scratchpad/t11d/ray_map.py`, `rays/*.png`), grid of 10800 KB8 rays:

| case | back-face hits | navy rays |
|---|---|---|
| old render, nominal | 874 (grip_shell_r + orbbec, cut by the near plane) | 319 |
| old render, seed 0 | 5357 | 2225 |
| true view (module hidden, no clip), nominal | 0 | 0; grip_shell_r 7.3 % of the image at >= 11.8 mm |
| true view, seed 0 | 0 | 1718; **grip_shell_r 69 %** (the housing cavity's walls, seen from the front) |

## 2. New jitter
- `task.yaml` `camera_jitter_m: 0.002`: **uniform in [-2, +2] mm per axis, independently, in the camera's parent-body
  (grip_r) frame.** The draw is the same `rng.uniform(-a, a, 3)` call, so the random streams are unchanged; every
  episode's offset is exactly 0.2 x its old one. Seed 0: [+1.26, -1.99, +1.43] mm.
- Rotation unchanged: one measured unit mount (`Rig.cam0_mount_rotvec_deg`) + uniform +-1 deg per axis.
- Test `test_camera_jitter_range`, seeds 0-199:
  - |offset| <= 2 mm per axis, and max > 1.9 mm (the box is used);
  - mean |.| < 0.3 mm, std > 1 mm per axis;
  - rotation within 1 deg of a mount.
- Margin: at +-4 mm, 48/131 cases already fail (a)-(c) below, so 2 mm is not far from the limit of this geometry.

## 3. Interior check (test, `tests/test_wrist_view.py`)
**Method:** exact geometry on CPU, with no GPU and no thresholds on images.
- From the camera origin, mj_multiRay casts the full-frame fisheye's KB8 rays (`rig.camera(960, 720)`, every 8 px:
  10800 rays).
- It covers the geom groups the render draws (0-2), on the generated scene as rendered: `build_scene` -> `edit_spec`,
  then `make_sim` -> the near plane.
- A pose fails if:
  - **(a)** the first gripper hit is a back face (the camera is inside a solid or looks into an open shell);
  - **(b)** the first gripper hit is closer than the near plane along that ray (near / the ray's component on its cube
    face's axis): the plane would cut the surface open. This catches the old 20.7 mm defect at the nominal mount;
  - **(c)** the straight path from the nominal origin to the jittered one crosses a drawn gripper surface;
  - **(d)** more than 2 % of the rays see gripper surface that is occluded from the nominal origin (1 mm tolerance).
    - The cavity case needs this. Seed 0 is NOT caught by (a)-(c): it reaches the cavity through the opening of its
      own hidden module and sees the cavity's walls from the front.
    - At +-2 mm parallax uncovers at most 128 / 130 rays (1.2 %, open / closed fingers; p50 42-44). Behind a wall the
      count is in the thousands: seed 0 has 7520 rays (70 %), the old corners up to 9950.
- **Cases:** the nominal camera, both measured mounts, and the 64 corners (+-jitter per axis x +-1 deg per axis) on each
  mount: 131 cases. Run with fingers open and fully closed.
- **Why rays rather than a segmentation render:** exact and deterministic, no GL in the test, and the same rays as
  the renderer's remap. Back faces and the "hidden from nominal" test are not observable in a segmentation image.

**Results** (`scratchpad/t11d/measure_d.py`, `measure_view.py`):

| setting | (a)-(c) failing cases | (d) rays max | test |
|---|---|---|---|
| **new: +-2 mm, near 5 mm, module hidden** | **0 / 131** (open and closed) | 128 / 130 of 10800 | **pass** |
| +-4 mm, new render | 48 / 131 | 1225 | fails |
| **old: +-1 cm**, new render | **48 / 131** ((a) 16, (b) 32); (d) on 128 / 131 | 9950 | fails |
| old near 20.7 mm, nominal camera | (b) at nominal: 874 rays cut (with the module drawn) | — | fails |
| old near, +-2 mm | 131 / 131 fail (b) | — | fails |
| seed 0 pose (old jitter), new render | (d) 7520 rays | — | fails |

`test_old_setting_is_caught` asserts the old near plane at nominal, at least one old +-1 cm corner, and seed 0's pose
all fail.

## 4. Real vs sim gripper outline
**Real mask** (`scratchpad/t11d/real_mask.py`): green-box clean data (960x720) and its Task 14 resize
(`cartesian_480`, 480x360).
- Per unit, 40 episodes spread over the unit's grounded episodes, every 6th frame (14aafbf5 1357 frames, 35ed8c08
  1162).
- Stability = the share of frame pairs 0.6 s apart whose blurred grey changes by <= 12 levels. The rigid body stays,
  the scene moves.
- Real body = stable pixels (Otsu threshold) in components that reach the bottom 10 % of the lens circle, which drops
  plain walls and ceilings. This rule does not use the sim mask.
- A first attempt (stability around the mode over all frames, and per episode) did not separate body from background
  because of lighting changes; superseded.

**Sim mask** (`scratchpad/t11d/outline.py`): per-pixel KB8 rays at the nominal position with each unit's measured
mount.
- Geoms of body grip_r (housing + fixed thumb); the moving finger is hidden; the camera module is hidden; no near clip.
- Ignored: outside the lens circle (theta >= 86 deg) and wherever the moving finger can be (5 angle pairs, dilated
  15 px).

| unit | size | IoU at Otsu | at Otsu -0.1 / +0.1 | real-only px | sim-only px |
|---|---|---|---|---|---|
| 14aafbf5 | 960x720 | **0.917** (thr 0.41) | 0.83 / 0.67 | 3169 | 1593 |
| 14aafbf5 | 480x360 | **0.914** | 0.73 / 0.67 | 842 | 375 |
| 35ed8c08 | 960x720 | **0.907** (thr 0.38) | 0.78 / 0.60 | 6474 | 597 |
| 35ed8c08 | 480x360 | **0.907** | 0.40 / 0.61 | 1619 | 136 |

The IoU depends on the threshold, because stability decays gradually. At Otsu the outline matches.

**Where real and sim differ** (overlays `outline_masks/overlay_<unit>_{960,480}.png`; green = both, red = real only,
blue = sim only):
- **Sim only:** a 1-3 px band along the left housing edge (grip_shell_r 1528 px at 960; grip_soft_tip_r 50).
- **Real only:** a patch at the bottom-right corner (x 820-950, y 585-650 at 960). It is a stable real part with no
  sim geometry; it appears on both units, larger on 35ed8c08. This is a model-geometry difference (gripette-sim,
  read-only), so it is not fixed. See Concerns.
- **The bottom-left corner:** real white housing = sim grip_shell_r (green), in the new render.
  - The pre-11d render (`overlay_current_<unit>_480.png`, magenta = navy) has the same outline there. Its IoU is
    essentially unchanged (0.915 / 0.903), because the Orbbec belongs to the same body. But that region was drawn as
    the navy Orbbec: 1375 / 1815 navy px at 480x360 (14aafbf5 / 35ed8c08).

**Fix (simgen-side only, `embodiments/floating.py`):**
- `edit_spec` moves the camera's own module mesh (`arducam_fisheye`) to geom group 5, which the render does not draw.
  Physics and the clearance check ignore geom groups.
- `make_sim` sets the near plane to `WRIST_NEAR_M = 5 mm` (`model.vis.map.znear = 0.005 / extent`). That is below the
  closest housing surface over the whole jitter range (test (b)).
- The near plane changes nothing else: seed 0 nominal, old vs new, upper half max diff 1 level, mean 0.0; all changed
  pixels are in rows >= 574 (the gripper).
- gripette-sim, gripette-core and openarm_gripette_simu are not modified. `localize._occlusion_mask` (grounding)
  renders the raw floating scene with its own renderer and is unchanged; its gripper outline is the same either way.

## 5. Eye check pilot_v9 (seed0 0, 10 episodes, 2 workers)
Generate: 10/10 in 10 attempts, 41.0 s = 4.1 s/episode, 0 error lines, GPU memory 18 MiB before and after.
Conversion:
- resize OK;
- graspproj: exactly one close 10/10, median labelled close 44 %;
- chunkrel: 62 chunks, 3100 frames, 0 jumps, 0 rotation jumps;
- `check_dataset_videos.py`: all segments decode cleanly.
- 2947 frames, the same as v8. The looks are the same as v8 (unchanged streams).

Re-simulation 10/10 success. Lengths 8.0-12.5 s, max rotation step 2.8-4.6 deg/frame.

Colour (final frames vs real), unchanged in practice:

| source | sim - real mean RGB |
|---|---|
| green_box | +0.5 / -1.3 / -0.1 (v8: -0.7 / -2.2 / +0.4) |
| blue_box | -4.2 / -6.1 / -10.4 (v8: -4.2 / -5.9 / -9.2) |

`first_frames_v7_v8_v9.png`:
- The navy shape and patch are gone in all 10 episodes: ep00 (seed 0) shows the grey housing where v7 / v8 showed
  the Orbbec.
- The camera offset now differs from v8 by at most 8 mm, so the fingers sit slightly differently in the frame.
  Scene, look and motion are the same.

## Tests
- New `tests/test_wrist_view.py`:
  - `test_camera_never_sees_inside_the_gripper[open|closed]`;
  - `test_old_setting_is_caught`;
  - `test_camera_jitter_range`.
  - Together with test_floating and test_randomize: 25 passed (79 s). Ruff clean.
- Pool (the spec hash changed): `simgen style-pool TASK --workers 4` -> **156/163** (low distal 31/34). The
  style_pool.json diff is only the spec hash.
- Solve:

| seeds | result |
|---|---|
| seed0 1000 | **18/20** (1002, 1017 table_penetration, as before) |
| seed0 2000 | **20/20** |

- Full suite, once, sequential (on 6adb121): **245 passed, 2 xfailed, 1 failed** (15.3 min). The failure was
  `test_cam0_mount::test_randomization_camera_rotation`, which asserted the old task default `camera_jitter_m == 0.01`.
  The assert was updated to 0.002 (46ca2b6). test_cam0_mount.py was rerun: 13 passed. The full suite was not rerun
  after this test-only change.

## Artefacts
- Datasets: `/home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/sim_data/pilot_v9_eye10_raw` (+ `_480`,
  `_graspproj`, `_graspproj_chunkrel`), and `pilot_v9_eye10_raw_gen.json`.
- `/tmp/claude-1000/pilot_v9_eye10/`:
  - `ep00-09` mp4s, `contact_sheet.png`, `stats.json` / `stats.csv`;
  - `first_frames_v7_v8_v9.png` (all 10 episodes, v7 | v8 | v9);
  - `outline_real_vs_sim.png` (real stable body | v9 ep01 | overlay);
  - `outline_masks/` (overlays per unit and size, incl. `overlay_current_*` for the pre-11d render, `outline.json`);
  - `seed0_render/` (seed 0's first frame with / without jitter, old render and the fix).
- Scripts in
  `/tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/t11d/`:
  probe.py (+probe.json), ray_map.py (+rays/), render_seed0.py, diff_near.py, real_mask.py (+real/), outline.py,
  stab_q.py, measure_view.py (+measure_view.json), measure_d.py, theta_d.py, first_frames.py, outline_artefact.py.

## Concerns
1. **The bottom-left housing is darker in sim than in real.**
   - Mean grey over the sim body mask in the bottom-left corner: real (per-pixel mode) 165; v9 frames 0 range 55-96.
   - That shell surface faces away from the scene light, so only ambient light reaches it. The real housing near the
     lens looks bright.
   - Not changed: a brighter / emissive shell material is a look change that would also affect the lit white parts.
     It needs a ruling.
2. **Real-only body patch at the bottom-right corner** (about 3-6k px at 960x720). The real device has a stable part
   there that the gripette-sim model lacks. This is a model-geometry difference outside simgen's write scope.
3. **The outline IoU depends on the threshold** (0.60-0.92 over Otsu +-0.1). The stability measure has no hard edge;
   the Otsu value is reported as the main figure.
4. **Test (d) uses a 2 % share threshold** (measured: up to 1.2 % at +-2 mm, 70 % in the seed-0 cavity case). +-4 mm
   already fails, so a future larger jitter would need re-examination, not a looser threshold.
5. The near plane is set in `make_sim`, so every sim made by the floating embodiment renders with 5 mm. Replay does not
   render. `realism_build` uses make_sim for its preview / calibration renders: rebuilding the look assets would now see
   the housing as in generation. It was not rebuilt.

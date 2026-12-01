# Task 10a report: pose frame from the dataset rig (Orbbec dcam_left) + per-dataset RPi intrinsics

**Status: DONE_WITH_CONCERNS.** The frame and intrinsics fix is implemented, tested and committed. The red-cube data is regrounded in `dcam_left`. Two results need a controller decision:
- **replay-real on all 163 kept episodes drops from 111/163 (68%) to 55/163 (34%).** In `dcam_left` the real fingertips sit about 11 mm higher at the grasp than in `oak_l`. Penetration goes away and `not_lifted` goes up.
- **The vision drift is reduced but not gone.** Slope p50 goes from −0.166 to −0.075, but 8/19 episodes are still below −0.08 (mean −0.083). Both results point to the same open SLAM-scale question (see Concerns).

## What was implemented

- **`grabette_simgen/rig.py`** (new).
  - `Rig(pose_frame, scene_xml, intrinsics, source)` is a frozen dataclass; `intrinsics` is excluded from the hash.
  - `intrinsics` holds KB8 values at 1296×972 as `{width, height, fx, fy, cx, cy, k1..k4}`.
  - `Rig.camera(w, h)` returns a `KB8Camera` with `project` and `rays`, scaled like cv2.resize: `(c+0.5)s−0.5`.
  - `Rig.to_meta()` and `rig_from_meta(meta)`: the scene path is re-derived from `pose_frame`. A `None` meta means a pre-rig grounding, which is read as `oak_l`.
  - `default_rig()` = `dcam_left` + vendored intrinsics. It is used when there is no grounding.
  - `intrinsics_from_openicc()` reads the OpenICC format, with `fy = focal_length · aspect_ratio` (as grabette `check_calibration.py` and grabette-postprocess `_intrinsics.py` do).
- **`rig_for_dataset(raw_root_or_meta)`** accepts a metadata dict, a local raw root (per-episode dirs) or a hub repo id.
  - `depth_camera.model`: `gemini305` → `dcam_left`; `oakd`, missing or unknown → `oak_l`.
  - Intrinsics come from the recordings' own `rpi_camera_intrinsics.json` if they ship one, otherwise from the vendored file. `source` records which one was used.
  - It resolves once per dataset. A `ValueError` lists the groups (with device ids) if the episodes disagree on the pose frame or on the shipped intrinsics, or if only some episodes ship intrinsics.
- **Decision: the rig is read from the grounding meta** (`meta["rig"]`), not from a task-spec field.
  - `extract_grounding(..., rig=None)` resolves the rig from `raw_repo` (else uses `default_rig()`) and stores it.
  - `Grounding.rig` reads it back.
  - The CLI (`check`, `generate`, `solve`), `style_pool._sweep_one` and `replay._replay_one` build the embodiment with `get_embodiment(name, rig=grounding.rig)`. `get_embodiment` now forwards kwargs.
- **`gen_floating_scene.py`** (new) is adapted from `gen_grabette_grasp.py`.
  - `grabette_root` = the model's `dcam_left` site. The table, cube, lights, mocap, defaults, actuators and weld are spliced from the old `grabette_grasp.xml` template, so all physics tuning is unchanged.
  - Output: `grabette_simgen/assets/grabette_right_dcam_left/` with `grabette_grasp.xml`, 29 LFS meshes in `meshes/` (22 MB), the vendored `grabette_right.urdf` and `provenance.json`.
  - Source: grabette commit `14d0296dd680…` (branch aruco-cube-frame) `robot.xml` + LFS meshes. Its `robot.urdf` is byte-identical to grabette-slam-github `aruco_cube/data/urdf/grabette_right.urdf`, except the robot name.
  - **Proximal sign.** The new model closes `proximal` toward + (range [0, π/2], the real convention). The generator flips that hinge (axis and range negated → [−π/2, 0]). This keeps simgen's single sim convention: `writer.sim_grip_to_real` stays "negate proximal", and so do the floating limits, `OCCLUSION_PROXIMAL` and every `real_grip_to_sim` call site.
  - Pinned by `test_sim_proximal_sign_vs_urdf`: the URDF chain at `sim_grip_to_real(q)` equals the scene at `q`. `test_sim_grip_to_real_sign` is unchanged and still passes.
  - The old `oak_l` scene stays available as `rig.SCENES["oak_l"]` (openarm_gripette_simu, untouched).
- **Vendored intrinsics:** `assets/rpi_camera_intrinsics.json`, a verbatim copy of grabette `packages/grabette/config/rpi_camera_intrinsics.json` (last commit b4467e6, sha256 d37815ba…). Provenance is in `rpi_camera_intrinsics.provenance.json`.
- **`gripette_sim/camera.py`** (the allowed additive change).
  - `FisheyeCamera(render_scale=1, calib=None)` and `_build_fisheye_remap(w, h, calib=None)`.
  - With `calib`, the remap uses that KB8 calibration, and pixels whose rays are ≥ 90° off-axis map outside the image.
  - Default behaviour is unchanged: the default maps are bit-identical to HEAD's `camera.py` (checked by loading the HEAD file). The gripette-sim tests pass (12/12).
- **The floating embodiment (`FloatingGripette(rig=None)`) renders through the rig.**
  - `base_scene = rig.scene_xml`.
  - `make_sim` builds `Simulation.from_model` and then replaces `sim._fisheye` with `FisheyeCamera(calib=rig.intrinsics)` (same 1296×972 pinhole, so the renderer stays valid, size-checked). **`Simulation`'s signature is not changed.** The cost is a dependency on the private `_fisheye` attribute.
  - Records carry `meta["pose_frame"]`.
- **Frame-agnostic helpers (no aliases kept; tests updated).**
  - `frames`: `grasp_point_in_root` (now FK, not hard-coded constants), `fingertip_point_in_root`, `collision_points_in_root` and `mesh_points_in_root`, each with `scene_xml=None`.
  - `localize`: `wrist_camera_in_root(scene_xml)`; `project`, `pixel_rays`, `segment`, `localize_box`, `detect_frames`, `localize_episode` and `gripper_occlusion_mask` take `rig=None`. The `gripette_sim` constants are no longer imported.
  - `grounding.oak_poses_L` → `root_poses_L`.
  - `EpisodeRecord.T_world_oak` / `T_L_oak` → `T_world_root` / `T_L_root`.
  - `SceneState.scene_xml`; `runner.plan_episode(..., scene_xml)` gets it from `emb.rig`, so skills plan with the executing embodiment's gripper.
  - The writer writes root (= pose-frame) poses and puts `pose_frame` into `meta/simgen.json`.
  - `fingertip_crosscheck` now compares in the `thumb_tip` frame, which both models share (the openarm model has `oak_l`, not `dcam_left`). Result: 0.05 mm.
- **Re-anchoring is unchanged** (`reanchor`, R_ANCHOR). Only the root body changed. The table plane is fitted in the depth camera's frame, which is the pose frame, so the planes caches are reused as they are.
- **Retuned to the regrounded data.**
  - `skills.APPROACH_DIR_OBJ` and `PREGRASP_DIST` are re-derived from the same medoid (kept 146, clean 158). `GRASP_R_OBJ` and `GRASP_Q_REAL` are unchanged.
  - `floating.OPEN_RAMP_S` 0.4 → 0.6 s: the "open" ramp overshot the open limit by up to 17.5 mrad on the new plans. Seeds 0–5 by ramp:

| OPEN_RAMP_S | max overshoot (seeds 0–5) |
|---|---|
| 0.4 s, new scene | 17.5 mrad |
| 0.4 s, old oak_l scene | 18.3 mrad (so it is plan-driven, not scene-driven) |
| 0.6 s | ≤ 4.7 mrad |
| 0.8 s | 0 |

  - `PLACE_RELEASE_H` is kept, with a comment: the medoid release point is now 70.0 mm instead of 60.2 mm.
- Predicates, the 1 mm penetration threshold and the 0.8 replay gate are untouched. Vision stays disabled in task.yaml.

## Rig resolution (red cube)

- Hub `glannuzel/put-red-cube-in-green-box-raw` has 180 episodes, all `depth_camera.model = gemini305` ("Orbbec Gemini 305", `rotate_180_in_capture`) → **`dcam_left`**.

| Device | Episodes | Orbbec serial |
|---|---|---|
| grabette-35ed8c08 | 120 | CV27864000VS |
| grabette-14aafbf5 | 60 | CV27864000VA |

- **Every episode ships `rpi_camera_intrinsics.json`, and all 180 are identical.** They are also identical to the canonical grabette config file: OpenICC, f 512.34, aspect 0.99741, c (639.45, 495.86), k (−0.00363, −0.00634, −0.00502, 0.00226), reproj 0.32 px.
- So there is **no per-device difference**. But both devices carry the same generic file, not a per-device calibration; see Concerns.
- Rig source as stored in `meta["rig"]`: `recording: hub:…/rpi_camera_intrinsics.json (180 episodes, devices grabette-14aafbf5, grabette-35ed8c08, all identical)`.
- The local `raw/` is a LeRobot dataset, not per-episode dirs, so it is not a rig source. `simgen ground` resolves the rig from `--raw-repo`.

## Tests

- **New `tests/test_rig.py`, 20 tests:**
  - rig from a dict, from local dirs (vendored vs recording), mixed datasets rejected, meta round-trip, `test_rig_red_cube_is_gemini` (hub; skips offline)
  - `test_root_to_camera_matches_urdf`: t = (+27.0, −37.9, −1.7) mm, 20° about x; equals the URDF to 1e-4 m
  - `test_fingertips_unchanged_vs_old_model` (5 poses, 0.1 mm)
  - `test_sim_proximal_sign_vs_urdf` (5 poses)
  - `test_intrinsics_from_calibration`: vs `cv2.fisheye.projectPoints` within 0.5 px, at 1296×972 and 960×720, plus ray round-trip
  - FisheyeCamera default/calib
  - `test_sim_render_uses_rig_intrinsics` (≤ 3 px)
  - floating embodiment uses its rig
- **Updated tests:** renames, and `test_fingertip_point_in_root` now pins both scenes and their (−30.5, −2.45, +1.79) mm offset.
- **RED/GREEN.**
  - RED 1: collection failed with `ImportError: cannot import name 'rig'`.
  - RED 2: the substantive checks fail on the old pieces (`/tmp/claude-1000/task10a/red_evidence.py`).
    - The old scene's camera-in-root is (−3.5, −40.4, 0.1) mm, 30.7 mm away from the URDF's camera-in-dcam_left. The new scene matches to 0.0001 mm / 0.0004°.
    - The render test with the stale `gripette_sim` calibration fails: mask centroid (645.0, 429.5) vs projected (630.7, 416.3), 19.5 px.
    - The first full run, before regrounding, failed `test_fingertip_point_in_root` (dcam_left values) and `test_frame0_action_matches_real` (the CLI read the pre-rig grounding as oak_l while the default rig is dcam_left).
  - GREEN: test_rig 20/20.
- **Full simgen suite (final): 145 passed, 4 xfailed (test_real_vision_grounding, test_replay_roundtrip_synthetic, test_replay_real_rate, test_grasp_is_pinch), 0 failed (6 min 11 s).** gripette-sim: 12 passed. ruff (E4, E7, E9, F) on simgen + gripette-sim: clean.
- **`test_grasp_is_pinch` is marked `xfail(strict=False)`** (reason in the test). Seed 0 now draws a low-distal style (q_real 1.23, 0.02), with a distal contact at 18.4 mm > PINCH_TIP_R 15 mm.
  - Over seeds 0–11, low-distal styles give 17–21 mm and the main mode 5–11 mm. The old scene fails the same way, so this is the style draw, not the mesh.
  - Controller decision: keep it xfail, change the seed, or exclude low-distal styles.
- **`test_real_vision_grounding` stays a strict xfail and still fails.**
  - Vision 149/163 (91%, needs ≥ 80%): OK.
  - Spread p50 5.5 mm (needs ≤ 5 mm): FAIL.
  - |vision − fingertip| p50 20.9 / p90 38.2 mm.

## New grounding (dcam_left)

- Kept 163/177 (92%): 8 no_grasp, 4 release_before_grasp, 2 no_release. Same as before.
- Fingertip crosscheck 0.05 mm. `--task` is given, so `grasp_T_obj` and `object_pose_source` (fingertip) are recorded.

| p50 (p10–p90) | before (oak_l) | after (dcam_left) |
|---|---|---|
| object x / y (m) | 0.210 / −0.008 | 0.217 / −0.030 |
| target x / y (m) | 0.205 / 0.298 | 0.229 / 0.285 |
| approach elevation (°) | 41.0 | 35.8 |
| grasp point z (mm) | 16.5 (3–39) | 27 (18–50) |
| release point z (mm) | 57 | 68 |
| transit h (mm) | 118 | 131 |
| tilt, q, times, table_h0, yaw | — | unchanged |

- **Style pool: 124/163 kept (low distal 20/34).** Before: 127/163 (22/34). Computed with OPEN_RAMP_S 0.6; seeds 0–4, min-success 5.

## replay-real, all kept episodes (`--episodes all --workers 14`)

- **Before (HEAD code + old grounding, oak_l): 111/163 = 68%.**
  - 49 not_lifted, 3 failed:inside.
  - Sim penetration >1 mm: 48/163. tip_dz at grasp p50 23.5 mm.
  - CSV: `/tmp/claude-1000/task10a/replay_before.csv`.
- **After (dcam_left + rig intrinsics, final code): 55/163 = 34%: 106 not_lifted, 2 failed:inside; sim penetration >1 mm 7/163 (p90 0.00); tip_dz at grasp p50 34.4 mm, tip_dxy p50 41.9 mm, min tip-cube p50 13.2 mm.**
  - CSV: `/tmp/claude-1000/task10a/replay_after.csv`.
- In `dcam_left`, the real fingertip path sits higher above the cube at the grasp: tip_dz p50 23.5 → 34.4 mm, grounded grasp-point z p50 16.5 → 27 mm (cube centre 12.5 mm). The gripper no longer goes into the table, but the fingers often close above the cube.
- This is the same magnitude as the investigation's `z_p50` for dcam_left (27.3 mm), which falls to 18.4 mm at SLAM scale 1.15.

## Vision drift (Task 10b method, same 21 episodes)

Method: per-frame segment + localize_box over [g−2.0 s, g−0.3 s]; slope of detected xy against the wrist-camera xy motion; spread = sqrt(var x + var y). Script: `/tmp/claude-1000/task10a/measure_drift.py`. The before run reproduces the investigation exactly.

| | episodes / dets | slope p50 | slope mean | neg | < −0.08 | spread p50 / p90 |
|---|---|---|---|---|---|---|
| before (oak_l, stale KB8) | 21 / 600 | −0.166 | −0.218 | 21/21 | 20 | 9.5 / 15.5 mm |
| after (dcam_left, rig KB8) | 19 / 571 | **−0.075** | −0.083 | 12/19 | **8** | **5.5 / 10.1 mm** |

- Episodes 55 and 96 now have < 5 detections; the cube touches the larger occlusion region.
- **Open SLAM-scale question for the user.** About half of the drift remains (8/19 episodes < −0.08, e.g. ep 174 −0.60, 104 −0.17, 155 −0.17), and replay shows the fingertips about 10 mm too high.
  - The investigation's scale sweep on dcam_left: slope ≈ 0 at about ×1.15 (slope p50 −0.007), with z_p50 falling from 27 to 18 mm.
  - So a ~15% SLAM translation-scale error (this dataset predates the SLAM fps export fix) would explain both results.
  - Not corrected here, as instructed.

## Rendering outputs
- Check sheet: `/tmp/claude-1000/simgen_localize_check_v2.png`, episodes 0, 17, 35, 55 at the last detected frame.
  - The yellow vision outline (rig intrinsics) sits on the real cube.
  - The sim gripper (Gemini-era mesh) overlays the real one closely in the blend.
  - The cyan hold-point cube is 21–33 mm off. In ep 55 the cube touches the occlusion region: 1 detection.
- Replay videos (real | sim wrist | sim external): `/tmp/claude-1000/simgen_replay_v2/` episodes 0, 1, 4, 5 (ep 0, 1 SUCCESS; ep 4, 5 FAIL).

## Files changed
- New:
  - `grabette_simgen/rig.py`
  - `grabette_simgen/gen_floating_scene.py`
  - `grabette_simgen/assets/grabette_right_dcam_left/{grabette_grasp.xml, meshes/*.stl (29, LFS), grabette_right.urdf, provenance.json}`
  - `grabette_simgen/assets/rpi_camera_intrinsics{,.provenance}.json`
  - `tests/test_rig.py`
- Modified:
  - `frames.py`, `localize.py`, `grounding.py`, `replay.py`, `skills.py`, `runner.py`, `writer.py`, `episode.py`, `sampling.py` (docstrings), `cli.py`, `style_pool.py`
  - `embodiments/{floating,base,__init__}.py`
  - `tasks/red_cube_green_tray/{grounding.json, style_pool.json}` (regenerated)
  - tests: `test_floating`, `test_grounding`, `test_localize`, `test_replay`, `test_runner`, `test_skills`, `test_writer`
- Outside simgen, only `libs/gripette-sim/gripette_sim/camera.py` (additive `calib=`).

## Self-review
- The sign convention is deliberately kept as "sim proximal closes negative" by flipping the hinge in the generator. The alternative (sim = URDF = real, identity map) would have needed sign threading through about 8 call sites and constants. The flip is pinned against the URDF.
- The `_fisheye` swap relies on a private attribute of `Simulation`. It is guarded by a size check. A public `fisheye=`/`calib=` kwarg on `Simulation.from_model` would be cleaner if the controller allows it.
- `rig_for_dataset` on a hub id downloads 2×N small files (HF-cached). It runs once per `simgen ground`.
- A pre-rig grounding loads as `oak_l` (legacy). Tests and tools without a grounding use `dcam_left`.
- `grounding._episode` and `fingertip_crosscheck` lazily import `writer` (and so lerobot) for `real_grip_to_sim`.

## Concerns
1. **replay-real regression (68% → 34%).** This is the main decision. The frame is now what the data says (dcam_left), but the SLAM trajectory then puts the fingers about 10 mm high. Together with the remaining drift, this points to a ~15% SLAM scale error upstream (option A of the 10b report). The 0.8 replay gate fails either way.
2. **Intrinsics are not per-device.** Both devices ship the same generic calibration file (identical bytes to the repo default), not their own calibration.
3. **FOV coverage.** With the new calibration (equidistant, f 512 at 1296 px wide), the real image reaches about 95° at the corners and about 74–76° at mid-left and mid-right. The 130° pinhole render covers only up to about 65° vertically and 71° horizontally. **14.4% of the sim frame is black** at the borders and corners (visible on the check sheet); the real frame has content there.
   - Options: a wider pinhole fovy with render_scale 2 (4× render cost), or a two-pass render. That needs a fovy parameter in FisheyeCamera/scene. Not done.
4. `test_grasp_is_pinch` is xfail (non-strict). See Tests.
5. OPEN_RAMP_S changed 0.4 → 0.6 s, a behaviour change in data generation (slower release).
6. The hub `frames.json` still mislabels the poses as oak_l (upstream, not touched).

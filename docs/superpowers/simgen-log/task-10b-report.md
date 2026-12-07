# Task 10b report: vision-based object localization in grounding

**Status: NEEDS_CONTEXT. Nothing is committed.** The code is implemented and works on sim and on real images. But on real data the vision object pose does not match the SLAM trajectory. With vision poses, replay-real drops from 29/40 to **5/40**. The brief's real-data acceptance (median spread ≤ 5 mm) fails at 10 mm. I stopped before committing a regenerated `grounding.json` or `style_pool.json`. That would replace a 72% grounding with a 12% one, and it would give 10c an inconsistent `grasp_T_obj`. An operator decision is needed (options at the end).

## What is implemented (uncommitted, in the worktree)
- `grabette_simgen/localize.py` (new):
  - `wrist_camera_in_oak()`: `gripette_cam` from grabette_grasp.xml relative to `grabette_root`, × diag(1,−1,−1). This undoes MuJoCo's −z camera convention.
  - `project` / `pixel_rays`: KB8 calibration scaled to 960×720 with pixel-centre alignment: f·s, (c+0.5)·s−0.5.
  - `gripper_occlusion_mask()`: segmentation renders of the gripper geoms only, remapped through KB8, united over near-open finger angles (proximal 0/−0.15, distal 0/0.2), dilated 4 px. Wider sweeps (−0.6) blank the area in front of the fingers.
  - `segment`: circular HSV hue ±8 around the spec rgba, S≥120, V≥50. Then open 3×3 and close 5×5, take the largest CC, and fill holes (glare). Returns empty if the blob touches the occlusion region or the image border.
  - `localize_box`: see the deviation below.
  - `detect_frames`, `combine` (median, circular median of yaw mod 90, spread), `localize_episode`, and `decode_frames` (PyAV, window only).
- `spec.py`: optional `detect: {method: color}` on every object. This adds a `None` field, so every spec hash changes.
- `grounding.py`:
  - New: `grounded_object`, `vision_window` ([g−2.0 s, g−0.3 s]), `vision_detections` (process pool), `_set_object_pose`.
  - `extract_grounding(..., spec=None, workers=1)` writes `object_pose_source`, `object_pose_fingertip_L`, `object_detect_n`, `object_spread_xy`, `object_spread_yaw_deg` and `grasp_T_obj`.
  - The summary prints the vision count, spread p50/p90 and |vision − fingertip| p50/p90.
- `cli.py`: `simgen ground --task T --workers N`.
- `task.yaml`: `cube.detect: {method: color}`.
- Tests: `tests/test_localize.py` (4 tests) and 2 new tests in `tests/test_grounding.py`.

**Deviation from the brief, step 1 of `localize_box`.** Lifting the silhouette onto the top plane z = size_z alone also includes the visible side faces. That overestimates the box by roughly h·tan(view angle), about 25 mm at 45°. I instead lift the outline onto z = size_z and z = 0, intersect the two convex polygons (≈ the footprint), then apply minAreaRect. The ±30% size check and yaw mod 90 are as briefed.

## Tests (TDD)
- RED: `test_localize.py` failed at collection with ModuleNotFoundError. In `test_grounding.py`, 3 tests failed with `detect` "Extra inputs are not permitted".
- GREEN (sim):
  - `test_camera_extrinsics_roundtrip`: pass (≤ 3 px).
  - `test_localize_rejects_wrong_size`: pass.
  - `test_localize_sim_ground_truth`: pass, **19/20**. Seed 1 had only 2 frames free of the fingers.
  - The 16 grounding tests pass.
- **Sim ground-truth accuracy:** xy error p50 ≈ 0.8 mm, max 1.3 mm; yaw error ≤ 0.43°. The fitted side is 25.7 mm for a 25 mm cube.
- `test_real_vision_grounding`: **FAILS** on spread (see below).
- I did not run the full suite or ruff, since nothing is to be committed.

## Real data (`simgen ground --task … --workers 8`, scratch output /tmp/claude-1000/simgen10b/grounding_new.json)
- Vision succeeds on **155/163** episodes; the other 8 fall back to fingertip.
- Per-frame spread: xy p50 **10.0 mm** / p90 17.0 mm (brief: ≤ 5 mm). Yaw spread p50 4.6° / p90 12.2°.
- |vision − fingertip (grasp-frame angles)|: p50 **31.2 mm** / p90 63.0 mm.

### Diagnosis
1. **The image side is right.** `/tmp/claude-1000/simgen_localize_check.png` shows 4 real episodes at about k_hi. The yellow outline is the vision pose re-projected; it sits on the real cube. The cyan outline is the cube at the hold-angle fingertip point. Middle and right columns: sim render at the same pose, and a blend.
2. **The spread is a systematic drift, not noise.** In every episode the detected xy moves back by **17%** of the camera's SLAM motion (regression slope p50 −0.17, on 21 episodes, all negative). Ep 0: x goes 0.277 → 0.268 over 9 cm of approach. A pose/frame time shift of −6 to +6 frames does not remove it.
3. **The table plane or intrinsics explain at most about +7% of range.** The real fitted cube side is 27.5 mm (+10%) against 25.7 mm (+2.6%) in sim. A plane or focal error would scale the fitted size and the range together; the range excess vs the hold point is 25% (p50). The "spread minimisation" grid is not a fair criterion: raising the table shrinks every lever arm.
4. **Consequence: SLAM motion and image geometry disagree.** A cube measured in L before the grasp is 4.3 cm (p50) from where the SLAM-path fingers close on it at the hold angles. Detections nearest the grasp do not fix this: 28 mm with the last 3 frames, 21 mm when extrapolated to the grasp frame.
5. **Replay-real, the deciding metric** (40 evenly spaced episodes, same code, only the object pose changed):

   | object pose | success |
   |---|---|
   | fingertip, grasp-frame angles (current) | **29/40** |
   | vision | **5/40** |
   | fingertip, hold angles | 18/40 |

   (`/tmp/claude-1000/simgen10b/replay_variants.py`)

So the vision pose is likely the more correct position relative to the start/camera. But the replayed SLAM gripper path does not reach it, so for replay, and for `grasp_T_obj` = inv(T_L_obj) · T_L[g], it is worse. Note that `grasp_T_obj` from vision would carry the ~4 cm discrepancy straight into 10c.

## Options for the operator
- **A. Investigate the SLAM scale / pose-video alignment upstream.** The consistent −0.17 slope points to a ~15% SLAM translation scale error, or a resampling mismatch in the clean stage. This dataset predates the SLAM fps fix (memory note: frames were at ~28 fps labelled 50; raw RPi frame ≈ 1.67·i + 7). If fixed, vision would agree with the trajectory. Best long-term option, outside simgen.
- **B. Split the roles.** Use vision `object_pose_L` for scene sampling, i.e. the cube relative to the start pose, which is what generated data needs. Compute `grasp_T_obj` / the replay pose from the gripper at the grasp (fingertip at hold angles, or the grasp-frame fingertip that replays best). Replay stays at 72%.
- **C. Correct the trajectory with vision.** Fit a per-episode SLAM scale from the drift slope, then rescale the path. More complex and speculative.
- **D. Drop vision for now** and fix 10c's grasp pose with the fingertip/hold estimate.

## Files changed (uncommitted)
- `libs/grabette-simgen/grabette_simgen/localize.py` (new)
- `grabette_simgen/grounding.py`
- `grabette_simgen/spec.py`
- `grabette_simgen/cli.py`
- `grabette_simgen/tasks/red_cube_green_tray/task.yaml`
- `tests/test_localize.py` (new)
- `tests/test_grounding.py`

`grounding.json` and `style_pool.json` are unchanged, so the pool sha is still valid. The spec hash changed because of the `detect` field, which only produces a warning.

## Commit (controller ruling: commit disabled pending Task 10a)
Ruling: the dataset poses are in `dcam_left`, not `oak_l` (30.7 mm offset), and the sim's KB8 intrinsics are stale. Task 10a will fix both.

Changes made for this commit:
- `detect:` removed from the red-cube task.yaml.
- Tests enable `detect` on a spec copy.
- `test_real_vision_grounding` is now `xfail(strict=True, reason="pose frame oak_l vs dcam_left + stale KB8 intrinsics; re-enable after Task 10a")`.
- `TaskSpec.spec_hash` drops an unset `detect`. Without that, the new field changed every spec hash, which broke `test_committed_pool_matches_grounding`; existing hashes are now unchanged.
- grounding.json and style_pool.json are unchanged.

Commands and results:
```
uv run --project $WT --package grabette-simgen --extra test pytest $WT/libs/grabette-simgen/tests -q
126 passed, 3 xfailed, 1 warning in 212.63s
uv run --project $WT ruff check $WT/libs/grabette-simgen
All checks passed!
git commit -m "feat(simgen): vision object localizer (disabled by default pending frame/intrinsics fix)"
[feat/simgen 7a8f8a0] 6 files changed, 662 insertions(+), 5 deletions(-)
```
Committed: localize.py, test_localize.py, grounding.py, spec.py, cli.py, test_grounding.py. Not committed: `docs/superpowers/plans/2026-11-27-grabette-simgen.md`, which had an uncommitted change from someone else and is left as is.

## Self-review and concerns
- Pending under option B: `tests/test_skills.py::test_default_style_is_grounding_medoid` and `test_sampling` use `object_pose_L[2]` as the grasp-heading yaw. With vision yaw they need the heading yaw (`object_pose_fingertip_L[2]`).
- The strict xfail `test_replay_real_rate` would stay xfail under vision poses.
- `gripper_occlusion_mask` needs a GL context (MUJOCO_GL=egl headless). The EGL `Renderer.__del__` prints harmless errors at interpreter exit.
- I imported the private `gripette_sim.camera._kb8_inverse_theta` and `skills._half_height` rather than duplicate them.
- Diagnostic scripts are in /tmp/claude-1000/simgen10b/ (`analyze_spread.py`, `grid_spread.py`, `slope.py`, `vs_hold.py`, `err_dir.py`, `overlay.py`, `replay_variants.py`).

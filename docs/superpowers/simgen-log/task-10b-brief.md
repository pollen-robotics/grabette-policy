### Task 10b: Vision-based object localization in grounding (added after Task 10, user decision A)

**Why.** `replay-real` reached 68% (111/163). The diagnostics showed the gripper mesh and the table plane agree with reality, but the object pose was wrong. It was taken as the fingertip midpoint at grasp, which is off by about 2 cm. On flat grasps the real fingertip midpoint sits about 32 mm high, above the cube. The user chose to measure the object pose from the wrist image instead.

**Files:**
- Create: `grabette_simgen/localize.py`
- Modify: `grounding.py` (object pose source, per-episode `grasp_T_obj`), `spec.py` (an optional per-object `detect:` block)
- Test: `tests/test_localize.py`, `tests/test_grounding.py`

**Interfaces (produces):**
- `wrist_camera_in_oak() -> (4,4)`: the optical frame (OpenCV: +z forward, x right, y down) of the wrist camera relative to `grabette_root` (= oak_l). Read it from `grabette_grasp.xml`'s `gripette_cam`, and undo MuJoCo's camera −z convention (the 180° about x applied by `gen_grabette_grasp.py`).
- `pixel_rays(uv: (N,2)) -> (N,3)`: unit rays in the optical frame, using the KannalaBrandt8 calibration in `gripette_sim.camera` (the same as the real camera). The real dataset frames are 960×720, which is the 1296×972 calibration scaled ×0.7407 (4:3). Scale fx, fy, cx and cy accordingly.
- `segment(img_rgb, rgba) -> mask`: an HSV threshold around the spec object's colour. Ranges are module constants with a comment. Keep the largest connected component and reject blobs touching the gripper-occlusion region (the fixed image region where the Gripette fingers appear; derive it from a sim render with no objects).
- `localize_box(mask, T_L_cam, size) -> (x, y, yaw) | None`:
  1. Intersect the boundary-pixel rays with the plane z = `size_z` in L (the top face).
  2. Fit `cv2.minAreaRect` in that plane.
  3. Take the centre as xy and the angle as yaw modulo 90°.
  4. Return None when the fitted rectangle's side lengths are not within ±30% of the spec size, or when the blob is too small.
- `localize_episode(frames, T_L_oak_seq, spec_obj, k_lo, k_hi) -> (x, y, yaw, n_used) | None`:
  - Run `localize_box` on every frame in `[k_lo, k_hi]`, where `k_hi = grasp − 0.3 s` and `k_lo = max(0, grasp − 2.0 s)`.
  - Return the per-axis median of the valid detections (circular median for yaw mod 90°) when `n_used ≥ 3`.
- Grounding changes:
  - Each episode's `object_pose_L` comes from `localize_episode` when the object has a `detect:` block in the spec. Otherwise, or when localization fails, it falls back to the fingertip estimate.
  - Record `object_pose_source ∈ {"vision", "fingertip"}` and the detection spread (std of the per-frame detections).
  - Add `grasp_T_obj (4,4)`: the oak_l pose at the grasp frame expressed in the object frame. The object frame is centred at the box centre (z = size_z / 2), with yaw from vision.
  - The summary prints the vision success count and the spread p50/p90.
- Red-cube `task.yaml`: `cube: {..., detect: {method: color}}`. The tray keeps its release-based target pose; the tolerance is large.

**Steps:**
- [ ] **Step 1: Failing tests.**
  - `test_camera_extrinsics_roundtrip`: project the sim cube centre with the module's model and compare to where the cube appears in a sim render (`Simulation.render_camera`, 960×720). Expect agreement within 3 px.
  - `test_localize_sim_ground_truth`: 20 floating-embodiment sim scenes with no distractors. Render the wrist view from each episode's start pose plus 5 pre-grasp poses of the grounded skill, then localize. Expect xy error ≤ 5 mm and yaw error ≤ 8° (mod 90) on ≥ 18/20.
  - `test_localize_rejects_wrong_size`: a blob scaled ×2 returns None.
  - `test_real_vision_grounding` (skip if the data is absent):
    - ≥ 80% of kept episodes get a vision pose;
    - median detection spread ≤ 5 mm;
    - median |vision − fingertip| xy offset is reported. Assert it is between 0 and 40 mm, as a sanity bound only.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS. Re-run `simgen ground` on the red-cube data, commit the new `grounding.json`, and paste the summary into the commit message. Save a contact sheet of 6 real episodes: the real frame at `k_hi` with the detected cube outline re-projected, at `/tmp/claude-1000/simgen_localize_check.png`.
- [ ] **Step 5:** Commit `feat(simgen): vision-based object localization in grounding`.


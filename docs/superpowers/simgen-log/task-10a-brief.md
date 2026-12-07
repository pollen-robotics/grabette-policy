### Task 10a: Correct pose frame (Orbbec dcam_left) and per-dataset RPi intrinsics (added after the frame investigation, user "go")

**Why.** The investigation report is at `/tmp/claude-1000/frame_investigation/`, with its results in `results.json`. It found two problems:
- All red-cube episodes come from an Orbbec Gemini 305, and the exported poses are in the `dcam_left` optical frame (grabette-slam-github `aruco_cube/urdf_frames.py:3`). simgen instead assumes `oak_l` from the old OAK URDF. The offset is (−30.5, −2.45, +1.79) mm in oak_l axes, with no rotation.
- `gripette_sim/camera.py` hard-codes a stale KB8 calibration. The current calibration is `grabette/packages/grabette/config/rpi_camera_intrinsics.json`, with f 512.3, cx 639.5, cy 495.9 and near-zero distortion.

The user will fix the real-robot stack (gripette_core `CONTROL_FRAME`, retarget, arm servicer) themselves. **Do not modify gripette-core, openarm_gripette_simu or their scenes.**

**Files:**
- Create: `grabette_simgen/assets/grabette_<side>_<camera>/...`. This is simgen's own floating-gripper scene, generated from the new URDF.
- Create: `grabette_simgen/gen_floating_scene.py`. It is the generator, adapted from `openarm_gripette_simu/scenes/gen_grabette_grasp.py`.
- Create: `grabette_simgen/rig.py`, which owns the rig description (pose frame, intrinsics).
- Modify: `embodiments/floating.py`, `frames.py`, `localize.py`, `grounding.py`, `writer.py`, `replay.py`, `skills.py` (wherever "oak" frame names or the gripette_sim calibration are assumed).
- Additive change allowed in `gripette_sim/camera.py`: `FisheyeCamera(calib: dict | None = None)`. Default behaviour must be unchanged.
- Test: `tests/test_rig.py`, plus updates to the affected tests.

**Interfaces (produces):**
- `rig.Rig` dataclass: `pose_frame: Literal["dcam_left","oak_l"]`, `scene_xml: Path`, `intrinsics: dict` (KB8 at 1296×972), `source: str`.
- `rig.rig_for_dataset(raw_root_or_meta) -> Rig`:
  - Read the depth camera model from the dataset's `metadata.json` (`depth_camera.model`): `gemini305` → `dcam_left`; `oakd` or missing → `oak_l`.
  - Read the RPi intrinsics from the recording's own calibration file if the dataset ships one. Otherwise fall back to `grabette/packages/grabette/config/rpi_camera_intrinsics.json`, vendored into simgen with provenance.
  - Record which source was used.
- The floating scene is generated from the new URDF (grabette-slam-github `aruco_cube/data/urdf/grabette_right.urdf`), rooted at `dcam_left`. Copy the meshes it needs into simgen's assets. **The proximal joint sign is flipped in the new URDF**: new proximal = −old. Keep `writer.sim_grip_to_real` and `real_grip_to_sim` consistent with the real data convention (proximal positive = closing). Re-derive the sign map and pin it with the existing writer test. Keep the old oak_l scene path available for OAK datasets; regenerating it from the old URDF is fine.
- Recorded and written poses are the root body = the dataset's pose frame. `writer.py` must write poses in that frame. `frames.grasp_point_in_oak`, `fingertip_point_in_oak` and `localize.wrist_camera_in_oak` become frame-agnostic, relative to the rig's root (`..._in_root`). Keep the old names as deprecated aliases only if tests need them.
- The task spec gains an optional `rig:` field, or the rig is read from the grounding meta. Pick one and say which.

**Steps:**
- [ ] **Step 1: Failing tests.**
  - `test_rig_red_cube_is_gemini`: the red-cube dataset resolves to `dcam_left`.
  - `test_root_to_camera_matches_urdf`: the RPi camera relative to the root equals t ≈ (+27.0, −37.9, −1.7) mm with the 20° x tilt, within 0.1 mm.
  - `test_fingertips_unchanged_vs_old_model`: fingertips relative to `grip_r` are identical to the old model at the same physical finger pose.
  - `test_intrinsics_from_calibration`: projecting a known 3D point with the rig intrinsics matches OpenCV `cv2.fisheye.projectPoints` with the JSON parameters, to within 0.5 px.
  - `test_sim_render_uses_rig_intrinsics`: a sim-rendered cube lands at the pixel predicted by those intrinsics, to within 3 px.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS.
  - Then re-ground the red-cube data and regenerate `style_pool.json`. Re-run `replay-real` on all kept episodes and write the summary to the report.
  - Then re-run the Task 10b vision drift measurement (slope and spread) with the vision localizer, using the new frame and intrinsics, on the same 21 episodes. Report before and after.
  - If the drift slope stays below −0.08, report it as an open SLAM-scale question for the user. Do not correct it.
- [ ] **Step 5:** Commit `fix(simgen): pose frame from dataset rig (Orbbec dcam_left) and per-dataset RPi intrinsics`.


# Task 10a-mount report: per-unit cam0 mount rotation + camera pose noise in generation

**Status: DONE_WITH_CONCERNS.** Commit `36af735` on feat/simgen (not pushed).

## Headline (localize, Task 10a-fix2 metric, grounding before -> after)
Offset = vision - fingertip object xy; "fwd / left" = that offset in the gripper heading frame
(median; a constant camera bias shows up there). Script: /tmp/claude-1000/task10a-mount/localize_stats.py.

| device | vision | abs(v - f) p50 / p90 mm | median offset fwd / left mm | detection spread p50 / p90 mm |
|---|---|---|---|---|
| 14aafbf5 before | 53/53 | 12.4 / 28.5 | +5.9 / -9.1 | 5.8 / 8.8 |
| 14aafbf5 after | 53/53 | **7.0 / 21.6** | **+1.8 / -1.8** | **4.9 / 8.2** |
| 35ed8c08 before | 105/110 | 24.8 / 44.5 | +21.2 / -4.4 | 8.4 / 12.8 |
| 35ed8c08 after | 109/110 | **10.8 / 19.0** | **+1.3 / -8.5** | **5.4 / 8.6** |
| all (grounding summary) | 158 -> 162/163 | 20.8 / 42.6 -> **10.1 / 20.0** | | 7.7 / 11.5 -> **5.4 / 8.5** |

The 35ed8c08 forward bias (21 mm) is gone. A -8.5 mm lateral median remains on 35ed8c08
(IQR 7.6 mm), see Concerns.

## Convention check
- Helper formula = the 10a-cam0 `SimCam.set_mount`: `R_body_mjcam' = R_body_mjcam @ F @ Rot(r) @ F`,
  F = diag(1,-1,-1); rotvec in the nominal optical frame; true = nominal @ Rot(r).
- 35ed8c08 asset value reproduced: Rot(14aafbf5) @ Rot(real-vs-real) = [-3.992, -0.057, -1.032].
- Re-render chamfer with the production helper (`/tmp/claude-1000/task10a-mount/chamfer_check.py`,
  c0_fit2 method: body outline r < 400 px vs real persistent edges):
  14aafbf5 4.07 -> **0.13 px** (results.txt: 4.07 -> 0.20); 35ed8c08 6.23 -> 1.06 px
  (that value is the composed one, not the direct-fit optimum 0.59).
- Render test: sphere on the ray of a pixel (cx+200, cy-40) for the 35ed8c08 mount lands within
  1 px with that mount (probe: 0.65 px); with the nominal mount it is 12-35 px away (asserted).

## Implementation
- `assets/cam0_mounts.json` (new): `_doc` with the convention; 14aafbf5 [-0.47, -2.07, -0.75],
  35ed8c08 [-3.99, -0.06, -1.03], provenance citing Task 10a-cam0, 2026-11-28, results.txt, the report.
- `rig.py`: `Rig.cam0_mount_rotvec_deg` (dict, hash=False), `Rig.cam0_mount(device_id)` (unknown ->
  (0,0,0) + one warning per device), `cam0_mounts()`, `make_rig(..., cam0_mount_rotvec_deg=None)` loads
  the asset when None (so `rig_for_dataset` and `default_rig` carry them), `to_meta` stores them,
  `rig_from_meta` reads them back (missing key -> {}; `rig_from_meta(None)` -> {}).
- `frames.py`: `apply_cam0_mount(model, rotvec_deg, camera="gripette_cam")` (the one helper; edits
  `cam_quat`, relative to the current orientation, apply once per compiled model), `mount_rotation`.
- `localize.py`: `wrist_camera_in_root(scene_xml, mount_deg)` = cached nominal @ Rot(mount);
  `gripper_occlusion_mask` / `_occlusion_mask(rig, mount)` render from an own model copy with the mount;
  `segment`, `detect_frames`, `localize_episode` take `mount_deg`.
- `grounding.py`: vision jobs carry `rig.cam0_mount(e["device_id"])` (5-tuple jobs), passed to
  `detect_frames`.
- Replay / kinematic rendering: `SceneSample.cam0_mount_deg` (None = nominal), filled by
  `replay.scene_from_episode(spec, e, rig)` (replay passes `grounding.rig`), applied by
  `scene.build_scene` right after compile. No randomization in replay -> no jitter.
- Generation: `RandomizeSpec.camera_rot_jitter_deg` (default 0, popped from `spec_hash` when 0 so other
  specs keep their hash); `sample_randomization(..., mounts=())` draws a unit mount uniformly (nominal
  if none) + U(-j, j) per axis, LAST (scene/lights/distractors draws unchanged), recorded in
  `RandomizationSample.camera_rot_deg`; `apply_to_model` applies it. `runner.rig_mounts(rig)` feeds the
  embodiment rig's mounts (run_episode, `simgen check`).
- task.yaml: `camera_rot_jitter_deg: 1.0`; `camera_jitter_m` stays 0.01 (> 0).
- `skills.py`: default-style constants re-derived (same medoid, episode 155; its vision yaw moved
  -27.8 -> -26.1 deg, so GRASP_R_OBJ / APPROACH_DIR_OBJ turn 1.7 deg about z; q and pre-grasp unchanged),
  as test_skills pins them to the grounding.

## Data regenerated
- `simgen ground <clean> --raw-repo glannuzel/put-red-cube-in-green-box-raw --orig-root <raw>
  --out tasks/red_cube_green_tray/grounding.json --task tasks/red_cube_green_tray --workers 8`:
  kept 163/177 (same exclusions), crosscheck 0.05 mm, vision 162/163, spread p50 5.4 / p90 8.5 mm,
  abs(vision - fingertip) p50 10.1 / p90 20.0 mm. Meta rig now carries the mounts.
  Previous file kept at /tmp/claude-1000/task10a-mount/grounding_before.json.
- `simgen style-pool tasks/red_cube_green_tray --seeds 5 --min-success 5 --workers 8`: kept 120/163
  (low distal 13/34), new grounding sha and spec hash recorded.

## Verification artefacts (/tmp/claude-1000/task10a-mount/)
localize_stats.py, chamfer_check.py, kinematic_blend_mount.py (copy of the template; scene with the
episode's mount, label shows it), kinematic_ep0.mp4 (14aafbf5), kinematic_ep130.mp4 (35ed8c08),
kinematic_ep0.png / kinematic_ep130.png (frame n/3). Body edges sit on the real gripper in both.

## Tests
- New `tests/test_cam0_mount.py` (11 tests): asset values + provenance; rig lookup, unknown device ->
  nominal with exactly one warning; meta roundtrip and old meta without the key; math (3 rotvecs:
  `wrist_camera_in_root` == nominal @ Rot(r) at 1e-9, MjModel cam_xmat after the helper matches, no
  translation); render (sphere test above); randomization (same rng -> same rotvec, within 1 deg of
  exactly one unit mount, both units drawn, no mounts -> around nominal, no jitter -> a unit mount);
  apply_to_model == helper; replay scene carries the episode device's mount and build_scene applies it
  exactly (no jitter, rand None); run_episode records `camera_rot_deg`.
- Updated: test_grounding (5-tuple vision jobs, mount comes from `rig.cam0_mount(device_id)`);
  test_localize / test_runner (`sample_randomization` gets the rig mounts, as run_episode).
- Markers:
  - `test_replay_roundtrip_synthetic`: strict xfail XPASSed (seed 0 draws another style), marker removed
    with a comment, as in 10a-fix; the grasp-frame bias is not fixed.
  - `test_solve_grounded[2000]`: **new strict xfail**, 17/20 (3 not_lifted). Diagnosis
    (`/tmp/claude-1000/task10a-mount/diag_solve.py`): with the new grounding and the OLD rng stream
    (no mount draw) it is 18/20 (2 not_lifted). So the regrounding costs ~2 seeds and the mount draw,
    which shifts the later style draw, costs one more. Physics does not depend on the camera. The
    threshold is not loosened.
  - `test_real_vision_grounding` still xfails (spread p50 5.4 mm > 5, was 7.7); its reason text still
    says 7.7.
- Full suite: 167 passed, 4 xfailed (replay_real_rate, solve_grounded[1000], solve_grounded[2000],
  real_vision_grounding). This is the full run (166 passed, 2 failed before the marker changes) plus a
  re-run of test_replay.py and test_sampling.py after them (16 passed, 3 xfailed). ruff (E4, E7, E9, F)
  is clean.

## Concerns
1. **New strict xfail on `test_solve_grounded[2000]`** (17/20, all not_lifted; 18/20 without the
   stream shift). This is borderline on the 18/20 threshold, and the failures are grasp misses with the
   new vision object poses, not a camera effect. The controller should decide whether that marker is
   acceptable or whether the failing styles need a look.
2. 35ed8c08 keeps a -8.5 mm lateral median offset (vision vs fingertip). The forward bias is gone. It
   may come from the weak ry/rz direction of the absolute sim fit, from the composed value, or from the
   fingertip reference itself.
3. Mounts are loaded by `make_rig` whenever none are given, so `default_rig()` and every dataset rig
   carry them. Generation without a grounding also draws from the two red-cube units. Old groundings
   (meta without the key) get no mounts.
4. The rotation jitter is added to the drawn unit mount as rotvecs (base + U(-1, 1) deg). For a few
   degrees this is the same as composing them to within ~0.01 deg. It matches the brief's "jitter is
   added".
5. Generated episodes have no device: regrounding sim data (`test_replay` roundtrip) logs one "no
   measured cam0 mount for device None" warning and uses the nominal mount. Their real mount is in
   `meta.randomization.camera_rot_deg`.
6. replay-real was not re-run. Replay physics does not depend on the camera, only on the new grounded
   object poses.

## Fix round 1 (commit `6ae3556`, base 36af735)
1. **Independent mount stream.** `sample_randomization` now draws the unit mount and the rotation jitter
   from `rng.spawn(1)[0]`. The child is derived from the parent's seed sequence and is deterministic.
   It does not advance the parent stream. The draw is skipped when there are no mounts and
   `camera_rot_jitter_deg == 0`. New test `test_camera_rotation_leaves_parent_stream_unchanged`
   (20 seeds) compares mounts + 1 deg jitter against no mounts + 0 jitter (= the pre-36af735 path):
   every other sampled field is identical, and the parent's next 8 draws are identical. Concern 4
   above (stream shift) no longer applies. The style pool does not depend on this: its sweep
   overrides the style, and the scene and randomization draws were already unchanged.
2. **test_solve_grounded**, re-measured (`/tmp/claude-1000/task10a-mount/diag_solve.py`):
   - [2000]: **18/20**, so its strict xfail is removed. Failures: 2002 not_lifted (style ep 0,
     q [0.946, 0.586]) and 2007 not_lifted (style ep 37, q [1.224, -0.01]). The rng stream is the
     same as before 36af735, so the 2 losses come from the regrounding alone.
   - [1000]: 16/20; its strict xfail stays. Failures: 1002 table_penetration (style ep 13),
     1004 not_lifted (ep 17), 1005 not_lifted (ep 33), 1017 table_penetration (ep 14).
3. **Double mount guarded.** `scene.build_scene` raises ValueError if `scene.cam0_mount_deg` and a
   non-zero `rand.camera_rot_deg` are both set. Comment added at `apply_to_model`. New test
   `test_build_scene_rejects_both_mounts`. The `test_real_vision_grounding` reason now says 5.4 mm.
4. **Full suite: 170 passed, 3 xfailed** (real_vision_grounding, replay_real_rate,
   solve_grounded[1000]). `test_replay_roundtrip_synthetic` still passes (no marker). ruff is clean.

Remaining concerns: the 35ed8c08 lateral offset (-8.5 mm); the mounts loaded by default in
`make_rig`; device-less sim episodes using the nominal mount.

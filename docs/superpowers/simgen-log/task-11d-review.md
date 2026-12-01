# Task 11d review (fd1d91d..46ca2b6)

## Spec verdict
1. Cause confirmed (seed 0 offset, distribution 0-199, renders with/without jitter): ✅ (numbers consistent; second cause, near plane, found and shown)
2. Jitter 2 mm per axis uniform, rotation 1 deg and mounts kept: ✅ (same `rng.uniform` call, streams unchanged; `task.yaml` 0.002)
3. Interior check test, fails on old setting: ✅ (with Minor caveats on (d))
4. Real vs sim outline, navy part identified, fix: ✅ (IoU 0.907-0.917 at Otsu; Orbbec is correct geometry behind the housing; fix = hide module + near plane; real-only patch reported, out of scope)
5. Eye check v9: ✅ per report (artefacts not verified from the diff)

## Quality verdict
Good. Minimal, commented, deterministic, no gate loosened. The 2 % threshold is semi-fitted (see Minor 1).

## Answers to the review questions
- **Group 5 for `arducam_fisheye`:** no effect on physics, collisions, the table-penetration check or clearance. `runner._gripper_mesh_verts` (runner.py:55-64) and `frames._gripper_points_in_root` (frames.py:204-218) iterate all mesh geoms of the gripper bodies by body id, and the latter filters by `contype`, never by `geom_group`. So the module's vertices stay in the lowest-vertex check, and its geom is a "visual"-class geom (contype 0) that does not collide. Intended: only the render drops it. Confirmed by grep: no `geom_group` use elsewhere in grabette_simgen.
- **5 mm near plane:** nothing legitimate lies within 5 mm of the lens. The closest gripper surface is 11.8 mm away (nominal), and the cube or tray cannot get closer than the fingers. Depth precision is not a concern at 5 mm. For `realism_build`, the report's concern 5 is real but low-risk. The bottom-left housing now renders instead of being cut, so look assets that were fitted on renders (vignette/tone gain) could shift slightly. The colour stats vs real moved by about 1 level (green_box), so a rebuild is not required, but it is worth noting for the next realism rebuild.
- **Interior test:** meaningful. It uses exact mj_multiRay geometry, and (a)/(b) are mechanistic. It fails on the old setting in three ways (old near plane at nominal, 48/131 old-jitter corners, seed 0 pose), and `test_old_setting_is_caught` asserts all three. The 2 % in (d) is reasoned (the parallax sliver measured 1.2 % max at +-2 mm vs 70 % behind a wall) but is a fitted threshold chosen within that gap, not derived. Acceptable: the gap is large, and the report says to re-examine rather than loosen.
- **`test_cam0_mount` assertion:** legitimate. Only the pinned default changed (0.01 -> 0.002), matching the intended new default; the 1.0 deg rotation assert and all the mount/determinism checks are untouched. Not weakened, and `test_camera_jitter_range` pins the value independently.

## Findings
### Important
- none.

### Minor
1. `tests/test_wrist_view.py:200-204` the comments disagree with the report: the comment says "up to ~1 %" and "seed 0: 57 %", while the report gives 1.2 % (128/10800) and 70 % (7520/10800). Fix the numbers in the comment. The threshold MAX_NEW_SHARE = 0.02 leaves a 1.7x margin on 1.2 %, so it is tight but not loosened.
2. `tests/test_wrist_view.py:324` seed 0's pose is hardcoded in a test; if mounts or the rig change, it silently stops representing seed 0. A comment states the origin; acceptable.
3. `tests/test_wrist_view.py:220` the near-plane cut uses a per-ray cube-face approximation (`face`), a reasonable model of MuJoCo's cubemap render in this embodiment; it is not checked against an actual render.
4. `embodiments/floating.py:143` `make_sim` mutates `model.vis.map.znear` on the caller's model (a side effect on the argument); fine here, as the model is per-episode.
5. The full suite was not rerun after 46ca2b6 (test-only assertion change; test_cam0_mount rerun: 13 passed). Acceptable.

## ⚠️ Cannot verify from diff
- The v9 eye-check artefacts (contact sheet, overlays, first-frame comparisons), the IoU numbers and the real-mask method (scripts live in the scratchpad, not in the diff).
- That the renderer really draws only groups 0-2 (mjvOption default); the test assumes `DRAWN`, and the eye check is what supports it. I did not run a render.
- The pool 156/163 and solve 18/20, 20/20 results, and the full-suite 245 passed / 1 failed (fixed) figures.
- The darker bottom-left housing vs real (concern 1) and the real-only bottom-right patch (concern 2) need a user ruling / gripette-sim change.
- I did not run any tests.

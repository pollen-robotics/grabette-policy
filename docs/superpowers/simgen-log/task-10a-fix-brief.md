# Task 10a-fix: per-device pose-origin offset

## Why
Commit 9c34e75 moved simgen's pose frame to the Orbbec `dcam_left` taken from the new URDF. Replay-real then fell from 68% to 34%: the real fingertips end up about 11 mm too high at the grasp. A data fit (/tmp/claude-1000/frame_fit/, see fit_results.json and fit.py) shows the SLAM scale is fine (s = 0.99 ± 0.02). The SLAM pose origin is offset from the URDF dcam_left by a constant t_off, expressed in the dcam_left optical frame (OpenCV: x right, y down, z forward). The real pose origin is at x_D − t_off, following the fit model x_L = T_L0·(R_rel·(x_D − t_off) + s·t_rel).

Fitted t_off (mm), t_off-only fit:
- global: (12.9, −19.4, −0.9)
- device 35ed8c08: (10, −24, 0)
- device 14aafbf5: (17, −12, −2)

Read fit_results.json for the exact per-device values and use those, not the rounded ones above. Before encoding anything, check the sign convention against fit.py.

## Requirements
1. **Rig field.** Add `pose_origin_offset_m: (3,) float` to the rig, in the dcam_left optical frame. Look it up per device id from the recording metadata, in a small vendored table (JSON/YAML next to the rig code) holding the two devices above. Unknown devices fall back to (0,0,0) with a warning.
   - Document in the table that the values are a data fit (frame_fit, 2026-11-27, 66 episodes, ±2 mm), to be replaced once the URDF/CAD is corrected.
   - Store the offset in the grounding meta, like the rig.
2. **Apply it consistently in all three places:**
   - grounding: the pose → gripper/camera transform;
   - the floating embodiment: the camera/root placement relative to the pose frame;
   - the writer: output poses must stay in the dataset's own pose frame, and simgen→dataset→simgen must round-trip within 1e-9.

   A single transform helper in frames.py/rig is preferred over three ad-hoc offsets.
3. **Tests.** RED first:
   - A unit test: the offset is applied with the same sign as fit.py. Use a synthetic pose; the fingertip moves by R·(−t_off).
   - The writer round-trip test.
   - A real-data test: the grasp fingertip-height p50 over the kept episodes lies in [−8, +5] mm. Fit result: −3.1.
4. **Regenerate and re-measure:**
   - Re-ground and regenerate the style pool with the existing CLI commands.
   - Run `simgen replay-real --episodes all` with `--workers 8`, not more: the user's machine is shared.
   - Re-measure vision drift on the same 21 episodes with /tmp/claude-1000/task10a/measure_drift.py.
5. **If the drift slope p50 is above −0.04 and spread p50 is at most 5 mm:** remove the strict xfail on `test_real_vision_grounding` and add `detect:` to task.yaml, as Task 10b intended. Otherwise leave both alone and report the numbers.
6. **Pinch test.** Re-check the `test_grasp_is_pinch` xfail added in 9c34e75. Remove the xfail if it passes now.
7. **Outputs:**
   - Re-render /tmp/claude-1000/simgen_localize_check_v3.png using /tmp/claude-1000/task10a/check_sheet_v2.py.
   - Render /tmp/claude-1000/simgen_replay_v3/ for episodes 0, 1, 4 and 5 using /tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/replay_video.py.

## Out of scope
- Finger timing, track mode and actuator tuning: that is Task 10c.
- The black-corner FOV issue: note it, don't fix it.
- Do not modify gripette-core or openarm_gripette_simu.
- Do not loosen predicates, the 1 mm penetration threshold, or the 0.8 replay gate.

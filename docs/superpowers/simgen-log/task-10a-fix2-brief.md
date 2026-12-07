# Task 10a-fix2: measured rig geometry + cam0 time offset (replaces per-device fit)

## Why
A ChArUco hand-eye measurement on Grabette 6867809a gives the following. Everything is in /tmp/claude-1000/handeye/: handeye_results.txt/json, stereo_results.txt/json and the scripts handeye.py, stereo.py, run_he.py.

1. **The SLAM pose origin is the Orbbec's other imager.** The SLAM pose frame P equals the dcam_left IMAGE frame within about 2 mm and 0.2°. But the measured T_P←rpi differs from the URDF's T_dcam_left←rpi, with the s=1 joint fit, "fit2 convention" line:
   - dR = [1.16, 0.59, 0.87] deg
   - t = [18.4, −3.0, −13.5] mm

   The x part equals the Gemini 305 baseline (18.16 mm): the stream named dcam_left is physically the URDF's dcam_right, probably swapped by the 180° capture rotation. The s-free variant is dR [0.95, 0.62, 0.89], t [17.8, 0.2, −9.2]. Use the **s=1** values (SLAM scale is 0.98–0.99; leave scale at 1).
2. **cam0 time offset.** The RPi fisheye `frame_timestamps` are offset from the SLAM/dcam host clock by +52 and +66 ms in the two clips, as defined by the handeye.py "B dt" step. Read the script for the sign convention.

   The clean dataset picks cam0 frames by these timestamps. So in simgen, vision localization (which pairs the cam0 image k with pose k) uses a pose from the wrong instant.

Commit 98cf180 has a per-device translation-only data fit, `assets/pose_origin_offsets.json`. A later rotation+translation fit (/tmp/claude-1000/frame_fit/v2/) gave rotations of opposite sign to this measurement, so those fits were most likely absorbing the time offset. They are now superseded.

## Requirements
1. **Replace the per-device table with one measured rig correction** (dR, t), in the same frames.py helper and the same convention as 98cf180. Write fit2 convention values into a vendored asset with provenance: "ChArUco hand-eye, grabette-6867809a, 2026-11-28, s=1 joint; dcam_left/right swap suspected; replace when URDF fixed".
   - Check the sign and convention against /tmp/claude-1000/frame_fit/v2/fit2.py and handeye.py with a unit test. The test applies the correction to the URDF T_dcam←rpi and recovers the measured X = T_P←rpi: rotvec [−18.83, 0.43, 0.97] deg, t [9.2, −34.5, 10.8] mm, within 0.05° / 0.1 mm.
   - Delete per-device lookups unless step 3 shows that per-device residuals remain.
2. **Add `cam0_time_offset_s` to the rig.** Vision localization must pair each cam0 frame with the pose interpolated at the corrected time.
   - Default: measure it on the red-cube data. Pick the dt in [−0.12, +0.12] s, step 0.01 s, that minimizes the vision-drift slope and spread over the 21 drift episodes (/tmp/claude-1000/task10a-fix/ has the adapted drift scripts).
   - Report the curve. Check it agrees in sign and roughly in size with +52 to +66 ms; if it disagrees, report and use the data value.
   - Store the value in the rig and in the grounding meta.
3. **Residual check.** With 1 and 2 fixed, re-run the v2 fit (/tmp/claude-1000/frame_fit/v2/fit2.py, adapted) with t-only per device, to quantify what per-device residual is left. Do not apply it unless it is above 5 mm or 1°; just report it.
4. **Regenerate and re-measure:**
   - Re-ground and regenerate the style pool.
   - Run `replay-real --episodes all --workers 8`.
   - Measure vision drift on the 21 episodes.
   - Count penetration, same definitions as the 98cf180 report: start-pose > 1 mm, any-frame > 1 mm.
   - Fingertip grasp height p50.
   - `test_solve_grounded`: the strict xfail from 98cf180 should be removable if start-pose penetration is back to ≤ 2/163.
   - Update test markers honestly: remove xfails that now pass and explain the change in a comment.
5. **Gripper timing check, report only, no fix (that is Task 10c).** Using the replay with the new cam0 offset, check whether real gripper angle events (close and open onsets from observation.state) look late against the cam0 video, by eye on the 4 replay videos and numerically if you can. The user saw late opening and closing; we need to know how much of it is this time offset.
6. **Outputs:**
   - /tmp/claude-1000/simgen_localize_check_v4.png
   - /tmp/claude-1000/simgen_replay_v4/ (episodes 0, 1, 4, 5)

## Out of scope
- Actuator tuning and track mode.
- The FOV black corners.
- Do not modify gripette-core, openarm_gripette_simu or grabette-postprocess.
- Do not loosen predicates, the 1 mm threshold, or the 0.8 gate.

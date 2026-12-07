### Task 10c: Skill and replay use grasp_T_obj and real finger timing (user decision A+C)

**Files:**
- Modify: `skills.py`, `sampling.py` (`sample_style`), `replay.py`, `embodiments/floating.py`, `style_pool.py` (regenerate the pool)
- Test: `tests/test_skills.py`, `tests/test_replay.py`, `tests/test_sampling.py`

**Interfaces (produces):**
- `SkillStyle` gains:
  - `grasp_T_obj (4,4)`, which replaces the fingertip-midpoint pinning in `_grasp`. The grasp pose is `T_L_obj(sampled cube, with the box 90° snap) · grasp_T_obj`.
  - `grip_traj_real: (M,3)`: rows of (t relative to the grasp frame, proximal, distal), taken from the drawn demo over `[closing onset − 0.2 s, grasp + 0.6 s]`. The closing onset is the last frame before grasp where proximal is within 5% of its pre-grasp minimum.
  - The approach and the pregrasp keep using the demo's own approach path relative to the object: the last 0.5 s before grasp, expressed in the object frame.
- **Finger command (decision C).** The floating embodiment gains a `"track"` grip mode. It commands the real→sim mapped angles from `grip_traj_real`, interpolated at the waypoint times, through the existing torque-capped position actuators, with no ramp. Skills use `"track"` around the grasp. `replay_plan` commands each real frame's own proximal/distal (real→sim) for the whole episode.
- `default_style()` comes from the medoid episode again, now including `grasp_T_obj` and `grip_traj_real`.
- Regenerate `style_pool.json` with `simgen style-pool`.

**Steps:**
- [ ] **Step 1: Failing tests.**
  - `test_grasp_pose_reproduces_demo`: for 10 grounded episodes, the skill's grasp pose with that episode's own style and scene equals the real oak_l grasp pose (from the clean data) within 1 mm / 0.5°.
  - `test_track_mode_follows_traj`: free fingers (no object) follow a commanded `grip_traj_real` within 0.05 rad.
  - `test_replay_real_rate`: remove the `xfail` marker. 20 evenly spaced episodes give ≥ 0.8.
  - `test_replay_roundtrip_synthetic`: remove the `xfail` marker. It must pass.
  - `test_solve_grounded` (seed0 2000 and 1000): ≥ 18/20, with ≤ 1 mm all-geometry table penetration.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement. Do not loosen predicates, the 1 mm threshold or the 0.8 gate. If replay stays below 0.8, **stop and report**, with the Task 10 diagnostics re-run.
- [ ] **Step 4:** Run the tests. Expected: PASS. Run `simgen replay-real` on all kept episodes and record the summary. Re-render `/tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/replay_video.py` into `/tmp/claude-1000/simgen_replay_v2` (episodes 0 1 4 5), and `demo_video.py` into `/tmp/claude-1000/simgen_demo_v4`.
- [ ] **Step 5:** Commit `feat(simgen): skill and replay reproduce demo grasp pose and finger timing`.

## Controller amendments (2026-11-28, supersede the text above where they conflict)
Since this task was written, Tasks 10a / 10a-fix / 10a-fix2 / 10a-mount landed (HEAD 6ae3556):
- The pose frame is now the rig's `dcam_left` (not oak_l), with the measured rig correction
  (`rig.pose_correction`) and the cam0 time offset (`rig.cam0_time_offset_s` = 0.06 s). Use
  `grounding.root_poses_L(actions, start_T_L, *rig.pose_correction)` for real poses. "Real oak_l grasp pose"
  in Step 1 means the real root pose from that function.
- Per-unit cam0 mount: replay scenes already carry it (`replay.scene_from_episode` -> `SceneSample.cam0_mount_deg`).
  Keep it.
- Vision localization is enabled; the grounding (`grounding.json`, regenerated in 10a-mount) has the vision
  object pose. Do not re-ground unless a change requires it.

Replay finger command, user decision (this session): **replay commands the real per-frame (proximal, distal)
angles plus ONE global actuator lag** (a single constant for the floating embodiment, measured once, e.g. by
cross-correlating commanded vs achieved sim finger angle on free fingers, or the lead time that best tracks;
document how). **No per-episode timing optimization** (it would make the 0.8 gate meaningless). The same
"track" mode and the same global lag are used by skills.

Also in scope:
1. **Typed replay failures and richer metrics.** `simgen replay-real` reports, per episode: outcome and a failure
   type (e.g. not_grasped / slipped / dropped_outside / inside_failed / table_penetration), plus
   timing-independent geometry metrics: cube position error at grasp (sim cube vs fingertip hold point) and
   min fingertip-to-cube distance during closing. Summary groups failures by type and by device.
2. **Remove the open ramp hack**: `OPEN_RAMP_S` back to 0.4 s (it was raised to 0.6 to mask timing
   overshoot; with "track" mode it should not be needed). If 0.4 measurably hurts, report numbers, do not
   silently keep 0.6.
3. **Grasp heading snap** (deferred from Task 9): the 90° box snap picks a heading ~90° off the demo for
   ~15/163 cube yaws > 45°. Choose the snap that is closest to the demo's grasp heading relative to the cube.
4. **fps assert** (deferred from Task 10): assert the clean dataset fps == embodiment FPS in replay (the
   red-cube dataset is ~30 fps; see the fps mislabel note in rig/grounding).
5. **Videos**: the replay video script now lives at
   /tmp/claude-1000/task10a-fix2/replay_video.py (copy it, do not edit it in place); a real/sim blend variant is
   /tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/replay_blend.py.
   Render episodes 0 1 4 5 17 35 130 160 into /tmp/claude-1000/simgen_replay_v5/ with the blend layout.
   demo_video.py into /tmp/claude-1000/simgen_demo_v4 as in Step 4.

Current xfails at HEAD 6ae3556: test_real_vision_grounding, test_replay_real_rate, test_solve_grounded[1000]
(16/20). test_replay_roundtrip_synthetic already passes (keep it passing). test_solve_grounded[2000] is 18/20
(at threshold, keep it passing). Goal: remove the replay_real_rate and solve_grounded[1000] xfails honestly;
real_vision_grounding may stay xfail (5.4 mm vs 5 mm bound, a pose residual issue out of scope).

If replay stays below 0.8 after this, STOP and report with the typed-failure breakdown; do not tune per episode.


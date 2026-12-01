# Task 10f report: warp the demo's hand path (B), min-jerk fallback (A), sequential close (b)

Status after fix round 3: **DONE**. Gates pass, the replay roundtrip failure is explained and fixed, and the full suite is green. See "Fix round 2" and "Fix round 3" at the end. Original status below: NEEDS_CONTEXT. The solve gate for 1000 is not met (17/20, needs >= 18). Two of the three failures are the known frame-0 start-pose penetrations, which no motion change can fix. The third is a grasp slip during the warped carry. I could not fix it without changing the design or loosening a gate. Everything else passes.

Commit: `d27674b` on feat/simgen (base 10410f1). Not pushed.

## What was built
- **skills.py**
  - New `DemoPath`: the style demo's root poses at 15 Hz plus its key frame times and its vision tray pose.
  - `_reach_warp`: the demo path from frame 0 to contact, re-anchored so its contact pose is the sim grasp. This is the demo path in the demo cube frame, attached to the sim cube. The start correction is applied fully through the idle (so the demo's own idle drift is kept), then fades with weight 1 - minjerk to 0 at the demo pre-grasp.
  - `_carry_warp`: the path from contact to the end, mapped from the demo tray frame onto the sim tray. The sim tray yaw is taken mod 90 deg, picking the representative closest to the demo's. The start correction fades to 0 at release. The retreat is rigid.
  - Corrections are a translation plus a scaled rotation vector.
  - Timing keeps the demo time stamps, scaled by the warped / demo length ratio clipped to [0.7, 1.5], with the segment-time floor on the chord.
  - Fallback A is the straight waypoints from before, each segment with quintic minimum-jerk timing, emitted every 1/15 s.
  - Sequential close: rest at the grasp, `PRE_CLOSE_PAUSE_S` 0.3 s with fingers open, then `OPEN_TO_ONSET_S` 0.4 s from open to the demo's onset angles, then the demo ramp onset → contact, then the demo squeeze (last `grip_traj_real` row) over `GRIP_SETTLE_S` 0.2 s, then the carry.
  - Release is sequential as before: rest, settle_s, open, grip_s, retreat.
- **sampling.py**: `nearest_styles` picks the k = 5 nearest pool demos using start→cube (3D), cube→tray (xy), and the cube / tray yaw relative to the start heading (wrapped by period, 0.1 m/rad). `sample_style(g, rng, scene, spec)`, `demo_path`, `episode_style(path=...)`.
- **runner.py**: `_style(g, rng, scene, spec)`.
- **grounding.py**: `Grounding.demo_paths` is read from the pool file.
- **style_pool.py**: `demo_paths()` writes 15 Hz paths with the key frames included. File size is 1.78 MB.
- **Removed**: Task 10e reach profiles, `profiled_move`, `progress_profiles`, `REACH_KNOTS`, `reach_motion_s` / `push_s` / `reach_rot` / `reach_trans`, and their tests. `reach_idle_s`, `approach_s`, `carry_s` and `retreat_s` are kept: the fallback still uses them as phase budgets.

## Decisions beyond the brief (please review)
1. **Clearance raise instead of strict fallback.** Warped samples are raised in z only, as the grasp already is, to keep the gripper `TABLE_CLEARANCE` above the table. A phase falls back only if it needs more than `WARP_MAX_RAISE` = 5 mm.
   - Why: the demo hand presses 1–4 mm lower just after contact. With a strict "any violation" rule, about 9% of carries would fall back for millimetre dips.
2. **Held cube kept off the table.** The held cube's corners are also kept ≥ 0 above the table during the carry. I read the design's "(table, tray walls with the held cube)" this way.
3. **Carry fallback criterion excludes the release raise.** The carry's translation correction is measured before the release raise, because the raise is a rule, not a scene mismatch. The raise itself is applied to the whole tray-frame path, so the start correction fades it in.
4. **Close ends at the demo's squeeze, not at `grasp_q_real`.** The close ends at the demo's last `grip_traj_real` row (contact + 0.6 s), not at the hold median `grasp_q_real`. With `grasp_q_real`, low-distal styles reach the command unblocked, nothing squeezes, and the grasp is lost (style 36).
5. **`OPEN_TO_ONSET_S` = 0.4 s, not 0.2 s.** With 0.2 s the finger strikes the cube and pushes the gripper up to 2.9 mm into the table.
   - At 0.2 s the pool was 145/163, with styles 0, 8, 11, 18, 24, 28 and 64 at 0/5.
   - At 0.4 s (the old settle ramp's time) those styles are 5/5 each.
6. **Fallback threshold.** `WARP_MAX_TRANS_FRAC` = 0.6, set from the measured distribution (the design started at 0.4). Rotation stays at 45 deg.

## Correction distribution and fallback rate (400 mixed draws, plans only)
- **Reach translation / chord**: p50 0.26, p90 0.55, p95 0.66. **Rotation**: p95 30 deg.
- **Carry translation / chord**: p50 0.16, p90 0.35, p95 0.43. **Rotation**: p95 34 deg.
- **Fallback rate at 0.4 / 45**: reach 32%, carry 10%. At 0.6 / 45: reach 13%, carry 6%.
- **Final rates**:
  - Reach 12.8%: correction 6.5%, clearance 6.3%.
  - Carry and retreat 7.0%: no_vision 3%, correction 3%, clearance 1%. The tray-wall check never triggered.
- **Release raise**: applied in 384/388 draws, p50 3.8 cm. The demos release the cube lower than the z_release rule, inside the tray.

## Results
- **Unit tests**: identity warp (synthetic, and 10 real demos in their own scenes), endpoints and correction weights, release raise, fallback on correction / no vision / clearance, close order. All pass.
- **Full suite** (without the two solve tests): 193 passed, 4 failed, then fixed. The 4 failures were 2 runner tests whose `_style` lambda signature needed updating, and 2 replay tests.
  - `test_replay_roundtrip_reanchoring`: fixed (it now rebuilds the `DemoPath`).
  - `test_replay_roundtrip_synthetic`: now a non-strict xfail. The seed-0 generated episode succeeds, but its replay is not_lifted. The replay code is unchanged and the cause is not isolated. My suspicion: the replay commands the recorded, cube-blocked finger angles, so it loses the squeeze command.
- **Pool**: 156/163 kept (low distal 31/34). Not kept: 3, 12, 25, 49, 56 at 0/5, and 4, 36 at 3/5.
- **Solve**:
  - 2000: 20/20.
  - 1000: **17/20**.
    - 1002 and 1017: table_penetration of 13 and 16 mm at frame 0. These are grounded start poses below the table, the same two failures as Task 10c.
    - 1000: not_lifted. Style 35 with its jitter loses the cube during the demo's slow pre-lift drift (about 0.7 cm xy in 0.3 s while the cube still touches the table). The same scene succeeds with the fallback carry, and with style 35 unjittered.
    - Extra check, seeds 1020–1059: 38/40 (1034 frame-0 penetration; 1052 not_lifted with the reach on fallback, a different cause).
- **Close-onset check** (24 generated episodes, seeds 0–23, all successful): the converter detected an onset in all 24. Gap from rest (< 1 cm/s) to onset: min 0.20 s, p50 0.23 s, p90 0.32 s. All ≥ 0.
- **Mixed-draw stats** (100 draws, sim / demo): peak linear speed ratio p50 1.01 (reach) / 1.00 (carry); peak angular 1.01 / 1.00; bell correlation reach 0.79 vs 0.87, carry 0.89 vs 0.92; bulge reach 0.17 vs 0.16, carry 0.24 vs 0.25; carry rotation 39 vs 42 deg.
- **Still time at the grasp**: 1.65 s in the plan, 1.47 s recorded (it was 1.97 s).

## Not done (stopped at the gate)
- The renders, strip, profile plot and side-by-side were not run.
- Scripts are ready in the scratchpad `t10f/` folder: `demo_video.py` and `profile_compare.py`, both adapted to `_style(g, rng, scene, spec)`, and `side_by_side.py`.

## Options for the 1000 gate (controller / user decision)
- (a) Start the warped carry at the demo's lift-off rather than its contact, skipping the on-table drift. This deviates from the design.
- (b) Accept 17/20, since 2 of the 3 failures are the pre-existing frame-0 start poses. This needs an explicit gate decision.
- (c) Strengthen the sim grasp (e.g. a squeeze command beyond the demo's). This is outside the design.

## Fix round 1 (controller ruling: option a, carry starts at the demo lift-off)

Commit: `72ec385` "fix(simgen): start the warped carry at the demo lift-off" (separate from `d27674b`). Not pushed.

**Change**
- `style_pool.carry_start(T, kc, kr)` gives the lift-off frame: the first frame after contact where the hand has moved more than ONSET_DIST (1 cm) or turned more than ONSET_ANGLE_DEG (3 deg) from its contact pose. It is `motion_onset` run on T[kc:kr+1], as ruled. If the hand never leaves before the release onset, the carry starts at contact.
- The lift-off frame is stored in the pool as `t_liftoff` and is always among the 15 Hz samples.
- New `DemoPath.t_liftoff` and `DemoPath.t_carry` (the lift-off, else the contact).
- `_carry_warp` now runs from t_carry to the release. Its start correction, the fallback criterion and the timing are all measured against the anchored demo lift-off pose.
- The demo's contact → lift-off segment is replaced by the sim's own close at rest.
- New tests: `test_carry_start` (style_pool) and `test_carry_starts_at_liftoff` (skills).

**Results**
- **Unit tests**: pass.
- **Full suite**, run once at the end: 202 passed, 3 xfailed. The xfails are the 2 earlier ones plus `test_replay_roundtrip_synthetic`, the non-strict xfail from the main round, still failing.
- **Pool**: 156/163 kept (low distal 32/34), 1.80 MB. Not 5/5: 3 (4/5), 4 (2/5), 12, 25, 49, 56 (0/5), 140 (4/5).
- **Solve**, run once, sequentially:
  - 1000: **18/20**. Failures are 1002 and 1017, table_penetration at frame 0, the start-pose cases. 1000 now succeeds.
  - 2000: **20/20**.
  - The pytest solve and penetration tests pass.
- **Fallback rate per phase** (400 mixed draws):
  - Reach 12.8%: correction 6.5%, clearance 6.3%.
  - Carry and retreat 7.2%: no_vision 2.8%, correction 3.1%, clearance 1.0%, tray_wall 0.5%.
  - Release raised in 385/389 draws (p50 3.8 cm).
- **Close-onset gap** (24 generated episodes, seeds 0–23, all successful): onset detected in 24/24. Gap min 0.20 s, p10 0.23 s, p50 0.27 s, p90 0.32 s; all ≥ 0.
- **Mixed-draw stats** (100 draws, sim vs demo; the demo carry is measured on the same lift-off → release window):
  - Peak linear speed ratio p50: reach 1.01, carry 1.00. Peak angular: 1.01 / 0.99.
  - Bell correlation: reach 0.81 vs 0.87, carry 0.61 vs 0.60.
  - Bulge: reach 0.17 vs 0.16, carry 0.22 vs 0.25.
  - Carry rotation: 39 vs 43 deg.
- **Still time at the grasp**: p50 1.67 s in the plan, 1.47 s recorded (it was 1.97 s before Task 10f).

**Artefacts** in /tmp/claude-1000/simgen_demo_v7/:
- `seed0.mp4`, `seed1.mp4`, `seed2.mp4` and `contact_sheet.png`. All three succeed; their styles are episodes 50, 68 and 75.
- `seed1_strip.png` (12 frames).
- `profile_compare.png`.
- `side_by_side_ep68.png` and `side_by_side_ep68_strip.png`: episode 68 in its own scene, demo path vs warped plan vs executed path, with external and wrist frames. The sim succeeds.
- Scripts are in the scratchpad `t10f/` folder. `demo_video.py` and `profile_compare.py` are copies changed only to pass the scene to the style draw, `_style(g, rng, scene, spec)`. In `profile_compare.py`, the sim "contact" marker is the first track waypoint, which is now the close start.

**Concern: hard carry start.** The demo hand is already moving when it crosses the 1 cm / 3 deg lift-off threshold. Its speed at that frame is p10/p50/p90 0.07 / 0.18 / 0.25 m/s (at contact it was p50 0.045). The warped carry therefore starts from rest with a velocity step of about 0.18 m/s. This shows in `profile_compare.png` (seed 1: about 0.35 m/s at the carry start) and in the lower carry bell correlation (0.61, against 0.89 when measured from contact).
- Smaller thresholds would soften it. Demo speed at the lift-off frame: 5 mm / 2 deg → p50 0.10 m/s (0.20 s after contact); 3 mm / 1 deg → p50 0.04 m/s (0.10 s after contact).
- Another option is a short time-scaling ease-in at the carry start.
- Not applied: the ruling asked for the motion_onset logic, and the gates pass. This needs a decision; it is the same kind of hard start the user complained about.

## Fix round 2 (controller ruling: lift-off threshold, gripper-vs-tray check)

Commit: `ad645cf` "fix(simgen): lift-off threshold 3 mm / 1 deg for the warped carry start" (base 72ec385). Not pushed.

**Change**
- New constants `style_pool.LIFTOFF_DIST` = 3 mm and `LIFTOFF_ANGLE_DEG` = 1 deg, commented: the hand must be nearly at rest where the warped carry starts.
- `motion_onset` now takes the thresholds as arguments. The reach onset keeps 1 cm / 3 deg; `carry_start` uses the lift-off ones.
- `test_carry_start` is updated to the new thresholds.
- **Kept: the threshold alone. No ease-in was added**, because seed 1000 did not regress.

**Speed at the carry start**
- Demo hand speed at the lift-off frame (163 episodes), p10/p50/p90: **0.013 / 0.039 / 0.108 m/s**. In round 1 (1 cm / 3 deg) it was 0.07 / 0.18 / 0.25. The lift-off now comes 0.03 / 0.10 / 0.20 s after contact.
- Sim carry first-step speed (plan, first 1/30 s after the carry start, 100 mixed draws): **p10/p50/p90 0.01 / 0.03 / 0.14 m/s**. The warped-only draws give the same numbers.
- One limit remains: `profile_compare.png` still shows a steep rise right after the start (seed 1 reaches about 0.35 m/s within about 0.15 s). This is the demo's own fast lift (its peak carry speed is about 0.5 m/s), now started from rest. It is no longer a velocity step.

**Gripper vs tray penetration** (measure only; 100 mixed draws, seeds 0–99, executed episodes, 30 fps; predicates unchanged)
- Two measures were taken:
  - MuJoCo contacts between gripper collision geoms and tray geoms.
  - `mj_geomDistance` between every gripper mesh geom (visual included; convex-hull distance) and every tray geom, while the root is within 15 cm of the tray.
- Results, per-episode max, for both measures: **p50 0.00 mm, p90 0.00 mm, max 5.91 mm; 2/100 episodes above 1 mm.**
  - Seed 64: 5.91 mm, `distal_soft_tip` vs `tray_wall_px` at t 6.07 s.
  - Seed 77: 3.78 mm, `grip_soft_tip_r` vs `tray_wall_nx` at t 7.2 s.
  - Both are finger tips against a tray wall, late in the episode (the release or retreat). Both episodes still succeed.
- The visual-mesh check found no case beyond these two collision contacts. So frame 4 of `side_by_side_ep68_strip.png` (ep 68, not in this set) is more likely the external view occluding the fingers behind the wall than a geometric pass-through. I did not check this further.

**Results**
- **Pool**: 156/163 kept (low distal 31/34), 1.80 MB. Not 5/5: 3 (4/5), 4 (3/5), 36 (3/5), 12, 25, 49, 56 (0/5).
- **Solve**, once each, sequentially:
  - 1000: **18/20** (1002 and 1017 table_penetration at frame 0).
  - 2000: **20/20**.
- **Tests**: `test_style_pool`, `test_skills`, `test_sampling` without the solve tests: 41 passed. The full suite was not re-run this round; its last run (round 1) was 202 passed, 3 xfailed.
- **Fallback rate per phase** (400 mixed draws): reach 12.8% (correction 6.5%, clearance 6.3%); carry and retreat 7.0% (no_vision 3.0%, correction 3.0%, clearance 1.0%). Release raised in 384/388 draws.
- **Mixed-draw stats** (100 draws, sim vs demo; demo carry on lift-off → release):
  - Peak linear speed ratio p50: reach 1.01, carry 1.01. Peak angular: 1.01 / 0.99.
  - Bell correlation: reach 0.79 vs 0.87, carry 0.78 vs 0.84 (round 1: 0.61 vs 0.60).
  - Bulge: reach 0.17 vs 0.16, carry 0.24 vs 0.25.
  - Carry rotation: 39 vs 43 deg.
- **Still time at the grasp**: p50 1.65 s in the plan.
- **Close-onset check**: not re-run this round. The close itself did not change; round 1 gave min gap 0.20 s and p50 0.27 s.
- **Artefacts** in /tmp/claude-1000/simgen_demo_v7b/: `seed0.mp4`, `seed1.mp4`, `seed2.mp4` (all three succeed; styles 50, 68, 75), `contact_sheet.png`, `profile_compare.png`.

## Fix round 3 (review: replay roundtrip failure, full suite)

Commit: `1273c4f` "test(simgen): ground the replay roundtrip fixture with the task spec" (base ad645cf). Not pushed. Test file only; no library code changed.

**1. `test_replay_roundtrip_synthetic`: cause found and fixed.**
- **The finger convention.** Replay-real does **not** command a full close at the grasp event. Per the Task 10c brief (decision C), `replay_plan` commands each frame's own recorded proximal/distal angles (track). The writer records the achieved angles (`rec.grip_q`). So the replay path does what the spec says, and there is no replay bug.
- **My earlier guess (squeeze lost) is refuted.** Diagnosis script: `t10f/roundtrip_diag.py` in the scratchpad. It rebuilds the seed-0 fixture and also records the finger command (ctrl) every frame.
  - At the hold, command minus achieved is about -0.04 rad: the fingers are not blocked short of their command, so no squeeze is lost.
  - Writing the generation's command as the gripper action and replaying that also fails: not_lifted, max lift 2.3 cm, the same as replaying the recorded angles.
- **The actual cause.** The fixture grounded the synthetic dataset **without the task spec**. So `object_pose_L` is the old fallback: the fingertip midpoint at the grasp-frame angles (the event-threshold crossing). With the sequential close, that crossing falls while the fingers are still ramping from sim open, so the replay cube was placed **45 mm** from the generated cube (0.2277, -0.0207 vs 0.1875, -0.0006). The replayed fingers closed beside it. This is the same grasp-frame bias described in the test's older comments.
- **The fix.** The fixture now grounds with `spec=spec`, as the real pipeline (`simgen ground`) does, so the object pose is localized in the sim wrist images. The vision pose is 13 mm from the generated cube, and the replay succeeds (lift 12.2 cm, 0.00 mm table penetration).
- The xfail marker is removed and the comment states the verified cause. `test_replay_roundtrip_reanchoring` still passes with the spec-grounded fixture.
- **Covering tests**: `tests/test_replay.py::test_replay_roundtrip_synthetic` and `::test_replay_roundtrip_reanchoring`; both pass.

**2. Full suite, run once after the fix**, sequentially, with `MUJOCO_GL=egl` and the NVIDIA EGL vendor file checked, at nice 10:

`nice -n 10 uv run --project <WT>/libs/grabette-simgen pytest -q <WT>/libs/grabette-simgen/tests -p no:cacheprovider`

Output: **203 passed, 2 xfailed** (the two pre-existing strict xfails), 1 warning (hppfcl deprecation), 1385 s. It ran on the committed round-2 pool (156/163) and includes the solve tests 1000 and 2000 and the penetration tests.

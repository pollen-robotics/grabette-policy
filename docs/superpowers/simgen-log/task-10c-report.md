# Task 10c report: grasp_T_obj + real finger timing ("track", one global lead)

**Status: BLOCKED.** Replay is still below the 0.8 gate. Following the brief ("If replay stays below 0.8
after this, STOP and report"), I stopped. **Nothing is committed.** The code is in the feat/simgen worktree
as uncommitted changes (11 files). I did not re-ground, regenerate the style pool, run the solve tests or
render the videos.

## Headline
| | HEAD 6ae3556 (35% threshold close/open) | 10c ("track" real angles + global lead) |
|---|---|---|
| replay-real, all 163 (8 workers) | 110/163 = 67% (52 not_lifted, 1 failed:inside) | **125/163 = 77%** |
| gate subset (20 evenly spaced, `test_replay_real_rate`) | - | **14/20 = 70%** (< 0.8) |
| grabette-14aafbf5 | - | 34/53 = 64% (not_grasped 14, slipped 5) |
| grabette-35ed8c08 | - | 91/110 = 83% (not_grasped 12, slipped 7) |
| failure types | - | not_grasped 26, slipped 12 (no dropped_outside, inside_failed or other) |

Per episode, versus the baseline: 31 episodes fixed and 16 broken (2, 6, 11, 18, 31, 43, 44, 78, 82, 91, 100,
106, 110, 136, 161, 165). Gate-subset failures: 18 slipped, 165 slipped; 50, 110, 145, 156 not_grasped.
CSVs: `task-10c-replay-all.csv` (this directory) and the baseline `/tmp/claude-1000/task10c/replay_base.csv`.

## Measured global lag: TRACK_LEAD_S = 58 ms
- Method (`/tmp/claude-1000/task10c/measure_lag.py`, result in `lag.json`):
  - Setup: free fingers, gripper parked 0.3 m above the table, away from the cube.
  - Input: the real (proximal, distal) traces of the 20 evenly spaced episodes, commanded in "track"
    mode with lead 0. The fingers start at the first real angles.
  - Criterion: the shift s that minimizes RMS(achieved(t) - commanded(t - s)), searched over 0-200 ms in
    1/120 s steps.
- Result: the minimum is at 58.3 ms for both joints, measured separately. RMS goes from 0.057 to
  0.036 rad. With that lead, the error is |err| p50 0.9 mrad, p99 0.052 rad, and the max is 0.66 rad (on
  real-data jumps the torque-capped sim cannot follow).
- One constant for the embodiment. No per-episode timing.
- Note: the real "open" proximal is 0.4-0.7 rad, not 0, and real episodes start half closed (about 0.8-1.3
  rad). In replay, the sim fingers start at 0 from `reset`, so there is a step at frame 0. This happens far
  from the cube. In the first lag attempt this transient dominated the RMS, so the measurement starts the
  fingers at q[0].

## Typed failures are geometry, not timing (timing-independent metrics)
- **not_grasped (26):** in 23/26, the larger of the two fingertip-to-cube-surface gaps over the closing
  window stays above 5 mm (min_tip_gap_closing p10/p50/p90 = 5.7 / 13.6 / 33.1 mm). One finger never
  reaches the cube, so a finger timing change cannot fix these. Successes: p50 4.6 mm.
- **slipped (12):** the cube is grasped and lifted (max lift p50 106 mm) and then lost before the
  release, so the outcome is failed:inside. Tip gap p50 3.1 mm. This is a hold/pinch-strength or contact
  issue, not timing.
- **hold_err_grasp** (sim cube vs fingertip hold point at the grasp frame) is p50 27 mm for both
  successes and failures. So the vision object pose and the real hold point disagree by about 2-3 cm
  across the data, whatever the outcome.
- Kinematic penetration at the grasp is unchanged (61/163 > 1 mm). Sim penetration > 1 mm went from 110
  to 104 (reported only).

Full replay summary (sim penetration, tip metrics, lowest mesh, phase) is in the `simgen replay-real`
output. Main lines: tip_dxy_grasp p50 38.5 -> 10.3 mm and min_tip_cube p50 11.7 -> 8.0 mm, so the closing
now meets the cube much better. The remaining failures are the geometric tail.

## Implemented (uncommitted)
- **floating.py**
  - New "track" grip mode: the command is `real_grip_to_sim(plan.track_q_real(t + TRACK_LEAD_S))`, with no
    ramp. After "track", "hold" keeps the last command.
  - `TRACK_LEAD_S = 0.058`, documented with the method above.
  - `OPEN_RAMP_S` is back to 0.4. Its effect on the solve tests was not measured, because I stopped
    before running them.
  - `fps` class attribute.
- **skills.py**
  - `Waypoint.q_real`; `Plan.track_q_real` (linear interpolation over the waypoints that carry it).
  - `SkillStyle` changes:
    - adds `grasp_T_obj`, `obj_yaw_demo` and `grip_traj_real`;
    - removes `grasp_R_obj` and `grasp_offset_obj`.
  - `_grasp` builds the grasp pose as `T_L_obj(psi) @ grasp_T_obj`, keeping the table-clearance raise. The
    heading snap now picks psi = the cube yaw modulo 90 deg closest to the demo's object yaw.
  - `pick` keeps "open" until the hand arrives at the grasp pose. It then tracks from (0, 0) to the first
    traj angles over `settle_s`, then follows `grip_traj_real` at its demo times. The default constants
    are the medoid's (episode 155): `GRASP_T_OBJ`, `OBJ_YAW_DEMO`, and 30 rows of `GRIP_TRAJ_REAL`.
- **grounding.py**
  - `closing_onset`: the last pre-grasp frame within 5% **of the episode's proximal range** above the
    pre-grasp min. My interpretation: a literal 1.05 x min would be 3.5 mrad, which is noise level.
  - `grip_traj` covers [onset - 0.2 s, grasp + 0.6 s].
  - The episodes gain `grip_onset_frame` and `grip_traj_real`. **The grounding needs a re-ground to carry
    them. Not done.**
- **sampling.episode_style**
  - Rotation jitter J is applied to `grasp_T_obj` about the object centre. dq is added to the traj angles.
  - Phase budgets use traj[0,0] and traj[-1,0] in place of grip_s at the pick.
- **replay.py**
  - `replay_plan(T_L, q_real, fps)`: every frame is "track" with its own angles.
  - fps assert: dataset fps must equal `emb.fps`.
  - `failure_type`: not_grasped / slipped (more than 30 mm from the fingertips before the release) /
    dropped_outside / inside_failed / other.
  - New columns: `failure_type`, `device_id`, `hold_err_grasp_mm`, `min_tip_gap_closing_mm`.
  - The summary groups failures by type and by device.
- **Tests**
  - New: test_grasp_pose_reproduces_demo, test_grasp_heading_snap_follows_demo, test_pick_uses_grasp_T_obj,
    test_track_mode_follows_traj, test_closing_onset_and_grip_traj, test_failure_type,
    test_replay_checks_fps.
  - Updated: medoid, runner (penetration and roll tests via grasp_T_obj, pinch test on the last track
    waypoint), sampling (grasp_T_obj, traj from the same episode).
  - Removed the xfail on test_replay_real_rate. It **will fail** (14/20).

## Tests run
- test_floating, test_skills, and the new grounding/replay unit tests: 25 passed, 2 failed.
- The 2 failures (test_default_style_is_grounding_medoid, test_grasp_pose_reproduces_demo) are a KeyError
  on `grip_traj_real`. They need the re-ground.
- ruff is clean.
- Not run: the full suite, test_solve_grounded, test_replay_roundtrip_synthetic.

## Concerns / decisions for the controller
1. Replay is 77% overall and 14/20 on the gate subset. The typed metrics show the remaining failures are
   geometric:
   - not_grasped: a fingertip never reaches the cube, by more than 5 mm in 23/26;
   - slipped: the hold is lost during the carry;
   - a hold-point error of about 27 mm across the data.

   More timing work cannot reach 0.8 without per-episode tuning, which the brief forbids. Options:
   - accept and gate lower (not my call);
   - look into the vision/hold-point residual and the 14aafbf5 device (64% vs 83%);
   - look into pinch strength for the slips (the torque cap of 1.6 N.m).
2. If the controller wants this landed anyway, the next steps are:
   - re-ground (`simgen ground ... --task ... --workers 8`) and diff the old fields against
     `/tmp/claude-1000/task10c/grounding_before.json`;
   - regenerate style_pool.json;
   - run the solve tests, including the OPEN_RAMP_S 0.4 check;
   - render the videos (the adapted scripts `/tmp/claude-1000/task10c/replay_blend.py` and
     `demo_video.py` are ready);
   - restore the strict xfail on test_replay_real_rate with the new number;
   - commit.
3. The onset "5%" interpretation (fraction of the range) is mine.
4. Replay starts the fingers at 0 (reset) while real episodes start half closed, which causes a step
   transient in the first ~0.5 s, far from the cube. I left it as is.

## Landing (user decision: land as is, replay 77% below the gate, recorded honestly)
- **Re-ground** (`simgen ground ... --task ... --workers 8`): kept 163/177 with the same exclusions, vision
  162/163, crosscheck 0.05 mm. The diff against HEAD's grounding.json
  (`/tmp/claude-1000/task10c/diff_grounding.py`) is **purely additive**: `grip_onset_frame` and
  `grip_traj_real`. No other episode field changed at 1e-9, so the **object poses are unchanged**; meta and
  exclusions are unchanged too. (The /tmp copy grounding_before.json was lost when /tmp was cleaned
  mid-task, so HEAD's file, read with `git show`, was the reference. It is identical.)
- **Style pool** (`--seeds 5 --min-success 5 --workers 8`): **87/163 kept (low distal 10/34)**, down from
  120/163 (13/34). The new grounding sha and spec hash are recorded, and load_grounding's sha check passes
  in the suite.
- **Solves** (`/tmp/claude-1000/task10c/solve_ramp.py`, same draws as `_solve`). Results are identical at
  both OPEN_RAMP_S values:

  | seed0 | OPEN_RAMP_S 0.4 | OPEN_RAMP_S 0.6 |
  |---|---|---|
  | 1000 | 18/20 (1002, 1017 table_penetration) | 18/20, same seeds |
  | 2000 | 20/20 | 20/20 |
  | max penetration of successes | 0.14 / 0.32 mm | 0.14 / 0.32 mm |
  | proximal open-limit overshoot | **21.5 mrad** | 5.2 mrad |

  0.4 is kept as briefed: solves are unaffected, but the opening overshoot at the release (which 0.6
  masked) is back to 21.5 mrad. This is not a grasp-timing effect. A sim proximal past its open limit
  becomes a slightly negative real proximal in written data. The numbers are noted in floating.py.
- **Markers** (true outcomes):
  - test_replay_real_rate: strict xfail restored (14/20, geometry residual).
  - test_solve_grounded[1000]: xfail removed (18/20).
  - **test_replay_roundtrip_synthetic: new strict xfail.** The replay succeeds, but its physics path dips
    1.57 mm below the table (pivot_bot_r, carry, t 3.07 s). The recorded path was 0.38 mm (kinematic and
    in generation). With lead 0 it is 1.55 mm, so this is not finger timing: re-commanding an achieved
    mocap path through the compliant weld sags again. The brief had asked to keep this test passing.
  - **test_grasp_is_pinch: new strict xfail.** With grasp_T_obj, the seed-0 grasp has the thumb pad
    touching the cube 28 mm from its tip. The demo hand-to-cube relation is ~27 mm deeper than the
    fingertip-site pinch. The cause (vision bias, genuinely deep real grasps, or the site model) is not
    established. (Reworded in fix round 1.)
  - test_real_vision_grounding: still xfail, unchanged.
- **Test fixes:**
  - test_localize: the grasp arrival is now the first "track" waypoint.
  - test_replay_roundtrip_reanchoring: the hold point is compared against the run's own plan grasp pose
    (rebuilt from the same rng draws), not against the cube centre, because the grasp is no longer
    pinned on the cube.
- **Suite:** 175 passed, 4 xfailed (real_vision_grounding, replay_real_rate, replay_roundtrip_synthetic,
  grasp_is_pinch). This comes from the full run (171 passed, 6 failed, 2 xfailed) plus a re-run of
  test_localize, test_replay and test_runner after the fixes and markers (17 passed, 4 xfailed). ruff is
  clean.
- **Videos:**
  - `/tmp/claude-1000/simgen_replay_v5/` (blend layout, real and sim proximal in the labels): episodes
    0, 1, 4, 5, 17, 130, 160 SUCCESS; episode 35 FAIL.
  - `/tmp/claude-1000/simgen_demo_v4/`: seeds 0, 1, 2 all succeed, plus contact_sheet.png.
  - Scripts `/tmp/claude-1000/task10c/replay_blend.py` and `demo_video.py` were recreated from the
    originals (lost in the /tmp cleanup) with the 10c adaptations.
- Lost in the /tmp cleanup: replay_base.csv and the lag json/scripts. The numbers quoted above were taken
  before the loss. The 10c replay CSV is kept as `task-10c-replay-all.csv` in this directory.

## Fix round 1 (base e09214e)
No grounding, frame or grasp-geometry changes. The machine crashed twice mid-round (amdgpu display
hang). I reviewed the uncommitted changes after the crash and they were intact. Everything after the crash
ran with MUJOCO_GL=egl on the NVIDIA EGL vendor, one heavy job at a time.

1. **Pinch xfail reworded**, in test_runner and in this report: "the demo hand-to-cube relation is ~27 mm
   deeper than the fingertip-site pinch; cause (vision bias, genuinely deep real grasps, or site model)
   not established".
2. **Grasp-to-object coverage restored** in test_replay_roundtrip_reanchoring:
   - `run_episode`'s info now also records `"style"` (the JSON SkillStyle actually used).
   - The test rebuilds the plan from the run's recorded scene and style, without replicating the rng draw
     order.
   - It asserts that the plan's grasp pose equals T_L_obj(sampled cube, yaw snapped mod 90 deg toward
     `obj_yaw_demo`) · grasp_T_obj within 1e-6, for rotation and xy. z may only go up (the clearance
     raise).
   - The regrounded hold point is still checked against that pose (< 10 mm).
3. **Sag isolation**, same seed-0 roundtrip episode (`/tmp/claude-1000/task10c/sag_isolate.py`):

   | generated with | replay "track" (10c) | replay "close" (pre-10c) |
   |---|---|---|
   | 10c grasp_T_obj + track pick (generation dip 0.38 mm) | ok, **1.57 mm** (pivot_bot_r, carry, 3.07 s) | fails (cube missed), 0.96 mm (carry, 1.67 s) |
   | pre-10c fingertip-pinned grasp + close pick (generation 0.00 mm) | 0.0 mm (replay fails) | 0.0 mm (replay fails) |

   - With lead 0 the "track" replay dips 1.55 mm.
   - **The trigger is the 10c grasp geometry, not the replay fingers.** The grasp_T_obj pose sits at
     the table-clearance limit (0.38 mm in generation), and replaying that achieved path through the
     compliant weld sags about 1.2 mm more.
   - The strict xfail is kept, with this cause, pending user sign-off.
   - Side finding: with the old pinned grasp the roundtrip replay also fails (no penetration), whichever
     replay fingers are used. That is the long-known grasp-frame bias from Task 10.
4. **Lag measurement checked in** as `simgen track-lead TASK CLEAN_ROOT [--episodes 20]`
   (`replay.measure_track_lead`). This matches the existing CLI pattern (style-pool, replay-real); there
   is no scripts/ directory in the package.
   - The lead is now an instance attribute, `FloatingGripette.track_lead_s` (default TRACK_LEAD_S), so it
     can be set to 0 for the measurement and restored afterwards.
   - Re-run on 20 episodes: **lead 58.3 ms**, per joint 58.3 / 58.3 ms, RMS 0.0571 rad at 0 ms and
     0.0356 rad at 58.3 ms. This reproduces the lost measurement. TRACK_LEAD_S stays 0.058, and the
     floating.py comment points to the command.
   - New test test_track_lead_matches_constant: 3 episodes, within 1/60 s, lead restored afterwards.
5. **OPEN_RAMP_S comment fixed.** 0.6 was masking the open-limit overshoot. 0.4 is kept, with the numbers.

Minor:
- Updated the `pick` docstring.
- Module doc notes the sim-open (0) approach and the stationary hand while closing.
- replay: the failure_type lift trace now uses the body origin (xpos), like max_lift. Before, it used the
  COM, which is 12.5 mm higher, so a cube counted as lifted about 12 mm early. This only affects the
  slipped classification; success is unchanged. The summary failure-type counts were not re-run.
- SLIP_DIST comment clarified.
- replay uses `e["grip_onset_frame"]` instead of recomputing it.
- `fps: int` declared in the Embodiment protocol.
- Tests use FPS / a CLEAN constant.

Tests: 172 passed, 4 xfailed (strict: replay_roundtrip_synthetic, replay_real_rate, grasp_is_pinch, real_vision_grounding), 4 deselected (slow test_solve_grounded x2 and test_grounded_no_table_penetration x2; the --deselect of test_replay_real_rate did not take, so it ran and xfailed). One run on EGL/NVIDIA, no other heavy job. ruff is clean. Commit caf5a33 (this report section is not part of the commit).

## Fix round 2 (base caf5a33): grasp pose at the finger contact frame
Follows the gap-check finding: grasp_T_obj froze the hand at the grasp frame g (the 35% threshold
crossing), about 0.28 s before finger contact, with the hand still moving in.

All heavy jobs ran sequentially: MUJOCO_GL=egl, NVIDIA EGL vendor (checked with printenv each time), 4
workers at most. /tmp was wiped again by the reboot, so the scripts in /tmp/claude-1000/task10c/ were
recreated.

### Contact frame (`grounding.contact_frame`)
- **Base rule (the gap check's, adopted):** the first frame in [g, r) where proximal ≥ q_hold − 5% of the
  episode's proximal range. q_hold is `grasp_q_real[0]`, the hold-window median.
- **Fallback:** if the hold angle is never approached, the frame of the largest proximal in [g, r).
- **Extra robustness rule:** the hand cannot lift the cube before holding it. If at that frame the root is
  more than `CONTACT_RISE` = 5 mm above its lowest point since g, the lowest-point frame is taken instead.
- Without that rule, 4 of 163 demos (episodes 38, 75, 107, 131) had the threshold frame after the lift had
  started, 10-66 mm up, because the fingers keep tightening during the lift. With it, the rise at the
  contact frame is p50 0.0 / p90 0.4 / max 1.5 mm.
- contact − g: p10 / p50 / p90 = 1 / 8 / 18 frames, max 29; 16 episodes have contact = g. Between g and
  contact the hand drops by p50 10.8 mm and p10 34.8 mm.

### Grounding fields
- **grasp_T_obj:** the real root pose at the contact frame, on the pose clock as before (the cam0 offset is
  only used for vision pairing).
- **New fields:** `grip_contact_frame` and `t_contact_s`.
- **grip_traj_real:** now covers [onset − 0.2 s, contact + 0.6 s], with times relative to the contact
  frame. This is the frame the skill's grasp pose is taken at, so in `pick` the hand is at that pose when
  the demo fingers close onto the cube.
- **episode_style budgets:** use t_contact_s. The approach runs up to the track start; the carry is counted
  after the track.
- grasp_R_L, grasp_tilt_deg, approach_dir_L and pregrasp_dist stay at g (unchanged, per the brief).

### Re-ground and diff vs HEAD
- **Changed:** grasp_T_obj in 147/163 episodes (translation change p50 17.2 / p90 50.9 mm). grip_traj_real
  changed in the same 147 (new time origin).
- **Added:** grip_contact_frame and t_contact_s.
- **Unchanged:** every other field, including the object poses (vision); meta; the exclusions.

### Default style
- The medoid is still episode 155, and its contact frame equals its grasp frame (65).
- The re-derived constants are identical; only the comment changed.

### Style pool
- **156/163 kept (low distal 32/34)**, up from 87/163 (10/34) at e09214e and 120/163 before Task 10c.
- This confirms that the grasp-frame freeze caused the drop.

### Replay metrics at the contact frame
- **hold_err_contact_mm:** replaces hold_err_grasp_mm. It is computed at the contact frame and includes a
  ~10 mm z term by definition: the tip sites pinch the cube low.
- **pad_thumb_mm / pad_finger_mm:** new. Each soft-tip collision geom's signed distance to the cube at the
  contact frame, from `mj_geomDistance`.
- **min_tip_gap window:** now [onset, contact + 0.6 s].

### replay-real (all 163, 4 workers)
- **Rates: unchanged at 125/163 = 77%, gate subset 14/20.** The replay does not use grasp_T_obj.
  - Per device: 14aafbf5 34/53 = 64% (not_grasped 14, slipped 5); 35ed8c08 91/110 = 83% (not_grasped 12,
    slipped 7).
  - Failure types: not_grasped 26, slipped 12. These are the same counts as before, so the xpos lift-trace
    fix changed no classification.
  - Gate-subset failures: 18 and 165 slipped; 50, 110, 145 and 156 not_grasped.
- **The new metrics now separate outcomes.** p50 values, successes vs failures:

  | metric (p50) | successes | failures |
  |---|---|---|
  | pad_thumb_mm | −1.4 | +3.8 |
  | pad_finger_mm | −2.4 | −1.7 |
  | hold_err_contact_mm | 11.4 | 14.0 |
  | min_tip_gap_closing_mm | 4.0 | 7.2 |

- So the failing replays have the thumb pad a few mm off the cube at contact. That is consistent with the
  per-device vision residual from the gap check, not with the old 27 mm.
- CSV: `task-10c-replay-all.csv`, overwritten with this run.

### Solves
- seed0 1000: **18/20** (1002, 1017 table_penetration). seed0 2000: **20/20**.
- Max penetration of successes is 0.75 / 0.68 mm.
- The numbers are unchanged; the failures are the 2 known start-pose seeds.

### Markers
- **test_replay_roundtrip_synthetic:** XPASSed, marker removed. This was not isolated: the seed-0 draw now
  comes from the 156-style pool.
- **test_grasp_is_pinch:** still fails, strict xfail kept with an updated comment. Seed 0 now draws the
  style of episode 48 (14aafbf5, contact 14 frames after g). The thumb pad touches the cube 31 mm from its
  tip at frame 79. The grasp-frame freeze no longer explains this, and the cause is not established.
- **test_replay_real_rate:** strict xfail kept (14/20), comment updated.
- **test_real_vision_grounding:** unchanged.

### Test updates
- Contact-frame unit tests (threshold, rise rule, fallback).
- test_grasp_pose_reproduces_demo now compares against the root pose at the contact frame.
- The sampling and medoid tests compare against grasp_T_obj; grasp_R_L stays at g.

### Suite
- Full suite including the slow solve tests: 176 passed, 1 failed (the synthetic XPASS), 3 xfailed.
- After the marker change, test_replay, test_runner and test_grounding re-ran: 36 passed, 2 xfailed.
- Total: **177 passed, 3 xfailed**. ruff is clean.

### Videos
- `/tmp/claude-1000/simgen_replay_v6/` (episodes 0, 1, 4, 5, 17, 35, 130, 160).
- `/tmp/claude-1000/simgen_demo_v5/` (seeds 0, 1, 2 and a contact sheet).

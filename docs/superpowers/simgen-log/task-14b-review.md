# Task 14b review (e0509f1..c9d8428)

Verified: diff, runner/sampling/skills/writer/floating code paths, fast tests
(test_trim_rest, test_pilot_rotation_jump_plan_fixed, test_style_pool.py: 14 passed), artefacts exist
(/tmp/claude-1000/pilot_v2_eye10/: 10 mp4, contact_sheet.png, stats.csv; sim_data/pilot_v2_eye10_*).
Not re-run: solve, full suite, generation (heavy).

## Spec compliance
- ✅ 1 Task string: set at the source (task.yaml `language`), tested on spec + tasks.parquet + simgen.json; pool
  re-swept because spec_hash changed, diff shows only date/spec_hash changed (kept 156/163 unchanged).
- ✅ 2 Rest trimming: record-only trim after success evaluation (runner.py:181); plan, PRE_CLOSE_PAUSE_S, close
  ramp, squeeze, 0.1 s hold, warped motion untouched (only leading idle and trailing rest frames dropped). Start
  p50 0.18-0.20 vs real 0.23 s, end 0.00 vs 0.00 s: within ~0.2 s. Gap breakdown reported.
- ✅ 3 Rotation jumps: two causes found in simgen (demo-path SLAM glitch; distractor-blocked gripper), not a
  converter. Fixes + regression tests present.
- ✅ 4 Double closes: cause explained (two-stage demo closing ramp, plateau > merge_gap), no change, verdict given.
- ✅ 5 Ten episodes + converted datasets + mp4s + contact sheet + stats.
- ❌ Solve gate seed0 2000: 19/20 (required 20/20). Not loosened, honestly reported, but the binding gate is not met.

## Consistency of trimming (state/action/video/timestamps/frame_index)
- `trim_rest` (runner.py:74-87) slices every per-frame field of EpisodeRecord identically (T_world_root, T_L_root,
  grip_q, images, arm_q); `meta` is per-episode. The writer derives state and action from the same arrays,
  frames are added sequentially so LeRobot assigns frame_index/timestamp from 0 at 1/fps: consistent.
- `dataset_poses` re-anchors to the first written frame, as real data does; regrounding then defines L at the
  trimmed start, so replay remains self-consistent (test_replay 9/9 per report).
- `b = moving[-1] + 2` keeps the end frame of the last moving step; `a <= moving[0]` never drops motion. Correct.

## Findings

### Critical
None.

### Important
1. Solve gate seed0 2000 = 19/20 (< 20/20, binding). Seed 2003 now fails `gripper_blocked` (33 deg off plan,
   9.6 deg/frame steps). The rejection looks correct, but the gate is unmet and needs an explicit user decision
   (accept 19/20 with the new gate, or plan-aware distractor placement as a new task). Do not raise
   MAX_TRACK_ROT_DEG to pass it. (report Concerns 1; runner.py:44, 174-175)

### Minor
2. The gripper_blocked gate is an indirect proxy: it bounds plan-vs-root rotation error (30 deg), not the property
   that matters (recorded per-frame rotation step > 8.33 deg). A blocked gripper at < 30 deg that snaps back could
   still leave a > 8.33 deg step (2003 had 9.6 deg/frame at 33 deg, i.e. close to the threshold). It catches every
   pilot case (clean max 17.6 deg), so acceptable now; consider also checking the recorded step directly, or at
   least count > 8.33 deg steps in the next larger run. Translation off-plan (15-24 mm in ep 29) is not gated.
   (runner.py:158-163)
3. Demo-path glitch cut checks rotation only (sampling.py:240-241); a pure translation tracking jump (ep 76 also
   jumped 71 mm) would pass. None in the pool beyond ep 76, so fine for now; a one-line position check would make
   it robust.
4. Replay test (test_replay.py:72-75): still meaningful (whole path at 1e-4 after one rigid planar transform, plus
   level/same-height asserted), but the yaw of M is now unconstrained, so the test no longer checks that the
   regrounded L has the same heading convention as the sim L (previously enforced by shift-only). Cheap to restore:
   assert M's yaw equals the heading of the first written pose frame in sim L (or bound it to a few deg).
   Docstring lines 59-61 ("differ by how closely the sim tracks the start pose", "Both have x along the pose
   frame's start heading") are partly stale; line 58 exceeds the file's line width.
5. `trim_rest` measures speed on the scene root (T_L_root), the real metric on the dataset pose frame; the offset
   makes the two differ slightly under rotation. Negligible at 0.03 m/s, but the comment at runner.py:45-47 says
   "as the sim-vs-real comparison measures it".
6. test_pilot_rotation_jump_plan_fixed (test_runner.py:243) asserts `t[-1] < 6.0` but not that the drawn style is
   episode 76; if the pool/rng changes it could pass vacuously on another style. Assert the episode id (or that
   the uncut path's max step > 30 deg).

## Verdict
Changes needed — code is sound and the trim/glitch/blocked logic is correctly placed; the only blocker is the
binding solve gate (2000: 19/20), which needs the user's decision rather than code changes. Minor items optional.

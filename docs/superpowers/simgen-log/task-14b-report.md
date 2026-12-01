# Task 14b report: pilot fixes + 10 episodes for the eye check

Status: DONE_WITH_CONCERNS (solve gate seed0 2000 is 19/20, not 20/20: the new gripper_blocked
gate correctly rejects a distractor-collision episode; see Concerns). No 500 run, no Hub, no training, no robot.
Safety: MUJOCO_GL=egl and __EGL_VENDOR_LIBRARY_FILENAMES=10_nvidia.json checked before every heavy job;
one heavy job at a time, nice 10, 1 worker; no EGL error, freeze or OOM.

## Commits (feat/simgen, base e0509f1, not pushed)
- fe4b909 fix(simgen): cut demo paths at real tracking glitches
- 8f11421 feat(simgen): trim recorded rest, fail episodes whose gripper is pushed off the plan
- 00a21a8 feat(simgen): use the real dataset's task string
- c9d8428 test(simgen): replay roundtrip aligns the two L by a planar transform

## 1. Task string
Real final dataset meta/tasks.parquet: `put the red cube in the green box`. Set at the source,
tasks/red_cube_green_tray/task.yaml `language` (the writer passes spec.language through).
The language is part of spec_hash, so the committed style pool's provenance no longer matched: the pool was
re-swept (`simgen style-pool red_cube_green_tray --seeds 5 --min-success 5 --embodiment floating --workers 1`,
with all the changes below): kept 156/163 (low distal 31/34); episode list, per-style results and demo paths
identical to the old pool, only date and spec_hash changed. Test: test_writer::test_task_string_is_the_real_one
(spec, tasks.parquet and simgen.json of a generated dataset). test_spec_change_warns updated to the new string.

## 2. Rest trimming
Metric (scratchpad t14b/rest.py): hand speed = |p[t+1]-p[t]| x 30 from action positions; rest = < 0.03 m/s;
start rest = time before the first moving step, end rest = time after the last one.

| dataset | n | length p10/p50/p90 (s) | start rest p10/p50/p90 | end rest p10/p50/p90 |
|---|---|---|---|---|
| real (final) | 217 | 5.07 / 5.90 / 7.23 | 0.00 / 0.23 / 0.60 | 0.00 / 0.00 / 0.07 |
| sim pilot v1 (before) | 500 | 9.56 / 10.35 / 11.90 | 0.07 / 0.47 / 0.77 | 0.67 / 0.80 / 0.90 |
| v1 with the new trim applied offline (prediction) | 500 | 8.50 / 9.37 / 10.87 | 0.00 / 0.20 / 0.50 | 0.00 / 0.00 / 0.00 |
| sim v2 eye10 (after, generated) | 10 | 8.30 / 9.20 / 10.34 | 0.00 / 0.18 / 0.41 | 0.00 / 0.00 / 0.03 |

Where the excess came from (500 pilot plans re-built from their seeds, t14b/phases.py): leading rest = the demo's own
idle (warped reach keeps it; 89% warped) plus the slow start of the onset correction / min-jerk fallback (fallback
start rest p50 0.70 s); the real 30 fps start rest is also shortened by SLAM jitter (the style demos' own 15 Hz
path start rest p50 is 0.40 s). Trailing rest = the retreat's eased stop + SETTLE_S 0.5 s.
Fix (runner.trim_rest, record only: plan, execution, success check unchanged): drop the first LEAD_TRIM_S = 0.25 s
of the leading rest (capped at the rest itself), and drop the whole trailing rest (keep up to the first rest frame
after the last moving step). PRE_CLOSE_PAUSE_S, the closing ramp, the squeeze/GRIP_SETTLE_S, the 0.1 s hold and the
warped motion are untouched. Start p50 0.18-0.20 vs real 0.23 s, end 0.00 vs 0.00 s.
Test: test_runner::test_trim_rest (synthetic record: start rest shortened by exactly 0.25 s, end rest 0, all
fields trimmed alike, a still record unchanged).

Remaining length gap: p50 9.20 s (eye10; 9.37 predicted on the 500) vs real 5.90 s, about +3.4 s. Breakdown,
sim plan phase vs the same style demo's phase (500 pilot plans; means, additive; p50 in brackets):
| phase | sim | demo (real) | diff |
|---|---|---|---|
| reach incl. idle | 2.42 (2.40) | 2.18 (2.13) | +0.24 (eased stop, time scale, fallbacks) |
| close block vs demo contact->lift-off | 1.77 (1.77) | 0.11 (0.10) | +1.66 (sequential close at rest; the human closes during the reach) |
| carry | 2.12 (2.07) | 1.70 (1.63) | +0.42 (eases at both ends, path-length time scale) |
| release pause (settle_s 0.4 + grip_s 1.0) | 1.40 | 0.00 | +1.40 (the human opens while moving) |
| retreat | 2.33 (2.30) | 1.96 (1.90) | +0.37 (eases) |
| final settle | 0.50 | 0.00 | +0.50 (now trimmed) |
| total | 10.54 (10.32) | 5.95 (5.80) | +4.59, minus trimming ~1.05 -> ~+3.5 |
The two big remaining items are the sequential close block (+1.7 s) and the release pause (+1.4 s), both by design
(user ruling: close at rest wanted); the release pause (settle_s + grip_s) is a candidate for a later task.

## 3. Rotation jumps (> 8.33 deg per frame)
Pilot: 18 steps in 5 episodes (3, 29, 87, 319, 458); identical keys in raw sim actions and in the final dataset,
so NOT a converter issue (t14b/jumpdiag.py). Two causes, both in simgen:
- A (episodes 3, 87, 319, 458): all drew the style of grounding episode 76, whose demo path (style_pool demo_paths)
  has a real SLAM tracking jump of 116 deg rotation + 71 mm in ONE 15 Hz sample at t = 6.00 s (release 4.23 s, end
  6.40 s): in the retreat. The warped retreat slerped through it, so the PLAN itself turned 55-58 deg per 30 fps
  frame (the weld then smeared it over 3-4 frames). Over the 156 pool paths, per-path max step p50 7.5, p99 11.7 deg;
  ep 76 is the only one above 12 deg. Not slerp/sign/2 pi/tray-map: the poses themselves jump.
  Fix: sampling.demo_path cuts a path before the first step > DEMO_MAX_STEP_DEG = 30 deg when it is at/after the
  release onset (ep 76's retreat now ends at 6.00 s, eased to rest), and returns None (fallback motion) if a glitch
  came earlier (none in the pool).
  Tests: test_style_pool::test_demo_path_cuts_tracking_glitch (synthetic path; cut after release, None before);
  test_runner::test_pilot_rotation_jump_plan_fixed (seed 3's real scene + style: plan max step < 8.33 deg; it was
  54.8/58.1 deg). test_demo_path_roundtrip's synthetic fixture had a 2-sample ~38 deg step and was adjusted (same rotation on both samples).
- B (episode 29): plan is smooth (< 10 deg per 15 Hz sample). Re-simulated (t14b/ep29.py): the open gripper rubs a
  distractor cylinder during the reach, is twisted up to 107 deg off its plan (pos 15-24 mm), then loses contact and
  the weld snaps it back at 37/52/22 deg per frame. Offline plan-vs-recorded rotation error over the 500 pilot
  episodes (t14b/trackerr.py): p50 2.9, p90 3.9 deg; excluding the 5 jump episodes max 17.6 deg; ep 29 107 deg.
  Fix: runner fails an episode whose root rotation is > MAX_TRACK_ROT_DEG = 30 deg from the plan at any recorded
  frame, reason "gripper_blocked" (info["max_track_rot_deg"]). This is a new, stricter gate (no predicate loosened).
  Test: test_runner::test_gripper_blocked_fails_episode (seed 29 now fails gripper_blocked).
After: eye10 max per-frame rotation step 3.35-4.28 deg, chunkrel n_rot_jumps_spliced 0 (pilot v1: 132).

## 4. Double closes / sign flips (pilot, 8 + 8 episodes; t14b/closediag.py, closeact.py, closeplan.py)
The two sets are disjoint (16 episodes).
- Sign flips (10, 69, 115, 130, 246, 251, 325, 481): low-distal styles whose sim distal stays at 0 (|max| < 5e-4 rad).
  normalize_closing_sign flips the channel on the sign of that noise; values are ~0 and clamped at 0, so nothing
  changes. One close each, task performed. Harmless.
- Multiple closes (76, 163, 225, 297, 318, 395, 398, 411): all from two style demos whose closing onset is 1.77 s
  before contact (proximal closes first to ~0.6, distal ~1 s later), the demo's own two-stage closing, reproduced by
  "track" after the sim's 0 -> onset-angles ramp. The encoded closure plateaus ~0.4 for ~23 frames (> merge_gap 8)
  while the distal rises (the change goes into the strategy), so segment_grip sees close 0 -> 0.41 then 0.42 -> 0.57.
  In the final dataset the closure action stays 1.0 continuously from the first onset to the release (no reopen);
  the only effect is the latched strategy: ~0.04 for ~1.5 s, then 0.40, switching at the second onset, while the hand
  is still at rest, >= 0.1 s before the lift. All 8 are successes. Verdict: not a sim artefact with a cheap fix
  (it follows the demo's closing ramp, which the brief says not to change); mostly harmless, 1.6% of episodes
  (real: 27/217 multi-close). No change made.
Eye10: graspproj exactly one close 10/10, sign-flipped 0.

## 5. Ten episodes for the eye check
Generated `simgen generate ... -n 10 --workers 1 --seed0 0 --repo-id local/pilot_v2_eye10_raw` -> 10/10 in 10 attempts.
Converted with the t14 sequence into sim_data/: pilot_v2_eye10_480 (resize), pilot_v2_eye10_graspproj (one close 10/10,
multi 0, flips 0, median close 42%), pilot_v2_eye10_graspproj_chunkrel (60 chunks, 3000 frames, jumps spliced 0,
rot jumps spliced 0), decode check: 10 episodes clean.

| ep | seed | length s | start rest s | end rest s | max rot step deg | closes (closure>=0.9 runs) | success (re-sim) |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 9.17 | 0.53 | 0.00 | 3.61 | 1 | yes |
| 1 | 1 | 9.10 | 0.03 | 0.03 | 3.70 | 1 | yes |
| 2 | 2 | 10.37 | 0.17 | 0.00 | 3.47 | 1 | yes |
| 3 | 3 | 9.27 | 0.30 | 0.00 | 3.71 | 1 | yes |
| 4 | 4 | 8.30 | 0.00 | 0.00 | 3.61 | 1 | yes |
| 5 | 5 | 8.30 | 0.20 | 0.03 | 3.79 | 1 | yes |
| 6 | 6 | 9.23 | 0.13 | 0.00 | 3.57 | 1 | yes |
| 7 | 7 | 9.30 | 0.00 | 0.00 | 3.35 | 1 | yes |
| 8 | 8 | 10.33 | 0.40 | 0.00 | 4.28 | 1 | yes |
| 9 | 9 | 9.13 | 0.20 | 0.00 | 3.73 | 1 | yes |
Episode 3 (seed 3) is the pilot's ep-76-style glitch case: now 3.71 deg max.

Artefacts (/tmp/claude-1000/pilot_v2_eye10/): ep00_seed0.mp4 ... ep09_seed9.mp4 (left: wrist cam0 decoded from the
final dataset, 480x360; right: third-person render re-simulated from the seed, trimmed exactly as the runner trims;
strip below: hand speed 0-0.5 m/s white, closure action red, 0.03 m/s rest line grey, cursor), contact_sheet.png
(one row per episode, 6 frames), stats.csv.
Datasets: /home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/sim_data/pilot_v2_eye10_{raw,480,graspproj,graspproj_chunkrel}.

## Tests
- New: test_writer::test_task_string_is_the_real_one, test_runner::test_trim_rest,
  test_runner::test_pilot_rotation_jump_plan_fixed, test_runner::test_gripper_blocked_fails_episode,
  test_style_pool::test_demo_path_cuts_tracking_glitch.
- Pool: 156/163 (unchanged, identical kept set).
- Solve: seed0 1000 18/20 (2x table_penetration, gate >= 18/20 met); seed0 2000 19/20 (1x gripper_blocked, seed 2003:
  gate 20/20 NOT met, see Concerns).
- Full suite (once, sequential, 22 min): 211 passed, 2 xfailed, 1 failed: test_replay_roundtrip_reanchoring. Cause:
  the test assumed the first written frame is the exact start pose (sim L and regrounded L differ by a shift only);
  with the leading rest trimmed it is up to 8 frames later and the hand's idle drift adds a small yaw (0.9 mm path
  error vs 1e-4 tolerance). Fixed in the test (commit c9d8428): align by the planar transform from the first frame,
  asserted level and at the same height. test_replay.py rerun: 9/9 passed. (The full suite was not rerun a second time.)

## Concerns
1. Solve seed0 2000 = 19/20. Seed 2003 was a "success" before; re-simulated (t14b/ep29.py 2003): the gripper rubs a
   distractor box during the reach, 33 deg off the plan, with per-frame steps up to 9.6 deg (> 8.33) as it frees
   itself. The gate is doing its job (that episode would have put a rotation jump in the data); I did not loosen
   it or the solve gate. The root cause is distractor placement: distractors avoid the start point and the
   cube/tray footprints (+ 0.12 m), not the gripper's reach path. A cheap start->cube segment keep-out would not
   have caught seed 29 (its distractor sits 0.164 m from the segment vs 0.159 m clearance; t14b/corridor.py), so a
   real fix needs plan-aware placement (e.g. reject distractors within X of the planned gripper sweep), which also
   changes the rng stream (every later draw) and needs a pool re-sweep. Decision for you: (a) accept 19/20 with the
   gate (rejection costs ~0.2-5% of attempts), (b) plan-aware distractor placement (new task), (c) raise
   MAX_TRACK_ROT_DEG above 33 deg to let 2003 pass (it would then keep a 9.6 deg/frame step; not recommended).
2. Remaining length gap ~+3.4 s is dominated by the close block (+1.7 s) and the release pause (+1.4 s); the brief
   kept both out of scope.
3. The start-rest metric on real data is shortened by SLAM jitter at 30 fps; the trim matches the measured metric
   (p50 0.18-0.20 vs 0.23 s), not the demos' "true" idle (15 Hz p50 0.40 s).
4. The eye10 sample is small (10); its start rest p90 0.41 vs real 0.60 s and length p50 9.20 vs predicted 9.37 s
   on the 500.

## Scripts (scratchpad t14b/)
jumpdiag.py, ep29.py, pooldiag.py, trackerr.py (+trackerr.csv), rest.py, phases.py (+phases_pilot_v1_raw.csv),
trimsim.py, gap.py, closediag.py, closeact.py, closeplan.py, corridor.py, pooldiff.py, eye10.py.
Scratchpad: /tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/t14b/

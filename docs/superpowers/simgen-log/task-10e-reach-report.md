# Task 10e: reach timing from the demo. Report

**Status: DONE_WITH_CONCERNS.** The main concern: sim peak speeds during the reach motion are about 2-3x the demo's (see Concerns).

**Commit:** `d200843 feat(simgen): reach timing from the demo (idle wait + rotation/translation profiles)` on `feat/simgen` (base 1af54f5). Not pushed.

## Round 1 (NEEDS_CONTEXT, resolved)
With profiles over [frame 0, pre-grasp] and no clearance, the pool dropped to 155/163:
- Episode 24 went from 5/5 to 4/5 (seed 3, `table_penetration` 2.02 mm).
- Its demo translates before it rotates, so the unturned gripper was carried low (plan alone, without physics: -0.6 mm mid-reach).

The coordinator ruled:
- clear the table at each knot (option 1);
- split the reach into an idle wait plus the motion profile;
- keep the tray-yaw wrap;
- reuse `demo_video.py`;
- the `reach_profiles` map is fine as the pool format.

## Implementation (d200843; timing SUPERSEDED by fix rounds 1 and 2 below)
> The reach timing described here (`reach_idle` fraction, `_seg_time` duration stretched to
> `approach_s`) was replaced by the demo durations (fix 1) with a segment-time floor on the
> motion (fix 2). The profiles, onset, clearance and tray-yaw parts still hold.

- **skills.py**
  - `REACH_KNOTS = 16`.
  - `SkillStyle.reach_idle` (default 0) and `reach_rot` / `reach_trans` (default linear).
  - `_Chain.profiled_move`:
    - holds the start pose for `idle` x the reach duration (one waypoint, only if idle > 0);
    - then knot k at (idle + (1 - idle) tau_k) x the duration, with position = lerp(p_k) and rotation = slerp(r_k);
    - the last knot is exactly the pre-grasp;
    - the reach duration (`_seg_time`) and `stretch` to `approach_s` are unchanged;
    - the pre-grasp -> grasp push is still a separate segment;
    - `Plan` is unchanged.
  - Clearance: `_clear_table` is factored out of `_grasp` (same rule). Each intermediate knot is raised in z so the open gripper's mesh stays TABLE_CLEARANCE above the table.
- **style_pool.py**
  - `reach_end`: the last frame before contact where the root is >= `pregrasp_dist` from its contact-frame position, else the contact frame (0/163 episodes needed that fallback).
  - `motion_onset`: the first frame more than `ONSET_DIST` = 1 cm or `ONSET_ANGLE_DEG` = 3 deg from frame 0.
  - `progress_profiles`: over [onset, pre-grasp], clipped, running max, end = 1 exactly, 16 knots. Linear below 5 deg / 2 cm (0/163 episodes).
  - `reach_profiles`: computes `reach_idle` = onset / pre-grasp frame, reading trajectories with `replay._clean` + `grounding.root_poses_L`.
  - The sweep uses each episode's profiles; the pool file gets `reach_profiles` for the kept styles.
- **grounding.py**: `Grounding.reach_profiles`, loaded from the pool file. Fixed the line-35 docstring (it now refers to `tray_period`). grounding.json is unchanged.
- **sampling.py**: `episode_style(reach=...)`. `_stat_pose` wraps release-point fallback tray yaws with `localize.tray_period` before the jitter std.
- **tray_shape.py**: removed `_collect_job`.

## Tests
- **New**
  - early-rotation profile reproduced (within 0.05);
  - clipping and monotonicity;
  - linear fallback;
  - motion onset;
  - `reach_end`;
  - pick follows (p_k, r_k) and ends at pre-grasp then grasp;
  - pick idle wait;
  - knots clear the table on a translate-before-rotate reach (some knots raised, z only, exactly to clearance);
  - fallback tray-yaw wrap;
  - pool CLI writes profiles;
  - the committed pool has profiles.
- **Updated**: the existing pick-index tests.
- **Full suite** (once, sequential, before the last rounding-only pool regen): 196 passed, 2 xfailed, 1 failed.
  - The failure was `test_committed_pool_has_reach_profiles`: the translation end stored as 0.9999999999999999.
  - Fixed by setting the profile end to exactly 1. I then regenerated the pool: 156/163, per-style results identical to HEAD.
  - test_style_pool reran: 10/10 passed. I did not rerun the whole suite: the change only affects the last knot value, and the plan already sets that knot to exactly the pre-grasp.
- **Solve** (same calls as test_solve_grounded):
  - seed0 1000: 18/20 (1002, 1017 `table_penetration`);
  - seed0 2000: 20/20;
  - max penetration on successes 0.75 / 0.70 mm;
  - no regression.

## Pool
156/163 kept (low distal 32/34). Per-style ok counts are identical to the HEAD pool.

## Pool check (plans only, each style in its own grounded scene, 156 styles)
- **Profile match.** |sim - demo| rotation fraction at half the motion time: median 0.0017, p90 0.0066, max 0.029. For translation, the median is 0.0016.
- **Rotation lead over the demo motion window**, at half the motion time:

  | Quantity | p50 | p90 |
  |---|---|---|
  | rotation done | 0.391 | 0.570 |
  | translation done | 0.317 | 0.457 |
  | rotation - translation | 0.087 | 0.251 |

- **Idle fraction:** p50 0.37, p90 0.54.
- **Motion duration:** demo p50 0.93 s; sim p50 0.48 s (sim/demo p50 0.54, p90 0.73).
- **Peak speeds**, both measured over the 16 knot segments:

  | | Demo p50 / p90 | Sim p50 / p90 | Sim/demo p50 / p90 |
  |---|---|---|---|
  | Linear (m/s) | 0.267 / 0.374 | 0.543 / 0.783 | 1.90 / 2.73 |
  | Angular (deg/s) | 72.8 / 107 | 217 / 329 | 2.77 / 4.99 |

- **Pre-10e linear reach, for comparison:** whole reach p50 0.74 s; peak 0.205 m/s (0.73x the demo) and 80 deg/s (0.96x the demo).

## Tray yaw std (all 163 episodes, 10 fallbacks)
- Before: 0.2082 rad (11.93 deg). After: 0.2108 rad (12.08 deg).
- Wrapping is kept as ruled. The fallback yaws 64.0, 49.8 and 69.5 deg wrap to -26.0, -40.2 and -20.5 deg.

## Artefacts
- `/tmp/claude-1000/simgen_demo_v6/seed0.mp4`, `seed1.mp4`, `seed2.mp4`, `contact_sheet.png`. All three succeed.
- `/tmp/claude-1000/simgen_demo_v6/seed1_strip.png`
- `/tmp/claude-1000/simgen_demo_v6/profiles.png`: episodes 24, 99 and 172, the least, median and most rotation lead. The sim curves overlay the demo curves.
- The package has no generate/render CLI. The v6 videos were rendered with `/tmp/claude-1000/task10c/demo_video.py`, the same script as v5.
- The check script is `scratchpad/t10e_check.py`. It was run with `uv run --with matplotlib`, an ephemeral install; the project venv has no matplotlib.

## Concerns
1. **Peak speeds are not close to the demo's.** The sim motion lasts about half the demo's, because the sim reach itself is short:
   - Whole reach: 0.74 s in the sim vs 1.43 s in the demo (p50).
   - `approach_s` subtracts `settle_s` and the track pre-window (about 0.77 s together), and the push takes its nominal share of the stretch.
   - As ruled, the duration and `stretch` are unchanged. So the idle wait plus the shaped profile give motion peaks of 1.9x (linear) and 2.8x (angular) the demo's, against 0.73x / 0.96x for the old linear reach.
   - Fixing this needs a timing decision, for example giving the reach its demo duration (onset to pre-grasp) and taking the remainder from the push.
2. **Clearance-raised knots break the exact lerp.** They depart from lerp(p_k) in z only. That is by design, but the sim translation curve on profiles.png can deviate slightly where this happens.

---

# Fix round 1: demo reach timing (user decision, option A)

**Status: DONE_WITH_CONCERNS.** Commit `d4bb003 fix(simgen): time the reach with the demo's idle, motion and push durations`, a separate commit after d200843. Not pushed.

## Change
- With a pool style, `pick` now runs:
  - a wait of `reach_idle_s` (demo frame 0 -> motion onset);
  - the 16 profile knots over `reach_motion_s` (onset -> pre-grasp);
  - the push over `max(push_s, segment-time rule)`, where `push_s` is the demo's pre-grasp -> contact time and the rule is speed / ROT_SPEED / MIN_SEGMENT_S;
  - then `settle_s` and the track window, unchanged.
- No `approach_s` stretch is applied with demo timing.
- `style_pool.json` stores `reach_idle_s`, `reach_motion_s` and `push_s` per kept style. The idle fraction field is dropped.
- `default_style()` keeps today's timing: no wait, segment-time moves, `approach_s` stretch.
- **`approach_s` consumers.** Grep over the package and tests:
  - It is set only by `sampling.episode_style` and read only by `skills.pick` (the stretch).
  - It is kept for styles without demo timing (`default_style`, a grounding without pool profiles).
  - `carry_s` and `retreat_s` are untouched.
- **Tests:**
  - `test_pick_reach_demo_timing` replaces the idle-fraction test. It checks the wait, the knot times, the push time, that `approach_s` is ignored, and that settle and track timing are unchanged.
  - New `test_pick_push_floored_at_segment_time`.
  - The committed-pool check now tests the duration fields.

## Results
- **Pool:** 156/163 (low distal 32/34). The kept set is unchanged. Episode 140, already excluded, went from 4/5 to 0/5.
- **Pool check** (156 styles, own scenes, plans only):

  | | Demo p50 / p90 | Sim p50 / p90 | Sim/demo p50 / p90 |
  |---|---|---|---|
  | Motion duration (s) | 0.93 / 1.42 | 0.93 / 1.42 | 1.000 / 1.000 |
  | Peak linear (m/s) | 0.267 / 0.374 | 0.282 / 0.411 | 1.04 / 1.23 |
  | Peak angular (deg/s) | 72.8 / 107 | 114 / 200 | 1.53 / 2.52 |

  - The profile match is unchanged: median 0.0017.
  - The angular excess is not a timing problem. The demo keeps turning during its push: pre-grasp -> contact rotation is p50 21.5 deg, p90 35.0 deg.
  - The sim push is a pure translation at the grasp rotation, so the sim reach must turn more: 52.4 deg vs the demo motion's 29.9 deg (p50), a ratio of p50 1.64, p90 2.75.
- **Total episode duration (plan):** p50 8.59 s vs 7.58 s with the pre-10e timing. The change is p50 +0.97 s, p90 +1.54 s.
  - Grasp arrival now equals the demo contact time (p50 2.13 s, p90 2.70 s).
  - The extra time is the settle plus the track window that follow it.
- **Still time at the grasp before the lift:** p50 1.97 s, p90 2.38 s. That is `settle_s` 0.40 s (fixed) plus the replayed track window, p50 1.57 s, p90 1.98 s. Not changed.
- **Solve:** 1000: 18/20 (1002, 1017 `table_penetration`); 2000: 20/20. Max penetration on successes 0.75 / 0.69 mm. No regression.
- **Full suite** (once, sequential, at the end, after the final pool regen): 198 passed, 2 xfailed.

## Artefacts
- `/tmp/claude-1000/simgen_demo_v6b/seed0.mp4`, `seed1.mp4`, `seed2.mp4`, `contact_sheet.png`. All three succeed.
- `/tmp/claude-1000/simgen_demo_v6b/seed1_strip.png`
- `/tmp/claude-1000/simgen_demo_v6b/profiles.png`
  - Normalized profiles, identical to v6. `/tmp/claude-1000/simgen_demo_v6/profiles.png` was regenerated with the same curves.
- Rendered with `/tmp/claude-1000/task10c/demo_video.py`. The package has no generate/render CLI.

## Concerns
1. **Angular peak is 1.5x (p50) / 2.5x (p90) the demo's.** The cause is the push design, not timing: the demo turns about 22 deg during its push, the sim none.
   - Matching it would need the push to rotate (slerp from the pre-grasp rotation to the grasp rotation), with the pre-grasp rotation taken from the demo pre-grasp frame.
   - That is a design change; I did not make it.
2. **Episodes are about 1 s longer (p50).** Of the hold at the grasp, 1.6 s (p50) is the replayed track window. It is reported for the later pause decision and was not changed.

---

# Fix round 2: segment-time floor on the reach motion (review Important #1)

**Status: DONE.** Commit `10410f1 fix(simgen): floor the demo reach motion time at the segment-time rule`, a separate commit after d4bb003. Not pushed.

## Change
- In `_Chain.profiled_move`, `motion_s = max(demo reach_motion_s, _seg_time(start, pre-grasp))`, exactly as the push is floored. Without demo timing it is still the segment time.
- A comment in `profiled_move` and `pick` states that clearance is enforced at the knots only, and that the runner's 1 mm table-penetration check on the executed episode is the gate.
- **Tests:**
  - new `test_pick_reach_motion_floored_at_segment_time`: a 0.05 s demo motion is slowed to the segment time;
  - new `test_reach_window`: onset 24, pre-grasp 80, and the no-motion fallback (49, 49);
  - `test_pick_reach_demo_timing` now uses a motion longer than the segment time.
- The old top "Implementation" section is marked superseded.

## Mixed draws
200 draws through run_episode's path (`sample_scene`, randomization, `sample_style`), plans only. Peaks are knot-segment speeds, sim ÷ the demo of the drawn style.

| | p50 | p90 | max |
|---|---|---|---|
| Peak linear, before the floor | 1.28 | 2.45 | 5.42 |
| Peak linear, after | 1.08 | 1.78 | 3.03 |
| Peak angular, before the floor | 1.72 | 2.97 | 5.82 |
| Peak angular, after | 1.40 | 2.42 | 4.97 |

- The floor applies in 85/200 draws (42.5%).
- Sim motion time after the floor: p50 1.00 s, p90 1.57 s, max 1.99 s. The demo motion of the drawn style: p50 0.90 s, p90 1.53 s.
- The floor is a constant-speed bound on the whole motion, so a sharply shaped profile can still peak above `speed` / ROT_SPEED within single knots.
- The angular excess also includes the push-rotation cause from fix round 1.

## Results
- **Pool:** 156/163, per-style counts identical to the previous commit. Note: the sweep runs each style in its own grounded scenes, where the floor rarely applies.
- **Solve:** 1000: 18/20 (1002, 1017 `table_penetration`); 2000: 20/20. Max penetration on successes 0.75 / 0.69 mm. No regression.
- **Full suite** (once, sequential): 200 passed, 2 xfailed.
- **Seeds 0-2:** the floor applies to all three, so they were re-rendered.

  | Seed | Style episode | Demo motion (s) | Segment time (s) |
  |---|---|---|---|
  | 0 | 48 | 0.733 | 0.743 |
  | 1 | 106 | 0.600 | 1.105 |
  | 2 | 109 | 0.667 | 1.060 |

## Artefacts
- `/tmp/claude-1000/simgen_demo_v6c/seed0.mp4`, `seed1.mp4`, `seed2.mp4`, `contact_sheet.png`. All three succeed.
- `/tmp/claude-1000/simgen_demo_v6c/seed1_strip.png`
- Mixed-draw script: `scratchpad/t10e_mixed.py`.

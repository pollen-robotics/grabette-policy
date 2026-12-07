# Task 10e fix 2 review (d4bb003..10410f1)

**Verdict: Resolved.**

- Important #1: `profiled_move` now uses `motion_s = max(demo motion_s, _seg_time(T0, T, style))`, and `seg` when `motion_s` is None. `_seg_time` already includes MIN_SEGMENT_S, so the old floor is subsumed. Same pattern as the push floor.
- New `test_pick_reach_motion_floored_at_segment_time` checks that a 0.05 s demo motion is slowed to the segment time. The existing demo-timing test was updated to use a motion longer than the segment time, so it still tests the non-floored path.
- Minors: direct `test_reach_window` (onset 24, pre-grasp 80, fallback (49, 49)); knots-only clearance comment present in `profiled_move` and `pick`; the old Implementation section in the report is marked superseded.
- Ran the 8 reach/floored tests in test_skills.py and test_style_pool.py: all pass.

New findings: none.

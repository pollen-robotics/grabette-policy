# Task 10e review (base 1af54f5, head d4bb003)

### Spec Compliance
**Compliant.** I checked every requirement and every binding ruling against the diff and found no missing, extra or misunderstood item. Line numbers below are from the head files in the worktree.

- Profiles: `reach_end` (style_pool.py:37-42) uses the brief's pre-grasp definition and falls back to the contact frame. `progress_profiles` (style_pool.py:54-79) computes the geodesic rotation ratio and the projected translation ratio, clips to [0, 1], applies a running max, uses the 5 deg / 2 cm linear fallback and resamples to K = 16.
- Ruling 1 (clearance): `_clear_table` (skills.py ~375) is factored out of `_grasp` with the same rule and is applied to every intermediate knot with the open-finger mesh (skills.py:460-463). `test_pick_reach_knots_clear_the_table` uses a profile that translates before it rotates and asserts that at least one knot is raised.
- Ruling 2 (idle and onset): `ONSET_DIST` = 0.01 m and `ONSET_ANGLE_DEG` = 3.0 are named constants (style_pool.py:33-34), and `motion_onset` (style_pool.py:45-51) uses them. The profiles are computed over `T[k0:k1+1]`, the window [onset, pre-grasp] (style_pool.py:103). `profiled_move` holds the start pose for the idle, then runs the knots.
- Ruling 3 (tray-yaw wrap): `_stat_pose` (sampling.py:98-109) wraps with `localize.tray_period`, and a unit test covers it.
- Ruling 4 (renders): no render CLI was added.
- Ruling 5 (pool format): `reach_profiles` is stored as a map in style_pool.json (style_pool.py:175-178) and loaded at grounding.py:777.
- Ruling 6 (demo durations):
  - The three durations are computed as specified: idle = k0/fps, motion = (k1-k0)/fps, push = (kc-k1)/fps (style_pool.py:105-106).
  - The push is floored at the segment-time rule with `move(min_dt=push_s)` (skills.py:469).
  - `approach_s` is dropped only when `reach_motion_s` is set (skills.py:465-469).
  - `settle_s` and the track window are untouched. `test_pick_reach_demo_timing` asserts this.
  - `default_style()` keeps the old timing: `reach_motion_s` is None, so `profiled_move` falls back to `_seg_time`, followed by the stretch.
- Folded minors: the grounding.py:35 docstring is fixed, and `tray_shape._collect_job` is removed.
- Constraints:
  - `git diff --stat 1af54f5 d4bb003 -- .../grounding.json` is empty, so grounding is unchanged.
  - Nothing outside libs/grabette-simgen was touched. No predicates or gates were changed.
  - The pool keeps 156/163 and has 156 profile entries; I checked this with an aggregate script.

Items I could not verify from the diff:
- The solve results (18/20 and 20/20) and the full suite count (198 passed, 2 xfailed). I did not re-run them, as instructed.
- That per-style ok counts match HEAD apart from episode 140 (4/5 -> 0/5, already excluded). The diff of style_pool.json shows only that one per_style_ok line changed.
- The renders and profile plots in /tmp.

### Strengths
- The change is small and well placed. `Plan` is unchanged, and `_Chain.profiled_move` reduces exactly to `move` for linear profiles with no wait. A test checks this against `Plan.sample` (test_skills.py:230-233).
- Several edge cases are handled by construction:
  - The onset is searched only in `T[:k1+1]` (style_pool.py:87), so it can never come after the pre-grasp frame.
  - Frame 0 can never count as moved, so the onset is at least frame 1 whenever the hand moves.
  - The last knot is exactly T (skills.py ~373), the profile end is forced to 1 (style_pool.py:72), and the first knot is skipped.
- The tests check real behaviour, not mocks:
  - knot times and positions, recovered by projection and by geodesic ratio;
  - the exact z-only lift to TABLE_CLEARANCE;
  - push floor equal to the measured rule;
  - settle and track offsets unchanged.
- No remnants of the old `reach_idle` fraction remain; a grep finds no `reach_idle\b` or `idle_frac`.
- Consumers of the new fields:
  - Risk checked: whether other code consumes the new fields or `approach_s`. I grepped the package and tests.
  - `episode_style` is the only producer and `pick` the only consumer.
  - `approach_s` is read only at skills.py:467.
  - `write_pool`'s only caller is cli.py:214, which passes `sweep` rows, and those carry `"reach"`.
- Timing of `place`:
  - Risk checked: whether `place` relies on the pick timing. I read runner.py:77-79 and skills.py:483-504.
  - `place` starts from the last pick waypoint and stretches relative to `scene_state.t`, so it does not depend on pick's absolute timing.
- Pool aggregates:
  - Profiles have first = 0 and last = 1 for all 156 entries; none is linear; no entry has idle = 0.
  - Motion is 0.200-1.800 s (p50 0.933).
  - Push is 0.467-1.133 s.

### Issues
#### Critical
None.

#### Important
1. **The reach motion has no speed floor, only MIN_SEGMENT_S** (skills.py ~366, `motion_s = max(motion_s, MIN_SEGMENT_S)`).
   - The push is floored at the segment-time rule, but the motion is not.
   - `sample_style` draws the style episode independently of the scene episode (sampling.py:174 vs `sample_scene`). So in the sim, the start -> pre-grasp distance and angle generally differ from the style demo's, while the demo's `reach_motion_s` is used unchanged.
   - The pool contains a style with `reach_motion_s` = 0.200 s, already at the floor. Its 15 knot segments are about 13 ms each.
   - The report's peak-speed check (1.04x linear, 1.53x angular p50) was run only with each style in its own scene. Mixed style/scene draws are not measured.
   - The report itself notes the sim reach turns about 1.6x more than the demo motion, because the push does not rotate.
   - Ruling 6 asks for exactly the demo motion duration, so this is per spec. Still, it is a velocity-spike risk that the ruling did not address explicitly. Options:
     - floor `motion_s` at `_seg_time(T0, T)`, as the push is floored;
     - or report peak speeds on generated (mixed) scenes and accept them explicitly.
   - Controller decision.

#### Minor
2. **Clearance applies to knots only, not between them** (skills.py:460-463, `clear` on knot poses).
   - `Plan` lerps and slerps between knots. A segment from a raised knot to an unraised one, or a segment that rotates while low, can in principle dip below TABLE_CLEARANCE between knots.
   - With 15 dense knots the dip is small, and the physics penetration check is the real gate. A one-line comment noting this would help.
   - The path stays continuous: the lift is in z only and the neighbouring knots are untouched.
3. **`reach_window` has no unit test** (style_pool.py:82-87).
   - It is the function that guarantees onset <= pre-grasp and the no-motion fallback (onset = k1, motion 0, floored to 0.2 s).
   - `motion_onset` and `reach_end` are tested separately, but not their composition.
4. **`simgen style-pool` now needs the clean dataset** (style_pool.py:97-98, via `meta["clean_root"]`).
   - `test_style_pool_cli` skips when the data is absent (test_style_pool.py:127-128), so the CLI test silently loses coverage on machines without it.
   - Acceptable, but worth a note in the CLI help or docstring.
5. **The report is partly stale.** Its top "Implementation" section still describes the superseded design: `SkillStyle.reach_idle` as a fraction, and `stretch` to `approach_s` unchanged. Only the "Fix round 1" section matches d4bb003. Readers should take the last section as authoritative.
6. **Test output noise:** a third-party `DeprecationWarning` (hppfcl -> coal) appears on every pytest run. It predates this diff and is not caused by it. I saw it in the one focused run: `test_skills.py -k "reach or push or approach or phase_timing"` gave 6 passed, 1 warning.

### Assessment
**Task quality:** Approved

**Reasoning:** All brief requirements and rulings 1-6 are implemented as specified, with tests that check real behaviour. Grounding is unchanged, the pool keeps 156/163, and no old idle-fraction code or orphans are left. The one Important item is a design-level velocity risk (no segment-time floor on the demo-timed motion when the style and scene come from different episodes). It follows the user's ruling literally, so it does not block. It should go to the controller for a decision.

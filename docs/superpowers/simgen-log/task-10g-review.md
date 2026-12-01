# Task 10g review

(Line numbers are diff-file lines of task-10g-review-code.diff, with the new-file context given as skills.py etc.)

## Spec Compliance
- ✅ Retime only: `_eased` (diff 188-239) reuses the old samples' exact poses and adds only poses interpolated on the same lerp + slerp path (`_interp`, diff 236); the middle is a pure shift.
- ✅ Math (derived independently):
  - g' = 3s^2 - 2s^3 = s^2 (3 - 2s) >= 0 on [0,1], zero only at s = 0, so h is strictly increasing (no backwards motion).
  - h(tau) = 2U g(tau/2U) gives h' = g'(s): h'(0) = 0 so speed is 0 at the boundary (linear and angular alike, as only time changes); h'(2U) = 1, h''(2U) = g''(1)/2U = 0, h(2U) = U. This matches the old timing (u = tau - U) in value, velocity and acceleration. h''(0) = 0 too.
  - Peak speed in the window <= the old speed (h' <= 1), so the segment-time floor and the scaled timing are never violated by easing.
  - Window continuity: start 2Ui -> Ui = (2Ui - Ui); end end-2Uo -> L-Uo = (end-2Uo-Ui). Windows do not overlap since w <= half of the demo time gives Ui + Uo <= L.
  - Duration = L + Ui + Uo exactly (diff 213); each is the plan time of w of demo time. Claim holds.
  - Interaction with `_scaled_dur`/floor: easing acts on the already scaled and floored offsets (u), and U is measured in that plan time through np.interp(d, u), so uniform scaling and the reach's idle (unscaled) + motion (scaled) mix are both handled. Short phases: w = min(EASE_S, demo/2), tested.
  - Edge cases: Ui = 0 or Uo = 0 never reach the 2*U division (strict `<`/`>` guards); brentq brackets valid (rhs in [0, 0.5)); x == L maps to `end`.
- ✅ Index alignment of `d` vs offsets: reach D.t[:ic+1] vs [0, off] (n+1); carry D.t[ic:ir+1] (D.t_carry = lift-off, same slice as `_carry_warp`); retreat D.t[ir:] vs [0, t[k+1:]-t[k]]. Consistent.
- ✅ Boundaries eased: reach end, carry start/end, retreat start/end; reach start left (p50 0.014 < 0.02) per brief rule. Fallback A untouched.
- ✅ Plan.sample, grounding data, predicates, thresholds, 0.8 gate untouched in the diff. No forbidden packages touched.
- ✅ M1 (GRIP_HOLD_S 0.1 s, `ch.wait` after the squeeze; test checks it), M5, M6 (30 deg, report claims re-measure 30.4), M7 (`_fallback_reason`, same logic as the two inlined expressions), M10, M11 (warning + dead branch removed; the committed pool must contain t_liftoff, which the updated test asserts).
- ⚠️ Cannot verify from the diff: pool 156/163, solve 18/20 and 20/20, suite 207 passed, the boundary and mixed-draw numbers, the artefacts. Taken from the report; the marker comment in test_sampling.py states the same numbers.

## Strengths
- Math is right and documented concisely in the docstring; the unit tests check each stated property (boundary speed, C1 at the inner ends, on-path, exact duration, one-end, short phase) on a constant-speed phase with a non-trivial rate.
- `no_ease` fixture keeps the Task 10f warp tests meaningful.
- Honest report: names the +1.1 s duration cost, the reach bell-correlation drop, and the un-eased reach start.

## Issues
### Critical
None.
### Important
None.
### Minor
1. skills.py `place` (diff 355-369): `D`, `ic`, `ir` are bound inside the first `if warped is not None:` and silently reused by the later retreat `if`. Correct today, fragile if the first branch is edited. Fix: bind D/ir before the branch.
2. test_skills.py (diff 688): `len(placed) > len(D.t) - D.index(D.t_contact) + 2` is a weak check that dense windows were added; it would pass with fewer than the intended waypoints. Low value, acceptable.
3. Design trade-off the user should see (report concern 1-2): +12% episode duration (+1.1 s p50) and reach bell correlation 0.79 -> 0.70; a quartic map costs 2x U per end. Not a defect; relay it.
4. Warning in grounding.py (diff 16-18) fires on every `load_grounding` call, not "once" in the strict sense; Python's default filter dedups per call site only. Acceptable.

## Assessment
**Task quality:** Approved
**Reasoning:** The time map is monotone, rest-to-rest at the boundary, matches the demo timing in value/velocity/acceleration at the inner end, grows duration by exactly the windows' plan time, and composes correctly with `_scaled_dur`, the floor and short phases; the retime-only, no-loosening constraints hold and the gate numbers are consistent across report and markers. Only minor maintainability points remain.

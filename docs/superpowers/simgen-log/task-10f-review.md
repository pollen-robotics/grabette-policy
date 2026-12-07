# Task 10f review (10410f1..ad645cf: d27674b, 72ec385, ad645cf)

### Spec Compliance
- ✅ Spec compliant (brief + design + the three controller amendments), with two small deviations that are reasonable and covered by evidence (Minor 1, 2) and one process gap (Important 2).
  - Reach warp: the demo path is re-anchored on the sim grasp. The start correction is w = 1 − minjerk, full through the idle and 0 from the pre-grasp. Timing uses the length ratio clipped to [0.7, 1.5], with a segment-time floor (skills.py:590-624).
  - Carry: runs from the demo lift-off (amendment 1). The tray is mapped by its yaw representative mod period (skills.py:568-575). The release raise follows the z_release rule. The correction is measured against the anchored lift-off pose. The retreat is rigid in the tray frame (skills.py:627-690).
  - Lift-off uses 3 mm / 1 deg as separate constants; the reach onset keeps 1 cm / 3 deg (style_pool.py LIFTOFF_*, `motion_onset` parameterised). This is amendment 2.
  - Fallback A is per-segment quintic minimum jerk, emitted every 1/15 s, with no corner blending (skills.py:503). This is amendment 3. It triggers on no demo, correction, clearance (> 5 mm raise), tray wall, and no vision (carry/retreat).
  - Close sequence: rest → 0.3 s pause → ramp → squeeze → carry (skills.py:710-722). The release is sequential.
  - Pairing uses k = 5 on start→cube, cube→tray and relative yaws (sampling.py nearest_styles). The rng stream is unchanged.
  - The pool is under 5 MB. Plan.sample and grounding.json are untouched. default_style() takes the fallback.
  - The Task 10e orphans are gone: `git grep` at the head finds no reach_profiles / profiled_move / REACH_KNOTS / reach_motion_s / push_s / reach_rot / reach_trans / progress_profiles / stretch / ch.move.
- ⚠️ Cannot verify from the diff:
  - The pool count (156/163), the solve gates (1000 18/20, 2000 20/20), the fallback rates and the close-onset gap are all taken from the report. I did not re-run them.
  - The full suite was not re-run after round 2, which regenerated the pool (see Important 2).
  - The round-2 artefacts (v7b) do not include a regenerated strip or side-by-side; those are still the round-1 ones in v7.

### Controller observation (seed 1 / ep 68: carry rises in ~0.1-0.15 s vs ~0.4 s for the demo): not reproduced; it is a misreading of the plot
Checked with planning-only scripts (scratchpad `rev10f_carry.py`, `rev10f_plot.py`, `rev10f_zoom.py`; zoomed plot `rev10f_carry_zoom.png`).
- **Time scaling:** for the seed-1 carry, warped length 0.292 m against demo 0.290 m gives scale 1.007 and a duration of 1.607 s against the demo's 1.600 s. No compression.
- **Start-correction derivative:** w = 1 − minjerk has zero first and second derivatives at τ = 0. The correction adds no velocity at the carry start; its velocity peaks mid-carry.
- **Resampling:** the lift-off frame is an exact sample (style_pool.py, `ks` includes `kl`). Sim waypoint segment speeds equal the demo's:
  - Plan: 0.017 / 0.019 / 0.063 / 0.133 / 0.227 / 0.280 / 0.333 / 0.359 m/s.
  - Demo: 0.017 / 0.021 / 0.059 / 0.130 / 0.221 / 0.276 / 0.327 / 0.350 m/s.
- **Same estimator as profile_compare.py** (30 Hz gradient + 0.1 s moving average), sim aligned at its carry start and demo at its lift-off. Speeds at 0.1 / 0.2 / 0.3 / 0.4 / 0.5 s:

  | | 0.1 s | 0.2 s | 0.3 s | 0.4 s | 0.5 s |
  |---|---|---|---|---|---|
  | demo (m/s) | 0.025 | 0.094 | 0.214 | 0.304 | 0.348 |
  | sim (m/s) | 0.025 | 0.098 | 0.217 | 0.305 | 0.350 |

  The two curves overlay.
- **Why the plot misleads:**
  - profile_compare.py aligns the demo at its contact (t = 0) but the sim at its close start. The sim carry begins at +1.20 s and its rise runs from +1.33 to +1.74 s, which is 0.4 s.
  - On a 9 s wide panel, 0.4 s is about 20 px.
  - The demo's visible rise is also preceded by its contact → lift-off drift.
- **Related real effect (Minor 4):** when the scale is below 1, the whole carry is sped up uniformly, its start included. In seed 0 (scale 0.81) the first segment is 0.10 m/s against the demo's 0.081.

### Strengths
- The warp is compact and readable:
  - `_corrected` applies a translation plus a scaled rotation vector.
  - `_tray_map` resolves the yaw period.
  - `_scaled_dur` and `_raise_clear` are each a few lines and match the design wording.
- Fallback criteria are measured honestly. The carry correction is taken before the release raise. The clearance raise is reported separately and capped.
- The tests check real behaviour:
  - identity warp, both synthetic and on 10 real demos in their own scenes;
  - weight 0 from the pre-grasp on and at the release;
  - rigid retreat;
  - release raised exactly to the rule;
  - fallback on correction, no vision and clearance;
  - close order with the hand still, sampled every 10 ms through Plan.sample.
- Markers and comments state true numbers: the solve history, the OPEN_TO_ONSET_S evidence and the LIFTOFF rationale.
- The six choices beyond the brief each have evidence:
  - 1 (raise ≤ 5 mm instead of strict fallback), 2 (held cube ≥ 0) and 3 (release raise excluded from the criterion) are sound.
  - 5 (OPEN_TO_ONSET_S 0.4 s) fills a gap in the design: going from sim open to the demo onset angles. It is backed by data (145 → 156).
  - 6 (WARP_MAX_TRANS_FRAC 0.6) is within the brief's latitude and meets the target (reach 12.8% < 20%).
  - 4 is acceptable but is a small spec deviation (Minor 1).

### Issues
#### Critical (Must Fix)
None.

#### Important (Should Fix)
1. **The replay round trip fails for an unexplained reason and is hidden by a non-strict xfail** (tests/test_replay.py:130-131).
   - Task 10c fix 2 had removed the marker because the test passed. This task makes it fail again (not_lifted).
   - The cause is not isolated. A non-strict xfail passes whether the test fails or passes, so it will never report again.
   - The implementer's hypothesis is cheap to test: the replay commands the recorded, cube-blocked finger angles and so loses the squeeze. Isolating it means replaying with the commanded fingers, or comparing recorded and commanded angles at the hold.
   - Why it matters: if it holds, the recorded action stream of a generated episode does not reproduce its own grasp. That is a property of the data this task produces, even if the grasp-projection converter later masks it.
   - Fix: confirm or refute the hypothesis, then use a strict xfail with the verified reason (or fix the cause).
2. **The full suite was not run after the final pool regeneration.**
   - The brief says "Full suite once at the end". Round 2 regenerated style_pool.json, which changes the seed draws that test_replay and test_runner depend on, but ran only test_style_pool, test_skills and test_sampling.
   - The last full run (202 passed, 3 xfailed) is against the round-1 pool. One sequential run closes this.

#### Minor (Nice to Have)
1. **The squeeze replaces the "hold"** (skills.py:714-720).
   - The design says: demo ramp to contact, then *hold* GRIP_SETTLE_S, then the carry. The code instead ramps from the contact angles to the demo's contact + 0.6 s squeeze over GRIP_SETTLE_S, and the carry starts as soon as the command arrives. No settled hold is left before the lift.
   - The evidence for the squeeze target is sound (style 36), and the gates pass because the carry starts nearly from rest. It should still be stated as a deviation, or a short hold should be added.
2. **The idle keeps the demo's drift** (skills.py:606-607). The design says "idle: as now", meaning a still wait. The code applies the full correction through the idle, so the demo's sub-1 cm / 3 deg drift is replayed. This is harmless and is disclosed in the report and the module doc.
3. **Velocity steps remain at the other warped phase boundaries** (skills.py:612, 688, 689). Demo speed at the boundary where the sim starts or stops from rest, on the 156 pool paths at 15 Hz (p10 / p50 / p90):

   | Boundary | p10 | p50 | p90 |
   |---|---|---|---|
   | Reach end (into contact) | 0.020 | 0.051 | 0.096 m/s |
   | Carry start | 0.011 | 0.029 | 0.138 m/s |
   | Carry end (into release onset) | 0.021 | 0.048 | 0.113 m/s |
   | Retreat start | 0.027 | 0.052 | 0.154 m/s |

   The carry start fixed in round 2 is now the smallest of the four. The design accepted "come to rest" without easing, so this is not a defect against the spec. It is the same class of hard start/stop the user complained about; worth a controller decision (e.g. a short ease at each boundary).
4. **Uniform length-ratio time scaling also scales the start** (skills.py:583-587, 687-688). A correction that shortens the path mid-carry speeds up the whole carry (seed 0: scale 0.81, first segment 0.10 against the demo's 0.081 m/s). This follows the design as written; noted for the stats.
5. **Garbled module-doc sentence** (skills.py:37-39), left by the round-1 splice: "The sim tray (tray yaw representative closest to the demo's), raised if the held cube would end below the `z_release` rule". The verb and the release pose are missing. The line is also far over the file's width. The demo_paths docstring wrapping (style_pool.py:75-77) and the provenance f-string line are overlong too.
6. **Comment number mismatch** (skills.py:102): the reach rotation p95 is "31 deg", the report says 30 deg.
7. **Duplicated fallback criterion** (skills.py:616 and 679): the same expression appears in `_reach_warp` and `_carry_warp`. A one-line helper would keep the two in sync.
8. **`_in_tray_walls` has no unit test** (skills.py:551). The function is triggered by 0.5% of draws in round 1. A two-case test, one box straddling a wall and one clear, would pin its logic.
9. **Weak timing assertion** (tests/test_skills.py:446): `rel=0.5` on the first carry offset. The exact expected value, (t[il+1] − t[il]) × dur / (t_release − t_liftoff), is computable.
10. **The pool test does not check `t_liftoff`** (tests/test_style_pool.py:137): it should be among the samples and lie between t_contact and t_release.
11. **A stale pool file silently drops everything to the fallback** (grounding.py:777). A pre-10f pool file has no "demo_paths", which silently means 100% fallback A. The sha256 and spec-hash checks do not catch it. A warning when the pool has episodes but no demo_paths would surface it. The `"t_liftoff" in p` compatibility branch (sampling.py:240) is the same kind of speculative compatibility code.

### Assessment
**Task quality:** Needs fixes
**Reasoning:**
- The implementation matches the brief, the design and all three amendments.
- The orphans are removed cleanly and the tests exercise the real warp behaviour.
- The controller's seed-1 concern is a plot-alignment artefact: the warped carry reproduces the demo's speed profile from lift-off to within a few mm/s, with no time compression.
- Two things stop it being trusted as final:
  - The replay round-trip regression is hidden behind a non-strict xfail with no isolated cause.
  - The required final full-suite run was skipped after the last pool regeneration.
- Both are small to close. The Minor items are cleanup or design follow-ups; the velocity steps at the phase boundaries are worth a controller decision.

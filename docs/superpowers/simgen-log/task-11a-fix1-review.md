# Task 11a fix round 1 review

## Finding Verdicts
- [Critical] Solve 1000 distractors: ADDRESSED in code (randomize.py:87 PATH_CLEARANCE, :117 _hand_path_xy, :171-173 rejection; deterministic, rng stream only gains skipped tries). Test test_randomize.py:680 checks 200 seeds. Reported results (pool 156/163, solve 1000 18/20, 2000 20/20) are unverified claims from the report; gates not loosened. The two remaining 1000 failures are the known frame-0 table_penetration.
- [Important] s2 far edge: ADDRESSED (realism_build.py:356-367 per-session threshold min(165, seed p10 - 5), edge needs beyond-plane median V < p10 - 10, else task.yaml fallback). s2 x1 0.54 -> 0.65 task.yaml, y1 0.54 -> 0.60 task.yaml per report. Test test_darker_session_edges added (synthetic 0.82 gain).
- [Controller] Eye check: ADDRESSED in simgen, converters untouched. Graspproj no-close traced to noise-free sim finger channel (runner.py:469 add_grip_noise, GRIP_NOISE_RAD = real/sqrt2, own rng stream, record only). Rotation jumps: skills.py `_scaled_dur` now also scales by rotation ratios; ROT_SPEED 1.5 -> 1.25. Residual 3/200 plans over 5 deg/frame are disclosed (demo's own speed).

## Judgement on specific questions
- Grip noise: applied after evaluate_success and trim_rest (runner.py:498-499), so the predicate and simulation are untouched. Writer sets action = state (writer.py:109-111, "clean stage: action[t] = [pose[t], grip[t]]"), so the noise does appear in the action grip channel too. That mirrors the real clean format (action = observed grip), so it is consistent, not a leak into the predicate; worth the user knowing.
- test_gripper_blocked_fails_episode: still tests the same behaviour (a box on the reach path produces track error > MAX_TRACK_ROT_DEG and reason gripper_blocked, asserted unchanged). It is now synthetic (hand-placed box via monkeypatched sample_randomization) because the sampler no longer produces such a box. Not weakened; the thresholds are untouched. Slight fragility: relies on a[1] being the scene positional arg.
- No predicate, 1 mm penetration threshold, 0.8 replay gate or solve gate loosened in the diff.

## New Breakage in the Fix Diff
- Minor: report claims "table and panorama images unchanged (sha256); only look.json changed" but git shows realism/s1/table.png and s2/table.png both changed (s2: 203870 -> 255108 bytes, expected as the window grew). The report statement is wrong; the change itself is consistent with the new rects.
- Minor: _hand_path_xy ignores the retreat after the place and any non-pick/place solver calls; fine for this task, a limit for other specs.
- Minor: ROT_SPEED and the `_scaled_dur` change slow all plans (duration p50 +0.3 s), which alters every seed's trajectory; disclosed in the report.
- No Critical or Important new breakage found.

## Out-of-Scope Observations
- Real-channel tremor not modelled in grip noise (disclosed).
- Lighting DR narrowing (review Minor 3) left unchanged; stated to user.

## Verdict
All three findings ADDRESSED. No Critical/Important new breakage. Solve and pool numbers are the implementer's unverified reruns.

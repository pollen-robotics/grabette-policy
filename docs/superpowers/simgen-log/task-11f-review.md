# Task 11f review: lighting calibration (commits 9f9aaa5, 6748c2c; base 5dbb0d5)

Reviewer: task reviewer. Read the brief, the report, the diff (5dbb0d5..6748c2c) and the 11e review. Read worktree
context (randomize.sample_randomization, runner.run_episode, realism.room_of / apply_to_model). Viewed
`shadow_sheet_16_lightings.png` and `housing_exposure_hist_per_source.png`. Re-ran the implementer's `summ.py` on
`c7_s{1,2,3}.json` (JSON only). Ran one sampling-only check, no render:
`scratchpad/t11f_review/rig_check.py`, 600 seeds with the real grounding and catalog. Full suite not re-run
(implementer: 260 passed, 2 xfailed).

## Spec compliance

| # | Requirement | Verdict | Notes |
|---|---|---|---|
| 1 | Room skybox tone per look; library rooms; table_light | ✅ | `simgen realism room` writes look.json "room" (sky_gain, dark_share, dark_sky). The look.json diff is only the new block. Rerunning it is idempotent: `_render_pass` renders without "room", so gain 1 and nothing compounds. Library sky range is scaled by the sets' sky_gain (`realism.real_ranges`). table_light is 1.08, stated with the reason. |
| 2 | Dark-room regime: share stated, calibrated on real dark episodes | ✅ | The share comes from the data per look (s1 0.46, s2 0.77, s3 0, library 0.40), not a flat 15-25 %. Checked: library = (0.463x163 + 0.773x44)/271 = 0.404. My sample: s1 0.52, s2 0.79, s3 0, library 0.36, overall 0.45 (report: ~0.44). Calibrated against s1's real dark episodes. |
| 3 | Lamps >= ~0.40 m from the hand path and centre; swing before/after | ✅ | Enforced by moving the lamp out; no extra draws. Min 0.400 over 600 seeds (my check). Swing max 3.46 -> 2.90, but p90 1.88 -> 1.99 (stated honestly). Swing numbers not re-verified. |
| 4 | Lower ambient, visible shadows in most tiles, housing in range | ✅ | Sheet viewed. Third-person shadow clear in rigs 0-7, 9, 11-13; faint in 8, 10, 14, 15. That is ~12/16 (the report says 12/16, with 10 clear and 11 not, a borderline call). |
| 5a | task.yaml calibration comment, like with like | ✅ | Same subsets, median and p5-p95, sim vs real per set. Matches `summ.py` output exactly. |
| 5b | LightRigSpec defaults = task values | ✅ | Tested (`test_spec_defaults_are_the_task_values`, includes DarkRoomSpec). |
| 5c | randomize.py draw-count docstring | ✅ | Spot distance is now drawn unconditionally. This changes only the rig stream. |
| 5d | Look-build preview with the rig, or a stated reason | ✅ / ⚠️ | A reason is stated in the `_render_pass` docstring, but part of it is inaccurate (Minor 1). |
| 5e | Procedural-path headlight specular zeroed | ✅ | `apply_to_model` zeroes it on every rig path; tested. |
| 5f | Clip light diffuse where the old code did | ⚠️ (deliberate) | Clipped on the legacy path; not on the rig lights, with a reason given. Measured: dark-room max light diffuse p90 1.12, max 1.64, > 1 in 13 % of dark episodes; bright max 1.05. |
| 6a | Housing: median within ~5, p5-p95 overlap | ✅ s1 (+3.8), ✅ s2 (+0.3), ⚠️ s3 (+6.9) | Verified with `summ.py` on c7. |
| 6b | Frame: median within ~3, within the real range | ✅ s1 (-1.9), ✅ s2 (-2.1), ⚠️ s3 (-4.0); ❌ spread | The sim p5 is 14-15 levels below the real p5 for s1 and s2, and the sim p95 is 10-16 above the real p95 (s1 101-141 vs 115-130). Medians are met; "within the real range" is not (Important 1). |
| 6c | Dark/bright split reproduced in direction | ✅ | s1 sim housing 144 -> 181 (+37), frame 134 -> 116 (-18). Real: 143 -> 198, 128 -> 117. The dark-room housing is 17 short (Concern 3). |
| 6d | Speed <= ~10 % slower than 11e | ✅ | 3.18 vs 3.59 s/episode (single run, load-dependent). |
| 7 | Gates; streams unchanged | ✅ | Pool 156/163, same styles (diff = spec_hash + date). Solve 18/20 and 20/20. Streams: see the dedicated check below. |
| 8 | Eye check + artefacts | ✅ | All listed artefacts are present in /tmp/claude-1000/pilot_v11_eye10/. The six s1 eye-check housings on the histogram (122, 152, 161, 167, 179, 192) match the report. |
| T | Tests: lamp distance, dark share/ranges, determinism, streams | ✅ | 5 new tests plus updated ones; the lamp test is non-vacuous (asserts `moved > 0`). |
| C | Forbidden packages untouched; gates not loosened | ✅ | The diff touches only grabette-simgen (code, task assets, tests). |

### Dedicated checks: streams, older looks, library
- **Streams.** The regime draw (`rng.random() < dark_share`) is the first draw of the rig's own child stream
  (randomize.py:320). `room_of` draws nothing.
  - I ran 600 seeds with the real catalog vs the same catalog with every "room" block removed.
  - The parent stream's next draw was identical in all 600.
  - Every RandomizationSample field except `lights`, `look.room` and the library's `sky_level` was identical in
    600/600.
  - `sky_level` is a value change from `real_ranges` x sky_gain, not a shift in the stream.
- **Looks without a room block (older look.json, test catalogs).** `room_of` falls back to ROOM_DEFAULT (share 0)
  and `realism.apply_to_model` uses `look.get("room", ROOM_DEFAULT)`.
  - Without a room block, no episode drew dark (asserted over 600 seeds).
  - The hard index `look["room"]` at randomize.py:263 and :478 is safe: `sample_look` always adds the key.
  - No code path rebuilds a RandomizationSample from saved metadata (grep), so older episode JSON cannot reach
    `rand.lights["dark_room"]`.
- **Library looks.** These use the weighted share and the median dark_sky (0.59). The library's sky range is now in
  the sets' bright-room range.
- **Look-build reproducibility.**
  - `_device_masks` makes the same rng draws in the same order as before, so the gripper mask is unchanged.
  - The housing residual adds no draws.
  - `room_split` uses fixed strides.
  - `room()` rewrites tone and colours with identical values.

## Task quality verdict
**Good: approve the code. The calibration is approved with one open ruling (s3 and the spread).** The code is small and
in the existing style. Stream isolation is correct and checked beyond the tests. Every number in the report that I
re-derived (sections 1-3, the s1 split, shares, eye-check housings) matches the artefacts. The open points are
calibration ones and are all disclosed in the report's concerns.

## Findings

### Critical
None.

### Important
1. **Requirement 6b is not met as written for the spread (and only marginally for s3)** (report section 3,
   Concerns 1-2).
   - The sim per-episode frame grey p5-p95 is 2-3x wider than the real one for every source: s1 101.0-140.7 vs
     115.5-130.4; s2 101.5-138.8 vs 115.2-123.1.
   - Roughly 30 % of sim episodes fall outside the real p5-p95 (by histogram).
   - s3's frame median is -4.0 (target ~3).
   - Failure scenario: a policy trained on the mix sees many darker and brighter frames than the robot camera ever
     produces. That is fine as augmentation, but it is not "within the real range".
   - This is not a code defect. The task should be closed as DONE_WITH_CONCERNS with a user ruling on (i) the s3
     offset and (ii) whether the wider spread counts as augmentation or as an error.

### Minor
1. **realism_build.py `_render_pass` docstring (diff l.612-615): "the rig normalizes the table top's light to that
   same nominal light" is no longer true.** The rig gives table_light 1.08 x nominal, and 1.3 x nominal in the dark
   room. The tone measured under LOOK_LIGHT is then scaled by 1.08 in generation. That is covered by the
   calibration, but the stated reason is inaccurate. Fix: say the rig puts table_light x the nominal light and
   that table_light is calibrated on top of the tone.
2. **test_light_rig.py `test_dark_room_regime` docstring says "lower ambient share", but the dark ambient share
   (0.45-0.7) is higher than the bright one (0.3-0.6).** A misleading test doc; fix the word.
3. **randomize.py:262 — the hand's way puts the objects at z 0 and joins start -> cube -> tray with straight
   chords.** The real hand lifts during transport.
   - Against a lifted transport segment (+0.15 m) the minimum lamp clearance is 0.285 m (p5 0.364; 0.7 % of lit
     spots are under 0.30).
   - Within "~0.40" and as the brief worded it ("as for distractors"). If the hot-spot concern matters, add one
     lifted way point.
4. **Unclipped rig diffuse.** It reaches 1.64 (13 % of dark episodes have a light > 1). This is deliberate and
   documented. Effect: the near-white housing may saturate under a near low lamp, which partly explains the short
   dark-room housing *spread*, not its median. No action; noted for when dark-room housing is revisited
   (Concern 3).
5. **The real dark/bright split used for validation (`summ.py`: band < 110 AND 11e body > 170) is not the code's
   rule (band < 110 AND `housing_masks` > 200).** Two classifiers for the same concept: the s1 shares agree (28/60
   vs 0.46 of 82), but the report's split table and look.json `dark_share` come from different rules. State this
   in the report or use one rule.
6. **realism.apply_to_model now applies sky_gain also without a rig** (`scene_lights=True` path). A from_demos task
   with no rig gets s3's sky dimmed by 8 %. Probably intended; it is not mentioned in the report.
7. **Style nits.**
   - randomize.py:362: the return dict line is long (> 120 chars).
   - realism_build.py: three blank lines before `room()` and before `_rehash()`.
   - Ruff passes, so cosmetic only.

## View on Concern 1 (s3 housing +7 / frame -4): not a decision
- **The deviations are within the 30-episode sampling noise.**
  - s3's sim housing spread is 101.7-188.6 (sd ~26). The standard error of a 30-episode median is ~1.25 x 26 /
    sqrt(30) ≈ 6 levels, so +6.9 is ~1 SE.
  - The frame spread is 117.7-162.6 (sd ~14, median SE ~3), so -4.0 is ~1.3 SE.
  - The s3 eye check, with only 2 episodes, is not evidence either way.
  - Neither offset is shown to be systematic.
- **The direction is structural if it is real.** Housing too bright with the frame too dark is the
  anti-correlated pattern that no global factor fixes. s3's real housing sits low against its bright table
  (131.8 vs table centre 166.9, the lowest housing/table ratio of the three sets). Part of the frame deficit is
  likely s3's sky_gain 0.917, which dims the band.
- **Option (b) (per-look bright-room ambient / table_light in look.json "room") would work but adds a calibration
  knob** for a source at 10 % of the mix, measured on a noisy 30-episode median.
- **My view: (a) accept now, with a cheap check first.** Re-measure s3 with ~60-90 seeds, CPU/EGL time only. If
  the offsets persist beyond ~2 SE, (b) is the principled fix and fits the existing "room" block. If they shrink,
  nothing to do. Concern 2 (the spread) matters more for all sources than s3's median does.

# Task 11e review: randomized light rig (commits dd06bb9, 5dbb0d5; base 46ca2b6)

Reviewer: task reviewer. Read brief, report, diff; read worktree context (randomize.py, scene.build_scene,
runner.run_episode, cli.py check, realism.LOOK_LIGHT); viewed the 16-lighting shadow sheet; ran one sampling-only
check (`scratchpad/t11e_review/lamp_near.py`, no render). Full suite not re-run (implementer: 255 passed, 2 xfailed).

## Spec compliance

| # | Requirement | Verdict | Notes |
|---|---|---|---|
| 1a | Fixed light count compiled, unused switched off | ✅ | 4 rig lights added in apply_to_spec; scene lights `active=False`; off lights `active=False` + zero diffuse. Base scene (incl. gripper) is in `ms` before `_add_light_rig`, so all scene lights are disabled. |
| 1b | Own RNG stream, other streams identical | ✅ | `rng.spawn(1)` after every other spawn in sample_randomization (randomize.py:260). No later `spawn` on the episode rng in runner/cli/sampling (checked by grep), so the style draws and children indices are unchanged. Test compares rig vs no-rig for 20 seeds x 2 texture modes + parent's next draws. |
| 1c | Per light on/off (>=1), dir/spot, hemisphere incl. low elevation, diffuse, specular, colour temp, castshadow | ✅ | key always on; sides 10-60 deg; spot p 0.8; 4000-6500 K; specular 0-0.3. |
| 1d | Bounce fill from below, tinted by table mean colour, random strength | ✅ | directional, up within 30 deg, `strength x table_light x table_rgb`, no shadow. |
| 1e | Random ambient | ✅ | headlight ambient = U(0.5, 0.95) x table light. |
| 1f | Ranges in task.yaml, documented, stated | ✅ | task.yaml + report section 1 (but see Important #1 on the yaml comment). |
| 2 | <= 2 shadow casters; s/episode before/after; <= ~25 % | ✅ | MAX_SHADOW_LIGHTS=2 enforced at sampling and asserted in the compiled model test; 3.02 -> 3.59 s (+19 %). |
| 3a | Housing: sim distribution covers real | ⚠️ mostly | Per episode sim 154 (122-201) vs real 161 (135-205): lower tail covered, upper p95 4 levels short; first frame sim p95 209 vs real 218. Large improvement from 75; acceptable as "covers" only loosely. |
| 3b | Overall exposure within the real range | ❌ (pending ruling) | Green eye10: 3/6 episodes above the real max 133.3 (frame +7.7); 30-seed p95 141.2 > 133.3. Blue_box moved further off (-9/-11/-15). Implementer flagged it (Concern 1). |
| 3c | Shadows vary (16-lighting sheet) | ✅ | Viewed: direction/length change visibly in ~5/16 tiles (rigs 3, 4, 5, 9, 11); most others are faint because of the high ambient share. Meets the letter; variation is mostly mild. |
| 4 | Physics untouched; pool/solve after hash change | ✅ | Lights only; pool 156/163 same styles (diff = spec_hash only); solve 18/20, 20/20. |
| 5 | Eye check v10 + conversion + artefacts | ✅ (per report) | 10/10, one close each, 0 jumps; artefact paths listed. Not re-verified beyond the shadow sheet. |
| T | Unit tests (determinism, ranges, >=1 on, <=2 casters, streams unchanged) | ✅ | tests/test_light_rig.py covers all; plus hash-without-rig golden e54a1c21496e. |
| C | Forbidden packages untouched; gates not loosened | ✅ | Diff touches only grabette-simgen (randomize, realism, spec, task.yaml, style_pool, tests). |

## Task quality verdict
Good. The code is small, commented in the existing style, and the stream isolation is correct and tested. The
normalization (table-top light = table_light x intensity x E_nom) is exact by construction and tested. The open
issue is calibration (3b), not code correctness. Approve the code; the exposure criterion needs the user's ruling.

## Findings

### Critical
None.

### Important
1. **task.yaml:62-64 — the calibration comment overstates the result.** It says "the episode mean brightness stays in
   the real range (129 vs real 125, 111-133)". 129 is a sim median vs a real mean, and the sim p5-p95 is 110-141, so
   the upper tail (and 3 of the 6 green eye-check episodes) is above the real max 133.3. Also "median 154, p5-p95
   130-202" mixes subsets (154 = all 30 seeds, 130-202 = the green-only percentiles; all-seed p5 is 122). Failure
   scenario: a later task reads the yaml as the calibration record and treats exposure as solved. Fix: state the
   real numbers (median, p5-p95, same subset) and that exposure is at/over the real upper edge pending Concern 1.
2. **Requirement 3b (overall exposure) not met as written** (report sections 3, Concern 1). Not a code defect, but
   the task cannot be called DONE against its success criteria without a user ruling on the trade-off.

### Minor
1. **randomize.py:311 — conditional draw.** `spot_distance_m` is drawn only when the light is a spot, so the
   docstring at randomize.py:285-286 ("the same number of draws whatever is switched on") is false for the type. It
   only affects the rig's own stream (determinism holds), but changing `spot_prob` reshuffles every later rig draw.
   Either draw unconditionally or fix the docstring.
2. **randomize.py:424 + spot ranges — near-lamp hot spots.** Sampling check (2000 rigs, real task ranges, probes
   +-0.2 m around the centre at 5-25 cm height): an on spot gives the hand's way median 2.3x, p90 3.9x, p99 6.7x,
   max 13.7x the centre's light; 9 % of on spots sit below 25 cm (side elevation 10 deg x 0.5 m = 9 cm above the
   table, inside the table area). Intentional per the report ("gripper nearer the lamp"), and the per-episode
   housing stats include it, but within-episode swings / saturation of the housing and cube were not measured
   (only per-episode medians and first frames). Suggest one per-frame housing-variance check real vs sim, or a
   lamp minimum height.
3. **spec.py:132-149 — LightRigSpec defaults differ from the calibrated task values** (table_light 1.0 vs 0.95,
   ambient (0.35,0.35) vs (0.5,0.95), key elevation 35-85 vs 50-88, spot_prob 0.3 vs 0.8, spot distance 0.8-2.0 vs
   0.5-1.2). Unused, uncalibrated second set of numbers; a new task copying `rig: {}` gets lighting nobody measured.
   Either make the fields required or set the defaults to the calibrated values.
4. **realism_build.py:756 — look build preview still renders without the rig** (`RandomizationSample(...)` with
   `lights=None`, old LOOK_LIGHT path). The looks' tone is calibrated there; under option (d) of Concern 1 this tool
   would calibrate against a lighting that generation no longer uses. Note for the follow-up, no change needed now.
5. **randomize.py:445-454 — procedural (non-look) rig path leaves the scene headlight specular as compiled**, while
   the look path zeroes it. Only tests use procedural textures with the rig; harmless today.
6. **Light diffuse is no longer clipped to [0, 1]** (tint channel > 1 at 4000 K; spot gain on top). The old path
   clipped. OpenGL clamps the final colour, so effect is only saturation; mention for consistency.
7. Shadow variation is visible but mostly faint (ambient share 0.5-0.95 makes ~2/3 of rigs nearly shadowless in the
   wrist view). Meets the brief; if stronger shadow diversity is wanted, the lower ambient bound is the knob.

## View on Concern 1 (exposure vs housing trade-off) — not a decision

- **The numbers support a real trade-off along `table_light`:** the sweep is monotone and nearly linear
  (1.0: housing 162 / frame 133.6; 0.95: 154 / 129.1; 0.9: 147 / 124.3), about 1.5 housing levels per frame level.
  No single `table_light` puts both the housing median (161) and the frame mean (125) on target.
- **But it is not a pure two-way trade:** the 0.93 / closer-spot row (housing 152, frame 123.6) beats the 0.9 row on
  both and costs only 2 housing levels vs the chosen 0.95 for 5.5 frame levels less. Spot distance is a second
  lever that partly decouples housing from frame (near lamps favour the gripper over the table), and it is missing
  from options (a)-(d). Its cost is the table centre (135 vs real 158.5), so the honest framing is a three-way
  trade housing / frame mean / table centre.
- **Structural reason, supported by the report's own real-data split:** real housing and frame are anti-correlated
  across rooms (bright room: housing ~145, frame ~126; dark room with auto-exposure: housing ~195, frame ~114).
  In the sim a single exposure scale moves both up together, so no global light setting can reproduce the
  bright-housing/dark-frame mode. That supports option (d) (dim / recalibrate the room skybox and add a
  "dark room, near lamp" regime) as the principled fix, with (a)/(b) as interim choices.
- **Caveats on the evidence:** the +7.7 frame offset comes from only 6 green eye-check episodes (the 30-seed sample
  gives +4 at the median, vs a real mean, not median); the skybox root cause (top band 152 vs 129) is stated but
  was not isolated by an experiment (e.g. rendering with the sky dimmed); and blue_box has no stated real range, so
  "-5 darker than v9" cannot be judged against the criterion.

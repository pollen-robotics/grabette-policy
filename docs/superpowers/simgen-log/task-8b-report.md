# Task 8b report: fingertip pick skill grounded in the demo grasp style

**Status: DONE_WITH_CONCERNS.** Commit `7f5e0f1` on `feat/simgen`: `feat(simgen): fingertip pick skill grounded in demo grasp style`.

## What was implemented
- **skills.py**
  - `SkillStyle` gains `grasp_R_obj` (3,3) and `grasp_q_real` (2,).
  - `default_style()` is built from module constants taken from the **medoid** demo episode. There are no hand-tuned values.
  - `_grasp`: grasp yaw psi = the object yaw modulo its symmetry, picking the equivalent closest to 0 (the box keeps its 90° snap). The oak_l orientation is `Rz(psi) @ grasp_R_obj`. `approach_dir_L` is also stored in the object yaw frame and re-yawed by psi.
  - The fingertip midpoint (`fingertip_point_in_oak` at the target angles, mapped with `writer.sim_grip_to_real`) goes on the object centre + `grasp_offset_obj`, which defaults to 0: the grounding defines the object position as the fingertip midpoint.
  - **Table-clearance guard:** if any pad vertex, open or at the target, would be less than `TABLE_CLEARANCE` = 2 mm above the table, the pose is raised along z by just enough. For the default red-cube grasp it is **inactive**: the lowest pad sits 4.6 mm above the table at the target and 8.4 mm when open.
  - Pick: the pre-grasp sits `pregrasp_dist` back along the approach direction. The "close" waypoint carries `close_q_real`. Place backs out along the approach direction, not the finger axis.
  - New `Waypoint.close_q_real` and `Plan.close_q_real(t)`.
- **frames.py**: `collision_points_in_oak(prox_sim, distal_sim)` gives the pad hull vertices in oak_l. This is a small additive helper next to `fingertip_point_in_oak`.
- **embodiments/floating.py**
  - The close ramps to `close_q_real` mapped to sim. It goes to the joint limits only when that is None, which keeps the old behaviour and its test.
  - The torque cap was retuned to 1.6 N·m. The close ramp stays at 0.4 s.
  - **"open" is now ramped too** (`OPEN_RAMP_S` = 0.4 s), see Concerns.
- **runner.py**: `info["max_table_penetration"]` is the deepest negative contact `dist` between any `SceneIndex.gripper_bodies` geom and `simgen_tabletop`. It is sampled at every recorded 30 fps frame. Values above 1 mm (`MAX_TABLE_PENETRATION`) fail the episode with reason `"table_penetration"`, which takes precedence over the other reasons.
- **Contact parameters (friction, solref and so on) were not touched. The scene XML is untouched.**

## Medoid choice and distal modes
- Standardized (tilt, q_real[0], q_real[1]) with joint median (53.81°, 0.939, 0.696) and sd (5.49, 0.140, 0.298).
- Medoid = kept index 146 = **clean episode 158 (orig/raw 160)**, distance 0.191. The next closest are episodes 155, 143, 63 and 152, at distances 0.192 to 0.262.
- Medoid values:
  - Tilt 54.6°.
  - q_real (0.931, 0.728).
  - Approach 30.7° below horizontal, with a 15° lateral component in the object frame.
  - Pregrasp 0.114 m.
  - Object yaw −43.9°.
  - Grasp point z 14.3 mm.
  - Release point z 60.2 mm.
- The jaw axis is not horizontal. In the medoid it is rolled 18.7° up, unlike the Task 6 `gripper_R`.
- **Distal modes:**
  - Low mode (distal < 0.3): n = 34/163, distal median 0.003, proximal median 1.26.
  - High mode: n = 129, distal median 0.739, proximal median 0.914.
  - The medoid is in the **high mode**. Tilt is the same in both modes (54.2° and 53.6°).
- `test_default_style_is_grounding_medoid` re-derives the constants from grounding.json.

## Tests (TDD)
RED, against the Task 6 code:
- test_skills fails to import (`TABLE_CLEARANCE`, new fields).
- `test_no_table_penetration[0,1000]`: KeyError (the field did not exist).
- `test_table_penetration_fails_episode` fails.
- `test_grasp_is_pinch` fails. The power-grasp contacts were **50 mm from the thumb tip and 17 mm from the finger tip**, against the 15 mm pinch radius, so the test discriminates.
- The two solve tests passed with the old grasp.

GREEN: **full simgen suite 101 passed**, and ruff is clean.

New or changed tests:
- `test_pick_uses_fingertips[5 yaws]`: fingertip midpoint within 1 mm in xy, z on target or raised exactly to clearance, orientation = Rz(psi) @ grasp_R_obj, close target = the demo angles.
- `test_pick_approaches_along_approach_dir`.
- `test_default_style_is_grounding_medoid`.
- `test_solve_red_cube_floating[0, 1000]` (≥ 18/20).
- `test_no_table_penetration[0, 1000]`.
- `test_table_penetration_fails_episode`: forces a 3 cm-low grasp with the guard disabled.
- `test_grasp_is_pinch` (seed 0). Over the last 0.2 s before the lift, exactly the two tip geoms touch the cube, and every contact is within 15 mm of its tip site in the oak x-z plane. This radius is needed because only the two soft tips collide in this scene, so "only pad geoms" alone is trivially true.
- `test_close_targets_waypoint_q` (floating).

## Results
- Seeds 0–19: **20/20**, pinch 20/20.
- Seeds 1000–1019: **18/20**, pinch 18/20. Failures 1001 and 1004 are `not_lifted:cube`, caused by distractor collisions (see Concerns).
- **Max table penetration is 0.00 mm** over all 40 episodes, successful or not: no gripper–tabletop contact with dist < 0.
- Grasp tilt is 54.6° from vertical (Task 6: 75°). The approach is 30.7° below horizontal (Task 6: 15°).

## Tuning sweep
Columns are solves and pinch-at-hold.

| ramp / cap | seeds 0–19 | seeds 1000–1019 |
|---|---|---|
| 0.4 s / 0.5 N·m | 3/20 (17 not_lifted), pinch 0/20 | – |
| 0.4 / 0.8 | 20/20, **pinch 1/20** (squeeze too weak; distal loses contact) | 18/20, pinch 3/20 |
| 0.4 / 1.2 | 20/20, 20/20 | 18/20, 18/20 |
| **0.4 / 1.6 (chosen)** | 20/20, 20/20 | 18/20, 18/20 |
| 0.4 / 2.0 | 20/20, 20/20 | 18–19/20 |
| 0.4 / 3.0 | 20/20, 20/20 | 19/20 (before the release change), 19/20 |
| 0.2 / 1.6, 0.8 / 1.6 | 20/20, 20/20 | 18/20, 18/20 |
| 0.2 / 1.2, 0.8 / 2.0 | 20/20, 20/20 | – |

Unlike Task 6, caps of 2 N·m or more no longer fail: the close now stops at the demo angles instead of the joint limit.

Why the cube is still squeezed although the target equals the demo hold angles: the sim pad collision hulls are about 2 mm proud of the tip sites on each side. The hull gap at the demo angles is 21.2 mm, against a 25 mm cube. The finger is therefore blocked short of the target and squeezes at the cap.

## Files changed
- `libs/grabette-simgen/grabette_simgen/{skills.py, frames.py, runner.py, embodiments/floating.py}`
- `libs/grabette-simgen/tests/{test_skills.py, test_runner.py, test_floating.py}`

## Concerns and decisions to review
1. **Distractor collisions cause the 2/20 failures on 1000–1019.** The steeper grasp's open distal finger reaches further, and on 1001 and 1004 it lands on a randomized distractor; diagnosed from the contacts. `randomize.CLEARANCE_MARGIN` (0.10 m) was sized for the Task 6 grasp. Measured with cap 1.6: margin 0.12 / 0.14 / 0.16 gives 20/20 on 1000–1019 with pinch 20/20. **Not changed**, because randomize.py is outside this task's file list. Recommend raising it to 0.12.
2. **`place_release_h` changed from 0.02 to 0.0457**, taken from the medoid's release point z of 60.2 mm (minus the cube half-height and the tray floor). This is outside the brief's grasp scope and was needed for a reason:
   - With the 20 mm release, the opening finger hit the tray wall.
   - The wall pushed it back closed, and once the gripper backed out it snapped open, overshooting its open limit by 16–21 mrad.
   - That broke `test_writer::test_grip_sign_matches_real` (real proximal −0.016 < −0.01).
   - The constant bakes in red-cube and tray geometry (commented). Task 9 should sample it from the grounding properly.
3. **"open" is now ramped** (`OPEN_RAMP_S` = 0.4 s) for servo realism and less limit slam. The remaining overshoot is about 6 mrad, which leaves only about 4 mrad of margin against the writer test's 10 mrad bound.
4. **Thumb pre-contact.** Because the pad hulls are proud of the tip sites, the fixed thumb pad touches the cube (up to about 3 mm hull overlap) during the last centimetres of the approach. This happens partly because the demo approach has a 15° lateral component. The cube is nudged and pressed about 2 mm into the table before the close (cube–table, not gripper–table). Everything still solves, but it is visible in the dynamics. A fix would shift the grasp along the jaw toward the finger by the hull overlap; it is not done because it would move the fingertip midpoint off the cube centre.
5. **Table-clearance guard** in `_grasp` is inactive for the default grasp. It is kept as a cheap guard against the user's complaint for Task 9's sampled styles (demo grasp z p10 = 3 mm). Easy to drop if judged speculative.
6. Penetration is sampled at the 30 fps frames, not at every 1 ms substep.
7. The `approach_dir_L` field name is kept per the brief, but its value is now in the object yaw frame (documented).
8. Gravity compensation was evaluated and rejected: static sag is only 0.33 mm. The 6 mm tracking error seen during motion is weld lag.

## Fix (controller ruling): distractor clearance margin
Commit `c78e047` (`fixup! feat(simgen): fingertip pick skill grounded in demo grasp style`) raises `randomize.CLEARANCE_MARGIN` from 0.10 to 0.12. The comment explains why: the open distal finger at the demo grasp sweeps further than in Task 6.

Re-run after the change:
```
uv run --project $WT --package grabette-simgen --extra test pytest \
  $WT/libs/grabette-simgen/tests/test_randomize.py $WT/libs/grabette-simgen/tests/test_runner.py \
  $WT/libs/grabette-simgen/tests/test_skills.py -q
-> 31 passed in 52.01s

uv run --project $WT --package grabette-simgen python /tmp/claude-1000/simgen8b/solve.py 1000 20
-> CLEARANCE_MARGIN 0.12: seeds 1000-1019: 20/20 fails {} max table penetration 0.00 mm
uv run --project $WT --package grabette-simgen python /tmp/claude-1000/simgen8b/solve.py 0 20
-> CLEARANCE_MARGIN 0.12: seeds 0-19: 20/20 fails {} max table penetration 0.00 mm
```
`solve.py` runs the committed defaults with no overrides. Concern 1 is resolved.

## Videos
`/tmp/claude-1000/simgen_demo_v2/seed0.mp4`, `seed1.mp4`, `seed2.mp4` and `contact_sheet.png`. All three succeed. The demo script needed no changes.

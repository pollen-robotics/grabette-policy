### Task 8b: Fingertip pick skill grounded in demo grasp style (added after Phase 1 user review)

The user reviewed the Phase 1 videos and found two problems: the Grabette collides with the table at grasp (the pads sit about 5 mm into it), and the demos grasp the cube by the fingertips, not in a power grasp. This task replaces the Task 6 hand-tuned grasp.

**Files:**
- Modify: `skills.py`, `embodiments/floating.py` (close target, torque cap), `runner.py` (penetration failure reason)
- Test: `tests/test_skills.py`, `tests/test_runner.py`

**Interfaces (produces):**
- `SkillStyle` gains:
  - `grasp_R_obj: (3,3)`: the oak_l orientation relative to the object yaw frame;
  - `grasp_q_real: (2,)`: the real-convention finger close target.
  `approach_dir_L`, `pregrasp_dist` and `grasp_offset_obj` stay.
- `default_style()` builds these from the **median** of the red-cube grounding (Task 8 output), as module constants with a comment giving their source. It never uses hand-tuned values.
- `pick` and `place` place the **fingertip midpoint**, computed with `frames.fingertip_point_in_oak` at the target close angles, on the object centre plus `grasp_offset_obj`. They approach along `approach_dir_L` from `pregrasp_dist`.
- The floating embodiment's close target is `grasp_q_real` mapped to sim. It is not the joint limit. The close is ramped and still torque-capped; retune both for the pinch and comment the chosen values.
- `run_episode` records `max_table_penetration` per episode: the deepest contact between any gripper geom and the table. Penetration above 1 mm is a failure with reason `"table_penetration"`.

**Steps:**
- [ ] **Step 1: Failing tests.**
  - `test_pick_uses_fingertips`: the last pick waypoint's fingertip midpoint, at the target angles, is within 1 mm of the cube centre plus offset.
  - `test_no_table_penetration`: over 20 solve seeds, `max_table_penetration ≤ 1 mm` for every successful episode.
  - `test_solve_red_cube_floating`: 20 seeds, at least 18/20, and again on seed0 = 1000.
  - `test_grasp_is_pinch`: at the grasp hold, only the fingertip pad geoms contact the cube. The palm and `grip_r` body geoms other than the thumb tip do not.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement and tune. Do not loosen predicates or the 1 mm penetration threshold.
- [ ] **Step 4:** Run the tests. Expected: PASS. Render seeds 0–2 with `/tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/demo_video.py` into `/tmp/claude-1000/simgen_demo_v2` for the user.
- [ ] **Step 5:** Commit `feat(simgen): fingertip pick skill grounded in demo grasp style`.


### Task 9: Grounded samplers and skill styles

**Files:**
- Modify: `sampling.py`, `skills.py`, `tasks/red_cube_green_tray/task.yaml` (switch to `from_grounding`, `inflate: 1.2`, tray `min_distance: {cube: 0.15}`)
- Test: `tests/test_sampling.py`

**Interfaces (produces):**
- `sample_scene(spec, grounding: Grounding | None, rng, feasible: Callable[[SceneSample], bool] = lambda s: True, max_attempts=200) -> SceneSample`.
  - `from_grounding`: draw a random real episode (bootstrap), take its pose, and add Gaussian jitter whose std is `(inflate − 1) ×` the per-axis std of the empirical distribution.
  - `start_T_L` and `table_h0` come from the same drawn episode, so object and start poses stay correlated as in the data.
  - Raises `PlacementError(constraint_name)` after `max_attempts`.
- `sample_style(grounding, rng) -> SkillStyle`: bootstrap from the per-episode style samples.

**Steps:**
- [ ] **Step 1: Failing tests.**
  - `test_grounded_samples_cover_real`: 2000 samples. The p10–p90 of the cube→tray distance lies within ±15% of the grounding's p10–p90.
  - `test_impossible_constraint_raises`: `min_distance: {cube: 5.0}` raises `PlacementError` matching `"min_distance"` within `max_attempts`.
  - `test_solve_grounded`: `test_solve_red_cube_floating` again, now with grounding. Expect ≥ 18/20.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit `feat(simgen): grounding-driven placement and skill style sampling`.


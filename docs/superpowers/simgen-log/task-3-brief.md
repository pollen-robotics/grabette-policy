### Task 3: Randomization (lights, textures, distractors, camera jitter)

**Files:**
- Create: `randomize.py`
- Modify: `spec.py` (typed `RandomizeSpec`), `scene.py` (apply it)
- Test: `tests/test_randomize.py`

**Interfaces (produces):**
- `sample_randomization(cfg: RandomizeSpec, scene: SceneSample, spec: TaskSpec, rng) -> RandomizationSample`. The result holds:
  - light intensity and direction;
  - table and floor texture parameters (`kind ∈ {flat, checker, noise}`, two rgb colours, repeat);
  - a distractor list `[{shape, size, rgba, x, y, yaw}]`;
  - camera position jitter.
- `apply_to_spec(mjspec, rand)` handles textures and distractors, which need geometry before compile. `apply_to_model(model, rand)` handles lights and the camera. For lights and the camera, reuse `openarm_gripette_simu.domain_randomization` internals where their signature fits; otherwise reimplement locally. That module must not be modified.
- **Distractor placement:** rejection-sample on the table. Keep a clearance of `max(object half-extent) + 0.02 m` from every task object and from the vertical projection of the gripper start. A distractor that cannot be placed after 50 tries is dropped, and the drop is recorded in the sample.

**Steps:**
- [ ] **Step 1: Failing tests.**
  - `test_same_seed_same_sample`, and `test_different_seed_differs`.
  - `test_distractors_clear_objects`: over 200 seeds, every distractor's xy distance to the cube and tray footprints is ≥ the clearance.
  - `test_no_spawn_contact`: build the scene for 50 seeds, run `mj_forward`, and assert there is no contact between distinct non-table bodies at t=0.
  - `test_light_in_range`: intensity lies within the spec's range.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit `feat(simgen): per-episode randomization of lights, textures, distractors, camera`.


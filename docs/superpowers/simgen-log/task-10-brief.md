### Task 10: `replay-real`

**Files:**
- Create: `replay.py`
- Modify: `cli.py`
- Test: `tests/test_replay.py`

**Interfaces (produces):**
- `replay_episode(spec, grounding, clean_root, episode_id, emb) -> tuple[bool, dict]`:
  - builds a scene whose `SceneSample` is exactly that episode's grounding (no randomization);
  - converts the real `oak_l` trajectory to L: `T_L_oak(t) = T_cam0_L⁻¹ · T0⁻¹ · T_t`, the inverse of the Global Constraints re-anchoring;
  - turns it into a `Plan` with `grip = close` between the detected grasp and release, `open` otherwise;
  - executes it and evaluates success.
- `simgen replay-real TASK CLEAN_ROOT [--episodes K|all] [--min-rate 0.8]`. Prints the rate and a per-episode failure table (episode, failing predicate, min gripper_center-to-cube distance at grasp). Exit code 1 below the minimum rate.

**Steps:**
- [ ] **Step 1: Failing tests.**
  - `test_replay_roundtrip_synthetic`: generate one synthetic episode, write it, then replay it with `replay_episode` using a grounding built from that synthetic dataset. Expect success. This checks that the re-anchoring is inverted correctly.
  - `test_replay_real_rate` (skip if the data is absent): 20 evenly spaced episodes, rate ≥ 0.8.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS. If the real rate is below 0.8, **stop and report** the failure table instead of tuning predicates. It signals a frame or grasp-point problem that needs the operator.
- [ ] **Step 5:** Commit `feat(simgen): replay-real validation`.


### Task 7: Clean-schema writer and `generate`

**Files:**
- Create: `writer.py`
- Modify: `cli.py`
- Test: `tests/test_writer.py`

**Interfaces:**
- **Produces:**
  - `clean_features(with_arm: bool) -> dict`. It matches the clean `info.json` (Global Constraints) and, when `with_arm`, adds `observation.arm_joints` float32 (7,).
  - `sim_grip_to_real(grip_q: (N,2)) -> (N,2)`: the sign/offset map onto the real proximal/distal convention.
  - `write_dataset(records: Iterable[EpisodeRecord], out_dir: Path, repo_id: str, task: str, spec: TaskSpec, embodiment: str) -> Path`.
    - Pose = `T_to_pose(reanchor(T_world_oak))`.
    - `action[t] = [pose[t+1], grip[t+1]]`, and the last frame repeats.
    - `observation.state = grip`, `is_lost = 0`.
    - Write `meta/simgen.json`: spec hash, embodiment, seeds, per-episode randomization, failure counts.
  - `simgen generate TASK -n N --embodiment E --out DIR [--repo-id ID] [--seed0 S] [--workers K]`. Only successful episodes are written, until N are collected or `max_attempts = 3N` is reached.

**Steps:**
- [ ] **Step 1: Failing tests.**
  - `test_features_match_clean`:
    - load the real clean `info.json` (skip if absent);
    - for every key in the real features except `observation.images.cam0`'s `info` block, assert the same dtype, shape and names;
    - the image shape is (3,720,960).
  - `test_frame0_action_matches_real`: generate 1 episode. `action[0][:6]` is close to `[pose[1]]`, and `pose[0] == [0,0,0,-1.209,1.209,-1.209]` within 1e-3.
  - `test_grip_sign_matches_real`: in a generated successful episode, `max(proximal) > 0.3` and `min(proximal) ≥ -0.01`.
  - `test_loads_with_lerobot`: `LeRobotDataset(repo_id, root=out)` loads, with `len == sum of episode lengths`.
  - `test_grasp_projection_runs`: run the `grabette_dataset_tools.grasp_projection_convert` CLI entry point (read its click signature) on the output. Expect exit code 0.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement. Video encoding uses LeRobot's defaults for H.264 at 30 fps, mirroring `collect_grasp_dataset.py`'s `LeRobotDataset.create` call.
- [ ] **Step 4:** Run the tests. Expected: PASS. Then run `simgen generate libs/grabette-simgen/tasks/red_cube_green_tray -n 5 --embodiment floating --out <scratch>`. Expected: 5 episodes written.
- [ ] **Step 5:** Commit `feat(simgen): clean-schema LeRobot writer and generate CLI`.

**End of Phase 1.** Have the reviewer render one generated episode's first frame and attach it to the review.


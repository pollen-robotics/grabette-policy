### Task 6: Scripted pick/place skills, runner, `check` and `solve`

**Files:**
- Modify: `skills.py` (implement `pick` and `place`), `cli.py`
- Create: `runner.py`
- Test: `tests/test_skills.py`, `tests/test_runner.py`

**Interfaces:**
- **Produces:**
  - `SkillStyle` dataclass:
    - `approach_dir_L: (3,)` (default straight down, `[0,0,-1]`)
    - `pregrasp_dist=0.10`, `grasp_offset_obj: (3,)` (default 0), `lift_h=0.10`, `transit_h=0.15`
    - `place_release_h=0.02`, `speed=0.25` m/s, `settle_s=0.4`
  - `pick(scene_state, object, style) -> list[Waypoint]` and `place(scene_state, object, target, style) -> list[Waypoint]`.
    - Each produces gripper-SE(3) waypoints in L that put `gripper_center` at the grasp and place points.
    - Yaw follows the object yaw modulo the gripper's symmetry (90° for a box).
    - Both are registered in `SKILLS`.
  - `default_style() -> SkillStyle`. `sample_style(grounding, rng) -> SkillStyle` comes in Task 9.
  - `run_episode` raises `NotImplementedError("head camera (Casquette) not implemented in v1")` if
    `"head" in spec.cameras`. The design reserves the slot but v1 does not implement it.
  - `run_episode(spec, emb, seed, grounding=None, render=True) -> tuple[EpisodeRecord, bool, dict]`. Steps:
    1. sample the scene and randomization;
    2. build;
    3. reset;
    4. plan by chaining `spec.solver` skills;
    5. execute;
    6. settle 0.5 s with the gripper open;
    7. evaluate success.
    The info dict carries the per-predicate results and a failure reason.
  - CLI commands:
    - `simgen check TASK [--seeds 50]`: schema, compile, a 1 s settle with no interpenetration. It fails if any object's speed is > 0.02 m/s after 1 s, or if any spawn contact exists.
    - `simgen solve TASK -n N --embodiment E [--seed0 S]`: prints the success rate and a failure-reason histogram. Exit code 1 if the rate is below `--min-rate` (default 0.9 for floating, 0.7 for openarm).

**Steps:**
- [ ] **Step 1: Failing tests.**
  - `test_pick_waypoints_reach_grasp`: the last pick waypoint's `gripper_center` coincides with the cube centre plus the grasp offset, within 1 mm.
  - `test_solve_red_cube_floating`: 20 seeds, with `render=False` for speed. Success ≥ 18/20.
  - `test_check_cli_passes` via `click.testing.CliRunner`.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement. Tune the default style until the solve test passes. Don't change predicate thresholds to get there.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit `feat(simgen): scripted pick/place skills, episode runner, check/solve CLI`.


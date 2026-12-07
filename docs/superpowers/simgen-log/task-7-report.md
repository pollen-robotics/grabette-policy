# Task 7 report: clean-schema writer and `generate`

Commit: 360b278 `feat(simgen): clean-schema LeRobot writer and generate CLI` (branch feat/simgen)

## Implemented
- `grabette_simgen/writer.py`: `clean_features(with_arm)`, `sim_grip_to_real`, `write_dataset(...)`.
  - Records are consumed lazily (generator), one episode at a time, so memory stays bounded.
  - Optional extra kwarg `failures: dict` (recorded in `meta/simgen.json`).
  - LeRobotDataset.create mirrors the prior art: fps 30, robot_type "grabette", use_videos, `RGBEncoderConfig(vcodec="h264")`. `add_frame` requires `task` (language string).
  - Pose = `T_to_pose(reanchor(T_world_oak))`; `action[t]` = [pose[t+1], grip[t+1]], last repeats; `observation.state` = real-convention grip; `is_lost` = 0.
  - `meta/simgen.json`: spec_hash, task, language, embodiment, seeds, per-episode randomization, failures.
- `cli.py`: `simgen generate TASK -n N --embodiment E --out DIR [--repo-id] [--seed0] [--workers]`. Only successes written; stops at N or `max_attempts = 3N`; exit 1 if fewer than N. Default repo id `local/<spec.name>`.
- `--workers K`: accepted, K>1 raises a click UsageError (sequential only).

## Sign map derivation
- Real convention (gripette `config.settings`): robot frame, 0 = open, positive = closing, limits [0, 1.632] (proximal), [0, 2.02] (distal).
- Sim (grabette_grasp.xml): proximal range [-pi/2, 0] (closes negative) -> real = -sim. Distal range [0, pi/2] (closes positive) -> real = +sim. No offsets.
- Distal was not ambiguous: its sim range is [0, +pi/2] and the actuator closes toward the positive limit (`closed = [range[0] of proximal, range[1] of distal]` in floating.py).
- Result on 5 generated episodes (1044 frames): proximal in [-0.010, 0.544] (real [0.07, 1.56]); distal in [-0.026, 1.593] (real [-0.005, 1.30]).
- Documented in the `sim_grip_to_real` docstring.

## Tests (tests/test_writer.py, 9 tests, all pass; full simgen suite 74 passed; ruff clean)
features match clean info.json (dtype/shape/names, image (3,720,960)), written info.json matches real (codec h264, yuv420p, fps 30, 720x960), frame-0 action / last-frame repeat vs. independent run_episode, pose[0] = [0,0,0,-1.209,1.209,-1.209] within 1e-3, grip sign (max prox > 0.3, min >= -0.01, action grip = next state, is_lost = 0), LeRobotDataset loads with len == frames and simgen.json contents, grasp-projection CLI exit 0, `--workers 2` rejected, sign map unit test.
- TDD RED: first run failed at collection, `ModuleNotFoundError: No module named 'grabette_simgen.writer'`. GREEN: 9 passed after implementing.

## grasp_projection_convert
`grabette_dataset_tools.grasp_projection_convert.main` (click): `--src_root`, `--dst_root`, `--repo_id` (local id, for the stats pass), optional `--rest_is_closed`, `--overwrite`. Invoked via CliRunner with `--repo_id local/simgen_test` and the default (NOT `--rest_is_closed`): the sim gripper starts open and the clean red-cube data starts open as well. Exit 0.

## Generate run
`simgen generate .../tasks/red_cube_green_tray -n 5 --embodiment floating --out /tmp/claude-1000/simgen_gen5`: 5/5 in 5 attempts (seeds 0-4), 1044 frames, 960x720 decoded from video.
- Output: /tmp/claude-1000/simgen_gen5
- Frame 0 PNG: /tmp/claude-1000/simgen_gen5_frame0.png

## Files changed
- libs/grabette-simgen/grabette_simgen/writer.py (new)
- libs/grabette-simgen/grabette_simgen/cli.py (generate added)
- libs/grabette-simgen/tests/test_writer.py (new)

## Self-review
- Per-episode randomization in simgen.json is recomputed in `generate` with the same rng order as run_episode (scene then randomization); correct only while run_episode keeps that order and `grounding=None` (grounded runs come in Task 9; must be revisited then, ideally by having run_episode put it into `rec.meta`).
- `write_dataset` raises ValueError if zero episodes are produced (generate with 0 successes crashes instead of exiting cleanly).
- The dataset root must not already exist (LeRobot behaviour).

## Concerns
1. `--workers K>1` unsupported (error raised); sequential only.
2. Sim gripper distribution vs real: sim distal reaches 1.59 (real max 1.30) while proximal only reaches 0.54 on the small cube (real up to 1.56). Sign is right, but grasp shape differs from human demos; the grasp-projection step encodes it fine, but the distribution shift is worth a look.
3. Sim distal minimum -0.026 and proximal -0.010 (slightly negative, like real's -0.005; within tolerance of the test's >= -0.01 only for proximal over the tested seed).
4. randomization recompute duplication (see self-review).

## Fix report (controller rulings 3 and 4), commit 07596b5 (fixup)
- run_episode `info` now carries JSON-able `scene` (SceneSample) and `randomization` (RandomizationSample); `generate` copies `info["randomization"]` into `rec.meta` -> simgen.json. The rng replay code and its imports were removed (concern 3 resolved, also for grounded runs).
- Zero successes: `generate` catches the writer's ValueError (only when 0 successes) and raises `click.ClickException` with the attempt count and failure histogram -> exit 1, nothing written (concern 4 resolved).
- Tests added: test_runner.py::test_run_episode_info_has_sampled_scene_and_randomization; test_writer.py::test_generate_zero_successes_exits_cleanly (monkeypatched failing run_episode, expects exit 1, "6 attempts", histogram, no output dir) and ::test_simgen_json_randomization_from_run_episode.
- Command: `uv run --project $WT --package grabette-simgen --extra test pytest $WT/libs/grabette-simgen/tests -q` -> 77 passed; ruff check -> All checks passed!

## Fix report: action[t] is the pose at t (not t+1)
- writer.py: `action[t] = [pose[t], grip_real[t]]`, `observation.state[t] = grip_real[t]`; no shift, no last-frame repeat.
- Tests: test_frame0_action_matches_real (action[0][:6] == anchor within 1e-6; action[:, :6] == pose[t] of seed-0 episode), test_grip_sign_matches_real (action[:, 6:] == observation.state exactly), new test_real_clean_action_is_pose_at_t (pandas read of real clean parquet, episode 0: action[0] anchor, action[:,6:] == state exactly; skips if absent).
- Command: `uv run --project $WT --package grabette-simgen --extra test pytest $WT/libs/grabette-simgen/tests -q` -> 93 passed; ruff check -> All checks passed!

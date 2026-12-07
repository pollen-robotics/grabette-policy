# grabette-simgen Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a deterministic engine that turns a task spec (`task.yaml`) and a real Grabette dataset into a validated, randomizable MuJoCo pick-and-place task and a synthetic LeRobot dataset in the real "clean" schema. Also build a Claude Code skill that authors the spec.

**Architecture:** There are three layers:
- **Engine** (`libs/grabette-simgen/grabette_simgen`): scene builder (MjSpec), samplers, randomizer, skills, predicates, embodiments, writer, grounding extractor and validation CLI.
- **Spec** (`tasks/<name>/task.yaml`): validated by pydantic.
- **Agent skill** (`.claude/skills/simgen-author`).

All geometry is expressed in the episode's **level start frame L**:
- origin on the table plane, directly below the frame-0 `oak_l` origin;
- +z is the table normal;
- +x is the frame-0 optical axis projected on the table.

Each embodiment supplies `T_world_L`.

**Tech Stack:** Python 3.12, MuJoCo ≥3.6 (`mujoco.MjSpec`), pydantic v2, PyYAML, click, numpy/scipy, LeRobot 0.6.x (dataset v3.0), uv workspace, pytest.

**Spec:** `docs/superpowers/specs/2026-11-27-grabette-simgen-design.md`. Read it before any task.

## Global Constraints

- **Package location:** new uv workspace member `libs/grabette-simgen`, Python package `grabette_simgen`, console script `simgen`. Workspace members glob is `libs/*` (already covered).
- **Dependencies:**
  - `requires-python = ">=3.12"`, `mujoco>=3.6`, `lerobot[dataset]>=0.6.1,<0.7.0`
  - workspace deps `gripette-sim`, `openarm-gripette-simu`
  - test extra: `pytest>=8`, `grabette-dataset-tools`
- **Do not change the behaviour of other packages.** Do not modify `libs/gripette-sim`, `libs/gripette-core` or `robots/openarm/openarm_gripette_simu`, except for additive changes that a task explicitly lists. Their existing tests must stay green.
- **Lint:** the ruff gate is `select = ["E4","E7","E9","F"]` (root pyproject).
- **Run commands from anywhere, using absolute paths.** `WT=/home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.claude/worktrees/simgen`. Test command:
  `uv run --project $WT --package grabette-simgen --extra test pytest $WT/libs/grabette-simgen/tests -q`
  No `cd`, no shell redirection. Write helper scripts to files rather than heredocs.
- **Never read any `imu_data.json`.**
- **Output schema is the clean stage.** It must match `/home/steve/grabette-work/put_red_cube_green_box/pipeline/clean/meta/info.json`, verified in this session:
  - `observation.images.cam0`: video (3, 720, 960), H.264, 30 fps
  - `action`: float32 (8,) names `[x,y,z,ax,ay,az,proximal,distal]`
  - `is_lost`: float32 (1,) names `[right_is_lost]`
  - `observation.state`: float32 (2,) names `[proximal,distal]`
  - plus LeRobot index columns. `action[t] = pose[t+1]`; the last frame repeats.
- **Pose convention of the clean data** (measured on 177 episodes): every episode's frame-0 action is `[0,0,0,-1.209,1.209,-1.209, …]`. That is position 0 and a constant anchor rotation `R_anchor = rotvec(-1.209, 1.209, -1.209)`. The recorded pose is `oak_l` re-anchored as `T_anchor · T0⁻¹ · T_t`, rotation as an axis-angle rotvec. Synthetic data must follow the same rule.
- **Gripper channel convention of the clean data:**
  - proximal ∈ [0.07, 1.56] rad (0 = open, positive = closing);
  - distal ∈ [−0.005, 1.30].
  - The floating scene's `proximal` joint range is [−π/2, 0], so the writer must map sim → real sign. Derive the map from the `gripette` package's joint convention (`grasp_projection.py` reads it), and pin it with the Task 7 test.
- **Cameras:** only the wrist RPi KB8 fisheye (`gripette_sim.camera.FisheyeCamera`, existing calibration), rendered through `Simulation.render_camera(out_size=(960, 720))`.
- **Determinism:** each episode is fully determined by `(spec hash, embodiment, seed)`.
- **The red-cube reference data lives locally:**
  - clean: `/home/steve/grabette-work/put_red_cube_green_box/pipeline/clean`
  - raw: `/home/steve/grabette-work/put_red_cube_green_box/raw`
  - depth: hub repo `glannuzel/put-red-cube-in-green-box-raw`
  - Integration tests that need these data must `pytest.skip` when the path is absent.

## Review Focus

1. **Frame and quaternion mix-ups.** MuJoCo quaternions are (w,x,y,z); scipy's are (x,y,z,w). The recorded frame must be `oak_l` (the `grabette_root` body in `grabette_grasp.xml`), not the camera site.
   Expected: a synthetic episode's frame-0 action equals `[0,0,0,-1.209,1.209,-1.209,…]`, and a pure +x motion in L shows up the same way it does in real data.
   Pinned in Task 5 and Task 7.
2. **Proximal sign or range flipped relative to real data.** Expected: synthetic proximal at grasp is positive and inside the real range [0, 1.56]. Pinned in Task 7.
3. **Real episodes with no grasp, several grasps, or a release before the grasp.** Expected: the episode is excluded with a named reason and counted. A regrasp uses the first grasp and the last release. Pinned in Task 8.
4. **Placement constraints that cannot be satisfied** (e.g. `min_distance` larger than the region). Expected: a `PlacementError` naming the constraint after `max_attempts`, never an endless loop. Pinned in Task 9.
5. **Spawn interpenetration** (a distractor inside the cube or tray, or the gripper start inside an object). Expected: the sample is rejected and redrawn, and the `check` command fails loudly if it still happens. Pinned in Task 3.

---

## File structure

```
libs/grabette-simgen/
  pyproject.toml
  README.md
  grabette_simgen/
    __init__.py
    spec.py            # pydantic TaskSpec + load_task()
    registry.py        # name → callable registries for skills/predicates/shapes + plugins.py loader
    frames.py          # SE(3) helpers, level frame, R_anchor re-anchoring, quat orderings
    shapes.py          # primitive + parametric (tray) + mesh-file geoms into an MjSpec body
    scene.py           # build_scene(): base embodiment XML + table + objects + randomization → MjModel
    randomize.py       # RandomizationSample: lights, textures, distractors, camera jitter
    sampling.py        # SceneSample: object/target poses in L; samplers; PlacementError
    predicates.py      # inside, on_top, lifted, released, settled, grasped
    skills.py          # Waypoint, Plan; pick(), place()
    episode.py         # EpisodeRecord
    embodiments/
      __init__.py      # get_embodiment(name)
      base.py          # Embodiment protocol
      floating.py      # FloatingGripette
      openarm.py       # OpenArmGripette
    runner.py          # run_episode()
    writer.py          # LeRobot clean-schema writer
    grounding.py       # dataset → Grounding (+ json io)
    replay.py          # replay-real
    compare.py         # render-compare contact sheet
    cli.py             # click group `simgen`
  tasks/red_cube_green_tray/{task.yaml, task.md, environment.md}
  tests/...
.claude/skills/simgen-author/SKILL.md
```

---

### Task 1: Package scaffold, spec schema, registry

**Files:**
- Create: `libs/grabette-simgen/pyproject.toml`, `grabette_simgen/__init__.py`, `spec.py`, `registry.py`, `tasks/red_cube_green_tray/task.yaml`
- Test: `libs/grabette-simgen/tests/test_spec.py`

**Interfaces (produces):**
- `load_task(path: Path) -> TaskSpec`. Accepts a directory or a `task.yaml`. If `plugins.py` sits next to the YAML, it is imported before validation.
- `TaskSpec` (pydantic, `extra="forbid"` on every model) with fields:
  - `name: str`, `language: str`, `grounding: Path | None`, `frame: Literal["level_start"]`
  - `objects: dict[str, ObjectSpec]`
  - `placement: dict[str, PlacementSpec]`
  - `environment: EnvironmentSpec`
  - `solver: list[SkillCall]`
  - `success: SuccessSpec`
  - `embodiments: list[Literal["floating","openarm"]]`
  - `cameras: list[Literal["wrist","head"]]`
- `ObjectSpec` is discriminated by `shape`:
  - `BoxSpec(size)`, `CylinderSpec(radius, height)`, `SphereSpec(radius)`, `CapsuleSpec(radius, length)`
  - `TraySpec(base, top, height, wall)`
  - `MeshSpec(source: Literal["file","generate"], path|prompt|image, scale)`
  - Common fields: `mass: float = 0.05`, `rgba`, `friction = (0.8, 0.01, 0.001)`, `fixed: bool = False`
- `PlacementSpec`: exactly one of `from_grounding: Literal["object_pose","target_pose"]`, `uniform: {x:[lo,hi], y:[lo,hi], yaw_deg:[lo,hi]}`, or `fixed: {x, y, yaw_deg}`. Also `inflate: float = 1.0` and `min_distance: dict[str, float] = {}`.
- `SkillCall`: a one-key dict `{skill_name: params}`.
- `SuccessSpec`: `all: list[PredicateCall]`.
- `TaskSpec.spec_hash() -> str`: sha256 of the canonical JSON dump, 12 hex chars.
- `registry.py`: `SKILLS`, `PREDICATES`, `SHAPES` dicts and the decorators `register_skill(name)`, `register_predicate(name)`, `register_shape(name)`. The validator rejects any skill or predicate name that is not registered at load time.

**Steps:**
- [ ] **Step 1: Failing tests.**
  - `test_load_red_cube_spec`: loads `tasks/red_cube_green_tray`. Asserts that `objects["cube"].size == [0.025]*3`, `objects["tray"].shape == "tray"`, and `embodiments == ["floating","openarm"]`.
  - `test_unknown_key_rejected`: a YAML with `objectz:` raises `pydantic.ValidationError`.
  - `test_unknown_skill_rejected`: `solver: [{teleport: {}}]` raises `ValueError` matching `"unknown skill 'teleport'"`.
  - `test_plugin_registers_skill`: `plugins.py` in `tmp_path` registers `wiggle`, and `load_task` accepts it.
  - `test_spec_hash_stable`: equal for two loads, different after a size change.
- [ ] **Step 2:** Run the tests and confirm they fail (import error).
- [ ] **Step 3: Implement.**
  - Write `pyproject.toml` (hatchling; mirror `libs/grabette-dataset-tools/pyproject.toml`; script `simgen = "grabette_simgen.cli:main"`).
  - Write `spec.py`, `registry.py`, and a stub `cli.py` with an empty click group.
  - Write the red-cube `task.yaml` with the values from design §5.4. Changes from the design:
    - tray `rgba: [0.1,0.7,0.2,1]`;
    - placement `fixed`: cube at x=0.20 y=0.00 yaw 0, tray at x=0.20 y=0.30 yaw 0. These are temporary until Task 9.
  - For now, skills and predicates register stub callables named `pick`, `place`, `inside`, `released`, `settled`, `lifted`, `on_top`, `grasped`. Later tasks replace their bodies.
- [ ] **Step 4:** Run the tests. Expected: PASS. Also run `uv run --project $WT --package grabette-simgen simgen --help`. Expected: exit code 0.
- [ ] **Step 5:** Commit `feat(simgen): package scaffold, task spec schema and registry`.

### Task 2: Frames helpers, shapes and scene builder

**Files:**
- Create: `frames.py`, `shapes.py`, `scene.py`, `embodiments/base.py`, `embodiments/__init__.py`
- Test: `tests/test_frames.py`, `tests/test_scene.py`

**Interfaces (produces):**
- `frames.py`:
  - `pose_to_T(pos, rotvec) -> (4,4)`, `T_to_pose(T) -> (pos, rotvec)`
  - `quat_wxyz_to_xyzw(q)` and the inverse
  - `level_frame_from(T0: (4,4), n: (3,), h0: float) -> (4,4)`. Returns `T_cam0_L`, the level frame as seen from the frame-0 `oak_l`. Built on `openarm_gripette_simu.retarget.level_frame`.
  - `R_ANCHOR = rotvec_to_matrix([-1.209, 1.209, -1.209])`
  - `reanchor(Ts: (N,4,4)) -> (N,4,4)`, computing `T_anchor · T0⁻¹ · T_t`.
- `embodiments/base.py`:
  - `class Embodiment(Protocol)` with:
    - `name: str`
    - `base_scene: Path` (a scene XML whose task bodies get stripped)
    - `strip_bodies: tuple[str, ...]`
    - `T_world_L(self, scene: SceneSample) -> (4,4)`
    - `start_T_world(self, scene: SceneSample) -> (4,4)`
    - `reset(self, sim, scene: SceneSample) -> None`
    - `execute(self, sim, plan: Plan, record_cb) -> ExecResult`
  - `get_embodiment(name) -> Embodiment`. Lazy import; floating is registered in Task 5 and openarm in Task 12.
- `scene.py`:
  - `build_scene(spec: TaskSpec, emb: Embodiment, scene: SceneSample, rand: RandomizationSample | None) -> tuple[mujoco.MjModel, SceneIndex]`
  - `SceneIndex` holds body, geom and joint ids per object name.
  - Approach:
    1. Run `gripette_sim.simulation._load_model`'s include-inlining on `emb.base_scene` (reuse it; do not copy it).
    2. Load the result as `mujoco.MjSpec.from_string`.
    3. Delete the bodies named in `emb.strip_bodies`.
    4. Add the table: a box whose top surface is at L's z=0, mapped through `T_world_L`.
    5. Add the objects at `scene.poses[name]` in L. Free objects get a `freejoint` named `<name>_joint`.
    6. Compile.
- `shapes.py`: `add_object(body: mujoco.MjsBody, name: str, spec: ObjectSpec) -> None`.
  - **Tray:** reproduce the splayed-wall geometry from the main checkout's untracked `robots/openarm/openarm_gripette_simu/scenes/table_cube_tray.xml`, which is copied verbatim in Appendix A below. Generalize it from `base`, `top`, `height`, `wall`.
  - **Mesh with `source: file`:** run CoACD convex decomposition if `coacd` is importable, otherwise use the single convex hull, and log which one was used.
  - **Mesh with `source: generate`:** raise `NotImplementedError("mesh generation backend not implemented (design §5.4); use shape primitives or source: file")`.
- Use a `SceneSample` dataclass stub `{poses: dict[str, (x, y, yaw)], start_T_L: (4,4), table_height_L: float}`. Task 9 fills it in properly. Put it in `sampling.py` now.

**Steps:**
- [ ] **Step 1: Failing tests.**
  - `test_reanchor_frame0`: for random `Ts`, `reanchor(Ts)[0]` equals `[R_ANCHOR | 0]`.
  - `test_quat_roundtrip`.
  - `test_tray_compiles_and_holds_cube`: build the red-cube scene with a dummy embodiment (`base_scene` = an empty-world XML written in the test). Drop the cube 5 cm above the tray centre and step 1 s. Assert the cube z stays inside the tray walls' height band and its xy stays inside the tray top rectangle.
  - `test_build_deterministic`: two builds with the same inputs produce identical `model.geom_pos` and `model.geom_size`.
  - `test_generate_mesh_not_implemented`: asserts the error message above.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement the files above.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit `feat(simgen): frames, shapes (incl. parametric tray), MjSpec scene builder`.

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

### Task 4: Predicates

**Files:**
- Create: `predicates.py` (replaces the Task 1 stubs)
- Test: `tests/test_predicates.py`

**Interfaces (produces):** every predicate is `fn(model, data, idx: SceneIndex, **params) -> bool`, registered under its name. `evaluate_success(spec, model, data, idx) -> tuple[bool, dict[str,bool]]`. The predicates:
- `inside(object, container, margin=0.005)`: object COM is inside the container's top rectangle shrunk by `margin` (in the container frame), and its z is below the wall top.
- `on_top(object, support)`.
- `lifted(object, height=0.05)`: relative to the object's spawn z, which `SceneIndex` stores.
- `released(object)`: no contact between the object and any gripper geom. Gripper geoms are those whose body is a descendant of the embodiment's gripper root, `SceneIndex.gripper_bodies`.
- `settled(object, vel_below=0.02)`: linear speed below the threshold.
- `grasped(object)`: contacts with both finger tips.

**Steps:**
- [ ] **Step 1: Failing tests.** Use hand-built states in a tiny model built by `build_scene` with the dummy embodiment:
  - cube placed at the tray centre makes `inside` true;
  - cube 1 cm outside the wall makes `inside` false;
  - cube 6 cm up makes `lifted` true;
  - cube with qvel 0.1 makes `settled` false.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit `feat(simgen): success predicates`.

### Task 5: Floating Gripette embodiment and episode record

**Files:**
- Create: `embodiments/floating.py`, `episode.py`, `skills.py` (only the `Waypoint` and `Plan` dataclasses for now)
- Test: `tests/test_floating.py`

**Interfaces:**
- **Consumes:** `build_scene`, `SceneSample`, `frames.*`.
- **Produces:**
  - `Waypoint(t: float, T_L: (4,4), grip: Literal["open","close","hold"])`. `T_L` is the `oak_l` pose in L.
  - `Plan(waypoints: list[Waypoint])` with `sample(t) -> (T_L, grip)`. Position is linearly interpolated, rotation is slerped, and `grip` is a step function.
  - `EpisodeRecord` holds:
    - `T_world_oak: (N,4,4)`, `T_L_oak: (N,4,4)`
    - `grip_q: (N,2)`, the sim proximal and distal qpos
    - `images: list[np.ndarray (720,960,3)]`
    - `arm_q: (N,7) | None`
    - `fps: int = 30`, `seed: int`, `meta: dict`
  - `FloatingGripette` implements `Embodiment`:
    - `base_scene = robots/openarm/openarm_gripette_simu/scenes/grabette_grasp.xml`
    - `strip_bodies` = that scene's table and cube bodies. Read the names from the XML.
    - `T_world_L`: L is placed at world origin with the table top at z = `TABLE_TOP_Z`, the floating scene's table height.
    - `execute`:
      - At each 1/30 s control tick, set `mocap_pos` and `mocap_quat` of `grabette_mocap` from `plan.sample(t)` mapped to world.
      - The gripper command is open = 0. Close = the joint's closed limit, with the scene's existing compliant actuator acting as the torque cap.
      - Step physics for `round((1/30)/model.opt.timestep)` substeps.
      - Record the `grabette_root` body pose (`oak_l`), the gripper qpos, and `sim.render_camera(out_size=(960,720))`.
    - Use `gripette_sim.Simulation` with `arm_joint_names=[]` on the built model. If `Simulation` only accepts a path, write the compiled XML via `mjspec.to_xml()` to a temp file in the scene dir, as `_load_model` does. Do not modify `Simulation`.

**Steps:**
- [ ] **Step 1: Failing tests.**
  - `test_floating_follows_plan`: a 2 s plan moving +0.10 m along L's x. The recorded `T_L_oak` final position is within 5 mm of the target.
  - `test_floating_grasp_lifts_cube`: a hand-written plan:
    - start 0.15 m above the cube, with the `gripper_center` site above the cube centre;
    - descend so `gripper_center` reaches the cube centre;
    - close; hold 0.5 s; lift 0.10 m.
    Assert `lifted(cube)` is true. Get the offset with `mj_forward`: the `gripper_center` site pose relative to the `grabette_root` body.
  - `test_record_shapes`: N frames give N images of shape (720,960,3) uint8.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit `feat(simgen): floating Gripette embodiment and episode record`.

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

### Task 8: Grounding extractor and `ground`

**Files:**
- Create: `grounding.py`
- Modify: `cli.py`
- Test: `tests/test_grounding.py`

**Interfaces:**
- **Produces:**
  - `detect_events(proximal: (N,), fps: int, thr_frac=0.35, debounce_s=0.15) -> Events | Rejection`.
    - The threshold is `min + thr_frac·(max − min)` of the episode's proximal.
    - Grasp is the first sustained upward crossing; release is the last sustained downward crossing after it.
    - Rejections: `"no_grasp"`, `"no_release"`, `"release_before_grasp"`, `"lost_tracking"` (any `is_lost` within ±0.5 s of an event).
  - **Grasp point (amended after Phase 1 user review: demos are FINGERTIP grasps).**
    - Add `frames.fingertip_point_in_oak(proximal_sim: float, distal_sim: float) -> (4,4)` to frames.py.
      - Position: the midpoint of the `thumb_tip` and `finger_tip` sites, relative to `grabette_root`, computed by FK of `grabette_grasp.xml` at the given SIM joint angles.
      - Orientation: identical to `grabette_root`.
      - Cache the model so the call stays cheap.
    - The extractor converts the real angles at the grasp frame to sim angles with the inverse of `writer.sim_grip_to_real`, then calls this function. The object pose is the fingertip-midpoint pose at grasp, and the target pose is the same point at release.
    - `grasp_point_in_oak()` (`gripper_center`) stays for backward compatibility; Task 8b retires its use in skills.
    - Log a cross-check against the Gripette `thumb_tip`/`finger_tip` in `openarm_gripette_model`. If the two disagree by more than 5 mm, warn loudly: per the design, the operator decides.
  - **Grasp-style statistics per kept episode** (amended), all expressed in L:
    - `grasp_R_L (3,3)`: the `oak_l` orientation at the grasp frame.
    - `grasp_tilt_deg`: the angle between the oak_l optical axis (+z) and −n, the straight-down direction.
    - `grasp_q_real (2,)`: the median proximal/distal over the hold window `[grasp + 0.2 s, release − 0.2 s]`, in the real convention.
    - `approach_dir_L (3,)`: the unit direction of fingertip-midpoint motion over the 0.3 s before grasp.
    - `pregrasp_dist`: the fingertip-midpoint distance to the object at grasp − 0.5 s.
    - The summary prints p10/p50/p90 of tilt and of each `grasp_q_real` channel.
  - `frame0_planes(raw_repo: str, episode_ids, cache_dir) -> dict[int, (n, h0)]`:
    - Reads existing `*_planes.json` from `/home/steve/grabette-work/put_red_cube_green_box/pipeline/` when the format matches. Inspect one first.
    - Otherwise fits with `openarm_gripette_simu.retarget.depth_to_points` and `fit_table_plane` on `dcam_depth.mkv`, the same way `examples/convert_to_jointspace.py::table_planes` does. Import that function if it can be imported without side effects; otherwise reproduce its ~20 lines.
    - **Episode mapping:** the clean dataset has 177 episodes and the raw one 180. Recover the clean→raw episode mapping the same way `convert_to_jointspace.py` does with `--orig_root`.
  - `Grounding` dataclass, with `to_json(path)` and `from_json(path)`. Per episode:
    - `start_T_L`, `object_pose_L (x,y,yaw)`, `target_pose_L (x,y,yaw)`, `table_h0`;
    - style samples: approach direction, pregrasp distance, lift height, transit height, phase durations.
    - It also records the list of excluded episodes with their reasons.
  - `extract_grounding(clean_root: Path, raw_repo: str, cache_dir: Path) -> Grounding`.
  - `simgen ground CLEAN_ROOT --raw-repo R --out grounding.json`. Prints a summary: counts, and p10/p50/p90 of each distribution. Exit code 1 if fewer than 80% of episodes are kept.

**Steps:**
- [ ] **Step 1: Failing tests.**
  - `test_events_simple`: a synthetic proximal step, 0 → 1.2 at t=2 s and back to 0 at t=5 s, gives grasp ≈ 2 s and release ≈ 5 s, ±1 frame.
  - `test_events_regrasp`: two grasps → first grasp, last release.
  - `test_events_no_grasp`: a flat signal → `Rejection("no_grasp")`.
  - `test_release_before_grasp`.
  - `test_real_grounding` (skip if the data is absent):
    - ≥80% of the 177 episodes are kept;
    - median `table_h0` ∈ [0.10, 0.40] m;
    - median distance from cube to tray ∈ [0.15, 0.45] m. The hand-made scene notes give 324 mm (p10–p90 223–408).
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS. Run `simgen ground` on the red-cube data and save `tasks/red_cube_green_tray/grounding.json` (commit it, since it is small). Paste the summary into the commit message.
- [ ] **Step 5:** Commit `feat(simgen): grounding extractor (events, grasp point, table plane, distributions)`.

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

### Task 10b: Vision-based object localization in grounding (added after Task 10, user decision A)

**Why.** `replay-real` reached 68% (111/163). The diagnostics showed the gripper mesh and the table plane agree with reality, but the object pose was wrong. It was taken as the fingertip midpoint at grasp, which is off by about 2 cm. On flat grasps the real fingertip midpoint sits about 32 mm high, above the cube. The user chose to measure the object pose from the wrist image instead.

**Files:**
- Create: `grabette_simgen/localize.py`
- Modify: `grounding.py` (object pose source, per-episode `grasp_T_obj`), `spec.py` (an optional per-object `detect:` block)
- Test: `tests/test_localize.py`, `tests/test_grounding.py`

**Interfaces (produces):**
- `wrist_camera_in_oak() -> (4,4)`: the optical frame (OpenCV: +z forward, x right, y down) of the wrist camera relative to `grabette_root` (= oak_l). Read it from `grabette_grasp.xml`'s `gripette_cam`, and undo MuJoCo's camera −z convention (the 180° about x applied by `gen_grabette_grasp.py`).
- `pixel_rays(uv: (N,2)) -> (N,3)`: unit rays in the optical frame, using the KannalaBrandt8 calibration in `gripette_sim.camera` (the same as the real camera). The real dataset frames are 960×720, which is the 1296×972 calibration scaled ×0.7407 (4:3). Scale fx, fy, cx and cy accordingly.
- `segment(img_rgb, rgba) -> mask`: an HSV threshold around the spec object's colour. Ranges are module constants with a comment. Keep the largest connected component and reject blobs touching the gripper-occlusion region (the fixed image region where the Gripette fingers appear; derive it from a sim render with no objects).
- `localize_box(mask, T_L_cam, size) -> (x, y, yaw) | None`:
  1. Intersect the boundary-pixel rays with the plane z = `size_z` in L (the top face).
  2. Fit `cv2.minAreaRect` in that plane.
  3. Take the centre as xy and the angle as yaw modulo 90°.
  4. Return None when the fitted rectangle's side lengths are not within ±30% of the spec size, or when the blob is too small.
- `localize_episode(frames, T_L_oak_seq, spec_obj, k_lo, k_hi) -> (x, y, yaw, n_used) | None`:
  - Run `localize_box` on every frame in `[k_lo, k_hi]`, where `k_hi = grasp − 0.3 s` and `k_lo = max(0, grasp − 2.0 s)`.
  - Return the per-axis median of the valid detections (circular median for yaw mod 90°) when `n_used ≥ 3`.
- Grounding changes:
  - Each episode's `object_pose_L` comes from `localize_episode` when the object has a `detect:` block in the spec. Otherwise, or when localization fails, it falls back to the fingertip estimate.
  - Record `object_pose_source ∈ {"vision", "fingertip"}` and the detection spread (std of the per-frame detections).
  - Add `grasp_T_obj (4,4)`: the oak_l pose at the grasp frame expressed in the object frame. The object frame is centred at the box centre (z = size_z / 2), with yaw from vision.
  - The summary prints the vision success count and the spread p50/p90.
- Red-cube `task.yaml`: `cube: {..., detect: {method: color}}`. The tray keeps its release-based target pose; the tolerance is large.

**Steps:**
- [ ] **Step 1: Failing tests.**
  - `test_camera_extrinsics_roundtrip`: project the sim cube centre with the module's model and compare to where the cube appears in a sim render (`Simulation.render_camera`, 960×720). Expect agreement within 3 px.
  - `test_localize_sim_ground_truth`: 20 floating-embodiment sim scenes with no distractors. Render the wrist view from each episode's start pose plus 5 pre-grasp poses of the grounded skill, then localize. Expect xy error ≤ 5 mm and yaw error ≤ 8° (mod 90) on ≥ 18/20.
  - `test_localize_rejects_wrong_size`: a blob scaled ×2 returns None.
  - `test_real_vision_grounding` (skip if the data is absent):
    - ≥ 80% of kept episodes get a vision pose;
    - median detection spread ≤ 5 mm;
    - median |vision − fingertip| xy offset is reported. Assert it is between 0 and 40 mm, as a sanity bound only.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS. Re-run `simgen ground` on the red-cube data, commit the new `grounding.json`, and paste the summary into the commit message. Save a contact sheet of 6 real episodes: the real frame at `k_hi` with the detected cube outline re-projected, at `/tmp/claude-1000/simgen_localize_check.png`.
- [ ] **Step 5:** Commit `feat(simgen): vision-based object localization in grounding`.

### Task 10a: Correct pose frame (Orbbec dcam_left) and per-dataset RPi intrinsics (added after the frame investigation, user "go")

**Why.** The investigation report is at `/tmp/claude-1000/frame_investigation/`, with its results in `results.json`. It found two problems:
- All red-cube episodes come from an Orbbec Gemini 305, and the exported poses are in the `dcam_left` optical frame (grabette-slam-github `aruco_cube/urdf_frames.py:3`). simgen instead assumes `oak_l` from the old OAK URDF. The offset is (−30.5, −2.45, +1.79) mm in oak_l axes, with no rotation.
- `gripette_sim/camera.py` hard-codes a stale KB8 calibration. The current calibration is `grabette/packages/grabette/config/rpi_camera_intrinsics.json`, with f 512.3, cx 639.5, cy 495.9 and near-zero distortion.

The user will fix the real-robot stack (gripette_core `CONTROL_FRAME`, retarget, arm servicer) themselves. **Do not modify gripette-core, openarm_gripette_simu or their scenes.**

**Files:**
- Create: `grabette_simgen/assets/grabette_<side>_<camera>/...`. This is simgen's own floating-gripper scene, generated from the new URDF.
- Create: `grabette_simgen/gen_floating_scene.py`. It is the generator, adapted from `openarm_gripette_simu/scenes/gen_grabette_grasp.py`.
- Create: `grabette_simgen/rig.py`, which owns the rig description (pose frame, intrinsics).
- Modify: `embodiments/floating.py`, `frames.py`, `localize.py`, `grounding.py`, `writer.py`, `replay.py`, `skills.py` (wherever "oak" frame names or the gripette_sim calibration are assumed).
- Additive change allowed in `gripette_sim/camera.py`: `FisheyeCamera(calib: dict | None = None)`. Default behaviour must be unchanged.
- Test: `tests/test_rig.py`, plus updates to the affected tests.

**Interfaces (produces):**
- `rig.Rig` dataclass: `pose_frame: Literal["dcam_left","oak_l"]`, `scene_xml: Path`, `intrinsics: dict` (KB8 at 1296×972), `source: str`.
- `rig.rig_for_dataset(raw_root_or_meta) -> Rig`:
  - Read the depth camera model from the dataset's `metadata.json` (`depth_camera.model`): `gemini305` → `dcam_left`; `oakd` or missing → `oak_l`.
  - Read the RPi intrinsics from the recording's own calibration file if the dataset ships one. Otherwise fall back to `grabette/packages/grabette/config/rpi_camera_intrinsics.json`, vendored into simgen with provenance.
  - Record which source was used.
- The floating scene is generated from the new URDF (grabette-slam-github `aruco_cube/data/urdf/grabette_right.urdf`), rooted at `dcam_left`. Copy the meshes it needs into simgen's assets. **The proximal joint sign is flipped in the new URDF**: new proximal = −old. Keep `writer.sim_grip_to_real` and `real_grip_to_sim` consistent with the real data convention (proximal positive = closing). Re-derive the sign map and pin it with the existing writer test. Keep the old oak_l scene path available for OAK datasets; regenerating it from the old URDF is fine.
- Recorded and written poses are the root body = the dataset's pose frame. `writer.py` must write poses in that frame. `frames.grasp_point_in_oak`, `fingertip_point_in_oak` and `localize.wrist_camera_in_oak` become frame-agnostic, relative to the rig's root (`..._in_root`). Keep the old names as deprecated aliases only if tests need them.
- The task spec gains an optional `rig:` field, or the rig is read from the grounding meta. Pick one and say which.

**Steps:**
- [ ] **Step 1: Failing tests.**
  - `test_rig_red_cube_is_gemini`: the red-cube dataset resolves to `dcam_left`.
  - `test_root_to_camera_matches_urdf`: the RPi camera relative to the root equals t ≈ (+27.0, −37.9, −1.7) mm with the 20° x tilt, within 0.1 mm.
  - `test_fingertips_unchanged_vs_old_model`: fingertips relative to `grip_r` are identical to the old model at the same physical finger pose.
  - `test_intrinsics_from_calibration`: projecting a known 3D point with the rig intrinsics matches OpenCV `cv2.fisheye.projectPoints` with the JSON parameters, to within 0.5 px.
  - `test_sim_render_uses_rig_intrinsics`: a sim-rendered cube lands at the pixel predicted by those intrinsics, to within 3 px.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS.
  - Then re-ground the red-cube data and regenerate `style_pool.json`. Re-run `replay-real` on all kept episodes and write the summary to the report.
  - Then re-run the Task 10b vision drift measurement (slope and spread) with the vision localizer, using the new frame and intrinsics, on the same 21 episodes. Report before and after.
  - If the drift slope stays below −0.08, report it as an open SLAM-scale question for the user. Do not correct it.
- [ ] **Step 5:** Commit `fix(simgen): pose frame from dataset rig (Orbbec dcam_left) and per-dataset RPi intrinsics`.

### Task 10c: Skill and replay use grasp_T_obj and real finger timing (user decision A+C)

**Files:**
- Modify: `skills.py`, `sampling.py` (`sample_style`), `replay.py`, `embodiments/floating.py`, `style_pool.py` (regenerate the pool)
- Test: `tests/test_skills.py`, `tests/test_replay.py`, `tests/test_sampling.py`

**Interfaces (produces):**
- `SkillStyle` gains:
  - `grasp_T_obj (4,4)`, which replaces the fingertip-midpoint pinning in `_grasp`. The grasp pose is `T_L_obj(sampled cube, with the box 90° snap) · grasp_T_obj`.
  - `grip_traj_real: (M,3)`: rows of (t relative to the grasp frame, proximal, distal), taken from the drawn demo over `[closing onset − 0.2 s, grasp + 0.6 s]`. The closing onset is the last frame before grasp where proximal is within 5% of its pre-grasp minimum.
  - The approach and the pregrasp keep using the demo's own approach path relative to the object: the last 0.5 s before grasp, expressed in the object frame.
- **Finger command (decision C).** The floating embodiment gains a `"track"` grip mode. It commands the real→sim mapped angles from `grip_traj_real`, interpolated at the waypoint times, through the existing torque-capped position actuators, with no ramp. Skills use `"track"` around the grasp. `replay_plan` commands each real frame's own proximal/distal (real→sim) for the whole episode.
- `default_style()` comes from the medoid episode again, now including `grasp_T_obj` and `grip_traj_real`.
- Regenerate `style_pool.json` with `simgen style-pool`.

**Steps:**
- [ ] **Step 1: Failing tests.**
  - `test_grasp_pose_reproduces_demo`: for 10 grounded episodes, the skill's grasp pose with that episode's own style and scene equals the real oak_l grasp pose (from the clean data) within 1 mm / 0.5°.
  - `test_track_mode_follows_traj`: free fingers (no object) follow a commanded `grip_traj_real` within 0.05 rad.
  - `test_replay_real_rate`: remove the `xfail` marker. 20 evenly spaced episodes give ≥ 0.8.
  - `test_replay_roundtrip_synthetic`: remove the `xfail` marker. It must pass.
  - `test_solve_grounded` (seed0 2000 and 1000): ≥ 18/20, with ≤ 1 mm all-geometry table penetration.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement. Do not loosen predicates, the 1 mm threshold or the 0.8 gate. If replay stays below 0.8, **stop and report**, with the Task 10 diagnostics re-run.
- [ ] **Step 4:** Run the tests. Expected: PASS. Run `simgen replay-real` on all kept episodes and record the summary. Re-render `/tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/replay_video.py` into `/tmp/claude-1000/simgen_replay_v2` (episodes 0 1 4 5), and `demo_video.py` into `/tmp/claude-1000/simgen_demo_v4`.
- [ ] **Step 5:** Commit `feat(simgen): skill and replay reproduce demo grasp pose and finger timing`.

### Task 11: `render-compare`

**Files:**
- Create: `compare.py`
- Modify: `cli.py`
- Test: `tests/test_compare.py`

**Interfaces (produces):**
- `contact_sheet(spec, grounding, clean_root, episode_ids, emb, out_png: Path) -> Path`. One row per episode. Columns:
  - real frames at start, pregrasp (grasp − 0.5 s), grasp and release;
  - the matching sim frames from `replay_episode` with rendering on.
  Each tile is labelled. Decode real frames with PyAV from the LeRobot video at the frame timestamps.
- `simgen render-compare TASK CLEAN_ROOT --episodes 0,40,80 --out sheet.png`.

**Steps:**
- [ ] **Step 1: Failing test.** `test_contact_sheet_shape`: 2 episodes give a PNG of 2 rows × 8 tiles; check its dimensions.
- [ ] **Step 2:** Run the test. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the test. Expected: PASS. Produce the sheet for the red-cube task and attach the path in the commit message.
- [ ] **Step 5:** Commit `feat(simgen): render-compare contact sheet`.

**End of Phase 2.**

### Task 12: OpenArm + Gripette embodiment

**Files:**
- Create: `embodiments/openarm.py`
- Modify: `sampling.py` (IK-feasibility hook), `writer.py` (arm joints)
- Test: `tests/test_openarm.py`

**Interfaces:**
- **Consumes:** `openarm_gripette_simu.retarget` (`Placement`, `placement_from_start_pose`, `Retargeter.chain`, `load_retarget_model`, `HOME_SEEDS`) and `openarm_gripette_simu.kinematics`.
- **Produces:** `OpenArmGripette` implements `Embodiment`:
  - `base_scene = scenes/table_grasp.xml` (it has the pedestal proxy that the retarget clearance checks need), and `strip_bodies` = its cube and table.
  - `T_world_L` comes from the nominal `Placement` (default: the setup recorded in `/home/steve/grabette-work/put_red_cube_green_box/pipeline/jointspace/meta/retarget.json` if present; otherwise `Placement` defaults) together with the episode's `table_h0`.
  - `feasible(scene)`: run `Retargeter.chain` on the planned waypoints, densified at 30 fps. It must succeed within the retarget tolerances (pos 10 mm, rot 5°).
  - `execute`: per-frame IK warm-started from `HOME_SEEDS[0]`, joint position commands under physics, and the gripper commanded as in the floating embodiment. Record `arm_q`, the world `oak_l` frame pose (the `CONTROL_FRAME` of `kinematics`), the gripper qpos, and images.
- The writer adds `observation.arm_joints` for this embodiment. The Cartesian columns are unchanged, so the same dataset works for both pipelines.

**Steps:**
- [ ] **Step 1: Failing tests.**
  - `test_openarm_tracks_plan`: a 0.10 m straight-line plan. The FK error stays below 10 mm throughout.
  - `test_solve_red_cube_openarm`: 10 seeds, with feasibility filtering. Expect ≥ 7/10.
  - `test_writer_arm_columns`: the generated dataset has `observation.arm_joints` with shape (7,).
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS. Run the full suite of `openarm_gripette_simu` and `gripette-sim` tests. Expected: unchanged results.
- [ ] **Step 5:** Commit `feat(simgen): OpenArm+Gripette embodiment with IK feasibility filter`.

**End of Phase 3.**

### Task 13: `simgen-author` Claude Code skill, README, operator inputs

**Files:**
- Create:
  - `.claude/skills/simgen-author/SKILL.md`
  - `libs/grabette-simgen/README.md`
  - `libs/grabette-simgen/tasks/red_cube_green_tray/task.md`
  - `libs/grabette-simgen/tasks/red_cube_green_tray/environment.md`
- Test: `tests/test_skill_doc.py`

**Content requirements:**
- **SKILL.md:**
  - Frontmatter: name `simgen-author`, plus a description that triggers on "create a sim task from a dataset" and similar requests.
  - Body: the loop from design §5.7, step by step, with the exact CLI commands:
    `ground → look at frames → read task.md/environment.md → write task.yaml → check → replay-real → solve → render-compare → REPORT.md`.
  - Gates and default thresholds (80 / 90 / 70 %).
  - The shape rule: use a primitive or parametric shape when it fits within about 5 mm, otherwise `mesh: generate`, which in v1 is a stop-and-ask.
  - Rules: never edit engine code; after 5 failed iterations on one gate, stop and ask the operator with the failure table; never loosen thresholds without asking.
  - A `REPORT.md` template.
- **README:** what the package does, the CLI reference and the pipeline position (clean stage), with an end-to-end command list for red-cube.
- **task.md / environment.md:** the operator-facing descriptions for red-cube, in plain language. They serve as examples of the expected inputs.

**Steps:**
- [ ] **Step 1: Failing test.** `test_skill_commands_exist`: every `simgen <cmd>` mentioned in SKILL.md and the README is a registered click command.
- [ ] **Step 2:** Run the test. Expected: FAIL.
- [ ] **Step 3:** Write the files.
- [ ] **Step 4:** Run the full `grabette-simgen` suite and ruff on `libs/grabette-simgen`. Expected: PASS and clean.
- [ ] **Step 5:** Commit `feat(simgen): simgen-author Claude Code skill and docs`.

**End of Phase 4.** The dry run of the skill on red-cube from raw inputs, and then on a second dataset, is an operator-attended session and not part of this plan.

---

## Appendix A — reference tray/scene (copied from the main checkout's untracked `table_cube_tray.xml`)

The executor copies the file into `libs/grabette-simgen/tests/data/table_cube_tray_reference.xml` in Task 2, as a test fixture for the tray geometry. Source path:
`/home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/robots/openarm/openarm_gripette_simu/scenes/table_cube_tray.xml`
Real dimensions: tray base 165×100 mm, top 180×120 mm, 30 mm tall, walls about 2 mm, splayed; cube 25 mm, 15 g.

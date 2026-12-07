# Task 5 report: Floating Gripette embodiment and episode record

**Status:** DONE_WITH_CONCERNS. Commit `8442154` on `feat/simgen`: `feat(simgen): floating Gripette embodiment and episode record`.

## What was built (libs/grabette-simgen)
- `grabette_simgen/skills.py`: added `Waypoint(t, T_L, grip)` and `Plan(waypoints)`.
  - `Plan.sample(t)` interpolates position linearly and slerps rotation (scipy `Slerp`). `grip` is a step function: the grip of the last waypoint with `w.t <= t`.
  - Times before the first waypoint or after the last are clamped. There is also a `duration` property.
  - The pick/place stubs are unchanged.
- `grabette_simgen/episode.py`: `EpisodeRecord` (dataclass with `kw_only`).
  - Fields: `T_world_oak (N,4,4)`, `T_L_oak (N,4,4)`, `grip_q (N,2)` (raw sim proximal and distal qpos), `images` (an empty list when `render=False`), `arm_q=None`, `fps=30`, `seed=0`, `meta`.
- `grabette_simgen/embodiments/floating.py`: `FloatingGripette`.
  - `base_scene` is `grabette_grasp.xml`. `strip_bodies = ("table", "red_cube")`. `gripper_root_body = "grabette_root"`.
  - `finger_tip_geoms = ("grip_soft_tip_r_collision", "distal_soft_tip_collision")`. These geoms are unnamed in the XML, so `edit_spec` names them by mesh name plus `contype != 0`.
  - `T_world_L` is a translation to `(0, 0, TABLE_TOP_Z=0.35)`: the tabletop geom is at z 0.34 with half-height 0.01.
  - `start_T_world` = `T_world_L @ scene.start_T_L`.
  - `make_sim(model)` returns a `ModelSimulation` with `arm_joint_names=[]`.
  - `reset(sim, scene)`:
    - runs `mj_resetData`;
    - teleports both the mocap and the `grabette_freejoint` qpos to the start pose, so the weld does not yank;
    - opens the fingers with ctrl 0 and zero qvel;
    - runs `mj_forward`.
  - `execute(sim, plan, record_cb=None, *, render=True) -> EpisodeRecord`:
    - Frame count is `round(duration*30)+1`. Frame 0 is the reset state, with no stepping.
    - For each frame k ≥ 1, it sets the mocap from `T_wL @ plan.sample(k/30)` and the gripper ctrl, then steps `round((1/30)/dt)` = 33 substeps.
    - Gripper ctrl: open → 0; close → the joint's closed limit read from `jnt_range` (proximal −π/2, distal +π/2); hold → the previous command.
    - After stepping it runs `mj_forward`, then records the **`grabette_root` body pose** (oak_l, not the camera) and the finger qpos.
    - If `render`, it records `render_camera(out_size=(960,720))`. Then `record_cb(k, sim)`.
- `grabette_simgen/embodiments/base.py`:
  - `ModelSimulation(Simulation)` gives a `gripette_sim.Simulation` over an already-compiled MjModel. It mirrors `Simulation.__init__` without the loading.
    - I chose this over writing an XML temp file because `build_scene` applies post-compile randomization (`apply_to_model`: lights, camera jitter), and an XML round trip would lose it.
    - gripette-sim is not modified. A test checks that the attribute set equals a path-built `Simulation`, which guards against upstream drift.
  - Protocol updates: a `make_sim` method; `execute(..., record_cb=None, *, render=True) -> EpisodeRecord`; and documentation for the optional `edit_spec` hook.
- `grabette_simgen/scene.py` (3 lines): `build_scene` calls the optional `emb.edit_spec(ms)` right after stripping. The ruling says to "name them in the stripped scene if unnamed", and this hook is how.
- `grabette_simgen/embodiments/__init__.py`: the lazy registry entry is now `FloatingGripette` (it was `FloatingEmbodiment`, matching the brief's class name).
- `grabette_simgen/frames.py`: `grasp_point_in_oak() -> (4,4)` is the `gripper_center` site in oak_l.
  - It composes the constant `grip_r`-in-root and site-in-`grip_r` transforms copied from the XML. It is exact because both are rigid.
  - Result: position `(0, 0.053, 0.0593)`.
  - It is tested against `mj_forward`.
- `tests/conftest.py`: `os.environ.setdefault("MUJOCO_GL", "egl")`.

## Tests (tests/test_floating.py)
- `test_floating_follows_plan`:
  - A 2 s plan, +0.10 m along L x, gives 61 frames.
  - Frame 0 equals the start pose.
  - The final position is within 5 mm of the target.
  - `T_world_oak == T_wL @ T_L_oak`, and `arm_q` is None.
- `test_grasp_point_matches_site`: `grasp_point_in_oak()` equals the gripper_center pose relative to grabette_root from `mj_forward`.
- `test_floating_grasp_lifts_cube`: after the plan, `grasped` and `lifted` are both true, and `grip_q` is raw (proximal < 0, distal > 0). **The plan deviates from the brief; see concern 1.**
- `test_record_shapes`: a 0.1 s plan with `render=True` gives 4 frames and 4 images, each (720,960,3) uint8.
- `test_plan_sample_interpolates`: lerp and slerp at the midpoint, the step grip, and clamping.
- `test_simulation_from_model_matches_path_sim`: the drift guard for `ModelSimulation`.
- `test_floating_index_has_gripper`: `grabette_root` is in `gripper_bodies`, the tips are resolved, and the table is stripped.

TDD evidence:
- RED: collection failed with `ImportError: cannot import name 'grasp_point_in_oak'`.
- After implementation: 6/7 passed, and the grasp test failed (concern 1). After the plan change: 7/7 passed.
- Full simgen suite: **51 passed**. `ruff check libs/grabette-simgen`: all checks passed.

## Concerns (please rule)
1. **The brief's grasp test is not physically achievable as written, so the test deviates.** Probe numbers are below.
   - **Gripper geometry.** I measured it in oak_l with the fingers open.
     - The open finger tip reaches z = 0.12, which is 6 cm past `gripper_center` (z = 0.059) along the finger axis.
     - With the gripper straight down and `gripper_center` at the cube centre (12.5 mm above the table), the tips would be about 5 cm into the table. The mocap stalls and the descending finger pushes the cube.
     - `gripper_center` also lies on the thumb's inner face (thumb x ≤ 0.011, gc x = 0). With the cube centred on it, the cube overlaps the thumb.
   - **What the test uses instead:**
     - a diagonal scoop: R_DOWN·Ry(−70°), finger side down, as in `collect_grasp_dataset`'s 65–75° tilts;
     - an approach along the finger axis from a pre-grasp 6 cm back;
     - a start 0.15 m above;
     - the cube centre placed at `gripper_center + 15 mm` along oak +x (the cube resting on the thumb face);
     - close, hold 0.5 s, lift 0.10 m.
   - **Robustness of this variant:** 12/15 over tilts −60/−70/−75 × ±3 mm cube offsets. All failures are at +3 mm world x.
   - **Robustness of the literal "gripper_center at cube centre" variant:** chaotic. It passes at −70/−75 but fails at −65 and −80, and 3 mm offsets flip the result.
   - **Implication for Task 8 (pick skill):** the per-object contact offset (cube half-width off the thumb face) and the diagonal approach need to be designed there. `grasp_point_in_oak()` stays the pure `gripper_center` site.
2. **"Compliant actuator as torque cap" is a false premise.** The scene's finger actuators are `position kp=120` with **no forcerange**.
   - A step command to the closed limit gives about 188 N·m at the start, and a fumbled grasp can fling the cube up to 0.9 m.
   - Adding a 1 N·m forcerange (probe) made top-down and tilted grasps fail outright, so a cap is not a drop-in fix.
   - I implemented the brief literally (a step to the limit). A ramped close or a tuned forcerange, with prior art closing to proximal −0.448 and distal 0.966 over about 200 ms, is a decision for the controller or Task 8. If wanted, it can be added through `edit_spec` or `execute` without touching the scene.
3. **The grasp test is deterministic but sits in a sensitive region.** Any change to the scene, the physics or the cube spec may flip it. Treat a future failure as a grasp-design signal, not an embodiment bug.
4. `EpisodeRecord.seed` defaults to 0, because `execute` does not know the seed. The runner or writer must set it.
5. Embodiment state: `execute` uses the `T_world_L` cached by `reset()`, and raises if `reset` was not called.
6. `ModelSimulation` duplicates the body of `Simulation.__init__`. It is guarded by the attribute-set test, but an upstream behavioural change would not be caught.

## Files changed
- libs/grabette-simgen/grabette_simgen/{frames.py, skills.py, episode.py (new), scene.py}
- libs/grabette-simgen/grabette_simgen/embodiments/{base.py, floating.py (new), __init__.py}
- libs/grabette-simgen/tests/{conftest.py (new), test_floating.py (new)}

Probe scripts (not committed) are in the session scratchpad: probe_grasp.py, probe_geom.py, probe_sweep.py, probe_vert.py and probe_axis.py.

## Fix after controller rulings (fixup commit `34c1fc6`)
Rulings: concerns 1, 4 and 6 accepted as they are. Concerns 2 and 3 are deferred to Task 6. Concern 5 is fixed here.

- gripette-sim (authorized, additive and behaviour-preserving):
  - The model-dependent part of `Simulation.__init__` moved to `Simulation._setup(model, arm_joint_names, mimic_joints)`.
  - `__init__` resolves the path, then calls `self._setup(_load_model(scene_xml), ...)`, so path construction is unchanged.
  - New classmethod `Simulation.from_model(model, *, arm_joint_names, mimic_joints=None)`: `cls.__new__` followed by `_setup`.
  - New test `libs/gripette-sim/tests/test_simulation_from_model.py`. On a minimal inline gripper scene it checks that `from_model` and the path constructor give:
    - the same attribute set;
    - the same model with separate data;
    - the same actuator names, camera id and gain snapshot.
    It also checks that `reset_joints` works and that `render_camera` returns the right shape.
- simgen: `ModelSimulation` and its drift-guard test are removed. `FloatingGripette.make_sim` returns `Simulation.from_model(model, arm_joint_names=[])`, and the type hints now say `Simulation`.

Verification:
- `uv run --project $WT --package gripette-sim pytest $WT/libs/gripette-sim/tests -q` → **12 passed** (11 existing + 1 new).
- `uv run --project $WT --package grabette-simgen --extra test pytest $WT/libs/grabette-simgen/tests -q` → **50 passed** (51 − the removed drift test).
- `uv run --project $WT --package openarm-gripette-simu pytest $WT/robots/openarm/openarm_gripette_simu/tests -q -x` → **89 passed**. I ran these because their Simulation subclasses the refactored constructor.
- `ruff check libs/grabette-simgen libs/gripette-sim` → all checks passed.

Note: `from_model` on a subclass skips that subclass's `__init__`. That is harmless for `ArmSimulation`, which only binds the default scene path.

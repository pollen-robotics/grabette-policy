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


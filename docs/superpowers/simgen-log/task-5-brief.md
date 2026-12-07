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


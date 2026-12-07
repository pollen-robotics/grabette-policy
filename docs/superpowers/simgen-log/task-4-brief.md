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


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


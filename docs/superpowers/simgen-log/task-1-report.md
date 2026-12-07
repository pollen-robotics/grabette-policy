# Task 1 report

Status: DONE_WITH_CONCERNS. Commit ff4513c `feat(simgen): package scaffold, task spec schema and registry`.

## Implemented (libs/grabette-simgen)
- pyproject.toml (hatchling, requires-python >=3.12, deps per global constraints plus pydantic/pyyaml/click, test extra, `simgen` script, workspace sources).
- grabette_simgen/registry.py (SKILLS/PREDICATES/SHAPES + register_* decorators), spec.py (all models extra="forbid"; ObjectSpec discriminated by `shape`; PlacementSpec exactly-one-of validator; TaskSpec registry-name validation; spec_hash; load_task with plugins.py import before validation), skills.py (pick, place stubs), predicates.py (inside, released, settled, lifted, on_top, grasped stubs), cli.py (empty click group), __init__.py (imports stubs to register them).
- tasks/red_cube_green_tray/task.yaml per design 5.4 (tray rgba [0.1,0.7,0.2,1]; fixed placements cube (0.20,0,0), tray (0.20,0.30,0)).
- tests/test_spec.py: 8 tests (5 brief tests + yaml-path load, unknown predicate, placement exactly-one).
- `grasped` predicate and `released: cube` bare-value params are accepted (SkillCall/PredicateCall are `dict[str, Any]`, one-key enforced).
- `environment.randomize` is `dict[str, Any]` placeholder; `environment.table` is typed.

## TDD
- RED: pytest run before spec.py existed: `ModuleNotFoundError: No module named 'grabette_simgen.spec'`, 1 collection error.
- GREEN: `uv run --project $WT --package grabette-simgen --extra test pytest $WT/libs/grabette-simgen/tests -q` -> `8 passed in 0.19s`.
- `simgen --help` exits 0 and prints usage. `uvx ruff check libs/grabette-simgen` -> All checks passed.

## Self-review / concerns
- uv.lock was regenerated and committed: it now says `requires-python = ">=3.12"` (was >=3.11), because the workspace takes the intersection of member constraints. The diff is large (157+/570-) as 3.11-only resolution markers dropped. grabette-dataset-tools has a "Python 3.11 CI lane" comment, so this may affect CI; the constraint >=3.12 is mandated by global-constraints, so I kept it. Controller should decide if the 3.11 lane matters.
- Stubs raise NotImplementedError when called; only name registration matters now.
- plugins.py is imported under a unique module name each load; registrations persist in the global registry (test cleans up `wiggle`).
- Did not run other workspace packages' tests (untouched).

## Fix report (controller ruling on requires-python)
Commit 45c01ff `fixup(simgen): keep workspace requires-python >=3.11, gate lerobot on py>=3.12`.
- grabette-simgen pyproject: `requires-python = ">=3.11"`, lerobot dep gated with `; python_version >= '3.12'` (dataset-tools pattern).
- `uv lock` regenerated: root requires-python back to >=3.11; uv.lock diff vs b525fb0 is 44+/14- (only simgen member and new deps).
- Re-verified: 8 tests passed, ruff clean, `simgen --help` exit 0.
- Caveat: on py3.11 lerobot is absent for this package; simgen code that imports lerobot (later tasks) must be py>=3.12-only or lazily imported.


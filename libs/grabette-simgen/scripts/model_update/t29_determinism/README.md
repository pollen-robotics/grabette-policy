# Task 29: arm IK determinism probes

Cause: placo 0.9.16 sums a KinematicsSolver's tasks into the QP in heap-address order
(`std::set<Task*>`); fixed in `gripette_core.kinematics` (canonical, name-sorted order).
Full account: `.superpowers/sdd/2026-11-27-grabette-simgen/task-29-arm-determinism-report.md`.

Trees are `git archive <rev> libs robots` extractions; `PY` is a workspace `.venv/bin/python`.
Some scripts carry the absolute paths of the T29 worktree / scratch: edit before reuse.

| script | what |
|---|---|
| `probe_order.py [K]` | K Kinematics in one process, heap perturbed: task order (dump_status) and IK digest per build |
| `probe_fixed.py [K]` | same on the fixed code: solver rebuilds per Kinematics, final order, digest |
| `probe_ctx.py`, `run_ctx.py N` | one Kinematics per fresh process (eval-stack imports), PYTHONHASHSEED random vs 0 |
| `probe_path.py TREE` | search + start chain of seeds 0 5 7 11 55 64 from an extracted tree (compare two install paths) |
| `tunables_on.py TREE` | the install-path test's probe under glibc malloc tunables (test sensitivity on a stock tree) |
| `eval_twice.py OUT N [preload.so]` | arm_t23 replay eval twice in one context, per-episode JSON comparison |
| `effect_runs.py TREE DATASET N OUT runs...` | OpenArm replay ceilings (arm_stored / arm_t23 / arm_search) from an extracted tree |
| `act_run.py TREE OUT` | the Task 27 ACT OpenArm eval (per_episode, seeds 100000-99) from an extracted tree |
| `compare_runs.py OLD NEW [label]` | old vs new run: task / clean counts, placement and success changes per episode |
| `placement_keys.py OLD NEW` | which `arm.placement` keys differ between two runs, and on how many episodes |
| `compare_full.py OLD NEW [label]` | full per-episode JSON equality (wall_s excluded) and arm-record equality: backs the "identical" claims |
| `builds_one.py K [arm]`, `builds_variants.py K arms...` | solver builds per Kinematics (fresh process) under glibc tunables / jemalloc / tcmalloc preloads (from the T29 review) |
| `solver_build_time.py` | cost of one solver rebuild (the retry unit) |
| `heap_variants_on.py TREE [tunables...]` | the heap-layout test's probe on any tree, default vs allocator variants (test sensitivity on stock code) |

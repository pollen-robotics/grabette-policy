# simgen — how we work on it in parallel

Status: 1 Dec 2026. Read with [DECISIONS.md](DECISIONS.md) (what was decided and why).
The visual status page (images, videos, literature review) is shared on claude.ai, ask for the link.

## Where we are

simgen (`libs/grabette-simgen`) generates MuJoCo episodes of "put the red cube in the green box" from the real
Grabette demos, in the exact format of the real training dataset (after the same converters).

Done: grounding from demos, style pool (156/163 demos kept), human-like motion warping, physics gates, LeRobot
export, realistic looks (2 green-box sessions, blue-box room, CC0 library), full-frame fisheye, camera fix
(no view inside the model), randomized lighting calibrated against real housing and frame brightness,
3.2 s/episode on 1 worker.

Next on the critical path: 500-episode pilot dataset (v2) -> first co-training run (real only vs real + sim)
-> real-robot evaluation.

## Workstreams

One owner per stream. Owners are filled in at the kickoff.

| # | Stream | Owner | Main files / folders | First deliverable |
|---|---|---|---|---|
| 1 | simgen core: looks, rendering, lighting | | `realism.py`, `realism_build.py`, `texture_library.py`, `fisheye.py`, light rig in `randomize.py` | #21 | 500-episode pilot v2 + stats vs real |
| 2 | Sim eval at training time | | `robots/openarm/openarm_gripette_simu/`, `policies/*` (eval callback) | Success rate logged every K training steps |
| 3 | Co-training experiments | | `policies/*`, training configs, HF Jobs | Real only vs real + sim at one ratio, same steps |
| 4 | Scale-up & infra | | `runner.py`, `writer.py`, `cli.py`, CI | #26 | Per-worker dataset shards, CI with the texture library |
| 5 | Grounding & new tasks | | `grounding.py`, `localize.py`, `tray_shape.py`, `tasks/<task>/` | #28 | Blue-box registration fix, then a second task |
| 6 | OpenArm embodiment in simgen | stream 2 or 1 | `embodiments/`, `skills.py`, `sampling.py` | Generation with the arm (reach, IK) |

Streams 2 and 3 need no simgen code changes to start: they work against a frozen dataset version and the
existing OpenArm sim.

### Stream 2 in more detail: sim eval at training time

Why: offline validation loss does not predict real success with few demos, and real-robot evals are slow.
A sim evaluator is how we pick checkpoints during co-training.

What exists: `robots/openarm/openarm_gripette_simu` is a MuJoCo OpenArm + Gripette server with the same gRPC
API as the real robot, and `examples/evaluate.py` runs any LeRobot checkpoint (Diffusion, ACT, Pi0.5) closed loop,
with chunk-relative actions (`--chunk_relative`). It uses its own older scene and look.

Phases:
1. **Training callback** (no simgen needed): every K steps, N sim episodes with `evaluate.py`, success rate and
   failure reasons logged. Run it in its own process; on a single 8 GB GPU it competes with training, so prefer
   a second GPU or a CPU-rendered eval.
2. **simgen scenes and looks**: same layouts, looks, lighting and success predicate as the training data.
   Needs the interface below (stream 1 delivers it).
3. **Validation against real**: 4-8 checkpoints evaluated in sim and on the robot (robot time needs a go);
   the sim ranking must match the real one before we trust sim numbers for checkpoint selection.

## Interfaces between streams

Keep these small and stable; change them by PR with the other owner as reviewer.

| Interface | Producer -> consumer | Content |
|---|---|---|
| Dataset version | 1 -> 2, 3 | `pilot_vNN` LeRobot datasets (raw, `_480`, `_graspproj`, `_graspproj_chunkrel`), generated commit + task spec hash in the metadata, Hub copy tagged `v3.0` |
| #22 | Eval scene export (to build) | 1 -> 2 | `seed -> MJCF scene (with look and lights) + object poses + success predicate (predicates.evaluate_success)` |
| Task spec | 5 -> 1, 6 | `tasks/<task>/task.yaml` schema (`spec.py`) |
| Real data format | real pipeline -> all | features, shapes, 30 fps, 480x360, same converters: resize -> `grabette_dataset_tools.grasp_projection_convert` -> chunk-relative stats |

## Rules (they prevent silent breakage, not only merge conflicts)

1. **One base.** `feat/simgen` is merged into `develop` first. Then short-lived branches per piece of work, off
   `develop`, merged through a PR reviewed by the owner of the files touched.
2. **Random streams are append-only.** A new kind of random draw gets a new child stream spawned after the
   existing ones. Inserting a draw into an existing stream changes every episode for everybody, with no conflict
   to warn you. `tests/test_light_rig.py` checks that the other streams do not move; copy that test when adding a
   new kind of draw.
3. **Never hand-merge `style_pool.json`.** It is regenerated whenever the task spec hash changes (any change to
   `task.yaml` or the spec). On a conflict take either side, rerun `simgen style-pool`, check 156/163.
4. **Shared files in small, separate PRs:** `spec.py`, `task.yaml`, `randomize.py`. New fields get defaults that
   keep the current behaviour.
5. **Same gates on every PR, never loosened to pass:** full test suite (includes the solve tests,
   `tests/test_sampling.py::test_solve_grounded`); style pool >= 156/163; solve >= 18/20 on each of the
   seed blocks 1000 and 2000 (currently 18/20 and 20/20); a 10-episode eye check; after the converters exactly one
   close per episode and no rotation jumps.
6. **Datasets are versioned.** Training runs cite a dataset version, never "latest".
7. **GPU safety.** MuJoCo EGL rendering once froze a laptop: always `MUJOCO_GL=egl` and
   `__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json`, one render-heavy job per GPU,
   CPU workers capped (`min(4, ncpu - 6)`, 1 thread each, `nice 10`).
8. **Do not modify** `gripette-core`, `gripette-sim`, `openarm_gripette_simu`, `grabette-postprocess`,
   `grabette-dataset-tools` or `grabette-chunkrel` from simgen work. Stream 2 owns `openarm_gripette_simu`.
9. **Real world.** Robot time and paid compute (HF Jobs) are planned with a cost estimate and agreed first.

## Open items (GitHub issues, labels `simgen` + `stream:*`)

| Issue | Item | Stream |
|---|---|---|
| 500-episode pilot v2 with all looks, stats vs real, blue-box offsets re-measured | 1 |
| Eval scene export (`seed -> scene + predicate`) | 1 |
| #23 | Sim eval: training callback (phase 1) | 2 |
| #24 | Sim eval: simgen scenes (phase 2), validation vs real (phase 3) | 2 |
| #25 | First co-training run + HF Jobs cost estimate | 3 |
| Per-worker dataset shards (the single LeRobot writer caps 2 workers at 1.16x) | 4 |
| #27 | CI: tests need the CC0 texture library (`simgen library fetch`) | 4 |
| Blue-box registration on plain marble (8/32 episodes register); other blue-box tables (episodes from ~430) | 5 |
| #29 | OpenArm embodiment (plan Task 12) | 6 |
| #30 | simgen README and skill (plan Task 13) | 1 |
| #31 | Cables (camera flex, finger sensor) not modelled; CAD export with cables if needed | 1 |
| #32 | gripette-sim fisheye remap centre at W/2 instead of (W-1)/2 (~0.8 px) | owner of gripette-sim |

## History

The full task-by-task log (briefs, reports, reviews, the decision ledger) is in
[docs/superpowers/simgen-log/](../superpowers/simgen-log/README.md). The design spec and plan are in
`docs/superpowers/specs/` and `docs/superpowers/plans/`.

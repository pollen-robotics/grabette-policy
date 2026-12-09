---
name: simgen-author
description: Use when asked to create a new simgen (grabette-simgen) sim task from a Grabette dataset, e.g. "make a sim task from this dataset", "add a simgen task for <task>", "write a task.yaml for these demos".
---

# simgen-author: a new sim task from a Grabette dataset

Status: written from the design (spec section 5.7) and the red-cube task, then corrected after a
first trial on `grab_coke_can` (2026-12). The look fallbacks (`--single-episode`,
`--split-sessions`) and the off-table check need `feat/simgen-realism-generic` and
`fix/simgen-check-visible-table`. Report anything that does not work as written.

Read `libs/grabette-simgen/README.md` first (rendering, commands), and use
`libs/grabette-simgen/grabette_simgen/tasks/red_cube_green_tray/task.yaml` as the reference task.
Tasks live in `libs/grabette-simgen/grabette_simgen/tasks/<name>` (`$T` below). Install with
`uv sync --package grabette-simgen --extra test` (`--all-packages` builds the robot's CAN driver,
which simgen does not need and which can fail to build).

## Scope

simgen's solver has two skills, `pick` and `place`: it covers "take an object and put it in or on
another". Anything else (pick only, stacking, opening, pouring, pushing) needs engine work.
**Stop and ask the operator**; do not write engine code.

Test it in step 1: plot the proximal angle (`observation.state[:, 0]`) per episode. Pick and place
closes then re-opens; a close with no re-opening is pick only (`ground` keeps ~0 % of it).

## Inputs (ask the operator for any that is missing)

- ORIG = Hub `<user>/<name>`, raw = Hub `<user>/<name>-raw`.
- CLEAN, the cleaned dataset, if it is not on the Hub, build it from ORIG: `remove_feature` the
  depth / extra camera streams first (`clean_dataset.py` re-encodes every stream and crashed on
  depth), then `policies/DiffusionPolicy/clean_dataset.py --keep_cameras right_cam0`, then
  `python -m grabette_dataset_tools.normalize_raw --camera right_cam0 --strip_prefix right_`.
- A plain description of the task and the scene: the objects **and what they are** (a commercial
  product has published dimensions: ask, never estimate a size by eye from fisheye frames; it
  was 31 mm off), which one is moved, where it goes, what counts as success.
- `ground` downloads the frame-0 depth serially (~20 MB per episode): prefetch it with
  `hf download <raw> --include "*/right/dcam_depth.mkv"`.

## Loop

1. **Look at the data.**
   - The task string in CLEAN's `meta/tasks.parquet`. If it is a slug (`grab-coke-can`), not an
     instruction, ask (`normalize_raw --task` can set it).
   - The recording units (`device_id`): an unit missing from `assets/cam0_mounts.json` uses the
     nominal mount; note it in REPORT.
   - Wrist frames (start, grasp, release) from 5-10 episodes. **Write the real grasp in REPORT**,
     with frames: where the object sits in the hand (against the housing or at the fingertips),
     which finger wraps it, the held joint angles. Step 9 compares the sim against it.
2. **Write `$T/task.yaml`**, copied from the red-cube task:
   - `language`: the instruction from step 1.
   - `objects`: shape, size, mass, colour. Use a primitive (`box`, `cylinder`, `sphere`,
     `capsule`, `tray`) when it fits within about 5 mm. A shape that fits no primitive needs
     `mesh`: `source: generate` is not implemented, so stop and ask.
   - `detect: {method: color}` works for **boxes only**. Without `detect:`, the object pose is
     the midpoint of the fingertips at the grasp (~2 cm, DECISIONS §2): the sim then grasps at
     the fingertips by construction. If the real grasp (step 1) is deeper, stop and ask. A
     task-local fix exists: `tasks/grab_coke_can/ground_pick.py` (`housing_fit`) moves the
     object, at the contact-frame hand pose, against the housing and the distal (see "Deep
     grasps" below).
   - `placement`: `from_grounding` (object_pose for the moved object, target_pose for the target).
   - `solver`: `pick` then `place`. `success`: `inside` or `on_top`, plus `released` and `settled`.
   - `textures: none` until step 4.
   - `arm_reachable: true` and `arm_collision_gate: true`, as in the red-cube task: generation then
     keeps only scenes an OpenArm placement reaches without collision. The episodes are still
     rendered with the floating Grabette (the arm is only used to evaluate policies).
3. `simgen ground CLEAN --raw-repo <raw> --orig-root ORIG --task $T --out $T/grounding.json`
   (gate: >= 80 % of episodes kept). Read its summary.
4. **Looks** (see "Look ladder" below): `simgen realism build $T`, then set `textures:
   {table: from_demos, floor: from_demos}` and `look_mix`. Do not borrow another task's looks:
   their table extent comes with them, and objects outside it float.
5. `simgen check $T` (every scene compiles and settles, every object on the visible table).
6. For a container: `simgen tray-shape $T CLEAN`, then copy the fitted dimensions into `task.yaml`
   with a comment saying they are estimated.
7. `simgen style-pool $T`, then `simgen replay-real $T CLEAN` (gate: >= 80 %).
8. `simgen solve $T -n 20 --seed0 1000` and `--seed0 2000` (gate: >= 90 % each with the floating
   gripper; draws rejected by the arm filters are listed, not counted).
9. **Eye check (a gate):** `simgen generate $T -n 10 --out <dir>`, then:
   - `python .claude/skills/simgen-author/scripts/grasp_sheet.py CLEAN <dir> sheet.jpg`: real and
     sim frames 0.5 s after the close. **The object must sit in the hand as in step 1**; if not,
     stop (the grasp, not the look, is wrong).
   - `python .claude/skills/simgen-author/scripts/front_view.py $T <object> <dir>/front 1 2 ... 10`:
     wrist and third-person views. No floating object, no object through the gripper.
   - Run `grabette_dataset_tools.grasp_projection_convert` on `<dir>`: exactly one close per
     episode and no rotation jumps (WORKSTREAMS rule 5).
10. Write `$T/REPORT.md` (template below).

When a gate fails, fix `task.yaml` (sizes, colours, placement, randomization) and rerun from the
failing step.

## Look ladder

The synthetic data's main value is diversity (other tables, rooms, lights), for transfer to other
places; the recording room is already in the real demos. Real looks add a sim-vs-real check and a
co-training anchor. So aim for the real scene, but never block on it:

1. **Registered looks.** `simgen realism build $T` (add `--split-sessions 30` when the dataset
   spans several days or rooms: one set per session). The build fails by itself if fewer than 5
   episodes register or the panorama covers < 25 % of the sphere.
2. **Single-episode look.** If 1 fails: `simgen realism build $T --single-episode` (the best
   episode's cloth and room, no registration).
3. **Library only.** If 2 fails too: `look_mix` on the library alone, and set the object
   colours from the real frames.

`look_mix`: name each set by its place or session, never by an object. Keep the library at
>= 30 % of the weight, whichever level is reached. After a build, read `stats` in each set's
`look.json` (`episodes_registered`, `pano_coverage_solid_angle`, `table_cloth_observed_frac`) and look at
`table.png` / `panorama.jpg`: the objects must not appear in them.

REPORT says which level was reached. Below level 1, recommend to the operator a mapping episode at
the start of the next sessions (objects removed, a slow sweep of the table from 30-40 cm, then a
slow turn on the spot); do not wait for it.

## Deep grasps (object against the housing)

Learnt on `grab_coke_can` (66 mm rigid can, REPORT.md there):
- **Check the fit before generating.** At the real held angles, the rigid can did not fit
  against the housing in the sim gripper: worst penetration p50 3.7 mm (rigid housing and links
  ~3 mm). Measure this first. If it does not fit, stop and report the penetration; do not tune
  around it. The operator then chose to open the fingers by the smallest offset that fits
  (`housing_fit` records it per episode); episodes with no fit are excluded.
- **Sim limits** (engine, not task fixes): the housing hulls (`grip_r`) do not collide with task
  objects, so nothing in sim stops an object pushed into the palm; the pads are rigid, so the
  sim holds ~0.2 rad under the real proximal angle. Report held angles sim vs real.
- **Expect the style pool to drop.** Deeper, the object is hit by the distal tip during the
  approach and tips over (can: 75 -> 12 styles). Trace a failing style before changing anything.
- A fingertip grasp had passed solve and conversion (10/10 one close): only the grasp sheet
  showed it was the wrong grasp.

## Rules

- **Never edit engine code** (`grabette_simgen/*.py`) or the packages listed in WORKSTREAMS.md rule 8.
- **Never loosen a gate or a threshold** to pass. A miss is reported with options.
- After **5 failed attempts on the same gate**, stop and ask the operator, with the table of attempts
  (what changed, result, failure reasons).
- Rerun `simgen style-pool` after every change to `task.yaml`; never hand-edit `style_pool.json`.
- Follow the GPU rules in the README; Hub uploads and paid compute need the operator's go.

## REPORT.md template

```markdown
# <task name>

Dataset: CLEAN / ORIG / raw repo, episodes kept by `ground` (N/M), recording units.

## Real grasp
- Where the object sits in the hand, which finger wraps it, held angles (frames).

## Assumptions
- Every value in task.yaml that is estimated or guessed, and why.

## Looks
- Ladder level reached, sets and weights, build stats.

## Gates
| Gate | Result | Threshold |
|---|---|---|
| ground kept | | >= 80 % |
| check | | all scenes |
| style pool | | |
| replay-real | | >= 80 % |
| solve 1000 / 2000 | | >= 18/20 each |
| eye check: grasp sheet, front view | | as the real grasp |
| after conversion: one close, no rotation jump | | 10/10 |

## Open doubts
- What looked wrong or uncertain, with frame examples.
```

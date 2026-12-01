---
name: simgen-author
description: Use when asked to create a new simgen (grabette-simgen) sim task from a Grabette dataset, e.g. "make a sim task from this dataset", "add a simgen task for <task>", "write a task.yaml for these demos".
---

# simgen-author: a new sim task from a Grabette dataset

Status: written from the design (spec section 5.7) and the red-cube task; **not yet tried on a
second task**. Report anything that does not work as written.

Read `libs/grabette-simgen/README.md` first (install, rendering, commands), and use
`grabette_simgen/tasks/red_cube_green_tray/task.yaml` as the reference task.

## Scope

simgen's solver has two skills, `pick` and `place`: it covers "take an object and put it in or on
another". Anything else (stacking several objects, opening, pouring, pushing) needs new skills in
the engine. **Stop and ask the operator**; do not write engine code.

## Inputs (ask the operator for any that is missing)

- The clean dataset (CLEAN), the pre-cleaning dataset (ORIG) and the Hub repo of the raw recordings.
- A plain description of the task and the scene: the objects, which one is moved, where it goes,
  what counts as success, anything unusual (colours, a second table, a dark room).

## Loop

1. **Look at the data.** Read the task string in CLEAN's `meta/tasks.parquet`. Extract a few wrist
   frames per episode (start, grasp, release) from 5-10 episodes and look at them.
2. **Write `tasks/<name>/task.yaml`**, copied from the red-cube task:
   - `language`: exactly the dataset's task string.
   - `objects`: shape, size, mass, colour, `detect: {method: color}` for coloured objects. Use a
     primitive (`box`, `cylinder`, `sphere`, `capsule`, `tray`) when it fits within about 5 mm. A shape
     that fits no primitive needs `mesh`: `source: generate` is not implemented, so stop and ask.
   - `placement`: `from_grounding` (object_pose for the moved object, target_pose for the target).
   - `solver`: `pick` then `place`. `success`: `inside` or `on_top`, plus `released` and `settled`.
   - Start with `look_mix` on the library only; add the demo looks after step 6.
3. `simgen ground CLEAN --raw-repo <repo> --orig-root ORIG --task tasks/<name> --out tasks/<name>/grounding.json`
   (gate: >= 80 % of episodes kept). Read its summary.
4. `simgen check tasks/<name>` (every scene compiles and settles).
5. For a container: `simgen tray-shape tasks/<name> CLEAN`, then copy the fitted dimensions into
   `task.yaml` with a comment saying they are estimated.
6. `simgen style-pool tasks/<name>`, then `simgen realism build tasks/<name>`; put the sets it prints
   into `look_mix` next to the library.
7. `simgen replay-real tasks/<name> CLEAN` (gate: >= 80 %).
8. `simgen solve tasks/<name> -n 20 --seed0 1000` and `--seed0 2000` (gate: >= 90 % each with the
   floating gripper, >= 70 % with `--embodiment openarm`).
9. **Eye check:** `simgen generate tasks/<name> -n 10 --out <dir>`, then compare its frames with real
   frames side by side (objects, table, lighting, grasp).
10. Write `tasks/<name>/REPORT.md` (template below).

When a gate fails, fix `task.yaml` (sizes, colours, placement, randomization) and rerun from the
failing step.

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

Dataset: CLEAN / ORIG / raw repo, episodes kept by `ground` (N/M).

## Assumptions
- Every value in task.yaml that is estimated or guessed, and why.

## Gates
| Gate | Result | Threshold |
|---|---|---|
| ground kept | | >= 80 % |
| check | | all scenes |
| style pool | | |
| replay-real | | >= 80 % |
| solve 1000 / 2000 | | >= 18/20 each |
| eye check (10 episodes) | | by eye |

## Open doubts
- What looked wrong or uncertain, with frame examples.
```

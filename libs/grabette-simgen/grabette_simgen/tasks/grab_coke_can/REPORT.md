# grab_coke_can

First test of the `simgen-author` skill on a second task (2026-12-02, macOS M5, `MUJOCO_GL=cgl`).
The demos grab a Coke can and lift it; they never put it down. That is outside the skill's
pick-and-place scope, so three task-local scripts stand in for engine changes (no engine file edited):

| File | Why |
|---|---|
| `plugins.py` | skill `lift`: the demo's own motion after lift-off, re-anchored at the sim grasp, holding the can |
| `ground_pick.py` | `simgen ground` with two runtime substitutions: release = last frame when the demo has none; clean -> orig episode mapping on whole episodes. Then the can pose is a housing fit (see Can pose) |
| `realism_pick.py` | `simgen realism build` with a cylinder footprint (it raises `TypeError` otherwise). Its output was not kept (see Looks) |

Dataset (all local, `~/grabette-work/grab_coke_can/`):
- ORIG: Hub `glannuzel/grab-coke-can` (163 episodes, 4.4 GB, 3.9 GB of it depth video).
- CLEAN: not on the Hub, built here (154 episodes, same count as Hub `grab-coke-can_act_graspproj`):
  `remove_feature` of the dcam / depth streams, `policies/DiffusionPolicy/clean_dataset.py`,
  then `python -m grabette_dataset_tools.normalize_raw --camera right_cam0 --strip_prefix right_`.
  `meta/stats.json` is copied from ORIG (lerobot 0.6.1 `aggregate_stats` fails on it; simgen does not read stats).
- raw repo: `glannuzel/grab-coke-can-raw` (163 dirs = 163 ORIG episodes; frame-0 depth ~2.6 GB in the HF cache).
- Recording unit: `grabette-7c756be4` for every episode. Its cam0 mount and hand-eye correction are not
  measured (the red-cube units are 14aafbf5 and 35ed8c08).
- Kept by grounding: 126/154 (82 %) with `ground_pick.py` (134 before the housing fit, 8 have no fit). `simgen ground` as written: crashes in
  the clean -> orig mapping; with that fixed, its event detector keeps 2/154.

Reproduce (from the repository root, `T=libs/grabette-simgen/grabette_simgen/tasks/grab_coke_can`, `W=~/grabette-work/grab_coke_can`):

```bash
MUJOCO_GL=cgl .venv/bin/python $T/ground_pick.py $W/pipeline/clean --raw-repo glannuzel/grab-coke-can-raw --orig-root $W/raw --task $T --out $T/grounding.json
MUJOCO_GL=cgl simgen check $T && MUJOCO_GL=cgl simgen style-pool $T
MUJOCO_GL=cgl simgen solve $T -n 20 --seed0 1000      # and --seed0 2000
MUJOCO_GL=cgl simgen generate $T -n 10 --workers 4 --out ~/grabette-work/sim_data/grab_coke_can_housing10_raw
```

## Assumptions
- **Can size 66 x 115 mm: nominal, not measured.** The operator identified a standard 330 ml
  Coca-Cola Zero can. The manufacturer spec of the 330 ml standard can is 66 mm x 115.2 mm
  ([Crown](https://www.crowncork.com/beverage-packaging/products/beverage-cans/113oz-330ml-standard);
  lid end ~52 mm, [Ardagh](https://www.ardaghmetalpackaging.com/metal/europe/graphics-portal/can-templates)).
  The wrist frames agree: the real lid centre, projected through the real camera poses at the
  grounded can xy, sits at 115-130 mm in 12 views. My first guess from the fisheye frames (slim can,
  58 x 146 mm) failed the eye check. The fingertip gap at the demo squeeze angles reads 55 mm
  (p10-p90 53.5-58.9), under the 66 mm body: the real pads are compressed (see the conversion failure).
- **Mass 0.345 kg**: an unopened can (flat tab in every frame looked at). Not measured.
- **Colour**: one red `rgba [0.75, 0.08, 0.10]`, by eye. The silver lid and the print are not modelled.
- **Can pose: housing fit** (`ground_pick.housing_fit`, operator decision 2026-12-03). The real
  demos hold the can deep in the Grabette, against the housing, the distal wrapped around it. The
  engine's fingertip-midpoint fallback (`detect:` handles boxes only) made every sim grasp a
  fingertip grasp. The fit places the can, at the contact-frame hand pose, touching the housing
  and the distal (both within 1 mm), worst penetration <= 0.5 mm beyond 2 mm of free pad
  compression. At the real hold angles the rigid 66 mm can does not fit in the sim gripper (worst
  penetration p10/p50/p90 3.0/3.7/4.7 mm; rigid housing 3.4 mm, proximal links 3.3 mm, p50). So
  the fit opens the fingers by the smallest offset where it does, and records it per episode
  (`grip_fit_offset_real`: p50 -0.12 rad proximal, -0.03 rad distal). 8 episodes have no fit
  (`no_housing_fit`: 42, 142, 144, 146, 149, 150, 151, 152). The can moves 43 mm (p50) from the
  fingertip estimate. The engine summary still labels these poses "fingertip fallback".
- **Looks: library only** (operator, 2026-12-03). The green-box looks borrowed from
  `red_cube_green_tray/realism` (s1, s2) show the red-cube room's table, estimated from the
  red-cube demos: 3/10 generated cans (seeds 3, 6, 9) stood off it, on the invisible colliding
  table, and appeared to float (10/50 `check` scenes, caught by the engine check added in
  `fix/simgen-check-visible-table`). Library looks show task.yaml's table: 0/50. `realism/` is kept
  but no longer drawn. Style pool rerun: 12/126, unchanged. See Looks below.
- **Lighting rig, table fallback, distractors, camera jitter**: copied from the red-cube task, not re-calibrated.
- **Success**: `lifted` 5 cm (the engine's own `not_lifted` height) and `grasped`.
- **Language**: `grab-coke-can`, the dataset string verbatim. It is a slug, not an instruction
  (`normalize_raw` flags it).

## Gates
| Gate | Result | Threshold |
|---|---|---|
| ground kept | 126/154 = 82 % (with `ground_pick.py` + housing fit; engine as is: crash, then 2/154) | >= 80 % |
| check | **FAIL 48/50**: seeds 7, 39, gripper below the table at spawn (`pivot_bot_r` / tabletop, up to 5 mm). A grounded real start pose, as the solve failures below; the 12-style pool draws other scenes than before (50/50 with the fingertip pool) | all scenes |
| style pool | **12/126 styles** (fingertip pose: 75/134; red cube: 156/163). See Pool | |
| replay-real | not runnable: `replay.py` requires a `place` step | >= 80 % |
| solve 1000 / 2000 | 18/20, 18/20 (floating; failures: 1017, 2001 `table_penetration`; 1008, 2019 `not_lifted`) | >= 18/20 each |
| solve openarm | not runnable: `embodiment 'openarm' is not implemented yet` (#29) | >= 70 % |
| eye check (10 episodes) | 10/10 written in 13 attempts. Real vs sim at the same instant (0.5 s after the distal reaches 90 % of its max): the sim can sits deep against the housing, lid seen from just above, as in the real frames | by eye |
| after conversion: one close per episode | 10/10, 0 open events (fingertip pose: 1/10; real data: 152/154) | 10/10 |
| held angles, proximal / distal (p50) | sim 0.47 / 0.61, real 0.67 / 0.64 (grounding `grasp_q_real`) | |
| after conversion: rotation jumps spliced | 0 | 0 |

Pool: with the can deeper, the sim distal often hits the can top during the approach and tips it
(traced: style 20, seed 1). Styles that never tip keep their 5/5; most lose one scene to
`not_lifted`. Style 0 fails on its own demo lift (2.8 cm < 5 cm). Not tuned further.

Held angles: the fit opens proximal by 0.12 rad, but the sim stops at proximal 0.47, 0.2 rad
under real. The distal closes first (0.71) and the proximal stalls on the can. Same as with the
fingertip pose (0.50 / 0.62). The pads are rigid in sim; that is the engine item below.

Conversion failure with the fingertip pose (superseded by the housing fit above), measured (4 attempts, stopped there as the rules say): the sim fingers reach the
demo squeeze (proximal ~0.70), then the closing distal pushes the proximal back to ~0.48-0.55 on a
rigid 66 mm cylinder. The real fingers hold 0.66 / 0.68 (compliant pads). `segment_grip` needs a
grasp held within 0.06 closure for 25 frames, so it misses the close. Drop > 0.06 closure in
10/10 seeds at r 33 mm, 10/10 with a 50 g can, 5/10 at r 29 mm, 3/10 at r 27.5 mm, 1/10 at r 26 mm.
Options: (a) keep the true size; the sim episodes are not usable for co-training until fixed
(current state). (b) Shrink the can to ~52 mm to match the real finger angles: 14 mm below the
known 66 mm, and still 1/10. (c) Engine or scene work: compliant sim pads, or a squeeze target set
at the contact. **Decision (operator, 2026-12-02): (a), keep the 66 mm can; the fix goes to the
engine (sim pads), outside this task.** Until then these sim episodes are not for co-training.

Solve failures: all four (seeds 1001, 1018, 2001, 2009) are 5-10 mm below the table at t = 0.13 s,
in the grounded real start pose. 11/134 real start poses are > 1 mm below the fitted plane (hand
resting on the table, plus plane error), and every grounded episode can be drawn as a scene. This
caps solve near 92 %. The red cube has the same mechanism, at a lower rate (DECISIONS: seeds 1002, 1017).

## Open doubts
- Open item for Steve (engine): the housing hulls (`grip_r`, SELF_HULLS in gen_floating_scene)
  have contype 0, so the sim housing does not collide with the can. Nothing stops a can pushed
  into the palm. The housing fit places it against the housing, but only the pads hold it.
- Open item (engine): sim pads are rigid, so the sim holds 0.2 rad under the real proximal angle.
- No nearest-style pairing: `sampling.nearest_styles` needs a target, so every pool style is drawn
  for every scene. A task-local fix (grasp turned to the scene's start -> can bearing) changed
  nothing on solve (18/20, 18/20 both ways) and was dropped.
- Sim episodes start with open fingers; the real ones start closed (rest-is-closed). The projection
  of the real data must use `--rest_is_closed` if that was the recording convention. Its
  `grasp_projection.json` does not say.
- Looks: `realism build` on these demos registered 1/67 episode mosaics, with an empty panorama
  and `sky_gain: Infinity`. The camera is low and near-horizontal, so little table is seen. That
  set also breaks the library looks (`realism.real_ranges` gives NaN), so the red-cube sets are used.

## Skill problems (for PR #38)
1. **Install** (README): `uv sync --all-packages` builds `openarm-can`, the robot's C++ CAN driver,
   which simgen does not need, and fails with the macOS 27 SDK. Fix: `uv sync --package grabette-simgen --extra test`.
2. **Inputs**: CLEAN does not exist on the Hub, and the skill does not say what it is or how to make
   it. Fix: say ORIG = Hub `<user>/<name>`, raw = `<user>/<name>-raw`, and give the CLEAN recipe
   (`clean_dataset.py --keep_cameras right_cam0`, then `normalize_raw --camera right_cam0 --strip_prefix right_`).
   Warn that `clean_dataset.py` re-encodes every stream before dropping cameras: the depth stream
   crashed it (episode length 167 vs 166), so strip the extra streams first. Its stats step fails
   on lerobot 0.6.1. Both are follow-ups for the DiffusionPolicy owner.
3. **Scope check is not operational**: the skill says "pick then place" but gives no test. Fix: in
   step 1, plot the proximal angle per episode. A close with no re-opening means pick-only, so
   stop and ask (`ground` keeps ~0 %). Name the `plugins.py` extension point and what it cannot
   cover (events in `ground`, `replay-real`, nearest-style pairing).
4. **`detect: {method: color}` for coloured objects** is wrong for non-boxes:
   `grounded_object` raises for any other shape. Fix: "boxes only; other shapes: no `detect:`,
   fingertip fallback (~2 cm, DECISIONS §2)".
5. **Episode mapping**: `match_episodes` keys on (length, first frame). A dataset recorded
   rest-closed has identical first frames, so `ground` crashes ("2 matching original episodes").
   Fix (engine, stream 5): compare whole episodes.
6. **Step order**: step 2 says to start with `look_mix` on the library only, but `textures:
   from_demos` (library included) needs `realism/index.json` from step 6. `check` (step 4) cannot
   run before it. Fix: build the looks before `check`, or start with `textures: none`.
7. **`realism build`** assumes box / tray objects (TypeError on a cylinder) and fails silently on
   low-camera demos (1/67 registered, `sky_gain: Infinity`, no error). Fix: the skill should say
   to check `stats.episodes_registered` and `pano_coverage_solid_angle` in `look.json` and to
   stop if they are low. Engine: raise on an empty panorama.
8. **Gates that cannot run**: `replay-real` needs `place`; `--embodiment openarm` is not
   implemented. Fix: mark both "when available" in the skill.
9. **Missing gates**: WORKSTREAMS rule 5 checks after conversion (one close per episode, no rotation
   jumps). The skill omits them, and they caught the main problem here. Fix: add a step 9b that
   converts the 10 eye-check episodes and counts the closes.
10. **Size estimation**: no method is given, and estimating by eye from fisheye frames was wrong
    by 31 mm. Fix: ask the operator what the object is (a commercial product has published
    dimensions); otherwise, or to check, project the object outline through the real camera poses
    (`realism_build._session(...).cam_poses`) for a few candidate sizes.
11. **Task string**: "exactly the dataset's task string" can be a slug (`grab-coke-can`). Fix: if
    it is not an instruction, ask; `normalize_raw --task` can set it when CLEAN is built.
12. **Small things**: paths are `libs/grabette-simgen/grabette_simgen/tasks/<name>`, not `tasks/<name>`;
    the frame-0 depth download is serial (~20 MB per episode), so prefetch it with
    `hf download <raw> --include "*/right/dcam_depth.mkv" ...`; the recording unit may be unmeasured
    (check `device_id` against `assets/cam0_mounts.json`).

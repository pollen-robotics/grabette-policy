# grab_coke_can

First test of the `simgen-author` skill on a second task (2026-12-02, macOS M5, `MUJOCO_GL=cgl`).
The demos grab a Coke can and lift it; they never put it down. That is outside the skill's
pick-and-place scope, so three task-local scripts stand in for engine changes (no engine file edited):

| File | Why |
|---|---|
| `plugins.py` | skill `lift`: the demo's own motion after lift-off, re-anchored at the sim grasp, holding the can |
| `ground_pick.py` | `simgen ground` with two runtime substitutions: release = last frame when the demo has none; clean -> orig episode mapping on whole episodes |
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
- Kept by grounding: 134/154 (87 %) with `ground_pick.py`. `simgen ground` as written: crashes in
  the clean -> orig mapping; with that fixed, its event detector keeps 2/154.

Reproduce (from the repository root, `T=libs/grabette-simgen/grabette_simgen/tasks/grab_coke_can`, `W=~/grabette-work/grab_coke_can`):

```bash
MUJOCO_GL=cgl .venv/bin/python $T/ground_pick.py $W/pipeline/clean --raw-repo glannuzel/grab-coke-can-raw --orig-root $W/raw --task $T --out $T/grounding.json
MUJOCO_GL=cgl simgen check $T && MUJOCO_GL=cgl simgen style-pool $T
MUJOCO_GL=cgl simgen solve $T -n 20 --seed0 1000      # and --seed0 2000
MUJOCO_GL=cgl simgen generate $T -n 10 --out ~/grabette-work/sim_data/grab_coke_can_eye10_raw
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
- **Can pose**: fingertip-midpoint fallback for all 134 episodes. `detect:` handles boxes only.
- **Looks**: `realism/` is a verbatim copy of `red_cube_green_tray/realism`. Only its green-box
  sessions s1 and s2 are drawn (same room and tablecloth, checked by eye). See Looks.
- **Lighting rig, table fallback, distractors, camera jitter**: copied from the red-cube task, not re-calibrated.
- **Success**: `lifted` 5 cm (the engine's own `not_lifted` height) and `grasped`.
- **Language**: `grab-coke-can`, the dataset string verbatim. It is a slug, not an instruction
  (`normalize_raw` flags it).

## Gates
| Gate | Result | Threshold |
|---|---|---|
| ground kept | 134/154 = 87 % (with `ground_pick.py`; engine as is: crash, then 2/154) | >= 80 % |
| check | 50/50 scenes | all scenes |
| style pool | 75/134 styles (red cube: 156/163) | |
| replay-real | not runnable: `replay.py` requires a `place` step | >= 80 % |
| solve 1000 / 2000 | 18/20, 18/20 (floating; failures: 4 `table_penetration`) | >= 18/20 each |
| solve openarm | not runnable: `embodiment 'openarm' is not implemented yet` (#29) | >= 70 % |
| eye check (10 episodes) | 10/10 written in 10 attempts; scene plausible, can uniform red (see doubts) | by eye |
| after conversion: one close per episode | **FAIL: 1/10** (real data: 152/154) | 10/10 |
| after conversion: rotation jumps spliced | 0 | 0 |

Conversion failure, measured (4 attempts, stopped there as the rules say): the sim fingers reach the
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
- The viewpoint at the grasp is less top-down in sim than in real (real: lid seen from above). It
  may come from the unmeasured unit 7c756be4 (mount, hand-eye) or from the fingertip-fallback can xy.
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

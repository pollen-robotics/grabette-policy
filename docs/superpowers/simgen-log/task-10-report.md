# Task 10 report: `replay-real`

**Status: DONE_WITH_CONCERNS / STOPPED AT THE 0.8 GATE.** The real replay rate is **70% (14/20)** on the 20-episode test and **68% (111/163)** on all kept episodes. That is below 0.8. Following the brief and ruling 4, I did not tune any predicate, scene or skill. The two rate tests are committed as `xfail(strict=True)`, so a later fix flips them and forces the marker to be removed. The operator has to decide what happens next (see "Decisions needed").

## What was implemented

- `grabette_simgen/replay.py` (new):
  - `replay_episode(spec, grounding, clean_root, episode_id, emb) -> (ok, info)`.
    - The scene is `scene_from_episode`: that episode's grounded object pose, target pose, `start_T_L` and `table_h0`, with no jitter and no randomization.
    - The path is `grounding.oak_poses_L(action, start_T_L)`, i.e. `T_L_cam0 · T0⁻¹ · T_t`, the same reconstruction grounding.py uses (`relative_poses`, no shift).
    - The plan has one waypoint per real frame. `close` toward `grasp_q_real` runs on [grasp, release), using the floating embodiment's existing ramp and torque cap. `open` applies otherwise. A `SETTLE_S` open settle is added at the end, as `runner.plan_episode` does.
    - Success = the task predicates only. The reason string uses the runner's format (`not_lifted:<obj>` / `failed:<preds>`).
    - Table penetration is measured over all gripper mesh vertices, visual ones included, with the same metric as the runner. It is reported only and never fails a replay (ruling 3).
  - Per-episode diagnostics (`info["diag"]`), which also form the CSV row:
    - `max_table_penetration_mm`, `pen_mesh` (the lowest gripper mesh at the deepest frame), `pen_t_s`, `pen_phase`;
    - `kin_pen_mm` / `kin_pen_grasp_mm`: a purely kinematic version (real pose plus real finger angles on the sim mesh, no physics);
    - `tip_dz_grasp_mm` / `tip_dxy_grasp_mm`: sim fingertip midpoint minus cube centre at the grasp frame;
    - `min_tip_cube_mm`: minimum distance within ±0.5 s of the grasp;
    - `grasp_tilt_deg`, `grasp_point_z_mm`, `grasp_proximal`/`grasp_distal`, `max_lift_mm`, `grasp_t_s`, `release_t_s`;
    - `grasp_point_bias_xy_mm`/`_z_mm`: the grounded grasp point (fingertip midpoint at the grasp-*frame* angles) minus the fingertip midpoint at the hold angles.
  - Batch tooling: `replay_many` (spawn process pool, the same pattern as style_pool), `write_csv`, `summary` (rate, failure reasons, failure table, penetration p50/p90/max with Pearson and Spearman correlation against tilt, mesh and phase histograms) and `evenly_spaced`.
- `cli.py`: `simgen replay-real TASK CLEAN_ROOT [--episodes K|all] [--min-rate 0.8] [--out-csv] [--embodiment floating] [--workers N]`. It exits 1 below the minimum rate. It uses `load_grounding(pool=False)`, so all kept episodes are eligible, not just the style pool.
- `grounding.py`: I extracted `oak_poses_L(a, T_L_cam0)` out of `_episode`. This is a pure refactor: `_episode` calls it, and replay reuses it, so the convention is defined once.
- `extract_grounding` / `orig_root`: no change was needed. It already accepts `raw_repo=None, planes={...}` with `orig_root=None`, and only requires `orig_root` when `planes` is None. The roundtrip test uses this path (the synthetic data has no original dataset).

## Tests (`tests/test_replay.py`)

| test | result |
|---|---|
| `test_evenly_spaced` | pass |
| `test_replay_roundtrip_reanchoring`: sim episode → clean dataset → grounding (known sim plane) → `oak_poses_L` equals the sim `T_L_oak` (atol 1e-4, pos + rot); hold-angle fingertip midpoint lands within 10 mm of the sampled cube | **pass**: the re-anchoring is inverted correctly |
| `test_replay_roundtrip_synthetic` (replay success) | **xfail strict**, see finding F1 |
| `test_cli_replay_real_exit_code_and_csv` ×2 (monkeypatched replay; exit code 0/1, CSV columns, summary) | pass |
| `test_replay_real_rate` (20 evenly spaced, ≥ 0.8) | **xfail strict**: 14/20 |

TDD evidence:
- RED: `ModuleNotFoundError: grabette_simgen.replay` on the first run.
- GREEN: evenly_spaced, CLI and re-anchoring pass. The two success tests still fail for the data reasons below and are now strict-xfail.

Full simgen suite: **121 passed, 2 xfailed** (134 s). Ruff: clean.

## Replay results

### 20 evenly spaced episodes (`simgen replay-real … --episodes 20`)

Success **14/20 = 70%**. All 6 failures are `not_lifted:cube`.

### All 163 kept episodes (`--episodes all --workers 12`)

CSV: `.superpowers/sdd/2026-11-27-grabette-simgen/task-10-replay-all.csv`

```
success rate: 111/163 = 68%
    49  not_lifted:cube
     3  failed:inside
penetration (sim) mm: p50 0.07  p90 2.79  max 9.30  (>1 mm: 48/163);  corr with tilt: pearson 0.06, spearman -0.04
penetration (kinematic) mm: p50 1.10  p90 6.91  max 12.21  (>1 mm: 84/163);  corr with tilt: pearson -0.12, spearman -0.14
penetration at grasp (kinematic) mm: p50 0.00  p90 0.86  max 10.74  (>1 mm: 16/163);  corr with tilt: pearson -0.06, spearman -0.16
tip_dz_grasp_mm: p10 13.0  p50 23.5  p90 45.9
tip_dxy_grasp_mm: p10 32.9  p50 41.9  p90 53.9     (sim fingers still OPEN at the grasp frame: close starts there)
min_tip_cube_mm: p10 5.0  p50 9.8  p90 22.3
grasp_point_z_mm: p10 3.3  p50 16.5  p90 39.4
grasp_point_bias_xy_mm: p10 2.7  p50 20.0  p90 30.3
grasp_point_bias_z_mm: p10 -4.1  p50 -1.2  p90 1.3
lowest mesh when > 1 mm: grip_soft_tip_r 32, pivot_bot_r 8, distal_soft_tip 5, screw 2, proximal_bend_r 1
phase when > 1 mm: carry 44, approach 4
```

The failure table (episode, min tip-cube distance, tilt, reason) for all 52 failures is printed by the CLI and is in the CSV (`success == False`).

Failed vs successful, medians:

| | ok | fail |
|---|---|---|
| tilt (deg) | 54.3 | 53.1 |
| grasp distal | 0.68 | 0.73 |
| grasp_point_z (mm) | 18.0 | 12.4 |
| grasp_point_bias_xy (mm) | 21.8 | **9.2** |
| min tip-cube (mm) | 8.7 | 13.1 |
| sim penetration (mm) | 0.07 | 0.06 |
| real lift delay after the grasp frame (s) | 0.67 | **0.40** |

Success by tilt bin:

| tilt | success |
|---|---|
| < 50° | 29/44 |
| 50–57° | 48/73 |
| > 57° | 34/46 |

Success by distal mode: low distal 28/34, high distal 83/129. Of the replays with sim penetration > 1 mm, 33/48 still succeed.

## Diagnosis and hypotheses (with evidence)

### H0: table penetration and tilt do not explain the real replay failures (rejected)

- Penetration is uncorrelated with tilt: sim Spearman −0.04, kinematic −0.14, kinematic at grasp −0.16.
- Success is flat across tilt bins.
- Penetration happens almost only during the **carry** (44/48 cases > 1 mm), mostly on the soft finger tip, i.e. the hand dragging or lowering the held cube. It is not at the grasp.
- At the grasp frame, the real path with the sim mesh clears the table: kinematic p50 0.0 mm, p90 0.86 mm, only 16/163 deeper than 1 mm.

### H1, answering Task 9's question: the flat-style "penetration" comes from the skill's grasp-point model, not from the mesh or the table plane (strong evidence)

I ran a kinematic study at each real grasp frame (`t10_kin.py`, 163 episodes). Lowest sim-mesh z above the table, in mm:

| pose | p10 | p50 | p90 | < −1 mm | Spearman vs tilt |
|---|---|---|---|---|---|
| real pose, open fingers | 0.0 | 11.6 | 31.3 | 13 | +0.21 |
| real pose, hold angles | −1.8 | 7.0 | 26.9 | 19 | +0.20 |
| skill pose (hold-angle fingertip midpoint on cube centre, same R), open | −6.3 | 7.5 | 12.6 | 31 | **−0.68** |
| skill pose, hold angles | −10.3 | 5.0 | 9.0 | 53 | **−0.63** |

Real hold-angle fingertip-midpoint height: p50 18 mm overall. Split by tilt it is **32 mm for tilt > 57°** and 15 mm for steeper grasps (Spearman with tilt +0.47). The cube centre is at 12.5 mm and its top at 25 mm.

What this shows:
- On the real path, the sim Gripette mesh does **not** go into the sim table, at any tilt.
- The skill does, and its penetration grows strongly with tilt. The cause is that it pins the fingertip midpoint to the cube centre.
- Humans grasping flat do not do this: their fingertip midpoint sits about 20 mm higher, above the cube top. So for flat grasps the real contact is not at the fingertip midpoint.
- Two explanations fit: the pads contact further back along the fingers, or the cube is pinched by the distal pad faces rather than the tips.
- The mesh and the table plane are consistent with reality: the real path clears the table, and the sim fingertip gap at the real hold angles is 24.9 / 27.3 / 32.7 mm (p10/50/90) for a 25 mm cube, so the angle mapping and kinematics agree.
- **Conclusion: the grasp-point estimate is wrong for flat grasps, not the mesh and not the table plane.**

### F1: grounding grasp-point bias (a confirmed defect, but not the cause of the real failures)

- `grounding._episode` puts the object at the fingertip midpoint at the **grasp-frame** angles. That frame is the 35% threshold crossing, when the fingers are still wide.
- The fingertip midpoint at the hold angles differs from it by **20 mm median (p90 30 mm)** in xy on real data.
- On synthetic roundtrips this offset is 32–40 mm, and the replay with the grounded pose fails (`not_lifted`) on 2/3 seeds.
- Moving the cube to the hold-angle midpoint makes **3/3** roundtrips succeed (`t10_rt2.py`). This is why `test_replay_roundtrip_synthetic` is xfail.
- On **real** data, the same A/B (cube at the hold-angle midpoint, `t10_ab.py`) drops the rate to **65/163 = 40%**. The grasp-frame-angle point is therefore the better real estimate, which fits H1: the real contact is not at the hold-angle fingertip midpoint.

### H2: sim finger lag vs the real timing (partial evidence; most likely cause of the residual `not_lifted`)

- Sim closing starts at the detected grasp frame and takes ≥ 0.4 s (ramp plus a torque-capped squeeze). The real fingers had already been closing for about 0.5 s before that frame (closing-onset lead p50 0.45–0.5 s).
- Failed episodes lift sooner after the grasp frame (p50 0.40 s vs 0.67 s), so the hand leaves before the sim pinch is established.
- Failed episodes also have a smaller grasp-point bias (9 vs 22 mm), meaning the fingers were already nearly shut at the threshold crossing, i.e. fast closers.
- Starting the close at the real closing onset instead (`t10_ab2.py`) gives **97/163 = 60%**, which is worse. Closing earlier with the cube placed at the grasp-frame point pushes the cube away.
- So timing and grasp-point placement are coupled, and neither single knob fixes it.
- An option for the operator: drive the sim fingers along the real proximal/distal trajectory (torque-capped) instead of a ramp from the grasp frame. This contradicts ruling 1, so I did not do it.

### Summary of hypotheses

| hypothesis | evidence | verdict |
|---|---|---|
| "penetration grows with tilt → mesh vs real Grabette geometry" | real path: no tilt correlation, mesh clears the table | rejected |
| "uniform z offset → table plane bias" | real path clears the table at p50 7–12 mm; finger gap matches the cube | not supported |
| "grasp-point estimate (fingertip midpoint) is wrong for flat grasps" | real hold-midpoint 32 mm high at tilt > 57°; skill penetration Spearman −0.68 vs tilt | **supported**: explains Task 9's 22% |
| "residual replay failures = cube placement / finger timing within ~1–2 cm and ~0.3 s" | not_lifted is 49/52; lift delay 0.40 vs 0.67 s; both A/Bs move the rate (40%, 60%) | **likely**; the grasp-point uncertainty (~2 cm) is larger than the pinch window |

## Decisions needed (operator)

1. **Grasp-point model.** Replace the fingertip midpoint with a tilt-dependent or learned contact point, e.g. the point on the finger pads closest to the cube volume. This affects grounding (object pose), the skill (Task 8b/9) and replay.
2. **Replay finger command.** Keep ruling 1 (a ramp from the detected grasp), or follow the real finger trajectory.
3. **Grounding object pose.** Grasp-frame angles (current; better on real data) or hold angles (correct for sim-generated data). This needs to be decided together with point 1.
4. Whether to accept the ~68% replay rate as the measured fidelity gap for now.

## Files changed

- `libs/grabette-simgen/grabette_simgen/replay.py` (new)
- `libs/grabette-simgen/grabette_simgen/cli.py` (the `replay-real` command)
- `libs/grabette-simgen/grabette_simgen/grounding.py` (`oak_poses_L` extracted; behaviour identical)
- `libs/grabette-simgen/tests/test_replay.py` (new)
- `.superpowers/sdd/…/task-10-replay-all.csv` (the 163-episode diagnostics)

Experiment scripts (not committed): `/tmp/claude-1000/t10_kin.py`, `t10_ab.py`, `t10_ab2.py`, `t10_rt2.py`, `t10_bias.py`, `t10_an.py`.

## Self-review

- The interface follows the brief. The scene is exactly the episode's grounding. The path uses the shared grounding helper. Close and open use the existing embodiment ramp and cap.
- Penetration is reported and never fails a replay. Success means predicates only.
- `scene_from_episode` raises on `uniform` placements, since there is no real pose to replay. That is acceptable for the red-cube spec.
- The CLI `--embodiment` is limited to `floating`, because the diagnostics read the `thumb_tip`/`finger_tip` sites.
- `_CLEAN_CACHE` reads the whole clean dataset once per process (about 1 s), which is fine.
- `tip_dxy_grasp_mm` is measured with the sim fingers still open, by construction, so it mostly reflects the open-finger geometry. `min_tip_cube_mm` is the more informative column.

## Concerns

- The two strict-xfail tests encode a known failure. They must be revisited when the grasp-point model changes.
- `replay-real` does not check that `CLEAN_ROOT` equals the grounding's `meta.clean_root`. Episode ids are clean indices, so a different clean dataset would replay the wrong episodes silently.
- The A/B experiments monkeypatch replay internals. They are diagnostic only and not part of the package.

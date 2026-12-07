# Task 8 report: grounding extractor and `simgen ground`

**Status: DONE.** Commit `a622766` on the simgen worktree, titled `feat(simgen): grounding extractor (events, grasp point, table plane, distributions)`.

## What I implemented
- **`frames.fingertip_point_in_oak(proximal_sim, distal_sim) -> (4,4)`**
  - Position: the midpoint of `thumb_tip` and `finger_tip`, relative to `grabette_root`, from FK (`mj_kinematics`) of `grabette_grasp.xml`.
  - Orientation: identity, the same as `grabette_root`.
  - The model and MjData are cached with `lru_cache`. `SCENE` is imported lazily from `embodiments.floating` to avoid a circular import.
  - `grasp_point_in_oak()` is unchanged.
- **`grounding.py`**
  - **`detect_events(proximal, fps, thr_frac=0.35, debounce_s=0.15, is_lost=None) -> Events | Rejection`**
    - Threshold: `min + 0.35·range`.
    - Debounce: `ceil(0.15·fps)`, which is 5 frames at 30 fps.
    - Grasp is the first sustained upward crossing. A signal that starts above the threshold does not count as a grasp.
    - Release is the last sustained downward crossing after the grasp.
    - Rejections:
      - `no_grasp`: no sustained upward crossing, or a flat signal.
      - `no_release`: no downward crossing at all.
      - `release_before_grasp`: downward crossings exist, but only before the grasp.
      - `lost_tracking`: `is_lost` within ±0.5 s of either event. I added `is_lost` as an optional kwarg because the brief's signature has no input for it.
  - **`frame0_planes(raw_repo, episode_ids, cache_dir)`**
    - Merges every `*planes*.json` in `cache_dir` whose entries have the `{dir, n, h0, inliers}` format. That format matched `pipeline/jointspace*_planes.json`; the three files are identical and each has 177 entries.
    - If two caches map the same episode to different `dir` values, it raises.
    - Missing episodes go through `convert_to_jointspace.table_planes`, cached in `cache_dir/simgen_planes.json`.
  - **Imports from `convert_to_jointspace.py`**
    - `read_episodes`, `match_episodes` and `table_planes` are imported from it.
    - Its module level is only imports and definitions, so it has no side effects. Because `examples/` is not a package, it is loaded by file path (`_cvt()`, cached).
    - The clean→raw mapping is `match_episodes(clean, orig)`. This is exact: 177 episodes mapped, and raw episodes 103, 131 and 177 are missing.
  - **`extract_grounding(clean_root, raw_repo, cache_dir, planes=None, orig_root=None, thr_frac, debounce_s) -> Grounding`**
    - If `raw_repo` is None, `planes` is required and is keyed by clean episode index.
    - Otherwise `orig_root` is required, for the episode mapping.
  - **Per kept episode, in L**
    - `start_T_L`, `table_h0`, `object_pose_L` and `target_pose_L`, each as (x, y, yaw):
      - The point is the hand-fixed fingertip midpoint, computed at the grasp-frame angles converted real→sim as (−p, d).
      - The object pose is taken at the grasp frame and the target pose at the release frame.
      - Yaw is the heading of the oak_l optical axis projected on the table. That is the same heading `skills._grasp` uses.
    - `grasp_frame`, `release_frame`, `grasp_R_L`, `grasp_tilt_deg` (computed as `acos(−R[2,2])`).
    - `grasp_q_real`: the median over `[g+0.2 s, r−0.2 s]`.
    - `approach_dir_L`: the motion over the 0.3 s before the grasp. It is zero if there was no motion.
    - `pregrasp_dist`: measured at g − 0.5 s.
    - `lift_h`: the z gain when the point first moves more than 3 cm sideways after the grasp.
    - `transit_h`: the maximum z of the point between grasp and release.
    - `grasp_point_z` and `release_point_z`.
    - Phase durations: `t_grasp_s`, `t_carry_s`, `t_retreat_s`.
  - **Exclusions**: each is recorded as `{episode, orig_episode, reason}`.
  - **`Grounding` dataclass**: has `to_json`, `from_json`, `kept_fraction` and `summary()`. The summary prints p10/p50/p90 of every distribution.
  - **`fingertip_crosscheck(q_real_pairs)`**
    - Compares the midpoint in oak_l from `grabette_grasp.xml` with the one from the Gripette in `openarm_gripette_model`. That model uses the real joint sign convention.
    - It runs inside `extract_grounding` at the open pose and at the median grasp q.
    - Above 5 mm it emits `warnings.warn` and prints `!!! WARNING ... operator must decide` in the summary.
  - **`grounding_path(task, spec)`**: resolves `spec.grounding` against the task directory. `task` can be a directory or a `task.yaml` path.
    - I deliberately did not resolve the path inside `load_task`: an absolute path would make `spec_hash` depend on the machine.
- **`cli.py`**: added `simgen ground CLEAN_ROOT --raw-repo R --orig-root O --out F [--cache-dir D]`.
  - `--cache-dir` defaults to the parent of CLEAN_ROOT, which is where the `*_planes.json` files live.
  - It exits 1 when fewer than 80% of episodes are kept.
  - **Deviation from the brief**: I added `--orig-root` and made it required. Without the pre-cleaning dataset, the clean→raw mapping cannot be recovered.

## Pose-convention check
- In the real clean data, `action[0]` equals the anchor `[0,0,0,−1.2092,1.2092,−1.2092]` to within 2e-4 for all 177 episodes.
- `T_anchor⁻¹·T_clean(t)` and `retarget.relative_poses(action)` agree to 2.8e-4. That residue exists only because `frames.R_ANCHOR` uses the rounded value −1.209. `relative_poses` uses the true `action[0]`, so it is exact, and I used it, following the repo convention in `convert_to_jointspace`.
- **In the real clean data, action[t] is the pose at frame t, not t+1.** The gripper part of `action[t]` equals `observation.state[t]` exactly (max diff 0.0), and `action[0]` is the anchor itself.
  - So I did **not** apply the brief's "rebuild pose[t] from action[t−1]" shift. That would duplicate the anchor at frames 0 and 1 and move everything one frame late.
- Note for the controller: `writer.py` writes `action[t] = state[t+1]`, as the global constraints require. That is one frame off compared with the real clean data, both for the pose and for the gripper. It is outside this task's scope, so I have not changed it.

## TDD evidence
- **RED**: `pytest tests/test_grounding.py` failed at collection with `ImportError: cannot import name 'fingertip_point_in_oak' from 'grabette_simgen.frames'`. All tests were written before `grounding.py` existed.
- **GREEN**: 13/13 passed in 1.6 s, including `test_real_grounding`.
- After adding the CLI exit-code tests (2 cases), the full simgen suite gave **92 passed** in 50 s.
- `ruff check libs/grabette-simgen`: all checks passed.

The tests:
- **Events**: `test_events_simple`, `test_events_regrasp`, `test_events_no_grasp`, `test_release_before_grasp`, plus `debounce_ignores_blips`, `no_release` and `lost_tracking`, which covers the ±0.5 s boundary.
- **Grasp point**: `test_fingertip_point_in_oak` (identity orientation, the open-pose value, and that the finger closes toward −x) and `test_fingertip_crosscheck_gripette_model` (under 5 mm).
- **Grounding**: `test_grounding_path_relative_to_task_dir`, `test_grounding_roundtrip_and_synthetic` (synthetic static camera with 45° tilt, h0 = 0.2, a lost episode excluded, JSON roundtrip), `test_extract_needs_planes_without_raw_repo`, and `test_cli_ground_exit_code` (exits 0 at 80% kept, 1 at 60%).
- **`test_real_grounding`**: 177 total, at least 80% kept, median table_h0 in [0.10, 0.40], median cube→tray distance in [0.15, 0.45]. It is skipped if the data is absent.

## Fingertip cross-check
The midpoint from `grabette_grasp.xml` and from `openarm_gripette_model` agree to **0.05 mm** at (0,0), (0.9,0.6), (1.2,0.3) and (1.5,1.2). This also confirms the real↔sim sign mapping, since openarm proximal = +real and grabette_grasp proximal = −real.
- At the open pose the midpoint is at (20.0, 53.0, 100.7) mm in oak_l.
- At a typical grasp angle of about (0.95, 0.6) it is at roughly (−40, 53, 92) mm.

## `simgen ground` summary (red cube)
```
kept 163/177 (92%)
  excluded    8  no_grasp
  excluded    4  release_before_grasp
  excluded    2  no_release
fingertip midpoint vs openarm_gripette_model: 0.05 mm (OK)
                                            p10      p50      p90
table_h0 (m)                              0.157    0.174    0.194
start tilt (deg)                         67.278   74.458   79.478
object x (m)                              0.119    0.210    0.287
object y (m)                             -0.120   -0.008    0.164
object yaw (deg)                        -37.040    1.934   38.832
target x (m)                              0.146    0.205    0.258
target y (m)                              0.093    0.298    0.373
object->target dist (m)                   0.152    0.303    0.409
grasp tilt (deg)                         46.461   53.812   60.314
grasp proximal (rad, real)                0.846    0.939    1.262
grasp distal (rad, real)                  0.003    0.696    0.846
approach elevation (deg below horiz.)    21.736   40.998   55.486
pregrasp dist (m)                         0.037    0.072    0.124
grasp point z (m)                         0.003    0.016    0.039
release point z (m)                       0.019    0.057    0.113
lift h (m)                               -0.022    0.030    0.065
transit h (m)                             0.100    0.118    0.147
t grasp (s)                               1.367    1.867    2.427
t carry (s)                               1.740    2.367    3.493
t retreat (s)                             0.853    1.533    2.033
```
Sanity checks:
- The median grasp-point z is 16 mm, close to the cube centre at 12.5 mm. This supports the fingertip grasp point and the plane/L frame.
- The cube→tray distance (p50 303 mm, p10–p90 152–409) is consistent with the hand-made notes (324 mm, p10–p90 223–408).

## Files changed
All paths are relative to the simgen worktree (`/home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/grabette-policy/.claude/worktrees/simgen`):
- `libs/grabette-simgen/grabette_simgen/grounding.py` (new)
- `libs/grabette-simgen/grabette_simgen/frames.py` (added `fingertip_point_in_oak` and the cached model)
- `libs/grabette-simgen/grabette_simgen/cli.py` (added `ground`)
- `libs/grabette-simgen/tests/test_grounding.py` (new)
- `libs/grabette-simgen/grabette_simgen/tasks/red_cube_green_tray/grounding.json` (new, 257 KB)

## Self-review
- **Choices I made where the brief is open**
  - Target pose uses the grasp-frame fingertip offset. The object is rigid in the hand, so the release-frame angles, where the fingers are already opening, would move the point.
  - The approach direction, pregrasp distance, lift and transit all use the same hand-fixed point.
- **Plane frame**: the depth-plane normal is used as if it were in the oak_l frame, which is the same assumption `convert_to_jointspace` makes. Any depth-camera → oak_l extrinsic is ignored, as in the prior art.
- **No-motion approach**: `approach_dir_L` is `[0,0,0]` rather than NaN when there is no motion (strict JSON). This never happens in the real data; the summary filters such entries out.
- **Cache merging**: caches carry no `raw_repo` tag. A stray `*planes*.json` from another dataset in `cache_dir` is detected only when a `dir` conflicts.

## Concerns
1. **Grasp style differs from the default skill.**
   - The demos grasp at a tilt of 54° from vertical (p10–p90 46–60°). The Task-6 default is 75°.
   - The approach is about 41° below horizontal, where the default is 15°.
   - Task 8b and Task 9 should re-validate grasp success at these tilts.
2. **Distal is bimodal.** Its p10 is 0.003 (in some episodes distal stays at 0 and only proximal closes) and its p50 is 0.70. There appear to be two grasp styles.
3. **`no_grasp` (8 episodes).** Most are likely episodes that start squeezed tighter than the grasp (proximal starts at 1.55 and the grasp plateau is 0.95). The episode-range threshold then sits above the plateau. The threshold was not loosened, since 92% are kept.
4. **`lift_h` p10 is negative (−2 cm).** In some demos the hand drops while sliding sideways after the threshold crossing. Clamp it or treat it as noise in Task 9.
5. **Writer/real off-by-one.** In the real data action[t] is the pose at frame t; the sim writer writes pose[t+1]. See the pose-convention check above.
6. **Committed metadata contains local paths.** `grounding.json` `meta` stores absolute local paths (`clean_root`, `orig_root`). They are harmless but machine-specific.

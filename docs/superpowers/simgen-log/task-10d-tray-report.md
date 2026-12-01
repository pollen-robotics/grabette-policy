# Task 10d report: tray vision localization

**Status: NEEDS_CONTEXT.** I stopped before changing the grounding, following the brief ("if the tray cannot be
localized reliably on real data, stop and report"). **Nothing is committed and nothing was re-grounded.** The only
change is uncommitted, in `libs/grabette-simgen/grabette_simgen/localize.py`: the tray localizer plus two small
generalizations. ruff is clean. test_localize and test_cam0_mount pass: 16 passed, 1 xfailed.

## Blocker: the spec tray is not the green tray
- The `tray:` in task.yaml (base 165x100, top 180x120, 30 mm tall) was copied from
  `tests/data/table_cube_tray_reference.xml`. That file's own header says the tray is the **blue tray of
  another dataset** (`glannuzel/red-cube-blue-box-2`).
- The green tray in this dataset looks **almost square and deeper**. Close real views:
  `/tmp/claude-1000/task10d/zoom_ep35.jpg` (frames 84, 92, 96) and `zoom_ep0.jpg`.
- **Fit quality with the spec size is poor everywhere**, close views included. The misfit is the number of
  disagreeing known pixels divided by the visible silhouette area:

  | | misfit (p50 over 173 views) |
  |---|---|
  | sim renders, true model | 0.005-0.02 |
  | real, spec size | **0.23** |
  | real, size left free per view | 0.12 overall, 0.04-0.07 on the closest views |

- **Size estimated from the data** (`size_close.py`). Each frame fits pose and size freely (rim L, rim W, height,
  splay) on 173 close, fully visible views from 9 episodes:

  | | p50 (mm) | IQR (mm) |
  |---|---|---|
  | rim L | 147 | 126-159 |
  | rim W | 129 | 113-139 |
  | height | 41 | 29-49 |
  | splay | 12 | 9-17 |

  Height and size trade off at oblique views, so this is **not good enough to define a sim asset**. The views
  under 0.3 m give a rim of roughly 143-156 x 129-154 mm.
- **Consequences of the wrong size:**
  - yaw is unreliable: the fit flips by 90 deg between frames, and the spread is 21-36 deg in the pre-grasp
    windows;
  - few frames pass the quality checks;
  - the sim tray's walls are in the wrong place for replay contact, wherever the tray is put.
- **With the estimated size** (147x129 rim, 41 high), the release window [r-30, r+30] gives:

  | episode | detections | yaw spread | xy spread | release point in tray frame |
  |---|---|---|---|---|
  | 0 | 20 | 1.6 deg | 9.6 mm | (-12, +14) mm |
  | 1 | 24 | 3.0 deg | 12.4 mm | (-31, -2) mm |
  | 130 | 8 | 35 deg (near-square: 90 deg ambiguity) | 23.8 mm | (+8, +21) mm |

  The release points fall inside the tray in these cases, so localization looks feasible once the true
  dimensions are known.

**Decision needed (user):** measure the green tray: rim outer L x W, floor L x W, height, wall thickness, and
whether the rim has a lip. Then update task.yaml `tray:`. That also changes:
- the sim tray (inside predicate, place skill, replay contacts);
- the spec hash and the style pool;
- the tray tests (test_tray_matches_reference_xml, and test_predicates hard-codes 0.18 x 0.12).

The alternative is to adopt a data-fitted size. I don't recommend it: the height is poorly determined.

## Finding: episode 35's misplaced tray is a late release event, not only a missing localization
- The cube is dropped at about frame 140: proximal 1.15 -> 0.77 rad, cube visibly in the tray at frame 149
  (`/tmp/claude-1000/task10d/explore_ep35.jpg`).
- The fingers stay at 0.75 rad until frame 178. That is above the 35% threshold, 0.66 rad (min 0.36, max 1.23).
- So `release_frame` = 179 is about 1.3 s late. The hand has left by then, and the hold point (0.114, 0.056) is
  about 34 cm from the tray, which every view places at about (0.19-0.23, 0.37-0.40).
- The release-point fallback has the same flaw. This affects anything that uses release_frame (t_carry_s,
  t_retreat_s, release_point_z). How often it happens is not measured.
- **Systematic offset:** on the episodes checked (0, 1, 4, 17, 130, 160), the localized tray centre is 14-48 mm
  beyond the release point, away from the start pose, even with the wrong size. Operators drop on the near side
  of the tray. So today's sim tray, centred on the release point, sits systematically too close to the start
  pose.

## Implemented (uncommitted, localize.py)
- **Generalizations:**
  - `gripper_occlusion_mask` / `_occlusion_mask` take the finger sweep as arguments (defaults unchanged);
  - `combine(dets, period)` handles yaw modulo `period` (default 90 deg, identical results for the cube).
- **Tray localizer:**
  - `tray_corners`, `tray_silhouette`: the frustum silhouette through the KB8 camera, one fillPoly per face,
    1/8 px precision;
  - `segment_tray`: HSV mask of the dark green tray, plus a "known" mask that excludes the gripper over the full
    finger sweep, the dilated red cube and dark pixels;
  - `localize_tray`, `detect_tray_frames`, `combine_tray`: yaw modulo 180 deg, and an episode rejection on spread
    (TRAY_MAX_SPREAD_XY / TRAY_MAX_SPREAD_YAW_DEG).
- **Method choice: a model-based silhouette fit, not a rim-plane projection.**
  - The tray is 30+ mm tall with splayed walls. From the wrist views (30-60 deg elevation) the near side of its
    silhouette is the base edge and outer wall, not the rim. Lifting it onto the rim plane biases the near edge
    by up to h·cot(elevation), about 20-50 mm. This is the same bias the cube localizer avoids with its
    two-plane intersection.
  - Instead, the full frustum silhouette at a candidate (x, y, yaw) is compared with the segmentation, counting
    only pixels that are known and inside the frame. A rim cut by the image border or hidden by the
    gripper/cube costs nothing, so partial views constrain the pose correctly. Nelder-Mead runs from two yaws
    90 deg apart, plus the previous frame's fit.
  - A frame is accepted when at least 50% of its predicted silhouette is visible and the misfit is at most 0.2.
- **Window:** not finalized. The near-release frames are mostly occluded or cut off. The post-release retreat and
  pre-grasp views are complete but far away. Candidate: [r - 1 s, r + 1 s].
- **Not done:** grounding integration (`target_pose_L` <- tray pose, `target_pose_release_L` kept,
  source/spread fields); re-ground; style pool; tests; blends; replay before/after; videos v7.

## Sim accuracy (informal, `/tmp/claude-1000/task10d/sim_try.py`)
Six known tray poses, with the camera at 0.22-0.45 m and 40-65 deg elevation, rendered by the floating
embodiment:

| views | xy error | yaw error |
|---|---|---|
| full | 0.5-1.8 mm | <= 0.5 deg |
| partly hidden by the gripper (41-45% visible) | 0.4-0.6 mm | <= 0.2 deg |

All are within 3 mm / 2 deg, but this is not yet a pytest test. Overlay: `/tmp/claude-1000/task10d/sim_try.jpg`.

## Safety note
- All heavy jobs ran one at a time on EGL/NVIDIA; I checked with printenv first.
- One breach: in the test run, my `--deselect` of test_real_vision_grounding did not match (the same thing
  happened in 10c). That test then ran `extract_grounding(..., workers=8)`, which is hard-coded in the test, for
  about 2 minutes. It finished normally (xfail).
- For later runs: deselect with `-k "not real_vision"`, or lower the test's workers to 4.

## Scripts and artefacts (/tmp/claude-1000/task10d/)
- explore*.py / .jpg: real frames and HSV;
- real_try.py and real/ep*.jpg: per-frame fits;
- zoom.py and zoom_ep*.jpg;
- size_fit.py, size_close.py, joint_size.py: size estimates (the joint multi-view fit was degenerate);
- dims_check.py: per-episode combine with the spec size vs the estimated size;
- ep35_release.py.

---

# Controller amendment 1: tray shape estimated from the videos

**Status: NEEDS_CONTEXT again.** The joint fit is reproducible and clearly better than the spec tray, but it
fails the amendment's stability gate: the rim L/W spread across subsets is above 5 mm. I stopped there. **Nothing is
committed, nothing re-grounded**, no style pool, no replay, no videos. All code below is uncommitted in the worktree.

## What was run
- **Command:**
  `simgen tray-shape grabette_simgen/tasks/red_cube_green_tray <clean> --episodes 40 --out-json /tmp/claude-1000/task10d/tray_shape.json`
  It runs in one process, so there is one decoder/renderer at a time. Safety: EGL/NVIDIA was checked first, and
  only one heavy job ran at a time.
  - A first attempt with a 4-process pool kept losing workers. The pool silently respawned them and the job hung,
    so I stopped it with TaskStop. View collection now runs in-process (about 10 s per episode).
- **Views:** frames where the segmented tray is entirely inside the image, at least 4000 px, and not touching the
  gripper, the cube or dark pixels. This gave 425 views from 39 of 40 episodes, both units.
- **Fit design:**
  - The shape (outer rim L x W, outer base L x W, rim height H) is shared by all views.
  - Each view gets its own tray pose, which absorbs the ~1 cm frame-to-frame pose and camera error.
  - Cost: disagreeing known pixels divided by the observed area, capped per view at 0.4 (robust loss).
  - Profile fit: Nelder-Mead over the shape, with every view's pose refitted at each candidate shape.
  - It uses the 60 largest views, at most 3 per episode. These are the close views; the far ones are mostly
    boundary noise.
  - Why profile: my first version alternated between poses and shape, and it stalled at its initial shape.
- **Inner rim edge:** not resolved in the segmentation. The wall thickness is not observable, so the code's
  default is 3 mm (`DEFAULT_WALL`).

## Results (outer dimensions, mm; per-view misfit p50)

| subset | views | rim L x W | base L x W | H | misfit |
|---|---|---|---|---|---|
| all | 60 | 120.8 x 116.2 | 109.6 x 129.3 | 48.4 | 0.101 |
| unit 14aafbf5 | 39 | 118.8 x 114.6 | 107.4 x 130.1 | 46.3 | 0.109 |
| unit 35ed8c08 | 60 | 118.8 x 117.9 | 126.0 x 107.9 | 49.4 | 0.110 |
| half 0 (alternate episodes) | 60 | 116.4 x 107.2 | 122.5 x 110.3 | 48.5 | 0.100 |
| half 1 | 57 | 123.2 x 117.6 | 107.7 x 127.6 | 47.3 | 0.129 |

- **Subset range:**
  - rim: 6.8 / 10.7 mm;
  - base: 18.6 / 22.2 mm as listed. The base's long axis flips between rim L and rim W across subsets; sorted, the
    base range is 4.1 / 2.9 mm;
  - H: **3.1 mm, stable**.
- **Held-out check:** each half's shape, applied to the other half's views with the poses refitted, gives misfit p50
  **0.125 and 0.107**. The spec (blue) tray gives **0.220 and 0.236**. So the fit generalizes, and the spec tray is
  clearly wrong.
- **The fit is physically implausible:**
  - the rim is nearly square (about 120 x 116);
  - in every subset, one base side (about 128) is **longer than the rim**. That means walls leaning inward on two
    sides, which a stackable splayed tray does not have;
  - the base's long axis is not tied to the rim's.
- **The cost is flat around the fit** (`profile2.py`, 80 largest views; capped-mean misfit):

  | shape (rim / base / H, mm) | misfit |
  |---|---|
  | fitted (inverted base) | 0.121 |
  | rim 120x116, base = rim | 0.123 |
  | rim 128x118, base 116x106, H 48 | 0.123 |
  | rim 120x116, base 114x110 | 0.127 |
  | rim 130x120, base 128x108 | 0.126 |
  | spec | **0.231** |

  The data pin down "a near-square tray of roughly 120-130 x 115-120 mm, about 48 mm tall". They do not pin down
  L vs W to 5 mm or the wall taper. The remaining misfit (~0.10) is segmentation boundary noise (blur, dark walls)
  that no shape can explain away.

**Verdict under the amendment:** rim L/W spread 6.8 / 10.7 mm > 5 mm, so the estimate is unstable: NEEDS_CONTEXT.

## Proposal for the controller / user
- Adopt a **square** tray, marked ESTIMATED in task.yaml:
  - rim 122 x 122 outer;
  - base 110 x 110 outer (6 mm outward taper per side, a physically plausible shape inside the flat region: about
    +2% cost vs the fit);
  - H 48;
  - wall 3 mm (default, not observed);
  - uncertainty about ±5 mm on L/W and ±3 mm on H.
- **Yaw ambiguity:** the data cannot tell the rim's L from its W (aspect ≤ 1.05, and the L/W assignment flips across
  subsets), so a non-square size would **not** resolve the 90 deg yaw ambiguity. My estimate is that nearly every
  episode would stay ambiguous, but this is not counted: tray localization was not run over all episodes with any
  fitted shape. A square model makes the tray's yaw genuinely modulo 90 deg, so the ambiguity disappears instead of
  being hidden in a mod-180 fit. In code that is `combine(..., period=pi/2)` for a square tray.
- **Alternatives:** accept the unconstrained fit (implausible inverted base), or wait for a ruler measurement.

## Release onset (implemented, verified on data, not re-grounded)
- **Rule:** `grounding.release_onset` takes the last frame in [contact, 35% crossing] whose proximal is within
  RELEASE_FRAC = 10% of the episode range of the carry maximum. The 35% crossing is kept as `release_cross_frame`.
- **Effect over the 163 kept episodes:** the crossing comes after the onset by p50 10 / p90 32 / max 72 frames.
  41 episodes differ by more than 0.5 s and 18 by more than 1 s.
- **Checked by hand:**
  - episode 26: hold 0.93 until about f149, open at f155, crossing f227 (fingers resting at 0.56-0.62 in between);
  - episode 35: onset about f120 vs crossing f179.
- **Fields that would change on re-grounding:** release_frame, target_pose_L (release point), release_point_z,
  t_carry_s, t_retreat_s and transit_h. The lift search and lift_h are bounded by the new release.
- **Kept on the crossing:** the hold window, grasp_q_real and the contact frame stay on `release_cross_frame`, so the
  grasp-side fields stay as they are. For episode 35 the hold window still includes the post-drop half-open plateau.

## Code state (uncommitted; ruff clean)
- **localize.py:** the tray localizer from the first round (unchanged).
- **tray_shape.py (new) and `simgen tray-shape` (cli.py):** view collection, profile fit, unit/half subsets,
  held-out check.
- **grounding.py:**
  - `release_onset`, `release_cross_frame`;
  - `grounded_target`, `tray_window` ([release - 1.0 s, release + 1.5 s]), `tray_detections`;
  - `_set_target_pose`: target_pose_L becomes the tray pose and the release point is kept as
    `target_pose_release_L`; it records target_pose_source (vision / release_point), the detection count, the
    spread and `target_yaw_flip_frac`;
  - meta and summary lines.
  - Tray vision is only active when task.yaml's tray has `detect:`, which **is not set yet**.
- **replay.py:** CSV columns `gripper_target_contact` and `target_pose_source`, and a summary line for gripper-target
  contacts.
- **Tests:**
  - new tests/test_tray.py: sim ground truth (7 rendered cases incl. partial / border views), yaw mod 180, fallback,
    release onset, grounding wiring;
  - test_grounding: the synthetic specs switch off tray detection;
  - test_scene: the reference-XML test now uses the blue tray's dims explicitly, and the cube-in-tray test reads
    the spec size;
  - test_predicates: the outside-wall and yawed-container tests read the spec size. The yawed test asserts a
    non-square tray; it would need rewriting for a square one;
  - test_localize: real_vision_grounding now uses workers=4.
- **Tests run:**
  - test_grounding + test_tray, unit only (`-k "not real and not sim_ground"`): **22 passed**;
  - the full suite was not run;
  - test_tray's sim ground-truth test has not been run in pytest form. The same localizer passed in the first round's
    script (0.4-1.8 mm, ≤ 0.5 deg).

## Artefacts (/tmp/claude-1000/task10d/)
- tray_shape.json: all fits;
- shape_drive.py and views.pkl: collection;
- profile.py, profile2.py: flatness checks;
- release_stats.py, ep35_release.py: release onset;
- blend_release.py, real_checks.py, diff_grounding.py: ready for the re-ground.

---

# Controller ruling: square ESTIMATED tray, finished (commit 1af54f5)

**Status: DONE_WITH_CONCERNS.** Committed on feat/simgen as 1af54f5 (not pushed). Every heavy job ran on EGL/NVIDIA
(printenv checked first), one at a time, with at most 4 workers.

## Changes
- **task.yaml tray:** the ESTIMATED square green tray.
  - Outer rim 122 x 122, outer base 110 x 110, H 48, wall 3 mm. The spec's centre lines are top 0.119 and
    base 0.107.
  - The comment gives the date, the `simgen tray-shape` command and ±5 mm L/W, ±3 mm H.
  - Tray `detect: {method: color}` added.
- **Yaw symmetry from the aspect:**
  - `localize.tray_period(spec)` is 90 deg when rim and base are square (SQUARE_TOL 1 mm), else 180 deg.
  - localize_tray wraps with it, and so do combine_tray and the grounding's yaw spread.
  - `target_yaw_flip_frac` is None for a square tray.
- **Tray acceptance:**
  - combine_tray now uses a **robust** xy spread (1.4826 x MAD per axis) and accepts up to 35 mm.
  - The first re-ground used a 15 mm plain-std cap, which sent 92/163 episodes to the release-point fallback.
    Its 71 accepted episodes all had the release point inside the rim.
  - I stored the vision pose for every episode (`target_pose_vision_L`) and checked the release point against it
    by spread bin. It falls inside the inner rim in 160/161 cases at any spread:

    | robust spread | release inside |
    |---|---|
    | 0-15 mm | 75/75 |
    | 15-20 mm | 40/41 |
    | 20-25 mm | 23/23 |
    | 25-35 mm | 20/20 |

  - The per-frame spread is far-view noise; the median over about 27 frames is much tighter.
  - The yaw cap stays at 5 deg (std).
  - **This took 3 re-grounds instead of 1**: the first with the old acceptance, then two after the change. All three
    finished normally.
- **Yawed-container predicate test:** builds its own rectangular tray (180x120), so it stays meaningful.
- **Reference-XML test:** uses the blue tray's dims explicitly.
- **test_replay_real_rate:** strict xfail removed. It now passes at 16/20, exactly at the gate.
- **test_cli_replay_real_exit_code_and_csv:** now passes `--workers 1`. The new default of 4 workers moved the
  monkeypatched replay into spawned workers, where the patch does not apply.
- **skills.PLACE_RELEASE_H:** comment only. With the 48 mm rim the cube is released about 1 mm above it; the solves
  pass.

## CPU caps (pool.py; the coordinator's requirements)
- `WORKERS_DEFAULT = min(4, max(1, cpu_count - 6))`, which is 4 here. It is the `--workers` default of ground,
  style-pool and replay-real. `generate` stays at 1.
- **Workers:**
  - OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1 are set in the parent's environment for the pool's lifetime, so the
    spawned children inherit them before numpy loads;
  - the initializer calls `cv2.setNumThreads(1)` and sets nice 10 (absolute, not cumulative).
- **Parent:** every `simgen` command (CLI group callback) and every pool caps OpenCV at 2 threads and nice 10.
- **Serial paths (workers=1)** and tray-shape use the worker caps.
- **Test:** `tests/test_pool.py`. Workers report `cv2.getNumThreads() == 1`, OMP_NUM_THREADS 1 and nice ≥ 10, and
  the environment is restored afterwards.
- **Measured (`ps -o nlwp`) and wall time:**

  | | per worker | parent | nice | load (16 cores) | grounding wall time |
  |---|---|---|---|---|---|
  | before | 79 threads | | 0 | ~30 | ~26 min |
  | after | 4 threads during grounding, 2 during style-pool | 69 (grounding; idle, its BLAS loaded before the cap), 49 (style-pool) | 10 | 3.5-6.7 | 7.6 and 11.2 min |

  - Style-pool took 5.1 min, replay-real (163 episodes) 2.5 min.
- **Concern 1 (workers dying):** view collection stays serial. `journalctl -k --since "-3h" -p 0..4` printed nothing:
  no OOM kills or GPU errors were logged. Not investigated further. Since the caps, none of the 4-worker pools has
  lost a worker.

## Re-ground: diff vs HEAD (diff_grounding.py)
- **Unchanged:** episodes and exclusions (kept 163/177).
- **meta:** `release`, `target` and `target_pose` keys added.
- **Changed:**
  - target_pose_L: 162;
  - release_frame, release_point_z, t_carry_s, t_retreat_s: 149;
  - transit_h: 21, because it is measured up to the release.
- **Added:** release_cross_frame, target_pose_release_L, target_pose_source, target_pose_vision_L, target_detect_n,
  target_spread_xy, target_spread_xy_robust, target_spread_yaw_deg, target_yaw_flip_frac.
- **Nothing else changed:** object poses, grasp fields, grasp_T_obj and grip traces are all identical.
- **Grounding summary:**
  - tray vision 153/163, release-point fallback 10 (2 with fewer than 3 detections, 8 over the spread caps);
  - robust spread p50 15.2 / p90 26.0 mm; yaw spread p50 2.6 / p90 4.0 deg;
  - |tray - release point| p50 23.9 / p90 36.2 mm.

## Real-data checks (real_checks.py)
- **Release point (hold point at the release onset) inside the inner rim (116 x 116 mm): 152/153 vision episodes.**
  HEAD's 35%-crossing point would give 131/153.
- **The one outside, episode 18 (local -49, -77 mm):**
  - the drop is done with almost no proximal opening (0.98 -> 0.95 rad at about f128) and some distal opening
    (0.55 -> 0.47);
  - that is below the onset rule's 10% of range, so the onset (f148) is about 0.6 s late. The blend shows the cube
    already in the tray and the hand away at f148;
  - the tray pose itself is right; this is a release-detection miss. Not fixed: 1/153, and a proximal-only rule.
- **Per unit:**

  | unit | episodes | robust spread p50 | yaw spread p50 | frames p50 |
  |---|---|---|---|---|
  | 14aafbf5 | 50 | 12.2 mm | 2.3 deg | 25 |
  | 35ed8c08 | 103 | 16.6 mm | 2.7 deg | 29 |

- **Fallbacks:** 10.
- **Yaw ambiguity:** none possible with the square model (yaw mod 90).
- **Release onset vs the crossing:** p50 10, p90 32 frames earlier; 41 episodes more than 0.5 s earlier, 18 more
  than 1 s.
- **Concern 3:** the hold window and contact frame stay on the crossing (episode 35's hold window includes the
  half-open plateau after the drop). Left as ruled.

## Sim accuracy (pytest test_localize_tray_sim_ground_truth)
- 7 rendered cases: the square task tray, and a 30 mm longer rectangle on alternate cases.
- They include views partly behind the gripper (visible 0.50-0.59) and one aimed off towards the frame border.
- **xy error 0.51-1.77 mm, yaw error 0.03-0.47 deg, all accepted** (threshold 3 mm / 2 deg).

## Replay-real, all 163, before (HEAD task + grounding, current code) vs after

| | before | after |
|---|---|---|
| all | 125/163 = 77% | **143/163 = 88%** |
| gate subset of 20 | 14/20 | **16/20** |
| unit 14aafbf5 | 34/53 (not_grasped 14, slipped 5) | 44/53 (not_grasped 9) |
| unit 35ed8c08 | 91/110 (not_grasped 12, slipped 7) | 99/110 (not_grasped 10, slipped 1) |
| failure types | not_grasped 26, slipped 12 | not_grasped 19, slipped 1 |

- **Fixed: 19 episodes.**
  - 12 "slipped": the cube left the fingers before the late 35%-crossing release, i.e. it was actually released
    early and fell beside the misplaced tray.
  - 7 not_grasped with gripper-tray contact (7, 20, 26, 27, 35, 142, 169): the old tray, at the release point, was
    hit around the grasp.
- **Broken: episode 97 (slipped).** Not investigated.
- **Gripper-tray contact:**
  - before: 74/163 replays, 20 of the 38 failures;
  - after: 126/163 replays, 17 of the 20 failures;
  - the after count is higher because the taller (48 mm) tray now sits under the real release path and the fingers
    touch its rim when dropping. It does not prevent success: 109 successful replays have contact.
- **Remaining gate failures:** 50, 110, 145, 156, all not_grasped (unchanged since 10c).
- After failures by tray source: vision 17, release_point 3.
- CSVs: /tmp/claude-1000/task10d/replay_before.csv, replay_after.csv.

## Style pool, solves, suite
- **Style pool:** `--seeds 5 --min-success 5 --workers 4` keeps **156/163 (low distal 32/34)**, the same as before.
  The new grounding sha and spec hash are recorded.
- **Full suite**, run once, sequentially, including the slow solve tests and replay-real, 12:40 min: 185 passed,
  2 xfailed (strict: grasp_is_pinch, real_vision_grounding), 2 failed. Both failures were
  test_cli_replay_real_exit_code_and_csv, from the workers default. Fixed with `--workers 1` and re-run:
  2 passed. Final: **187 passed, 2 xfailed**. ruff clean.

## Artefacts
- `/tmp/claude-1000/task10d/blend_release.jpg`: real | sim (exact kinematic replay) | blend at the release frame,
  sim tray outline drawn.
  - Episodes 35, 0, 1, 4, 17, 130, 160, the random 53, 134, 169, and 18.
  - The sim tray sits on the real tray in all vision episodes, including 35.
  - Episode 130 is a release-point fallback and is visibly offset.
- `/tmp/claude-1000/simgen_replay_v7/`: episodes 0, 1, 4, 5, 17, 35, 130, 160, **all SUCCESS** (episode 35 failed in v6).
- Scripts: real_checks.py, thr_eval.py, spread_stats.py, compare_replay.py, diff_grounding.py, make_before.py,
  replay_blend_v7.py (an unchanged copy of the template).

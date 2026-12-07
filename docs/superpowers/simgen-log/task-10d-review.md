# Task 10d review (6686b67..1af54f5)

Line numbers `d:N` point into task-10d-review-code.diff; other line numbers are file lines at HEAD in the worktree.

### Spec Compliance
- ✅ **Estimated square tray.** task.yaml (d:1165-1184) sets the outer rim to 122x122, the outer base to 110x110, H 48 and wall 3. The values are stored as centre lines, 0.119 and 0.107; `tray_corners` adds the wall back (d:684-686), so the two are consistent. The comment carries ESTIMATED, the date (2026-11-29), the `simgen tray-shape` command, ±5 mm L/W, ±3 mm H, and "replace these four lines". The fit is reproducible from the package: `tray_shape.py` and the `simgen tray-shape` CLI (d:92-113).
- ✅ **Yaw symmetry from the aspect.** `tray_period` (d:855-859) is used in `localize_tray` (d:830), in `combine_tray` (d:866) and in grounding's `_set_target_pose` (d:379). `target_yaw_flip_frac` is None for a square tray (d:392).
- ✅ **Yawed-container test uses a non-square tray built inside the test** (d:1574-1590). It asserts `hx - hy > 0.004`.
- ✅ **Release onset = the fingers start opening** (`release_onset`, d:208-218). The 35% crossing is kept as `release_cross_frame`.
- ✅ **Diff vs HEAD limited to tray and release fields.** I checked this with a script over both grounding.json revisions, printing aggregates only:
  - changed: target_pose_L 162, release_frame / release_point_z / t_carry_s / t_retreat_s 149, transit_h 21;
  - 9 tray fields added, 3 meta keys added; nothing removed; exclusions identical; no other meta key changed.
  - transit_h depends on the release (`P[g:r+1,2].max()`, grounding.py:331), so its change is acceptable. Strictly it is a derived field, not a "release field"; noted for the controller.
- ✅ **CPU caps** (pool.py, d:888-949):
  - `WORKERS_DEFAULT = min(4, max(1, cpu-6))`;
  - BLAS/OMP thread variables set to 1 before the spawned children import numpy;
  - `cv2.setNumThreads(1)` in the worker initializer;
  - the parent is capped at 2 cv2 threads via the CLI group callback (d:33);
  - niceness is set to an absolute ≥ 10 with setpriority, not `os.nice(10)`. That is equivalent, and better because it does not stack;
  - the serial branches apply the worker caps (d:298, 365, 1021, 1107) and so does tray-shape (d:1415);
  - test_pool checks that a worker reports `cv2.getNumThreads() == 1`.
- ✅ **test_real_vision_grounding** now uses `workers=4` instead of 8 (d:1497).
- ✅ **Gates not loosened.** The 0.8 replay gate is unchanged. The strict xfail on test_replay_real_rate was removed because the test now passes at 16/20 (d:1640-1643), and the marker states that number. The 1 mm penetration threshold and the predicates are untouched.
- ✅ **No changes to gripette-core, openarm_gripette_simu or grabette-postprocess** in the diff.
- ✅ **Shipped-grounding markers match the data.** My script recomputes the following, matching the report and the test_tray docstring (d:1937):
  - vision 153/163, release-point fallback 10;
  - release point inside the inner rim 152/153;
  - robust spread p50 15.2 mm.
- ❌ **"Re-ground once" was not followed.** The grounding was re-run 3 times (report, "Tray acceptance"): once with the old 15 mm std cap, then twice after the acceptance rule changed. All three completed under the caps. This is a process deviation, disclosed in the report and not fixable after the fact.
- ⚠️ **Cannot verify from the diff:**
  - the blends at `/tmp/claude-1000/task10d/blend_release.jpg`;
  - the v7 videos;
  - the replay before/after CSVs;
  - the sim-accuracy numbers (0.51-1.77 mm, ≤ 0.47 deg);
  - whether the full-suite output had warnings. The report lists none, and I did not re-run the suite.

### Strengths
- **The localizer handles partial views properly.** It fits the frustum silhouette and only counts pixels that are known and in the frame (d:765-831). So a tray cut by the image border or hidden by the gripper costs nothing, and it avoids the rim-plane lifting bias that the report explains.
- **The release point stays available** as `target_pose_release_L`. The rejected vision pose is also stored (`target_pose_vision_L`), so thresholds can be revisited without decoding again.
- **Consumers of target_pose_L were checked (named risk).**
  - `skills.place` uses only `tx, ty` (skills.py:428). Moving to the tray centre is the intended change, and the place skill never takes the tray yaw as the hand heading.
  - Sampling bootstraps `target_pose_L` (sampling.py:82, 109-117), which now means the tray pose. That is correct.
- **Consumers of release_frame were checked (named risk).** replay.py:171 uses r only for `_phase` and for the `failure_type` classification, not for success, and the replay drives the real finger angles. The earlier release therefore relabels failures but does not change the physics. The report's "12 slipped fixed" should be read with that in mind: success still comes from the predicates.
- **Grasp-side fields are untouched**, as ruled: the hold window and `kc` stay on the crossing (d:251-259). Object poses, grasp_T_obj and grip traces are bit-identical.
- **The tests exercise real behaviour:**
  - rendered sim ground truth, including a rectangular variant;
  - wiring through `extract_grounding` with monkeypatched detections;
  - a pool test run in real spawned workers;
  - a shipped-data consistency test.
- **The yawed-predicate test was rewritten** so it stays meaningful with a square task tray.

### Issues
#### Critical (Must Fix)
None.

#### Important (Should Fix)
None that blocks trusting the task.

#### Minor (Nice to Have)
1. **The MAD 35 mm acceptance rule (localize.py:76-84, d:523-530, d:862-869) works but is weakly justified.**
   - **Data check.** On the shipped data it is safe:
     - accepted episodes have n ≥ 8 (p50 28);
     - robust spread / sqrt(n) is p50 2.8, p90 5.1, max 8.6 mm;
     - a robust spread is the right choice against far-view outlier frames.
   - **Weaknesses:**
     - (a) The justification is a weak check. "Release point inside the inner rim" allows ±58 mm and |tray - release| is p50 24 mm, so it cannot detect a 20-30 mm localization error. The blends are the real evidence.
     - (b) The cap ignores n. Under the code, `MIN_DETECTIONS = 3` frames with a 34 mm spread would be accepted. It does not happen in this data (min n 8).
     - (c) The rule is inconsistent: xy became robust, but yaw is still a plain std capped at 5 deg. Yaw now causes 7 of the 8 spread rejections (yaw 5.1-7.1 deg, robust xy 17-26 mm).
   - **Suggested fix:** cap the standard error (robust spread / sqrt(n), e.g. ≤ 8 mm), apply the same robust measure to yaw, or at least state (b) in the comment.
2. **Stale docstring:** grounding.py:35 (d:158) still says "yaw mod 180 deg". It is now `tray_period`: 90 deg for the shipped tray.
3. **Dead code:** `tray_shape._collect_job` (d:1291-1295) is unused. The pool path was removed and collection runs in-process (`estimate`, d:1424-1426).
4. **`_init_pose` changes module constants at runtime:** `LZ.TRAY_MIN_VISIBLE` and `LZ.TRAY_MAX_MISFIT` are swapped inside try/finally (d:1330-1335). It works serially, but it is a global side effect; acceptance thresholds as keyword arguments of `localize_tray` would be cleaner.
5. **Fallback yaw is mixed with vision yaw.** A release-point fallback episode keeps the hand heading as the tray yaw: unbounded, not wrapped mod 90 (d:373-383). Sampling then takes a plain, non-circular std over all episodes (sampling.py:109).
   - Measured: yaw std 0.208 rad over all episodes vs 10.2 deg for vision episodes only.
   - Vision yaw reaches 39.5 deg, close to the ±45 deg wrap, so a plain std could jump on new data.
   - The effect is small at inflate 1.2. Wrapping the fallback yaw with `tray_period` would make it consistent.
6. **`release_onset` uses `seg.max()`** (d:216), which is not robust. A grip-overshoot peak right after contact, followed by a carry plateau more than 10% of the range lower, would put the onset early in the carry. The data show no such case:
   - release - contact is at least 32 frames;
   - the release point is inside the rim for 152/153;
   - episode 18 is the opposite case, a late onset.

   A high percentile instead of the max would harden the rule.
7. **Process-wide side effects of `limit_process`.** It renices permanently and caps cv2 in the calling process. It is called from library serial paths (replay_many, sweep, vision_detections, tray_detections) and from test_pool through `single_thread_pool`. So any pytest session that runs test_pool, or a serial path, continues at nice 10 with cv2 ≤ 2 threads. This is acceptable under the ruling ("same caps on serial paths"), but should be noted in the pool.py docstring.
8. **test_pool's assertion is convoluted:** `c == (1, max(NICE, c[1]), "1") and c[1] >= NICE` (d:1531). It means `c[0] == 1 and c[1] >= NICE and c[2] == "1"`; write that directly.
9. **The sim ground-truth test does not require partial views to be accepted.** Only cases 0-3 must be accepted (d:1828). A regression that rejects the partial and border cases (4-6) would pass silently, yet those cases are the robustness the brief asked for. Asserting acceptance for them, or a minimum count, would lock it in.
10. **Little clearance at release.** With the 48 mm rim, `PLACE_RELEASE_H` lets the cube's bottom go about 1 mm above the rim (d:1079-1082). The value is kept because the solves pass, but the margin is below the ±3 mm H uncertainty. Worth revisiting once the tray is measured.
11. **`WORKERS_DEFAULT` uses `os.cpu_count()`** (d:908), not the CPU affinity (`os.sched_getaffinity`). This is irrelevant on this machine.

### Assessment
**Task quality:** Approved

**Reasoning:** Every controller ruling is implemented and verifiable in the diff.
- The square estimated tray is documented with the date, the command and the uncertainty.
- The yaw period follows from the aspect.
- The release onset is fixed.
- The CPU caps and their worker test are in place, and test_real_vision_grounding uses 4 workers.

The grounding diff is confined to tray and release fields; transit_h is the only derived extra. I re-derived the shipped-data claims (153 vision, 152/153 inside the rim, spread p50) from the committed grounding.json. The target_pose_L and release_frame consumers stay correct.

The implementer's MAD 35 mm rule is defensible on this data, but its stated justification is weak, it ignores n, and it is inconsistent with the yaw cap (Minor 1). Making it n-aware would be a cheap hardening. The extra re-grounds broke the "once" ruling but were disclosed and ran safely. The rest are minor clean-ups.

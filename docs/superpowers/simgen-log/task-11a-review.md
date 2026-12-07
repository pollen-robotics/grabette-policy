# Task 11a review (c9d8428..61d7383)

Reviewer inputs: brief, implementer report, code diff (data assets excluded), worktree sources, lerobot 0.6.1 sources
in the worktree venv. Quick checks run by the reviewer (no rendering):
- `pytest` test_pool, test_randomize, test_realism_build, test_cam0_mount, test_realism (2 non-render tests),
  test_writer::test_generate_rejects_workers_out_of_range, test_runner::test_pilot_rotation_jump_plan_fixed,
  test_runner::test_gripper_blocked_fails_episode: **33 passed**.
- Video format, old writer (pilot_v2_eye10_raw) vs streaming writer (pilot_v4_eye10_raw): identical `info.json` video
  info (h264, yuv420p, 30 fps, g 2, crf 30, pyav), mp4 stream h264 / yuv420p / High / time_base 1/15360 / pts step 512
  in both, same stats keys. v4: info.json total_frames 2841 = decoded frames 2841 (no frame dropped).
- Object overhang: 300 seeds, task objects' footprints vs the drawn look's visible `table_rect`: s1 1/239 scenes
  past the edge (by 1 mm), s2 0/61. Not an issue.
Scripts: `scratchpad/t11a_review/{overhang.py, vinfo.py, nframes.py}`.

## Spec compliance

| # | requirement | verdict | note |
|---|---|---|---|
| 1 | build stage (`simgen realism build`, versioned, provenance, hashes, deterministic, large files out of git) | ✅ | index.json version + per-file sha256; look.json provenance (grounding path + sha256, roots, episodes); assets in git 1004 KB stated; cache outside git. Determinism reported (bit-identical table/panorama, tone to 1e-4) and unit-tested on a fixture. Doc nit, see Minor 4. |
| 2 | scene option, procedural kept, task uses new look | ✅ | `textures: from_demos` (table + floor), procedural path unchanged and still tested (test_randomize `_spec()` variant). task.yaml defaults to from_demos. |
| 3 | full-frame fisheye in simgen, rig size + KB8, 0.5 px test, partial faces, (W-1)/2 note | ✅ | fisheye.py, 960x720 = rig.camera(IMG_SIZE); 18 markers incl. >90 deg and seams, max |err| < 0.5 px; strip tiles; docstring note; gripette-sim untouched. |
| 4 | speed profile, ≤ 1.5x | ✅ | 6.98 vs 6.11 s/episode = 1.14x, breakdown before/after given; root cause (PNG round trip) identified. Timing measured before the final set-weight change (stated). |
| 5 | `--workers N`, ≤ WORKERS_DEFAULT, 1 thread, nice 10, own EGL, same episodes/order, test updated, 20-ep measure | ✅ | `run_seeds` ordered, bounded look-ahead, pool terminated on close; spawn pool via `single_thread_pool`; test_pool determinism test + test_writer range test. 1 vs 2 workers: same seeds/order/actions/states; images differ only by GPU raster noise (pre-existing, demonstrated on gripette-sim's renderer too). |
| 6 | closer to real (table extent, tone ±3, colours, session 2, per-session variety) | ✅ (with Important 2) | tone diff +0.8/-1.2/+1.3 on the eye-check set; colours from grounded masks + jitter; session 2 grounded with the existing pipeline; per-session draw weighted by real episodes. s2 far edge x1 = 0.54 is very likely wrong (Important 2). |
| 7 | eye check (10 eps, Task 14 conversion, artefacts) | ✅ | 4 datasets in sim_data, mp4s / contact sheet / real_vs_sim / stats.* present in /tmp/claude-1000/pilot_v4_eye10/. |
| Tests | solve gates 1000 ≥ 18/20, 2000 ≥ 19/20; pool ≥ 156/163 | ❌ | **seed0 1000 = 17/20** (Critical 1). 2000 = 20/20, pool 156/163 ✅. |

## Quality verdict: changes needed

Code is clean, commented, in the existing style; no constraint violation found (protected packages untouched, 1 mm
threshold / predicates / 0.8 replay gate / gates not loosened, worker caps respected). What blocks: the solve gate
(Critical 1, needs a user decision or a fix) and the wrong s2 far edge committed in the assets (Important 2).

## Findings

### Critical

1. **Solve gate seed0 1000 = 17/20 < 18/20 (binding gate), regression caused by this task.**
   `randomize.py:148` now samples distractors inside the look's visible `table_rect` (s1 y0 = -0.23 instead of -0.60),
   which concentrates them near the demo work area; seed 1001 is a new `gripper_blocked` (7.3 cm box on the reach).
   Not loosened, reported honestly, but the task cannot be accepted as done without either the user accepting it (as
   2003 was) or a fix (e.g. a distractor keep-out along the drawn style's hand path / a larger clearance; each needs a
   pool + solve rerun). Note also that the solve seeds are not the same episodes as before (concern 6 of the report),
   so 17/20 vs the earlier result is not a like-for-like comparison.

### Important

2. **s2 asset set: far edge x1 = 0.54 is very likely false and is committed** (`realism/s2/look.json`,
   classifier `realism_build.py:67` `V_CLOTH = 165` absolute). Session 2 is darker, its far cloth falls under the fixed
   V threshold, so "cloth ends" is detected 11 cm short; ~21 % of episodes (44/207 weight) show the room where the real
   table continues. Cheap mitigations: per-session threshold from the seed cloth distribution (the build already
   records `v_cloth_seed_p10_50_90`), or require `demos` edges to agree with a `seen`-not-cloth band that is also
   darker than the seed's p10, else fall back to task.yaml for that side (as s1 does). Rebuild s2 after.
3. **Physical vs visible table split (report concern 2) – check is correct, but a visual inconsistency remains.**
   The penetration check (`runner.py:213-214`) uses the INFINITE table-top plane (top z of `simgen_tabletop`, no xy
   bound), so it was never scoped to the box extent. Keeping the colliding box at task.yaml's extent
   (`scene.py:81-89`, grown to the look's rect if larger) keeps the check meaningful and consistent with the physics:
   it measures what the solver allowed, 1 mm unchanged. Cutting the box would have made the check fail styles whose
   real hand legitimately dipped past the real edge, which is the reason given. Remaining cost: between the visible
   edge and the task.yaml edge the gripper (and any dropped object) rests on an invisible surface; for styles 129/145/
   163-like paths the wrist camera sees the fingers stop 1-4 mm above "nothing" near the edge. Small, but it is a
   real-vs-sim visual discrepancy exactly where the co-training data is meant to look real; at minimum keep it
   documented as a known limitation (it is, in the scene.py comment). No change required for correctness.

### Minor

1. `writer.py:22` `ENCODER_QUEUE_FRAMES = 100_000`: effectively unbounded; fine for drop-avoidance, but every frame is
   copied again into the queue while `rec.images` is still held. With `--workers 2` the parent also holds up to
   workers + 1 pickled records (~0.6-0.8 GB each at 960x720). Worth a one-line note of the expected parent RSS for the
   500-episode run; not a bug. Format identity with LeRobot's PNG path verified (above); only the image stats path
   differs (LeRobot's streaming RunningQuantileStats on downsampled frames vs sampled-frame stats): same keys,
   approximately the same values — downstream conversion recomputes/ignores them.
2. `cli.py:153/159`: the pool is terminated on `results.close()` after N successes, but if `write_dataset` raises
   mid-run the `successes()` generator is not closed explicitly; the pool lingers until GC. A `try/finally:
   results.close()` inside `successes()` would make it deterministic.
3. `task.yaml:51`: lighting randomization narrowed ([0.6, 1.4] / 20 deg → [0.85, 1.15] / 15 deg). It is the
   prototype's approved value, but less lighting DR for a co-training set is a policy choice worth stating to the user
   explicitly (the comment records it).
4. `realism_build.py:35` docstring says index.json records the sha256 "of the input groundings"; index.json only has
   the output files' hashes (the grounding sha256 is in each look.json provenance). Fix the docstring.
5. `realism.py` `load_catalog` / `set_images` / `camera_gain` are `lru_cache`d by path: a rebuild of the assets in a
   long-lived process (e.g. a notebook) serves stale data. Fine for the CLI; mention it in the docstring.
6. Test changes are not weakenings: `test_gripper_blocked_fails_episode` moved 29 → 1001 with the same assertions
   (`max_track_rot_deg > MAX_TRACK_ROT_DEG`, reason `gripper_blocked`), verified passing; style-pool tests only copy
   the new realism/ dir; test_randomize keeps its assertions on a procedural variant of the task (the procedural path
   is still covered); "--workers 2 rejected" replaced by a range test plus a real 1-vs-2-worker determinism test.
   test_pilot_rotation_jump_plan_fixed (seed 3 → episode 76) still passes after the stream change (verified).

## ⚠️ Cannot verify from diff

- Determinism of the full build (two no-cache builds bit-identical) and the tone/colour numbers: report only;
  realism_build needs EGL + real data.
- The 17/20, 20/20, 156/163 and 1- vs 2-worker timings and dataset equality: report only (not rerun, per instructions).
- `real_vs_sim.png` / contact sheet visual quality: not inspected.
- GL context lifetime of `FullFrameFisheye` across many episodes (relies on GC, no explicit `close`); report states
  GPU memory unchanged over the 20-episode runs; a 500-episode run is the real test.

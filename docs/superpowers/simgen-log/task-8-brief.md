### Task 8: Grounding extractor and `ground`

**Files:**
- Create: `grounding.py`
- Modify: `cli.py`
- Test: `tests/test_grounding.py`

**Interfaces:**
- **Produces:**
  - `detect_events(proximal: (N,), fps: int, thr_frac=0.35, debounce_s=0.15) -> Events | Rejection`.
    - The threshold is `min + thr_frac·(max − min)` of the episode's proximal.
    - Grasp is the first sustained upward crossing; release is the last sustained downward crossing after it.
    - Rejections: `"no_grasp"`, `"no_release"`, `"release_before_grasp"`, `"lost_tracking"` (any `is_lost` within ±0.5 s of an event).
  - **Grasp point (amended after Phase 1 user review: demos are FINGERTIP grasps).**
    - Add `frames.fingertip_point_in_oak(proximal_sim: float, distal_sim: float) -> (4,4)` to frames.py.
      - Position: the midpoint of the `thumb_tip` and `finger_tip` sites, relative to `grabette_root`, computed by FK of `grabette_grasp.xml` at the given SIM joint angles.
      - Orientation: identical to `grabette_root`.
      - Cache the model so the call stays cheap.
    - The extractor converts the real angles at the grasp frame to sim angles with the inverse of `writer.sim_grip_to_real`, then calls this function. The object pose is the fingertip-midpoint pose at grasp, and the target pose is the same point at release.
    - `grasp_point_in_oak()` (`gripper_center`) stays for backward compatibility; Task 8b retires its use in skills.
    - Log a cross-check against the Gripette `thumb_tip`/`finger_tip` in `openarm_gripette_model`. If the two disagree by more than 5 mm, warn loudly: per the design, the operator decides.
  - **Grasp-style statistics per kept episode** (amended), all expressed in L:
    - `grasp_R_L (3,3)`: the `oak_l` orientation at the grasp frame.
    - `grasp_tilt_deg`: the angle between the oak_l optical axis (+z) and −n, the straight-down direction.
    - `grasp_q_real (2,)`: the median proximal/distal over the hold window `[grasp + 0.2 s, release − 0.2 s]`, in the real convention.
    - `approach_dir_L (3,)`: the unit direction of fingertip-midpoint motion over the 0.3 s before grasp.
    - `pregrasp_dist`: the fingertip-midpoint distance to the object at grasp − 0.5 s.
    - The summary prints p10/p50/p90 of tilt and of each `grasp_q_real` channel.
  - `frame0_planes(raw_repo: str, episode_ids, cache_dir) -> dict[int, (n, h0)]`:
    - Reads existing `*_planes.json` from `/home/steve/grabette-work/put_red_cube_green_box/pipeline/` when the format matches. Inspect one first.
    - Otherwise fits with `openarm_gripette_simu.retarget.depth_to_points` and `fit_table_plane` on `dcam_depth.mkv`, the same way `examples/convert_to_jointspace.py::table_planes` does. Import that function if it can be imported without side effects; otherwise reproduce its ~20 lines.
    - **Episode mapping:** the clean dataset has 177 episodes and the raw one 180. Recover the clean→raw episode mapping the same way `convert_to_jointspace.py` does with `--orig_root`.
  - `Grounding` dataclass, with `to_json(path)` and `from_json(path)`. Per episode:
    - `start_T_L`, `object_pose_L (x,y,yaw)`, `target_pose_L (x,y,yaw)`, `table_h0`;
    - style samples: approach direction, pregrasp distance, lift height, transit height, phase durations.
    - It also records the list of excluded episodes with their reasons.
  - `extract_grounding(clean_root: Path, raw_repo: str, cache_dir: Path) -> Grounding`.
  - `simgen ground CLEAN_ROOT --raw-repo R --out grounding.json`. Prints a summary: counts, and p10/p50/p90 of each distribution. Exit code 1 if fewer than 80% of episodes are kept.

**Steps:**
- [ ] **Step 1: Failing tests.**
  - `test_events_simple`: a synthetic proximal step, 0 → 1.2 at t=2 s and back to 0 at t=5 s, gives grasp ≈ 2 s and release ≈ 5 s, ±1 frame.
  - `test_events_regrasp`: two grasps → first grasp, last release.
  - `test_events_no_grasp`: a flat signal → `Rejection("no_grasp")`.
  - `test_release_before_grasp`.
  - `test_real_grounding` (skip if the data is absent):
    - ≥80% of the 177 episodes are kept;
    - median `table_h0` ∈ [0.10, 0.40] m;
    - median distance from cube to tray ∈ [0.15, 0.45] m. The hand-made scene notes give 324 mm (p10–p90 223–408).
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests. Expected: PASS. Run `simgen ground` on the red-cube data and save `tasks/red_cube_green_tray/grounding.json` (commit it, since it is small). Paste the summary into the commit message.
- [ ] **Step 5:** Commit `feat(simgen): grounding extractor (events, grasp point, table plane, distributions)`.


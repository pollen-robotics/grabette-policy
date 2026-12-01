# Task 10g report: ease the warped phases in and out of rest

Status: **DONE_WITH_CONCERNS** (all gates pass; concerns at the end).

Commit: `e0509f1` "feat(simgen): ease warped phase ends in and out of rest" on feat/simgen (base 1273c4f). Not pushed.

## What was built
- **skills.py**
  - `_eased(T0, d, off, W, ease_in, ease_out)` retimes a warped phase and leaves its path unchanged.
    - Let u be the old phase time and tau the new one. The path P(u) is the lerp + slerp between samples, as Plan.sample interpolates. The new plan visits P(h(tau)).
    - Eased start window: h(tau) = 2U g(tau / 2U), with g(s) = s^3 - s^4/2.
      - At the boundary: h(0) = 0 and h'(0) = 0, so linear and angular speed are both 0.
      - At the inner end: h(2U) = U, h'(2U) = 1 and h''(2U) = 0. Velocity is continuous there (C1), and so is acceleration.
      - h' = 3s^2 - 2s^3, so the speed rises as a smoothstep with no overshoot.
    - The end window is the mirror image.
    - U is the plan time of EASE_S = 0.2 s of demo time. If the phase is shorter than 0.4 s of demo time, w = half the phase.
    - Old samples are kept with their exact poses. Inside the windows a waypoint on the path is added every EASE_DT = 0.01 s. Their times are found with brentq on g.
    - **Duration bound:** each eased end adds exactly its window's old plan time, U = EASE_S × the local plan/demo rate. Rates are 1 for the retreat and the length-ratio scale for the reach and carry.
  - Which ends are eased: reach end, carry start, carry end, retreat start, retreat end.
    - The reach start is not eased: its p50 step is 0.014 m/s, under the brief's 0.02 threshold.
    - The retreat end is eased (p50 0.030).
    - Fallback A is untouched.
  - Easing is applied in `pick` / `place`. `_reach_warp` / `_carry_warp` still return the path at one sample per demo frame.
  - **M1:** `GRIP_HOLD_S` = 0.1 s still hold after the squeeze, before the lift. The pool stayed at 156/163 and the solve gates did not change, so no measurable harm.
  - **M5:** the garbled module-doc sentence is rewritten. The doc now also covers the ease and the hold.
  - **M6:** the comment now says reach rotation p95 30 deg. Re-measured with 400 mixed draws, thresholds open: 30.4 deg.
  - **M7:** `_fallback_reason()` is the one criterion, used by both warps.
- **style_pool.py (M5):** the demo_paths docstring and the provenance f-string are re-wrapped. The text is identical.
- **sampling.py (M11):** removed the dead `"t_liftoff" in p` branch. `demo_paths` always writes `t_liftoff`.
- **grounding.py (M11):** `load_grounding` warns when the pool has episodes but no demo paths. Python's default warning filter shows it once per call site.
- **Tests**
  - `no_ease` fixture: the three Task 10f per-sample warp tests now check the warp itself.
  - `test_ease_constant_speed_phase`, `test_ease_one_end_and_short_phase`, `test_warped_plan_starts_and_stops_at_rest`.
  - The close-order test now checks the hold.
  - M10: `t_liftoff` is among the samples and ordered between contact and release.
  - New `test_pool_without_demo_paths_warns`.
  - The solve marker comment in test_sampling.py is updated with the true numbers.

## Results
- **Unit tests** (synthetic constant-speed phase, 0.2 m/s and 30 deg/s, rate 1.25):
  - Boundary speed is under 1 mm/s and under 0.1 deg/s at both ends.
  - At the windows' inner ends the plan speed matches V / rate within 2%.
  - Every old sample is kept exactly, and every new pose lies on the lerp + slerp path within 1e-9.
  - Duration grows by exactly 2 × EASE_S × rate.
  - Short phase (0.3 s): the windows shrink to 0.15 s each.
  - Only the start eased: the end keeps the old speed and the duration grows by EASE_S × rate.
- **Full suite**, run once at the end, sequentially, nice 10, EGL checked: **207 passed, 2 xfailed** (the pre-existing strict ones), 956 s.
- **Pool regenerated:** **156/163** (low distal 31/34), 1.8 MB. Not 5/5: 3 (3/5), 4 (2/5), 36 (4/5); 12, 25, 49, 56 (0/5).
- **Solve**, once each, sequentially:
  - **1000: 18/20.** 1002 and 1017 fail with table_penetration of 13.3 / 15.8 mm at frame 0, the known start-pose cases.
  - **2000: 20/20.**
  - Max penetration in successful episodes: 0.36 / 0.15 mm.

### Boundary jumps (plan speed on the segment at the boundary, 100 mixed draws, before = Task 10f timing)
| Boundary | before lin p10/p50/p90 (m/s) | before ang p50/p90 (deg/s) | after lin p50/p90/max (mm/s) | after ang p50/max (deg/s) |
|---|---|---|---|---|
| reach start (not eased) | 0.006/0.014/0.028 | 3.8/14.8 | 14.2/28.2/53.4 (unchanged) | 3.8/22.0 |
| reach end | 0.012/0.046/0.121 | 23.2/57.0 | 0.028/0.072/0.109 | 0.013/0.059 |
| carry start | 0.012/0.031/0.140 | 14.9/35.6 | 0.020/0.092/0.221 | 0.009/0.039 |
| carry end | 0.021/0.052/0.098 | 21.2/35.7 | 0.032/0.063/0.140 | 0.013/0.039 |
| retreat start | 0.020/0.052/0.135 | 25.7/51.4 | 0.032/0.083/0.201 | 0.016/0.052 |
| retreat end | 0.017/0.030/0.064 | 9.7/23.9 | 0.019/0.040/0.129 | 0.006/0.022 |

Script: scratchpad `t10g/boundaries.py`. It spies `_eased`; "before" is a passthrough.

### Mixed-draw stats (100 draws, sim vs demo; `t10g/mixed_stats.py`, carry start moved past the hold)
- **Peak linear speed ratio p50:** reach 1.01, carry 1.00. **Peak angular:** 1.01 / 0.99.
- **Bell correlation:**
  - Reach: 0.70 vs demo 0.87 (Task 10f: 0.79).
  - Carry: 0.86 vs demo 0.84 (Task 10f: 0.78).
- **Bulge:** reach 0.17 vs 0.16, carry 0.24 vs 0.25. **Carry rotation:** 39 vs 43 deg.
- **Carry first-step speed:** p50 0.00 m/s (Task 10f: 0.03).
- **Fallback rate:** reach 13%, carry 9%.
- **Still time at the grasp:** p50 **1.75 s** (Task 10f: 1.65 s). The +0.1 s is the M1 hold.
- **Episode (plan) duration:** p50 **10.23 s**.
  - Easing adds p10/p50/p90 0.76 / 1.00 / 1.07 s on the same draws (9.31 → 10.23 s, with the hold in both).
  - The hold adds another 0.1 s.
  - Total vs Task 10f: about **+1.1 s p50** (+12%).

## Artefacts (/tmp/claude-1000/simgen_demo_v8/)
- `seed0.mp4`, `seed1.mp4`, `seed2.mp4`: all three succeed (styles 50, 68, 75).
- `contact_sheet.png`.
- `profile_compare.png`. Its 4th row is a carry-start zoom with the sim aligned at its carry start and the demo at its lift-off: smoothed curves plus the raw 5 ms plan speed. The sim now rises from 0 and lags the demo's rise by about 0.1–0.2 s (the ease window), then overlays it.
- Scripts are in the scratchpad `t10g/` folder:
  - `demo_video.py`: unchanged copy.
  - `profile_compare.py`: 4th row added. Run it with `uv run --with matplotlib`.
  - `mixed_stats.py`: hold-aware, prints the duration.
  - `boundaries.py`, `solve.py`, `corrections.py`, `pool_prov.py`.

## Concerns
1. **Duration +1.1 s p50 (+12%).** Each eased window takes twice its old time (C2 quartic map). A cubic map with h''(0) ≠ 0 would cost half as much (+0.5 × U per end), but the acceleration would then step at the boundary. Say if you prefer that trade.
2. **Reach bell correlation fell from 0.79 to 0.70.** The eased reach end adds a slow tail to the speed profile, which the symmetric-bell metric penalises. The carry bell went up.
3. **The reach start is not eased**, per the brief's rule: p50 0.014 m/s is under the 0.02 threshold. But its p90 is 0.028 m/s and its angular p90 is 15 deg/s. Easing it is a one-flag change in `pick` (ease_in=True), costing about +0.2 s.

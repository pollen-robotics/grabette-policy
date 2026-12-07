# Real-demo motion statistics (red cube -> green tray)

Source: `grounding.json` of `grabette_simgen/tasks/red_cube_green_tray` (163 kept episodes, 14 excluded; 153 with vision-localized tray, 10 release-point tray). Poses via `root_poses_L` + `replay._clean` (same as `style_pool.reach_profiles`), 30 fps. Units: `grabette-14aafbf5` (53 eps), `grabette-35ed8c08` (110 eps). Script: `/tmp/claude-1000/motion_stats/stats.py`; raw table: `/tmp/claude-1000/motion_stats/out.txt`. Values are p10 / p50 / p90.

Definitions: hand position = root (scene-root pose in L) unless marked fingertip (grasp point at grasp-frame angles, default rig scene). Heading = optical axis (root z column) projected on the table plane (never degenerate: contact tilt from vertical is 49/55/60 deg). Reach = motion onset (`motion_onset`, idle excluded) -> contact frame; carry = contact -> release frame (`release_frame`). Speed smoothed with a 0.1 s moving average; speed maxima = scipy `find_peaks` with prominence >= 10% of peak. Angles are absolute values unless noted.

## 1. Turning toward the goal (|angle| heading vs direction to goal, deg)

| Quantity | ALL | unit 14aa (n=53) | unit 35ed (n=110) |
|---|---|---|---|
| Reach, hand->cube, start | 8 / 28 / 45 | 3 / 19 / 34 | 13 / 31 / 50 |
| Reach, 50% | 4 / 16 / 30 | 4 / 14 / 25 | 6 / 17 / 31 |
| Reach, contact | 20 / 36 / 51 | 13 / 32 / 51 | 23 / 38 / 50 |
| Carry, hand->tray, contact | 18 / 81 / 132 | 35 / 87 / 123 | 14 / 78 / 135 |
| Carry, 50% | 4 / 29 / 64 | 12 / 34 / 55 | 4 / 27 / 65 |
| Carry, release | 50 / 61 / 70 | 50 / 58 / 68 | 51 / 61 / 71 |
| Carry |yaw change| | 9 / 36 / 67 | 13 / 36 / 61 | 8 / 35 / 67 |
| Carry total rotation (geodesic) | 20 / 44 / 79 | 22 / 47 / 73 | 18 / 42 / 80 |

Fingertip-point variant (ALL): reach start 13 / 39 / 68, 50% 6 / 27 / 44; carry contact 33 / 93 / 136, 50% 24 / 65 / 100.

Notes: the heading is the camera axis, which is tilted ~55 deg off vertical, and the root sits behind the fingertip, so the "error" at contact/release does not go to 0 even for a perfectly aimed hand (root-to-goal direction is the pose offset, not the aim). The meaningful signal is the evolution: reach error shrinks from ~28 to ~16 deg at mid-reach (hand aligns), then grows again to ~36 at contact (offset geometry). In the carry the hand does NOT face the tray at pick-up (median 81 deg root, 93 deg fingertip) and does not turn to face it on arrival; the net yaw change is a modest 36 deg median (p90 67), total rotation 44 deg.

## 2. Path shape (max deviation from the start-end chord / path length)

| Quantity | ALL | 14aa | 35ed |
|---|---|---|---|
| Reach dev/len | 0.09 / 0.14 / 0.21 | 0.09 / 0.14 / 0.21 | 0.09 / 0.15 / 0.21 |
| Carry dev/len | 0.19 / 0.24 / 0.31 | 0.20 / 0.26 / 0.32 | 0.19 / 0.23 / 0.30 |
| Carry peak height over chord (m) | 0.07 / 0.09 / 0.12 | 0.07 / 0.10 / 0.13 | 0.07 / 0.09 / 0.11 |
| Reach path length (m) | 0.18 / 0.24 / 0.30 | 0.22 / 0.25 / 0.31 | 0.18 / 0.24 / 0.30 |
| Carry path length (m) | 0.29 / 0.43 / 0.50 | 0.35 / 0.43 / 0.53 | 0.29 / 0.43 / 0.49 |
| Reach duration (s) | 1.17 / 1.60 / 2.13 | 1.44 / 1.80 / 2.27 | 1.10 / 1.53 / 1.97 |
| Carry duration (s) | 1.37 / 1.70 / 2.23 | 1.70 / 2.00 / 2.68 | 1.26 / 1.58 / 1.94 |

The carry is a clear arc (lift ~9 cm over the chord, ~24% of path length lateral/vertical bulge); the reach is a mildly curved path (14%).

## 3. Smoothness

| Quantity | ALL | 14aa | 35ed |
|---|---|---|---|
| Reach corr with min-jerk bell | 0.48 / 0.86 / 0.96 | 0.60 / 0.87 / 0.96 | 0.48 / 0.86 / 0.96 |
| Carry corr with min-jerk bell | 0.64 / 0.90 / 0.98 | 0.32 / 0.85 / 0.95 | 0.73 / 0.93 / 0.98 |
| Reach # speed maxima | 1 / 1 / 2 | 1 / 1 / 2 | 1 / 1 / 2 |
| Carry # speed maxima | 1 / 1 / 2 | 1 / 1 / 2 | 1 / 1 / 1 |
| Reach peak/mean speed | 1.56 / 1.82 / 2.19 | 1.56 / 1.78 / 2.06 | 1.56 / 1.82 / 2.21 |
| Carry peak/mean speed | 1.75 / 2.01 / 2.36 | 1.72 / 1.96 / 2.35 | 1.81 / 2.02 / 2.37 |

Single-peaked, near-bell profiles; peak/mean ~1.8-2.0 vs 1.875 for min-jerk. Reaches are less bell-like (the push/approach into contact plus a possible second peak).

## 4. Finger closing vs push

| Quantity | ALL | 14aa | 35ed |
|---|---|---|---|
| Closing onset -> contact (s) | 0.37 / 0.77 / 1.19 | 0.53 / 0.87 / 1.20 | 0.36 / 0.67 / 1.17 |
| Hand distance to its contact position at onset (mm) | 30 / 98 / 159 | 32 / 105 / 154 | 31 / 94 / 160 |

Onset = `grip_onset_frame` (`closing_onset`, within 5% of the proximal range of open). The fingers start closing ~0.8 s and ~10 cm before the hand arrives: closing is concurrent with the final approach, not a stop-then-close.

## 5. Release pose relative to the tray (153 vision episodes)

Tray frame: origin at the tray centre, x along tray yaw. Hand = root.

| Quantity | ALL | 14aa | 35ed |
|---|---|---|---|
| x (m) | -0.07 / -0.05 / -0.02 | -0.06 / -0.04 / -0.03 | -0.07 / -0.05 / -0.02 |
| y (m) | 0.02 / 0.04 / 0.06 | 0.02 / 0.04 / 0.05 | 0.02 / 0.04 / 0.06 |
| xy distance from centre (m) | 0.05 / 0.06 / 0.08 | 0.05 / 0.06 / 0.07 | 0.05 / 0.06 / 0.08 |
| hand z above table (m) | 0.10 / 0.11 / 0.13 | 0.10 / 0.11 / 0.13 | 0.10 / 0.11 / 0.13 |
| hand yaw - tray yaw, mod 90, signed (deg) | -14 / +19 / +34 | +2 / +20 / +35 | -16 / +17 / +33 |
| same, absolute (deg) | 5 / 20 / 35 | 4 / 20 / 35 | 5 / 20 / 35 |

## Interpretation

- **Warping demo paths.** Real carry is an arc with consistent shape (bulge ~24% of length, ~9 cm lift, single bell-ish speed peak, ~1.7 s), and the reach is a flat single-peak path. A MimicGen-style warp (affine map of the demo path from its own start/contact/release poses to new ones) preserves these naturally if the chord length stays near the demo range (reach 18-30 cm, carry 29-50 cm); the lift/bulge should be scaled with chord length (dev/len), and a fixed-height bulge would be wrong for short chords. Time should be rescaled with path length (speed profile peak/mean ~1.9 is stable), not kept constant.
- **Orientation.** Rotation along the carry is modest (44 deg median total, 36 deg yaw) and the hand does not face the tray: orient by interpolating start and end orientations (slerp with the demo's own profile) rather than a look-at-goal controller. Rotation scales with where the new tray/cube is, so the warped end orientation must come from the release rule below.
- **Finger timing.** Closing starts ~0.8 s / ~10 cm before contact, so the gripper-closing trigger should be tied to the approach phase (distance/time to contact), not to arrival; warping must keep the demo's finger trajectory time-locked to the last ~10 cm of the reach.
- **Release pose.** The hand releases at a very consistent offset from the tray centre in the tray frame: root at (-0.05, +0.04) m, ~6 cm from centre (p10-p90 5-8 cm), z ~0.11 m. The offset is systematic (the root is behind the fingertip), so release should be sampled as that offset in the tray frame, not centred on the tray. Hand yaw relative to the (square) tray is not aligned: median +19 deg mod 90, p10-p90 -14..+34, i.e. operators do not square the gripper to the tray; sample yaw offset from that distribution (mean ~+19, sd ~20 deg) in the tray frame, with the 90-deg ambiguity folded in.
- **Caveats.** Hand = root pose (fingertip variant given for headings only); heading error at contact/release is dominated by the camera-tilt/root-offset geometry. The 10 release-point episodes are excluded from carry-goal and release-pose stats. Per-unit differences are small except duration (unit 14aa ~25% slower in the carry: 2.0 vs 1.58 s) and carry-bell fit (0.85 vs 0.93).

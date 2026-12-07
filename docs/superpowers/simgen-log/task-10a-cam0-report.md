# Task 10a-cam0 report: cam0 mount per unit + finger angle check (measurement only)

Status: DONE_WITH_CONCERNS. No code changes and no commits. The scripts are in the session scratchpad as
`/tmp/claude-1000/-home-steve-Project-Repo-GRABETTE-GRABETTE-RELEASE-grabette-policy/0db017e9-aa29-4c3e-9db8-83e5a8065391/scratchpad/c0_*.py`
(data in `.../scratchpad/c0data/`). The outputs are in `/tmp/claude-1000/cam0_mount/`: `results.txt`, `results.json`,
`overlay_<unit>.png`, `persistent_edges.png`, `real_vs_real.png` and `finger_check.png`.

Convention: rotations are rotation vectors in degrees, in the nominal (URDF) cam0 optical frame (x right, y down,
z forward). The true camera is the nominal camera rotated by R: `R_root_opt_true = R_root_opt_nom @ R`. To apply R in
MuJoCo, set `cam_quat = quat(R_body_mjcam0 @ F @ R @ F)` with `F = diag(1,-1,-1)` (see `c0_common.SimCam.set_mount`).
Pixel values are at 960x720. The sim renders the `gripette_cam` of the rig's floating scene, the camera that
`sim.render_camera` uses.

## Method
- **Real evidence (requirement 1).** For each frame (every 2nd frame) I ran Canny with a 3x3 dilation. A pixel counts
  as visible unless the sim fingers at that frame's recorded angles, dilated by 41 px, cover it. Persistent edges are
  pixels whose edge fraction over visible frames is at least 0.5.
  - Inputs: 20 episodes per red-cube unit, spread over each unit's grounded episodes. For 6867809a, both ChArUco
    `raw_video.mp4` clips (1296x972, the same size as the calibration, resized to 960x720).
  - The image circle is the cone theta < 86 deg. The brightest-over-episodes frame goes black at 88-92 deg on all
    three units. A brightness threshold would wrongly mask the black arc of the gripper body.
  - Output: `persistent_edges.png`.
- **Sim (requirement 2).** I rendered segmentation and depth through the rig's KB8 model (as in
  `localize._occlusion_mask`) and took the inner outline of the gripper body (fingers hidden).
  - Each edge pixel is lifted to 3D with the depth render. For a candidate mount, the points are reprojected with KB8
    instead of re-rendering. This is exact for a pure rotation.
  - I checked the reprojection against re-renders with edited `cam_quat`/`cam_pos`: p50 0 px for rotations and
    translation alike.
- **Fit.** Cost is the mean truncated (15 px) distance transform from the sim points to the real persistent edges.
  Search: a 1-degree grid over +-8 deg, then Nelder-Mead from the 6 best nodes. I record the distinct local minima.
- **Real vs real.** A pure camera rotation warps the image by rotating pixel rays, independent of depth. So the
  relative mount between two units can be measured from their real persistent edges alone, with no sim geometry
  involved. I used a symmetric chamfer.

## Mount results
The first fit used the full body outline (`c0_fit.py`, kept as `superseded_full_outline_fit` in results.json). It was
dominated by outline parts with no real counterpart: the bottom-left white housing and the segments next to the
fingers. It left 4-8 px of residual and had several near-equal minima, so I do not use it.

The fit I use (`c0_fit2.py`) keeps only sim body edges within r < 400 px of the principal point. That is the region
where the two red-cube units' real edges agree to about 1 px after a pure rotation.

| unit | rot_deg (cam frame) | chamfer before -> after (median) | per-episode (5) |
|---|---|---|---|
| 14aafbf5 | [-0.47, -2.07, -0.75] | 4.07 -> 0.20 px (3.6 -> 0.0) | 4/5 within 0.1 deg; ep14 in an alternate basin [0.38, 4.83, 3.60] |
| 35ed8c08 | [-3.62, -0.49, -1.53] | 6.23 -> 0.59 px (5.4 -> 0.1) | 2/5 agree (ep90, ep176); ep60/142 [-0.9, -3.2, -5.1], ep119 [-2.9, 5.4, 1.9] |
| 6867809a | [2.07, 0.03, 0.00] | 9.19 -> 2.57 px (9.8 -> 0.0) | both clips agree within 0.1 deg |

**Real vs real, 35ed8c08 relative to 14aafbf5: [-3.54, 1.99, -0.21] deg.** This is the most solid number in the
report.
- Total rotation 4.1 deg; the mean edge shift is 21 px, matching the "20-30 px" seen in the evidence image.
- Symmetric cost 9.24 -> 3.82 px, with a unique minimum.
- Each of 5 episodes of 35ed8c08 fit against the 14aafbf5 aggregate gives rx -3.40..-3.67, ry 1.47..2.29,
  rz -0.79..0.33. The same-unit noise floor is 0.2-1.6 px.
- Cross-check: the 14aafbf5 sim fit composed with this relative rotation gives [-3.99, -0.06, -1.03]. That is within
  0.6 deg of the direct 35ed8c08 sim fit.

The sim fits run along a weak direction: ry and rz trade off. The body edges cover only the lower part of the image,
which explains the alternate basins in the per-episode fits. The real-vs-real fit uses more edges and has no such
ambiguity.

**6867809a (sanity unit).**
- Sim fit [2.07, 0.03, 0.0]. Real vs real relative to 14aafbf5: [2.19, 3.55, 2.04], with an alternate minimum
  [2.74, 1.73, 0]. The two clips disagree on that relative fit.
- This unit's image shows a different body: an exposed PCB and screws are in view, and the ChArUco scene adds strong
  background clutter. It is a weak reference for the red-cube units.
- The hand-eye result (rpi relative to dcam per the URDF, in the rpi frame) is [1.17, 0.25, 1.03] deg. Its reference
  is the dcam, not the gripper body, so it is not directly comparable. rx has the same sign and a similar magnitude
  (1.2 vs 2.1); rz does not agree.

**Translation is not identifiable.** 6-DoF fits wander to 9-27 mm of translation while the rotations jump (Jacobian
condition number 13-19). A pure rotation explains the 35ed8c08-vs-14aafbf5 difference to about 1 px in the region
that is well observed.

**Rotation vs intrinsics.** A mount rotation explains the mismatch. I found no evidence of an intrinsics error:
- After the rotation, the radial residual is about 0 for r < 400 px.
- The outer residual comes from edges with no counterpart, not from a smooth radial trend.
- Focal-scale fits are inconsistent: 0.93, 1.02 and 0.71 on the full outline. In the real-vs-real fit, 0.957 gains
  only 5 % of cost and shifts the rotation, so it is absorbed by the rotation.
- Caveat: all three units ship the same vendored intrinsics file, so per-unit intrinsics were never calibrated. The
  6867809a ChArUco clips could calibrate that unit's intrinsics if needed.

## Fingers (requirement 3, revised by the user)
Recorded extremes over all kept episodes (rad):

| unit | proximal min / p1 / p99 / max | distal min / p1 / p99 / max |
|---|---|---|
| 14aafbf5 (53 eps) | 0.176 / 0.312 / 1.490 / 1.526 | -0.005 / -0.005 / 0.888 / 0.974 |
| 35ed8c08 (110 eps) | 0.074 / 0.249 / 1.543 / 1.559 | -0.001 / 0.001 / 0.934 / 1.299 |

Operators rarely open fully, so a proximal minimum above 0 is expected and is not a zero offset. Downstream code must
accept that the open angle varies per operator.

**How the check works.**
- A static run is at least 10 frames during which both recorded angles stay within 0.02 rad of the run's start.
- Real evidence: edges persistent within the run, minus the body outline.
- I rendered the sim fingers at the RECORDED angle with each unit's corrected mount. I then did a 1-D search on
  proximal (distal at its recorded value), followed by a 1-D search on distal.
- I used 40 episodes per unit, spread over the recorded range. `finger_check.png` shows magenta = sim at the recorded
  angle and yellow = best image fit.

**Image-fit minus recorded angle** (runs with chamfer < 7 px):
- **35ed8c08 (76 runs):** proximal p50 -0.04 rad (IQR -0.05..-0.03), flat from 0.25 to 1.55 rad; distal p50 +0.02.
  This is a small but consistent offset of about 2 deg.
- **14aafbf5 (207 runs):** proximal p50 -0.03; distal p50 +0.02.
  - At recorded 0.9-1.3 rad: -0.015. Above 1.3 rad: -0.002.
  - Below 0.9 rad the results split in two: most runs sit near 0, and a cluster sits at about -0.17. This is not a
    constant offset. It is probably edge ambiguity (finger edge vs shadow or background on near-static runs), but I
    have not resolved it.

Conclusion: no per-unit offset larger than about 0.04 rad. The same recorded angle gives the same physical finger
position on both red-cube units to within about 2 deg. The rendered sim fingers at the recorded angle match the
image on most well-observed runs.

**6867809a.** The raw ChArUco `angle_data.json` columns look swapped relative to [proximal, distal]:
- The image-fit proximal matches the recorded column 1 to within 0.011 rad (p50).
- It differs from column 0 by 0.456 rad.
- This concerns the raw data's column order, not the hardware. The clean red-cube data is not affected.

I did not estimate the finger lag (optional). It was dropped with the change to requirement 3.

## Concerns
1. The absolute sim mount fit is weakly constrained (ry/rz trade-off; alternate basins on 1/5 and 3/5 episodes). The
   robust quantity is the relative rotation 35ed8c08 vs 14aafbf5, [-3.54, 1.99, -0.21]. The aggregate sim fits agree
   with it to within 0.6 deg.
2. The sim gripper body does not match the real one everywhere (bottom-left housing, segments next to the fingers).
   That is why only edges within r < 400 px are used. This could also be a model geometry issue, not a mount issue.
3. 6867809a has a visibly different body (PCB in view), so it is a weak sanity reference.
4. All units share one intrinsics calibration.
5. The 14aafbf5 finger result is bimodal below 0.9 rad (unresolved).
6. The ChArUco angle columns look swapped.

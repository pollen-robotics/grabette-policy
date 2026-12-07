# Gap check: localize (A) 10.1 mm vs replay hold_err_grasp (B) 27 mm

Measurement only. No change to the worktree (HEAD e09214e), no commits. Scripts and outputs are in
`/tmp/claude-1000/gap_check/`: kin_stats.py/.csv, geom_probe.py, image_check.py/.csv, ray_check.py/.csv,
pad_check.py/.csv, pad_by_outcome.py, render_sheet.py, contact_sheet.png, contact_zoom_kc.png.
The data covers the 162 vision episodes of the current grounding (53 from 14aafbf5, 109 from 35ed8c08).

## Verdict
The gap comes from the definitions, not from a placement or frame bug. The two numbers use different
gripper points at the same pose:
- (A) uses the fingertip midpoint at the grasp-frame angles. At that frame the jaw is still 64 mm open.
- (B) uses the midpoint at the hold angles, where the jaw is 25 mm. The thumb is fixed, so as the finger
  closes the midpoint moves 20 mm toward the thumb (root frame: x +15.5, z +11.3 mm, p50).

(B) also evaluates that hold point at the grasp frame g. Contact happens 8.5 frames (0.28 s) later, and in
that time the real hand still descends about 10 mm and moves about 18 mm. Physics adds only about 2 mm.

The two definitions agree when both use the contact frame. The true residual is then small on 14aafbf5
and about 6 mm on 35ed8c08, along the jaw axis.

## 1. What each number measures
| | (A) localize check (grounding summary) | (B) `hold_err_grasp_mm` (replay.py) |
|---|---|---|
| cube point | vision centre xy (box footprint ∩ top-plane lift, so the centre xy) | sim cube `xipos`, the 3-D centre (z = 12.5 mm), after physics up to frame g |
| gripper point | fingertip midpoint (thumb_tip, finger_tip sites) at the **grasp-frame** angles a[g] (35 % threshold crossing, jaw about 64 mm) = `object_pose_fingertip_L` | fingertip midpoint at **grasp_q_real** (median over the hold window, jaw about 25 mm) |
| pose / time | real root T_L[g], pose clock | **sim** root (physics, mocap weld) at frame g |
| dims | 2-D (xy) | 3-D |
| cam0 dt | applied to the vision images (k ↔ pose k + 1.8 frames); does not affect the reference point | not involved |

Checks:
- My recomputed Fg matches the grounding's `object_pose_fingertip_L` to 0.0 mm.
- A_xy p50 is 7.0 / 10.8 / 10.1 mm (14aafbf5 / 35ed8c08 / all). This reproduces the 10a-mount numbers.
- The replay spawns the sim cube at the vision xy exactly. Body origin is at z = 0, centre at 12.5 mm.
  No placement bug.

## 2. Same episodes, a common definition
p50 values (p10 / p90 are in the CSVs). "fwd/left/up" is the heading frame at g; "rx" is the root jaw axis.

| quantity | 14aafbf5 | 35ed8c08 | all |
|---|---|---|---|
| (A) \|V − Fg\| xy | 7.0 | 10.8 | 10.1 |
| Fg → Fh, same pose (midpoint shift from closing) | 17.6 | 21.3 | 20.0 |
| (B) kinematic: \|V3 − Fh(T_L[g])\| 3-D | 21.5 | 26.5 | 24.5 |
| (B) CSV (physics) | 22.3 | 29.7 | 26.8 |
| CSV − kinematic (weld lag + cube nudge) | +1.7 | +2.2 | |
| contact frame kc − g (frames) | 10 | 8 | 8.5 |
| hand drop g → kc (mm) | −10.8 | −10.2 | −10.3 |
| C = \|V − Fh(T_L[kc])\| xy / 3-D | 6.4 / 16.7 | 12.1 / 15.9 | 10.8 / 16.2 |
| C up (cube centre above the tip midpoint) | +13.7 | +8.3 | +9.7 |
| C left / rx | −3.0 / +8.2 | −11.1 / +13.8 | −9.5 / +12.4 |

kc is the first frame at or after g where proximal ≥ q_hold − 5 % of the proximal range.

Reading the table:
- (B) is roughly (A) plus the 20 mm closing shift of the midpoint, evaluated at a pose that is still
  descending. Physics adds about 2 mm.
- At the contact frame, the 3-D residual is about 16 mm. About 10 mm of that is z: the tip sites sit about
  3 mm above the table while the cube centre is at 12.5 mm. The tips pinch the cube low, so this part is
  definitional too.
- Successes and failures have the same (B) because the 20 mm definitional term dominates it. This explains
  "27 mm for successes and failures alike".

## 3. Kinematic replay at the contact frame (exact real pose and real finger angles, no physics)
**Pad signed distances** (`mj_geomDistance`, cube at the vision pose vs the soft-tip collision hulls;
negative = penetration). If the vision pose were exact, both pads would be about 0:

| device | d_thumb | d_finger | lateral = (d_th − d_fi)/2 | jaw sum |
|---|---|---|---|---|
| 14aafbf5 | +0.5 | −2.3 | **+1.5** (IQR about ±3.5) | −2.8 |
| 35ed8c08 | +3.4 | −9.1 | **+6.2** (p10 1.1, p90 10.9) | −5.3 |
| same, at frame g with the hold angles (what grasp_T_obj gives) | +16.4 | −11.5 | +13.9 | |

Positive lateral means the vision cube sits toward the finger, so it would have to move that far toward
the thumb to be centred.

**Real image at kc.** I lifted the red blob centroid (occlusion not rejected) to z = 12.5 mm:
- It is 8.8 mm (p50) from V; at the last vision frame, the same method gives 5.0 mm. The real cube does
  not move noticeably before contact: kv→kc p50 −1.5 fwd / −0.3 left.
- It is 11.3 mm from the hold point Fc (left −7.0 / −9.5 for 14aafbf5 / 35ed8c08).

So the image and the vision pose agree with each other. Both disagree with the sim hold point by the same
lateral offset.

**Along vs across the camera ray** (ray_check). The rays are steep (71° below horizontal). The across-ray
component of V − Fc is 9.1 mm (14aafbf5) and 14.1 mm (35ed8c08). Sliding V along its ray to match Fc in xy
would need cube heights of 30 to 37 mm. A table-plane or depth error therefore cannot explain the lateral
part.

**Contact sheet** (contact_sheet.png; gripper zoom at kc in contact_zoom_kc.png; episodes 0, 4, 35, 18 from
14aafbf5 and 130, 160 from 35ed8c08):
- The gripper body overlays the real one.
- In every real frame, the cube sits between the thumb arc and the dark finger, pressed against the finger.
- In the sim render, the cube overlaps the dark finger. This is clearly visible on the 35ed8c08 episodes
  (130, 160) and slight on 14aafbf5.

## 4. True residual (vision cube pose vs where the real fingers hold the cube)
- **14aafbf5:** about 1.5 mm (pad-based; tip-midpoint xy 6.4 mm), along the jaw axis toward the finger.
  The per-episode spread is about ±3.5 mm (IQR). Effectively unbiased.
- **35ed8c08:** about 6 to 7 mm (pad-based 6.2; tip-midpoint xy 12.1 mm, left −11), along the jaw axis
  toward the finger (heading-frame "right", root +x). This matches the remaining −8.5 mm lateral bias of
  10a-mount (A_left).
- Neither residual predicts the replay outcome. Per-device lateral medians: 14aafbf5 success 0.8,
  not_grasped 2.7, slipped 1.5; 35ed8c08 success 6.4, not_grasped 5.7, slipped 5.6. The 14aafbf5 replay
  deficit (64 % vs 83 %) is therefore not caused by the vision residual.

**Most likely responsible:**
1. For the 27 mm and the deep grasp:
   - `hold_err_grasp_mm` and `grasp_T_obj` both freeze the hand at the grasp frame g. That is the 35 %
     threshold crossing, 0.28 s before contact, while the hand is still about 10 mm high and moving.
   - Closing at that pose (the skill, and the metric's definition) leaves the cube about 14 mm off-centre
     along the jaw: thumb 16 mm away, finger 11 mm into it. This is the "thumb pad touching 28 mm from its
     tip" / deep-grasp xfail.
   - It is a choice of reference frame, not a frames bug. Using the contact frame (or the hold-start pose)
     for grasp_T_obj and the metric removes it.
2. For the 35ed8c08 6 mm:
   - The offset is a rigid one along the jaw axis, specific to this device.
   - pose_correction is rig-wide and largely common-mode, since it moves the camera rays and the fingers
     together.
   - The leading suspect is the composed 35ed8c08 cam0 mount: weak ry/rz, and its chamfer of 1.06 px is
     not the direct optimum of 0.59 px. About 3° at 128 mm range gives about 6 mm.
   - A secondary suspect is unit-specific finger calibration: the 35ed8c08 jaw sum is −5.3 vs −2.8 mm, so
     its real hold angles close the sim finger about 2.5 mm tighter. That accounts for about 1.2 mm of the
     lateral at most.

## Concerns
- The kc definition is mine (5 % of the proximal range below q_hold). kc = g on some episodes (p10 0 to 1
  frame).
- `mj_geomDistance` on deep mesh penetrations is approximate (convex hulls). The finger values of
  −9 to −16 mm are rough, but the sign and the device difference are robust.
- The blob-centroid lift is biased by occlusion and side faces (5 mm against V even at the vision frames).
  I use it only for agreement and direction.
- The contact sheet is a visual check on 6 episodes. The quantitative evidence is the pad distances on all
  162.
- `hold_err_grasp_mm` as defined in replay.py is misleading, because it mixes hold angles with the pre-contact
  pose. It should be redefined at the contact frame, or with the pad distances.

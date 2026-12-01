# Task 10f design: warp the demo's own hand path (B), with minimum jerk as fallback (A)

Status: APPROVED by the user 2026-11-29 (finger option b). Evidence: motion-stats-report.md (163 episodes).

## Why
Generated motion today is a chain of straight constant-velocity segments: hard starts and stops, and the carry is a
pure translation with no reorientation. The user finds it artificial and wants human-like motion, smooth and
oriented the way operators move. The data says humans:
- move with near minimum-jerk speed profiles (bell correlation 0.86 reach / 0.90 carry; one speed peak);
- follow curved paths (reach bulge 14% of path length, carry 24%; carry arcs about 9 cm above the chord);
- rotate during the carry (44 deg median);
- start closing the fingers 0.77 s before contact, about 10 cm out;
- release at a consistent offset in the tray frame (about 6 cm from the centre, near side) with yaw about +19 deg
  relative to the tray (mod 90).

## Approach (chosen by the user: B, with A as fallback)
Each free-space phase reuses the style demo's real 6-DoF hand trajectory, anchored to the sim objects. A
correction that fades smoothly along the path makes it start and end at the sim poses. The demo's smoothness,
curvature and rotations carry over; we do not invent them.

### Phases
1. **Reach + push** (motion onset -> contact). Express the demo path in the demo CUBE frame. In sim, attach it to
   the sim cube. A start correction (sim start pose vs anchored demo start) fades from 1 to 0 with a
   minimum-jerk weight, reaching 0 at the demo pre-grasp frame. So the final approach is the exact object-relative
   human approach, and the grasp equals the demo grasp relative to the cube (as today).
2. **Carry** (contact -> release). Start: the sim grasp pose. End: the demo's release pose relative to the demo
   tray (vision episodes), mapped onto the sim tray. This gives the release pose from data. The path is expressed
   in the tray frame, with a start correction fading to 0 at release.
3. **Retreat** (release -> release + retreat_s). The demo path in the tray frame, rigidly attached. No end
   constraint.
4. **Idle** before onset: as now (demo idle time).
Corrections are applied as translation + scaled rotation vector (SE(3) blend), with the weight
w(tau) = 1 - minjerk(tau).

### Timing
Keep the demo's own time stamps, so speeds and smoothness are human. If the warped path length differs from the
demo's, scale that phase's time by the length ratio, bounded to [0.7, 1.5], so speeds stay human. The segment-time
floor (Task 10e fix round 2) still applies.

### Style-scene pairing
To keep corrections small, draw the style among the k = 5 pool demos whose geometry is nearest the sim scene:
start -> cube vector, cube -> tray vector, relative yaws. This makes the style depend on the scene (today they are
independent); k = 5 keeps diversity.

### Fallback A (minimum jerk)
A phase falls back to today's waypoints, retimed with quintic minimum-jerk time scaling and blended through the
corners, when:
- the correction is too large (translation > 40% of the chord, or rotation > 45 deg; thresholds to be set from
  the measured distribution, fallback rate reported);
- or the warped path breaks clearance (table, tray walls with the held cube);
- or (carry/retreat only) the style demo has no vision tray pose (target_pose_source != vision).
Controller call (simplicity): minimum-jerk time scaling per segment (zero velocity at each waypoint), no corner
blending.
Physics stays the gate: the pool's per-style success and the solve tests.

### Fingers: sequential close, short pause (user decision: option b)
The grasp-projection converter (grabette_dataset_tools.grasp_projection_convert) turns the action closure into a
single step to 1.0 held from the detected closing onset. So what the policy learns from the fingers is only WHEN
the close fires. A close fired while the hand still moves is a hard timing call (too early = fingers shut before
the cube is between them); a close fired at rest is forgiving. Sim therefore teaches: reach, come to rest at the
grasp pose, pause, close, settle, lift.
- Pause PRE_CLOSE_PAUSE_S = 0.3 s at the grasp pose, fingers open.
- Close: the fingers follow the demo's own closing ramp from its closing onset (grip_onset_frame) to contact,
  then hold GRIP_SETTLE_S (start 0.2 s; may be tuned in [0.1, 0.6] if grasps slip, report the value) before the
  carry starts. This replaces today's settle + track window (~1.97 s still time p50).
- Known, accepted mismatch: in the real converted data the step fires at the human's onset, ~0.77 s before
  contact while still moving. Sim fires after rest. Co-training/fine-tuning absorbs timing style (user view).
- Release stays sequential too: the warped carry ends at rest at the release pose, the fingers open, then the
  warped retreat starts.
- Check: run the converter's onset detection on generated episodes; the detected onset must come after the hand
  is at rest (record the gap distribution).

### Supersedes
The Task 10e reach progress profiles (and their pool fields) become unused for pool styles. Remove what this
change orphans. Keep default_style() working (fallback A path).

## Verification
- Unit tests: warp reproduces the demo exactly when the sim scene equals the demo scene; endpoints hit the sim
  poses; the correction weight is 0 from the pre-grasp on; fallback triggers.
- Pool >= 156/163; solve 1000 >= 18/20, 2000 20/20.
- Speed stats on mixed draws (sim / demo peak linear and angular ~1); bell correlation and path bulge of generated
  plans vs demo; fallback rate.
- Renders seeds 0-2 + strip; side-by-side of a demo vs its warped sim path in its own scene.

## Out of scope
OpenArm IK feasibility of the warped paths (Task 12) and visual realism.

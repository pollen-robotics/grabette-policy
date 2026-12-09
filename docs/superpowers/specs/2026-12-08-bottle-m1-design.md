# Bottle milestone 1: replay both real hands in sim, bottle on the table, cap turns 90 deg

Status: draft for user approval (2026-12-08).
M1 run 2026-12-09: not met; see libs/grabette-simgen/scripts/bottle_m1/RESULTS.md.

## Intent
This is the first end-to-end check of simgen on a second task, which is bimanual and not pick-place. It replays the
real left and right hand paths of the bottle demos in MuJoCo and checks that:
- the left gripper holds the bottle on the table;
- the right gripper turns the cap by 90 deg or more.

Before anything is generated, this validates three things:
- the fused two-hand frames (Task 35);
- the two-hand plumbing in simgen;
- the cap physics.

## Task as specified by the user
- The bottle starts on the table and stays on it.
- The left hand grasps and holds the bottle.
- The right hand grasps the cap and turns it.
- Success: the cap turns 90 deg or more relative to the bottle.

## Inputs
- sim_data/t35_bottle_fused/: one parquet per day-1 episode with both hands' gripper_center poses in the left
  hand's SLAM world, plus source / reliable flags and proximal/distal openings; index.json holds the quality flags.
- Episodes: the 25-episode lenient set (seam <= 20 mm and 5 deg, right hand >= 95% reliable).
- The Grabette left/right models (r_/l_ frames) already in the repo.

## Approaches
- **A. Floating grippers driven by mocap (chosen).** Each Grabette is a mocap-driven floating gripper, as in the
  current single-hand floating sim, with the finger channels replayed from the demo. Cheapest. It isolates frames,
  contacts and the cap from any arm question, and is what generation would use first anyway.
- B. Two OpenArm arms with IK. Rejected for M1: it adds reach, collision and interpolator effects that hide the
  basic questions. It comes later, as an eval.
- C. Kinematic cap (the cap angle follows the right hand's roll, no contact). Rejected: it would not test whether
  the grasp can actually turn the cap, which is the point.

## Design
1. **Scene, per episode, estimated from the demo with no hand-entered dimensions:**
   - Table plane: from the lowest gripper_center heights at rest and the left grasp height. Note that world
     z-up is only "left Grabette started level".
   - Bottle: a cylinder standing on the table (free joint, so it can slide or tip). Its vertical axis passes
     through the cap centre.
   - Cap centre: the right gripper_center at the twist (median over the twist frames).
   - Bottle radius: from the left gripper's opening at grasp.
   - Bottle height: cap centre z minus table z.
   - Cap: a short cylinder on a hinge about the bottle axis, with joint frictionloss (a breakaway torque) and
     damping, so it turns only when gripped and twisted. No thread or slide in M1 (90 deg only).
2. **Two-hand replay:**
   - Both mocaps follow their hand's fused gripper_center path; the finger channels replay proximal/distal.
   - Unreliable frames are interpolated, and flagged in the report.
   - Option `--anchor-right-on-cap`: the right path from its approach onward is re-expressed relative to the
     estimated cap frame. This absorbs fusion offsets of 10-20 mm, and is the first form of the
     "segment relative to object" skill from the audit.
3. **Contacts:** finger pads and cap with torsional friction (condim 6), elliptic cones, a higher impratio and
   noslip iterations, so the twist passes through the pads.
4. **Checks per episode:**
   - cap angle reached (max and final);
   - bottle slide and tilt;
   - pad-cap slip;
   - success = cap angle >= 90 deg with the bottle upright and on the table.
   A video (third-person) per episode and a summary table.
5. **Fitting:** cap frictionloss and damping, and pad friction, are chosen so that most clean replays succeed
   and none succeed with the fingers open. One parameter set for all episodes, reported.

## Code changes (smallest that unlock this)
- Make simgen's single-side assumptions side-generic where M1 touches them: the names.SIDE constant, the
  per-side rig, and a left Grabette floating scene from the l_ model.
- A two-hand replay entry point (`simgen replay-bimanual` or a script) taking the fused parquet. Not yet the
  writer, the skills or the generation runner.
- Bottle + cap scene builder and a `cap_angle` predicate.
- Tests: scene geometry from a synthetic episode; the cap does not turn with open fingers; a scripted twist
  turns it 90 deg; the single-hand red-cube tests are unchanged.

## Non-goals (M1)
Randomization and generation, skills, the dataset writer, OpenArm arms, DAgger, head-camera rendering, realism
textures, day-2 episodes, and re-running SLAM.

## Left to the builder
MuJoCo contact parameters within the stated approach, bottle and cap mass, the exact interpolation of unreliable
frames, file layout.

## Success criteria
On the 25 clean episodes:
- a majority reach cap >= 90 deg with the bottle upright, with or without right-hand anchoring (both reported);
- 0 successes with the fingers forced open;
- the single-hand suites are still green, and the full CI lanes pass.

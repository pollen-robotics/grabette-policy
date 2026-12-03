"""Named nominal placements of the OpenArm eval embodiment (embodiments/openarm.py), in a module of its own
so the CLI can list them without importing the simulator.

The real setup (plan Task 12: /home/steve/grabette-work/put_red_cube_green_box/pipeline/jointspace/meta/
retarget.json, the joint-space conversion of the red-cube data): table top 0.34 m below the shoulder pitch
axis, nominal anchor (x, y, psi) = (0.1375 m, -0.2 m, 15 deg) in the robot base frame.

The ANCHOR (the frame whose frame-0 pose (x, y, psi) places) is the pre-#42 control frame, the CAD oak_l:
every placement below and the per-episode search box (arm_reach.BOX) were tuned with it. #42 S1 (ruling: no
behaviour change in the model update) keeps it although the arm's control frame is now P: see
anchor_in_control. Re-anchoring the placements on P is a possible later decision.
"""
import functools
TABLE_BELOW_SHOULDER = 0.34
NOMINAL_XY_PSI = (0.1375, -0.2, 15.0)
# (table top below the shoulder pitch axis m, anchor x m, y m, psi deg).
# "t19": the real setup above (Task 19). "t23": Task 23's re-search (convert_to_jointspace.search_nominal
# with driver-aware IK: RIGHT_DEFAULT_JOINTS_LIMITS - 3 deg incl. r_arm_roll, wrist roll ROLL_IK_LIMIT; over
# the roll-capped episodes + pilot_v12; table depth searched too): reachable end to end 143/200 vs 65/200
# for "t19". "t23_table034": the same search with the table kept 0.34 m below the shoulder (106/200).
# Reproduce: libs/grabette-simgen/scripts/placement_search/ (search.py docstring); report
# task-23-pedestal-report.md.
PLACEMENTS = {"t23": (0.42, 0.05, -0.2875, -11.25),
              "t23_table034": (0.34, 0.125, -0.30, -3.75),
              "t19": (TABLE_BELOW_SHOULDER, *NOMINAL_XY_PSI)}
# Task 24 (user ruling 2026-12-02): the arm placed per episode where the whole planned episode is
# reachable with the driver limits (arm_reach.py; Task 23's box, t23 as the warm start). The
# default of `simgen eval --embodiment openarm`; the named placements above stay selectable.
PER_EPISODE = "per_episode"
PLACEMENT_CHOICES = (PER_EPISODE, *PLACEMENTS)
DEFAULT_PLACEMENT = PER_EPISODE


@functools.lru_cache(maxsize=1)
def anchor_in_control():
    """(4,4) T_P_A: the placement anchor A (the OAK-era CAD oak_l, module doc) in the arm's control
    frame P: the inverse of openarm_gripette_simu.pose_frames' cad_oak_l -> P (the Gripette and the
    Grabette share that geometry), about 17.7 mm / 1.57 deg. Used ONLY to place the robot (the anchor
    pose sets the base); the arm is always commanded in P. Callers must not modify the result."""
    import numpy as np
    from openarm_gripette_simu.pose_frames import to_current_frame
    return np.linalg.inv(to_current_frame(np.eye(4), "cad_oak_l"))

"""S1 (#42): rig_corrections["dcam_left"] re-expressed in r_dcam_left (documentation only).

The hand-eye correction (T_P<-D = [dR | -t_off], frames._T_pose_root) is relative to the floating
scene root D, which stays the pre-#42 URDF's `dcam_left` label = the r_dcam_right eye
(names.SCENE_ROOT_IN_GRIP, a fixed pose since #42 D1). With Delta = T_D<-r_dcam_left (the scene's r_dcam_left site in its
root), the same physical P is

    T_P<-r_dcam_left = T_P<-D . Delta = [dR . R_Delta | dR . t_Delta - t_off]
    => dR' = dR . R_Delta,  t_off' = t_off - dR . t_Delta.

Prints Delta, (t_off', dR') and P in r_dcam_left (T_r_dcam_left<-P) next to the
value control_frame.py reads (the default hand-eye calibration file; since D1 in the
depth-corrected r_dcam_left: t (0.451, -3.579, 0.000) mm, rotvec (-1.164, -0.593, -0.872) deg).

Usage: python reexpress_rig.py [SCENE_XML [RIG_CORRECTIONS_JSON]]   (default: the package's)
"""
import json
import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from grabette_simgen import names
from grabette_simgen.rig import RIG_CORRECTIONS, SCENES

from openarm_gripette_model.control_frame import offset_mm_deg  # noqa: E402

PLAN_T_MM, PLAN_RV_DEG = (np.array(v) for v in offset_mm_deg("r"))   # the calibration file


def T_of(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.asarray(R).reshape(3, 3), p
    return T


def delta(scene) -> np.ndarray:
    """T_root<-r_dcam_left of a floating scene (its r_dcam_left site)."""
    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    r, s = m.body(names.ROOT_BODY).id, m.site(names.DCAM_LEFT).id
    return np.linalg.inv(T_of(d.xmat[r], d.xpos[r])) @ T_of(d.site_xmat[s], d.site_xpos[s])


def reexpress(c: dict, D: np.ndarray):
    """(t_off', rotvec_deg', T_r_dcam_left<-P) of a correction entry."""
    t_off = np.array(c["pose_origin_offset_m"])
    dR = Rotation.from_rotvec(np.radians(c["pose_origin_rotvec_deg"])).as_matrix()
    dR2, t2 = dR @ D[:3, :3], t_off - dR @ D[:3, 3]
    T_P = np.eye(4)
    T_P[:3, :3], T_P[:3, 3] = dR2.T, dR2.T @ t2              # inv([dR2 | -t2])
    return t2, np.degrees(Rotation.from_matrix(dR2).as_rotvec()), T_P


def main():
    scene = sys.argv[1] if len(sys.argv) > 1 else SCENES["dcam_left"]
    corr = sys.argv[2] if len(sys.argv) > 2 else RIG_CORRECTIONS
    D = delta(scene)
    print("Delta t (mm, root axes):", np.round(D[:3, 3] * 1e3, 5),
          " rot (deg):", np.degrees(Rotation.from_matrix(D[:3, :3]).magnitude()))
    c = json.loads(open(corr).read())["dcam_left"]
    t2, rv2, T_P = reexpress(c, D)
    print("t_off in root (mm):", np.round(np.array(c["pose_origin_offset_m"]) * 1e3, 4),
          " in r_dcam_left (mm):", np.round(t2 * 1e3, 4), " rotvec (deg):", np.round(rv2, 4))
    rv_P = np.degrees(Rotation.from_matrix(T_P[:3, :3]).as_rotvec())
    print("P in r_dcam_left: t (mm)", np.round(T_P[:3, 3] * 1e3, 4), " rotvec (deg)", np.round(rv_P, 4))
    print("   vs plan       : t (mm)", PLAN_T_MM, " rotvec (deg)", PLAN_RV_DEG)
    print("   difference    : |dt| = %.4f mm, d rot = %.4f deg" % (
        np.linalg.norm(T_P[:3, 3] * 1e3 - PLAN_T_MM),
        np.degrees((Rotation.from_rotvec(np.radians(rv_P)).inv()
                    * Rotation.from_rotvec(np.radians(PLAN_RV_DEG))).magnitude())))


if __name__ == "__main__":
    main()

"""S1 (#42): re-express rig_corrections["dcam_left"] in the new r_dcam_left.

The hand-eye correction (T_P<-D = [dR | -t_off], frames._T_pose_root) was fitted with D = the OLD
floating scene root: the aruco-cube-frame URDF's `dcam_left` site, which on a right Grabette is
the camera's right eye (eye swap, G1). The new export's `r_dcam_left` is the true left eye. With
Delta = T_Dold<-Dnew (from the OLD scene's grip_r pose in its root and the NEW model's
r_dcam_left site in r_grip, both MJCF), the same physical P is

    T_P<-Dnew = T_P<-Dold . Delta = [dR . R_Delta | dR . t_Delta - t_off]
    => dR_new = dR . R_Delta,  t_off_new = t_off - dR . t_Delta.

Prints Delta, the new (t_off, rotvec) and P in r_dcam_left (T_Dnew<-P) next to the plan's /
control_frame.py value t (0.451, -3.579, -13.240) mm, rotvec (-1.164, -0.593, -0.872) deg.

Usage: python reexpress_rig.py OLD_SCENE_XML NEW_ROBOT_XML RIG_CORRECTIONS_JSON
"""
import json
import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

PLAN_T_MM = np.array([0.451, -3.579, -13.240])
PLAN_RV_DEG = np.array([-1.164, -0.593, -0.872])


def T_of(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.asarray(R).reshape(3, 3), p
    return T


def main():
    old_scene, new_robot, corr_file = sys.argv[1:4]
    m = mujoco.MjModel.from_xml_path(old_scene)
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    r, g = m.body("grabette_root").id, m.body("grip_r").id
    T_Dold_grip = np.linalg.inv(T_of(d.xmat[r], d.xpos[r])) @ T_of(d.xmat[g], d.xpos[g])
    n = mujoco.MjModel.from_xml_path(new_robot)
    e = mujoco.MjData(n)
    mujoco.mj_kinematics(n, e)
    from grabette_simgen import names
    g2, s = n.body(names.GRIP).id, n.site(names.DCAM_LEFT).id
    T_grip_Dnew = np.linalg.inv(T_of(e.xmat[g2], e.xpos[g2])) @ T_of(e.site_xmat[s], e.site_xpos[s])
    Delta = T_Dold_grip @ T_grip_Dnew
    print("Delta t (mm, old dcam_left axes):", np.round(Delta[:3, 3] * 1e3, 5),
          " rot (deg):", np.degrees(Rotation.from_matrix(Delta[:3, :3]).magnitude()))

    c = json.loads(open(corr_file).read())["dcam_left"]
    t_off = np.array(c["pose_origin_offset_m"])
    dR = Rotation.from_rotvec(np.radians(c["pose_origin_rotvec_deg"])).as_matrix()
    dR_new = dR @ Delta[:3, :3]
    t_new = t_off - dR @ Delta[:3, 3]
    rv_new = np.degrees(Rotation.from_matrix(dR_new).as_rotvec())
    print("old t_off (mm):", np.round(t_off * 1e3, 4), " rotvec (deg):", np.round(c["pose_origin_rotvec_deg"], 4))
    print("new t_off (mm):", np.round(t_new * 1e3, 4), " rotvec (deg):", np.round(rv_new, 4))
    print("naive old_t - Delta (mm):", np.round((t_off - Delta[:3, 3]) * 1e3, 4))
    # P in the new r_dcam_left: T_D<-P = inv([dR | -t]) = [dR^T | dR^T t]
    t_DP = dR_new.T @ t_new
    rv_DP = np.degrees(Rotation.from_matrix(dR_new.T).as_rotvec())
    print("P in r_dcam_left: t (mm)", np.round(t_DP * 1e3, 4), " rotvec (deg)", np.round(rv_DP, 4))
    print("   vs plan       : t (mm)", PLAN_T_MM, " rotvec (deg)", PLAN_RV_DEG)
    print("   difference    : |dt| = %.4f mm, d rot = %.4f deg" % (
        np.linalg.norm(t_DP * 1e3 - PLAN_T_MM),
        np.degrees((Rotation.from_rotvec(np.radians(rv_DP)).inv()
                    * Rotation.from_rotvec(np.radians(PLAN_RV_DEG))).magnitude())))
    print(json.dumps({"pose_origin_offset_m": t_new.tolist(), "pose_origin_rotvec_deg": rv_new.tolist()}))


if __name__ == "__main__":
    main()

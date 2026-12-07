"""S1 (#42) snapshot: the deterministic geometry the model update can move, old or new tree.

Runs on 032dd50 (OAK-era arm, swapped-eye Grabette) and on the updated branch; names are
resolved by role, so the output keys are the same in both trees. Records (OUT.json + OUT.npz):
* scene/*: sha256 of the generated scenes and the arm scene;
* floating/<q>/<thing>: poses in the dataset pose frame P (scene root composed with the rig
  correction) of the floating Grabette's sites, gripper body, camera (optical), at 3 SIM finger
  angle pairs; floating/Y = frames.camera_in_pose_frame (Task 28's T_P_cam);
* arm/<thing>: poses in P of the arm's camera (optical), gripper_center, thumb_tip,
  finger_tip at q = 0 (P: old = CONTROL_FRAME . X, X = control_from_pose_frame; new = the
  kinematics' control frame);
* gate/<mode>: ArmCollisionGate gaps (dist, kind, pair) on fixed q (Q_FILE, made on the first
  run: uniform in 0.9 x the intersection of both trees' joint ranges, hard-coded below),
  fingers open and half closed; default exclusions and none.

Usage: <repo>/.venv/bin/python snapshot_geom.py OUT_STEM
"""
import contextlib
import hashlib
import io
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
Q_FILE = HERE / "gate_q.npy"
# both trees' arm ranges, intersected (rad); ArmSpec order
Q_LO = np.array([-1.3963, -1.7453, -1.5708, 0.0, -1.5708, -0.7854, -1.5645])
Q_HI = np.array([3.4907, 1.7453, 1.5708, 2.4435, 1.5708, 0.7832, 1.5708])
FINGERS_SIM = [(0.0, 0.0), (-0.448, 0.966), (-1.2, 0.3)]


def T_of(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.asarray(R).reshape(3, 3), p
    return T


def by_role(names, role):
    """The one name equal to `role` or ending in `_<role>` (old / new spelling)."""
    hits = [n for n in names if n == role or n.endswith("_" + role)]
    if len(hits) != 1:
        raise KeyError(f"{role}: {hits}")
    return hits[0]


def task_rig():
    """The red-cube task grounding's rig (its pose correction: the one every dataset uses)."""
    import grabette_simgen
    from grabette_simgen.grounding import load_grounding
    from grabette_simgen.spec import load_task
    task = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"
    return load_grounding(task, load_task(task), pool=False).rig


def floating(out):
    from grabette_simgen.frames import _T_pose_root, camera_in_pose_frame
    rig = task_rig()
    out["scene/floating_sha256"] = hashlib.sha256(Path(rig.scene_xml).read_bytes()).hexdigest()
    m = mujoco.MjModel.from_xml_path(str(rig.scene_xml))
    d = mujoco.MjData(m)
    sites = [m.site(i).name for i in range(m.nsite)]
    joints = [m.joint(i).name for i in range(m.njnt)]
    bodies = [m.body(i).name for i in range(m.nbody)]
    cams = [m.camera(i).name for i in range(m.ncam)]
    T_PD = _T_pose_root(*rig.pose_correction)
    root = m.body("grabette_root").id
    jp, jd = (m.joint(by_role(joints, r)).qposadr[0] for r in ("proximal", "distal"))
    for k, (qp, qd) in enumerate(FINGERS_SIM):
        d.qpos[:] = m.qpos0
        d.qpos[jp], d.qpos[jd] = qp, qd
        mujoco.mj_kinematics(m, d)
        T_wD_inv = np.linalg.inv(T_of(d.xmat[root], d.xpos[root]))
        for role in ("thumb_tip", "gripper_center", "finger_tip"):
            s = m.site(by_role(sites, role)).id
            out[f"floating/q{k}/{role}"] = T_PD @ T_wD_inv @ T_of(d.site_xmat[s], d.site_xpos[s])
        b = m.body("grip_r" if "grip_r" in bodies else "r_grip").id
        out[f"floating/q{k}/grip"] = T_PD @ T_wD_inv @ T_of(d.xmat[b], d.xpos[b])
        c = m.camera(by_role(cams, "gripette_cam")).id
        out[f"floating/q{k}/camera"] = T_PD @ T_wD_inv @ T_of(
            d.cam_xmat[c].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0]), d.cam_xpos[c])
    out["floating/Y"] = camera_in_pose_frame(str(rig.scene_xml), tuple(rig.pose_correction[0]),
                                             tuple(rig.pose_correction[1]))
    out["floating/pose_correction"] = np.concatenate([np.asarray(rig.pose_correction[0]),
                                                      np.asarray(rig.pose_correction[1])])


def arm(out):
    from openarm_gripette_simu.retarget import DEFAULT_SCENE, load_retarget_model
    out["scene/arm_sha256"] = hashlib.sha256(Path(DEFAULT_SCENE).read_bytes()).hexdigest()
    with contextlib.redirect_stdout(io.StringIO()):
        m = load_retarget_model()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    sites = [m.site(i).name for i in range(m.nsite)]

    def site_T(n):
        s = m.site(n).id
        return T_of(d.site_xmat[s], d.site_xpos[s])

    try:                                   # new tree: P = dcam_left . offset (the kinematics' one)
        from openarm_gripette_model import names
        from openarm_gripette_model.control_frame import offset_matrix
        T_wP = site_T(names.depth_camera_frame("r")) @ np.array(offset_matrix("r"))
        out["arm/P_source"] = np.array([1.0])
    except ImportError:                    # old tree: CONTROL_FRAME (oak_l) . X
        from grabette_simgen.embodiments.openarm import control_from_pose_frame
        from openarm_gripette_simu.kinematics import CONTROL_FRAME
        T_wP = site_T(CONTROL_FRAME) @ control_from_pose_frame(task_rig())
        out["arm/P_source"] = np.array([0.0])
    T_Pw = np.linalg.inv(T_wP)
    for role in ("camera", "gripper_center", "thumb_tip", "finger_tip"):
        out[f"arm/{role}"] = T_Pw @ site_T(by_role(sites, role))
    # the kinematics (placo) control frame vs this MuJoCo P
    with contextlib.redirect_stdout(io.StringIO()):
        from openarm_gripette_simu.kinematics import CONTROL_FRAME, Kinematics
        kin = Kinematics()
    T_kin = np.asarray(kin.forward(np.zeros(7), frame=CONTROL_FRAME)) if _forward_takes_frame(kin) \
        else np.asarray(kin.forward(np.zeros(7)))
    from openarm_gripette_simu.kinematics import ARM_JOINT_NAMES
    b = m.jnt_bodyid[m.joint(ARM_JOINT_NAMES[0]).id]
    while m.body_parentid[b] != 0:                  # the arm's root body (base frame)
        b = m.body_parentid[b]
    base = T_of(d.xmat[b], d.xpos[b])
    out["arm/kin_control_in_P"] = T_Pw @ base @ T_kin


def _forward_takes_frame(kin) -> bool:
    import inspect
    return "frame" in inspect.signature(kin.forward).parameters


def gate(out, gate_rows):
    from openarm_gripette_simu.collision_gate import ArmCollisionGate
    if not Q_FILE.exists():
        rng = np.random.default_rng(0)
        np.save(Q_FILE, Q_LO + (Q_HI - Q_LO) * (0.05 + 0.9 * rng.random((300, 7))))
    Q = np.load(Q_FILE)
    with contextlib.redirect_stdout(io.StringIO()):
        gates = {"default": ArmCollisionGate(detect=0.05), "none": ArmCollisionGate(detect=0.05, exclude=())}
    for mode, g in gates.items():
        for fk, fingers in enumerate([(0.0, 0.0), (0.7, 0.7)]):
            dist = []
            for i, q in enumerate(Q):
                gp = g.gap(q, fingers)
                dist.append(gp.dist)
                gate_rows.append({"mode": mode, "fingers": fk, "i": i, "dist": gp.dist, "kind": gp.kind,
                                  "pair": list(gp.pair) if gp.pair else None,
                                  "by_kind": {k: [v.dist, list(v.pair)] for k, v in g.gaps(q, fingers).items()}})
            out[f"gate/{mode}/f{fk}"] = np.array(dist)


def main():
    stem = Path(sys.argv[1])
    out, rows = {}, []
    floating(out)
    arm(out)
    gate(out, rows)
    np.savez(stem.with_suffix(".npz"), **out)
    stem.with_suffix(".json").write_text(json.dumps({
        "scalars": {k: v.tolist() if hasattr(v, "tolist") else v for k, v in out.items() if k.startswith("scene/")},
        "gate": rows}, indent=0) + "\n")
    print("wrote", stem.with_suffix(".npz"), len(out), "arrays,", len(rows), "gate rows")


if __name__ == "__main__":
    main()

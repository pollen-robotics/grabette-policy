"""Probe one tree's OpenArm right model on FIXED inputs (task N2, issue #42).

Run by model_diff.py in a fresh interpreter whose PYTHONPATH holds only that
tree's packages, so the OLD tree (wrist-roll mimic, CAD oak_l) and the NEW
tree (single roll joint, Orbbec dcam, control offset P) are probed with the
same arm q vectors and the same world IK targets. Everything is keyed by NAME.
Tree-agnostic: only uses what both trees export (kinematics module constants,
OPENARM_RIGHT_* paths, the eval scene loader); the mimic is applied when the
tree's kinematics module declares one.

    python model_probe.py IN.npz OUT_PREFIX
IN.npz: arm_q (N, 7), ik_q (M, 7) arm configs whose FK gives the IK targets
(targets are computed in THIS tree, see model_diff.py for why), ik_seed (7,).
Writes OUT_PREFIX.npz (arrays) + OUT_PREFIX.json (model facts).
"""

import json
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES",
                      "/usr/share/glvnd/egl_vendor.d/10_nvidia.json")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from openarm_gripette_model import OPENARM_RIGHT_XML  # noqa: E402
from openarm_gripette_simu import kinematics as K  # noqa: E402

SIM_STEPS = 600
MIMIC = getattr(K, "WRIST_ROLL_MIMIC", None)   # old tree only
ROLL_IDX = K.ARM_JOINT_NAMES.index(K.WRIST_ROLL)


def _T(xpos, xmat):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.asarray(xmat).reshape(3, 3), xpos
    return T


def mj_set_arm(model, data, q):
    data.qpos[:] = model.qpos0
    for n, v in zip(K.ARM_JOINT_NAMES, q):
        data.joint(n).qpos[0] = v
    if MIMIC is not None:
        data.joint(MIMIC).qpos[0] = -q[ROLL_IDX]
    mujoco.mj_kinematics(model, data)


def main():
    inp, out = np.load(sys.argv[1]), sys.argv[2]
    arm_q, ik_q, ik_seed = inp["arm_q"], inp["ik_q"], inp["ik_seed"]
    res, facts = {}, {}

    # ---- MuJoCo FK of every body and site (robot.xml) on arm_q
    model = mujoco.MjModel.from_xml_path(str(OPENARM_RIGHT_XML))
    data = mujoco.MjData(model)
    bodies = [model.body(i).name for i in range(1, model.nbody)]
    sites = [model.site(i).name for i in range(model.nsite)]
    for n in bodies + sites:
        res[f"mj/{n}"] = np.empty((len(arm_q), 4, 4))
    for k, q in enumerate(arm_q):
        mj_set_arm(model, data, q)
        for n in bodies:
            res[f"mj/{n}"][k] = _T(data.body(n).xpos, data.body(n).xmat)
        for n in sites:
            res[f"mj/{n}"][k] = _T(data.site(n).xpos, data.site(n).xmat)

    # ---- placo (URDF) through the repo's Kinematics: raw frames + control pose
    kin = K.Kinematics()
    frames = [f for f in kin.robot.frame_names() if f not in ("universe", "root_joint")]
    for f in frames:
        res[f"placo/{f}"] = np.empty((len(arm_q), 4, 4))
    res["control"] = np.empty((len(arm_q), 4, 4))
    for k, q in enumerate(arm_q):
        res["control"][k] = kin.forward(q)            # default = the control pose
        for f in frames:
            res[f"placo/{f}"][k] = kin.robot.get_T_world_frame(f)

    # ---- IK (fresh Kinematics, eval-server weighting): targets = this tree's
    # FK of ik_q for the control frame and the gripper frame
    kin = K.Kinematics(orientation_weight=10.0)
    for tag, frame in (("control", K.CONTROL_FRAME), ("gripper", K.GRIPPER_FRAME)):
        tg = np.stack([kin.forward(q, frame=frame) for q in ik_q])
        sol = np.stack([kin.inverse(T, current_joint_positions=ik_seed, n_iter=300,
                                    frame=frame) for T in tg])
        res[f"ik/{tag}/target"] = tg
        res[f"ik/{tag}/solution"] = sol
        res[f"ik/{tag}/reached"] = np.stack([kin.forward(q, frame=frame) for q in sol])

    # ---- eval scene: pedestal clearance + a short deterministic sim run
    from openarm_gripette_simu.pedestal import PedestalClearance
    from openarm_gripette_simu.simulation import _load_model
    from snapshot import EVAL_SCENE  # same scene as the #42 snapshot
    scene = _load_model(EVAL_SCENE)
    pc = PedestalClearance(scene)
    res["pedestal/clearance"] = np.array([pc.clearance(q) for q in arm_q])
    d = mujoco.MjData(scene)
    mujoco.mj_resetData(scene, d)
    start = ik_seed
    mj_set_arm(scene, d, start)
    names = [*K.ARM_JOINT_NAMES, *[scene.joint(scene.actuator_trnid[a, 0]).name
                                   for a in range(7, scene.nu)]]
    base = np.array([d.joint(n).qpos[0] for n in names])
    mujoco.mj_forward(scene, d)
    rec = []
    for step in range(SIM_STEPS):
        t = step * scene.opt.timestep
        d.ctrl[:] = base + 0.3 * np.sin(2 * np.pi * (0.3 + 0.1 * np.arange(scene.nu)) * t)
        if step > SIM_STEPS // 2:
            d.ctrl[-2:] = 1.2
        mujoco.mj_step(scene, d)
        rec.append([d.joint(n).qpos[0] for n in names] + list(d.ctrl))
    res["sim/qpos_ctrl"] = np.array(rec)     # (steps, 2 * nu): qpos by name, then ctrl

    # ---- model facts (compiled robot.xml), by name
    O = mujoco.mjtObj
    f = lambda a: [float(x) for x in np.ravel(a)]  # noqa: E731
    facts["bodies"] = {model.body(i).name: {
        "parent": model.body(model.body_parentid[i]).name,
        "pos": f(model.body_pos[i]), "quat": f(model.body_quat[i]),
        "mass": float(model.body_mass[i]), "inertia": f(model.body_inertia[i]),
        "ipos": f(model.body_ipos[i]),
        "meshes": sorted(mujoco.mj_id2name(model, O.mjOBJ_MESH, model.geom_dataid[g])
                         for g in range(model.ngeom)
                         if model.geom_bodyid[g] == i and model.geom_group[g] == 3),
        "n_collision": int(sum(1 for g in range(model.ngeom) if model.geom_bodyid[g] == i
                               and (model.geom_contype[g] or model.geom_conaffinity[g]))),
    } for i in range(1, model.nbody)}
    facts["joints"] = {model.joint(j).name: {
        "body": model.body(model.jnt_bodyid[j]).name, "axis": f(model.jnt_axis[j]),
        "limited": int(model.jnt_limited[j]), "range": f(model.jnt_range[j]),
        "armature": float(model.dof_armature[model.jnt_dofadr[j]]),
        "frictionloss": float(model.dof_frictionloss[model.jnt_dofadr[j]]),
    } for j in range(model.njnt)}
    facts["sites"] = {model.site(i).name: {
        "body": model.body(model.site_bodyid[i]).name,
        "pos": f(model.site_pos[i]), "quat": f(model.site_quat[i])} for i in range(model.nsite)}
    facts["actuators"] = {model.actuator(a).name: {
        "kp": float(model.actuator_gainprm[a, 0]), "bias": f(model.actuator_biasprm[a, :3]),
        "ctrlrange": f(model.actuator_ctrlrange[a])} for a in range(model.nu)}
    facts["collision_contype_conaffinity"] = sorted({
        (int(model.geom_contype[g]), int(model.geom_conaffinity[g]))
        for g in range(model.ngeom) if model.geom_group[g] == 3})
    facts["neq"] = int(model.neq)
    facts["placo_limits"] = {n: list(kin.robot.get_joint_limits(n)) for n in K.ARM_JOINT_NAMES}
    facts["control_frame"] = K.CONTROL_FRAME
    facts["sim_names"] = names
    facts["total_mass"] = float(model.body_mass.sum())

    np.savez(out + ".npz", **res)
    with open(out + ".json", "w") as fh:
        json.dump(facts, fh, indent=1)


if __name__ == "__main__":
    main()

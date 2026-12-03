"""Reference snapshot of the OpenArm model, for the rename of issue #42.

Everything here is deterministic and keyed by NAME, never by position, so a
snapshot taken before a rename and one taken after can be compared through the
old->new name map (`compare`). Positions (joint order, body order) are recorded
too, as part of the model summary, so a reordering is also caught.

What it records (`build`):
  * raw FK, placo   : every placo frame, for fixed q sets over ALL URDF joints
                      (fingers and the wrist-roll mimic included, each set
                      independently, no coupling);
  * raw FK, MuJoCo  : every body / site of the compiled robot.xml, same q sets;
  * repo FK         : `openarm_gripette_simu.Kinematics.forward` (mimic
                      coupling applied) for every frame, on arm-only q sets;
  * repo IK         : `Kinematics.inverse` on fixed targets, three frames, two
                      weightings (the default one and the eval server's);
  * pedestal        : `PedestalClearance` on the eval scene (table_grasp.xml),
                      the code path that names links;
  * sim run         : the eval scene stepped 1500 steps with a fixed actuator
                      command schedule, no rendering (qpos/qvel/ctrl/force);
  * model summary   : compiled robot.xml and eval scene: bodies, joints (type,
                      axis, range), geoms (type, size, contype/conaffinity,
                      group, XML class), masses/inertias, actuators, excluded
                      contact pairs, equality constraints, sites, cameras.

The q sets are built from the MJCF joint ORDER and LIMITS (unchanged by a
rename) with a fixed seed, so they are identical before and after.

Usage:
    python snapshot.py OUT_PREFIX     # writes OUT_PREFIX.npz + OUT_PREFIX.json
"""

import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES",
                      "/usr/share/glvnd/egl_vendor.d/10_nvidia.json")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import placo  # noqa: E402

from openarm_gripette_model import OPENARM_RIGHT_DIR, OPENARM_RIGHT_XML  # noqa: E402

SEED = 20261203
N_RANDOM = 50
STEP_DELTA = 0.4          # each joint +-0.4 rad alone
UNLIMITED_RANGE = (-0.4, 0.4)  # for joints without a range (the mimic)
EVAL_SCENE = (Path(__file__).resolve().parents[3]
              / "openarm_gripette_simu" / "scenes" / "table_grasp.xml")
IK_SEED_Q = np.array([1.0, 0.0, 0.0, 0.5, 0.0, 0.0, 1.5])  # server default
N_IK_TARGETS = 10
SIM_STEPS = 1500
SIM_RECORD_EVERY = 10


# ---------------------------------------------------------------- q sets

def _hinges(model):
    """MJCF hinge joints in model order: [(name, lo, hi)]."""
    out = []
    for j in range(model.njnt):
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        lo, hi = (model.jnt_range[j] if model.jnt_limited[j] else UNLIMITED_RANGE)
        out.append((model.joint(j).name, float(lo), float(hi)))
    return out


def _q_sets(limits, rng):
    """zeros, each joint +-STEP_DELTA alone (clipped to its range), N_RANDOM
    uniform draws within the ranges. `limits` is [(name, lo, hi)].
    Shape (1 + 2n + N_RANDOM, n)."""
    n = len(limits)
    lo = np.array([lim[1] for lim in limits])
    hi = np.array([lim[2] for lim in limits])
    sets = [np.zeros(n)]
    for i in range(n):
        for s in (+1.0, -1.0):
            q = np.zeros(n)
            q[i] = np.clip(s * STEP_DELTA, lo[i], hi[i])
            sets.append(q)
    sets.extend(rng.uniform(lo, hi) for _ in range(N_RANDOM))
    return np.array(sets)


# ---------------------------------------------------------------- FK

def _placo_raw_fk(joint_names, q_sets):
    robot = placo.RobotWrapper(str(OPENARM_RIGHT_DIR))
    frames = list(robot.frame_names())
    out = {f: np.empty((len(q_sets), 4, 4)) for f in frames}
    for k, q in enumerate(q_sets):
        for name, v in zip(joint_names, q):
            robot.set_joint(name, float(v))
        robot.update_kinematics()
        for f in frames:
            out[f][k] = robot.get_T_world_frame(f)
    return out, frames, list(robot.joint_names())


def _mujoco_raw_fk(model, joint_names, q_sets):
    data = mujoco.MjData(model)
    adr = [model.joint(n).qposadr[0] for n in joint_names]
    bodies = [model.body(i).name for i in range(model.nbody)]
    sites = [model.site(i).name for i in range(model.nsite)]
    out = {}
    for b in bodies:
        out[f"body/{b}"] = np.empty((len(q_sets), 12))
    for s in sites:
        out[f"site/{s}"] = np.empty((len(q_sets), 12))
    for k, q in enumerate(q_sets):
        data.qpos[:] = model.qpos0
        data.qpos[adr] = q
        mujoco.mj_kinematics(model, data)
        for i, b in enumerate(bodies):
            out[f"body/{b}"][k] = np.concatenate([data.xpos[i], data.xmat[i]])
        for i, s in enumerate(sites):
            out[f"site/{s}"][k] = np.concatenate([data.site_xpos[i], data.site_xmat[i]])
    return out


def _repo_fk_ik(arm_q_sets, rng):
    """FK/IK through the repo's own OpenArm binding (mimic coupling applied)."""
    from openarm_gripette_simu import kinematics as K

    out = {}
    kin = K.Kinematics()
    frames = list(kin.robot.frame_names())
    for f in frames:
        out[f"fk/{f}"] = np.stack([kin.forward(q, frame=f) for q in arm_q_sets])
    # The CONTROL pose (forward's default frame), under its own key: since N2
    # it is the virtual frame P (dcam_left . offset), not a URDF frame, and
    # fk/<dcam_left> above is the raw eye. Before N2 it was the oak_l frame.
    out["fk_control_pose"] = np.stack([kin.forward(q) for q in arm_q_sets])

    # IK targets: FK of random arm configs, for the three frames IK accepts.
    lo = np.array([kin.robot.get_joint_limits(n)[0] for n in K.ARM_JOINT_NAMES])
    hi = np.array([kin.robot.get_joint_limits(n)[1] for n in K.ARM_JOINT_NAMES])
    q_targets = rng.uniform(lo, hi, size=(N_IK_TARGETS, len(lo)))
    out["ik_q_targets"] = q_targets
    # Each weighting in its own minimal fresh interpreter (ik_worker.py):
    # placo's IK result depends on the process environment at ~1e-10 rad
    # (measured with model and code unchanged), so it is pinned there.
    for weight_tag, ow in (("ow1", 1.0), ("ow10", 10.0)):
        out.update({f"ik/{weight_tag}/{k}": v
                    for k, v in _run_ik_worker(ow, q_targets).items()})
    return out, frames


def _run_ik_worker(ow, q_targets):
    with tempfile.TemporaryDirectory() as tmp:
        tq, ts, to = (os.path.join(tmp, n) for n in ("q.npy", "seed.npy", "out.npz"))
        np.save(tq, q_targets)
        np.save(ts, IK_SEED_Q)
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p),
                   OMP_NUM_THREADS="1")
        subprocess.run([sys.executable, str(Path(__file__).with_name("ik_worker.py")),
                        repr(ow), tq, ts, to], check=True, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with np.load(to) as z:
            return {k: z[k] for k in z.files}


# ---------------------------------------------------------------- scene

def _load_eval_scene():
    # The repo's own loader, as the OpenArm package exports it (before #42 it
    # re-exported gripette_sim's unchanged; after, with the camera site bound).
    from openarm_gripette_simu.simulation import _load_model
    return _load_model(EVAL_SCENE)


def _pedestal(model, arm_q_sets):
    from openarm_gripette_simu.pedestal import PedestalClearance
    pc = PedestalClearance(model)
    return {"pedestal/clearance": np.array([pc.clearance(q) for q in arm_q_sets]),
            "pedestal/n_geoms": np.array([len(pc.arm_geom_ids)])}


def _sim_run(model):
    """Fixed command schedule on every actuator (by model index), no render."""
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    # Start the arm at the server's IK seed, mimic negated (same as
    # Simulation.reset_joints), so the gripper is above the table.
    hinge_adr = {model.joint(j).name: model.jnt_qposadr[j] for j in range(model.njnt)}
    act_joint = [model.joint(model.actuator_trnid[a, 0]).name for a in range(model.nu)]
    for name, v in zip(act_joint[:7], IK_SEED_Q):
        data.qpos[hinge_adr[name]] = v
    for e in range(model.neq):
        if model.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT:
            j1, j2 = model.eq_obj1id[e], model.eq_obj2id[e]
            data.qpos[model.jnt_qposadr[j1]] = (
                model.eq_data[e, 1] * data.qpos[model.jnt_qposadr[j2]])
    base = np.array([data.qpos[hinge_adr[n]] for n in act_joint])
    mujoco.mj_forward(model, data)
    t_idx = np.arange(model.nu)
    rec = {k: [] for k in ("qpos", "qvel", "ctrl", "actuator_force", "ncon")}
    for step in range(SIM_STEPS):
        t = step * model.opt.timestep
        data.ctrl[:] = base + 0.3 * np.sin(2 * np.pi * (0.3 + 0.1 * t_idx) * t)
        # fingers: close in the second half
        if step > SIM_STEPS // 2:
            data.ctrl[-2:] = 1.2
        mujoco.mj_step(model, data)
        if step % SIM_RECORD_EVERY == 0:
            rec["qpos"].append(data.qpos.copy())
            rec["qvel"].append(data.qvel.copy())
            rec["ctrl"].append(data.ctrl.copy())
            rec["actuator_force"].append(data.actuator_force.copy())
            rec["ncon"].append(data.ncon)
    return {f"sim/{k}": np.array(v) for k, v in rec.items()}


# ---------------------------------------------------------------- summary

def _name(model, objtype, i):
    return mujoco.mj_id2name(model, objtype, i) if i >= 0 else None


def _summary(model, xml_path=None):
    """Structural summary, names + exact float values (as repr strings)."""
    O = mujoco.mjtObj
    f = lambda a: [repr(float(x)) for x in np.ravel(a)]  # noqa: E731
    s = {"nq": model.nq, "nv": model.nv, "nu": model.nu, "nbody": model.nbody,
         "njnt": model.njnt, "ngeom": model.ngeom, "nsite": model.nsite,
         "ncam": model.ncam, "neq": model.neq, "nexclude": model.nexclude}
    s["bodies"] = [{
        "name": model.body(i).name,
        "parent": model.body(model.body_parentid[i]).name,
        "pos": f(model.body_pos[i]), "quat": f(model.body_quat[i]),
        "mass": f(model.body_mass[i]), "inertia": f(model.body_inertia[i]),
        "ipos": f(model.body_ipos[i]), "iquat": f(model.body_iquat[i]),
    } for i in range(model.nbody)]
    s["joints"] = [{
        "name": model.joint(j).name, "type": int(model.jnt_type[j]),
        "body": model.body(model.jnt_bodyid[j]).name,
        "axis": f(model.jnt_axis[j]), "pos": f(model.jnt_pos[j]),
        "limited": int(model.jnt_limited[j]), "range": f(model.jnt_range[j]),
        "qposadr": int(model.jnt_qposadr[j]),
        "armature": f(model.dof_armature[model.jnt_dofadr[j]]),
        "frictionloss": f(model.dof_frictionloss[model.jnt_dofadr[j]]),
        "damping": f(model.dof_damping[model.jnt_dofadr[j]]),
    } for j in range(model.njnt)]
    s["geoms"] = [{
        "name": model.geom(g).name, "body": model.body(model.geom_bodyid[g]).name,
        "type": int(model.geom_type[g]), "size": f(model.geom_size[g]),
        "contype": int(model.geom_contype[g]), "conaffinity": int(model.geom_conaffinity[g]),
        "group": int(model.geom_group[g]), "mesh": _name(model, O.mjOBJ_MESH, model.geom_dataid[g]),
        "pos": f(model.geom_pos[g]), "quat": f(model.geom_quat[g]),
        "friction": f(model.geom_friction[g]),
    } for g in range(model.ngeom)]
    s["sites"] = [{
        "name": model.site(i).name, "body": model.body(model.site_bodyid[i]).name,
        "pos": f(model.site_pos[i]), "quat": f(model.site_quat[i]),
        "group": int(model.site_group[i]),
    } for i in range(model.nsite)]
    s["cameras"] = [{
        "name": model.camera(i).name, "body": model.body(model.cam_bodyid[i]).name,
        "pos": f(model.cam_pos[i]), "quat": f(model.cam_quat[i]), "fovy": f(model.cam_fovy[i]),
    } for i in range(model.ncam)]
    s["actuators"] = [{
        "name": model.actuator(a).name,
        "joint": _name(model, O.mjOBJ_JOINT, model.actuator_trnid[a, 0]),
        "gainprm": f(model.actuator_gainprm[a, :3]), "biasprm": f(model.actuator_biasprm[a, :3]),
        "ctrlrange": f(model.actuator_ctrlrange[a]),
        "forcerange": f(model.actuator_forcerange[a]),
    } for a in range(model.nu)]
    s["exclude"] = sorted(
        sorted([model.body(int(p >> 16)).name, model.body(int(p & 0xFFFF)).name])
        for p in model.exclude_signature)
    s["equality"] = [{
        "type": int(model.eq_type[e]),
        "obj1": _name(model, O.mjOBJ_JOINT if model.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT
                      else O.mjOBJ_BODY, model.eq_obj1id[e]),
        "obj2": _name(model, O.mjOBJ_JOINT if model.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT
                      else O.mjOBJ_BODY, model.eq_obj2id[e]),
        "data": f(model.eq_data[e]),
    } for e in range(model.neq)]
    s["masses"] = {"total": repr(float(model.body_mass.sum()))}
    if xml_path is not None:
        # Compiled models drop default-class names; read them from the XML:
        # per body, the ordered list of geom classes.
        root = ET.parse(xml_path).getroot()
        s["geom_classes"] = {
            b.get("name"): [g.get("class") for g in b.findall("geom")]
            for b in root.iter("body")}
        s["default_classes"] = [d.get("class") for d in root.iter("default")
                                if d.get("class")]
    return s


# ---------------------------------------------------------------- build

def build():
    """Return (arrays, summary): arrays is {key: ndarray}, summary is JSON-able."""
    rng = np.random.default_rng(SEED)
    robot_model = mujoco.MjModel.from_xml_path(str(OPENARM_RIGHT_XML))
    limits = _hinges(robot_model)
    joint_names = [n for n, _, _ in limits]
    q_sets = _q_sets(limits, rng)

    arrays = {"q_sets": q_sets}
    placo_fk, placo_frames, placo_joints = _placo_raw_fk(joint_names, q_sets)
    arrays.update({f"placo_fk/{k}": v for k, v in placo_fk.items()})
    arrays.update({f"mj_fk/{k}": v for k, v in
                   _mujoco_raw_fk(robot_model, joint_names, q_sets).items()})

    # Arm-only q sets for the repo API: the 7 actuated arm joints (the first
    # 7 actuators), same construction.
    from openarm_gripette_simu.kinematics import ARM_JOINT_NAMES
    arm_limits = [lim for lim in limits if lim[0] in ARM_JOINT_NAMES]
    arm_limits.sort(key=lambda lim: ARM_JOINT_NAMES.index(lim[0]))
    arm_q_sets = _q_sets(arm_limits, rng)
    arrays["arm_q_sets"] = arm_q_sets
    repo, repo_frames = _repo_fk_ik(arm_q_sets, rng)
    arrays.update({f"repo/{k}": v for k, v in repo.items()})

    scene = _load_eval_scene()
    arrays.update(_pedestal(scene, arm_q_sets))
    arrays.update(_sim_run(scene))

    summary = {
        "mjcf_hinge_order": joint_names,
        "placo_joint_order": placo_joints,
        "placo_frame_order": placo_frames,
        "repo_frame_order": repo_frames,
        "repo_arm_joint_names": list(ARM_JOINT_NAMES),
        "robot_xml": _summary(robot_model, OPENARM_RIGHT_XML),
        "eval_scene": _summary(scene),
    }
    return arrays, summary


# ---------------------------------------------------------------- compare

# Summary fields that hold asset names (CAD part names), not model names: a
# mesh may share its spelling with an old link name but is NOT renamed.
_NOT_NAMES = {"mesh"}


def map_names(obj, name_map):
    """Recursively rename every string value and dict key through name_map,
    except asset-name fields (_NOT_NAMES)."""
    if isinstance(obj, str):
        return name_map.get(obj, obj)
    if isinstance(obj, list):
        return [map_names(x, name_map) for x in obj]
    if isinstance(obj, dict):
        return {map_names(k, name_map): (v if k in _NOT_NAMES else map_names(v, name_map))
                for k, v in obj.items()}
    return obj


def map_key(key, name_map):
    head, _, last = key.rpartition("/")
    return f"{head}/{name_map.get(last, last)}" if head else name_map.get(last, last)


def compare(before_arrays, before_summary, after_arrays, after_summary,
            name_map, atol=0.0):
    """List of differences after renaming `before` through name_map.
    atol=0 means bit-identical (array_equal on the raw values)."""
    diffs = []
    mapped = {map_key(k, name_map): k for k in before_arrays}
    for k in sorted(set(mapped) | set(after_arrays)):
        if k not in after_arrays:
            diffs.append(f"missing after: {k} (was {mapped[k]})")
            continue
        if k not in mapped:
            diffs.append(f"new after: {k}")
            continue
        a, b = before_arrays[mapped[k]], after_arrays[k]
        if a.shape != b.shape:
            diffs.append(f"shape {k}: {a.shape} -> {b.shape}")
        elif atol == 0.0:
            if a.tobytes() != b.tobytes():
                diffs.append(f"values {k}: max |d| = {np.max(np.abs(a - b)):.3g}")
        elif not np.allclose(a, b, rtol=0.0, atol=atol):
            diffs.append(f"values {k}: max |d| = {np.max(np.abs(a - b)):.3g} > {atol}")
    ms = map_names(before_summary, name_map)
    for k in sorted(set(ms) | set(after_summary)):
        if ms.get(k) != after_summary.get(k):
            diffs.append(f"summary {k} differs")
    return diffs


def load(prefix):
    prefix = Path(prefix)
    with np.load(prefix.with_suffix(".npz")) as z:
        arrays = {k: z[k] for k in z.files}
    return arrays, json.loads(prefix.with_suffix(".json").read_text())


def save(prefix, arrays, summary):
    prefix = Path(prefix)
    np.savez_compressed(prefix.with_suffix(".npz"), **arrays)
    prefix.with_suffix(".json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    arrays, summary = build()
    save(sys.argv[1], arrays, summary)
    print(f"{len(arrays)} arrays, {sum(a.size for a in arrays.values())} values")

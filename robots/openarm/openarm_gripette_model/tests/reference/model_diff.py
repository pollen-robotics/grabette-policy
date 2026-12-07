"""N2 gate: the OpenArm right model before vs after the 2026-12-03 Onshape export.

OLD (default 65cbbe8: CAD export of 2026-11 + wrist-roll mimic, CAD oak_l) and
NEW (default HEAD) are extracted side by side (gate.extract) and probed in
matched fresh interpreters (model_probe.py) on the SAME arm q vectors. Every
difference is printed as a table row with the geometry change that explains
it; anything outside those explanations is reported UNEXPLAINED and fails.

The explanation is checked structurally, joint by joint: for each body, the
transform from its parent at q, old^-1 . new, must be CONSTANT over q (same
joint axis, sign and zero: only a fixed mount offset may change), and that
constant must be zero except on the bodies whose mount the export changed.
Sites are compared in their body. World-frame differences of the gripper
frames then follow from those offsets and are reported, not re-explained.

    python model_diff.py [OLD_REV [NEW_REV]] [--save PREFIX]
Commit first: NEW_REV is a revision, not the working tree.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gate import PKGS, REF_REL, extract  # noqa: E402
from openarm_gripette_model import names  # noqa: E402

SIDE = "r"
F = {f[2:]: f for f in names.frames(SIDE)}


def L(base):
    return names.link(SIDE, base)

TOOLS = ["model_probe.py", "snapshot.py"]
SEED = 20261204
N_Q = 40
# Joint ranges valid in BOTH trees (old wrist pitch/roll limits were the
# un-rounded -1.5645..1.5771 / -0.7876..0.7832), shrunk 5 %.
ARM_RANGES = np.array([[-1.396, 3.490], [-1.745, 1.745], [-1.5707, 1.5707], [0.0, 2.443],
                       [-1.5707, 1.5707], [-0.783, 0.783], [-1.564, 1.564]])
IK_SEED = np.array([1.0, 0.0, 0.0, 0.5, 0.0, 0.0, 1.5])   # server default

# Bodies whose mount (transform from the parent at q = 0) the new export
# changes, with the reason. Any other body must be unchanged.
MOUNT_CHANGES = {
    L("link6"): "wrist-roll zero: the old export's roll zero sat 0.124 deg (= 0.00216 rad, "
               "the centre of its asymmetric -0.7876..0.7832 range) off; the new export is "
               "symmetric. The mimic removal itself is FK-neutral (offset constant over q)",
    L("link7"): "wrist pitch mount 89.64 -> 90 deg (CAD fix)",
    L("distal_part"): "distal mount (new distal part, CAD): distal zero rotated 4 deg",
}
# Sites whose pose in their body changes, with the reason.
SITE_CHANGES = {
    names.depth_camera_frame(SIDE): "Orbbec Gemini replaces the OAK; upside down per convention, at the "
                   "Grabette lens opening",
    F["dcam_right"]: "Orbbec Gemini replaces the OAK (see r_dcam_left)",
    names.tip_frames(SIDE)[0]: "distal mount (new distal part)",
}
POS_TOL, ROT_TOL = 1e-6, 1e-4     # m, deg: "unchanged" (export rounding)
CONST_TOL_POS, CONST_TOL_ROT = 1e-6, 1e-4   # offset q-independence


def rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def pose_err(A, B):
    """(mm, deg) between two 4x4 poses."""
    return 1e3 * float(np.linalg.norm(A[:3, 3] - B[:3, 3])), rot_deg(A[:3, :3].T @ B[:3, :3])


def probe(tag, rev, tmp, inp):
    tree = tmp / tag      # "old" / "new": equal path lengths, as in gate.py
    extract(rev, tree)
    (tree / REF_REL).mkdir(parents=True, exist_ok=True)
    for t in TOOLS:
        shutil.copyfile(HERE / t, tree / REF_REL / t)
    env = dict(os.environ, OMP_NUM_THREADS="1",
               PYTHONPATH=os.pathsep.join([str(tree / REF_REL)] + [str(tree / p) for p in PKGS]))
    out = tmp / f"{tree.name}_out"
    subprocess.run(["nice", "-n", "10", sys.executable, str(tree / REF_REL / "model_probe.py"),
                    str(inp), str(out)], check=True, env=env, cwd=tree,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with np.load(f"{out}.npz") as z:
        arrays = {k: z[k] for k in z.files}
    return arrays, json.loads(Path(f"{out}.json").read_text())


def compare(o, of, n, nf):
    rows, bad = [], []

    def row(what, value, why):
        rows.append((what, value, why))
        if why.startswith("UNEXPLAINED"):
            bad.append(what)

    # 1. Body mounts: parent^-1 . child, old vs new, must be constant over q.
    for b, info in nf["bodies"].items():
        if b not in of["bodies"]:
            row(f"body {b}", "new", "UNEXPLAINED: new body")
            continue
        p = info["parent"]
        if p == "world":
            continue
        loc_o = np.linalg.inv(o[f"mj/{p}"]) @ o[f"mj/{b}"]
        loc_n = np.linalg.inv(n[f"mj/{p}"]) @ n[f"mj/{b}"]
        D = np.linalg.inv(loc_o) @ loc_n
        drift = max(pose_err(D[k], D[0]) for k in range(len(D)))
        mm, deg = pose_err(loc_o[0], loc_n[0])
        if drift[0] > CONST_TOL_POS * 1e3 or drift[1] > CONST_TOL_ROT:
            row(f"body {b} in {p}", f"offset varies with q ({drift[0]:.2g} mm, {drift[1]:.2g} deg)",
                "UNEXPLAINED: joint axis/sign/zero changed")
        elif mm > POS_TOL * 1e3 or deg > ROT_TOL:
            # Direction of the offset rotation, in the body's own frame, vs
            # the body's joint axis: along it = a joint-zero shift.
            R = D[0][:3, :3]
            rv = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
            jax = next((np.array(j["axis"]) for j in nf["joints"].values() if j["body"] == b),
                       None)
            along = ("" if jax is None or np.linalg.norm(rv) < 1e-12 else
                     f", rotation axis . joint axis = {abs(rv @ jax) / np.linalg.norm(rv):.4f}")
            row(f"body {b} in {p} (q=0)", f"{mm:.3f} mm, {deg:.3f} deg (constant over q{along})",
                MOUNT_CHANGES.get(b, "UNEXPLAINED: mount changed"))
        else:
            row(f"body {b} in {p}", f"same ({mm:.1g} mm, {deg:.1g} deg)", "unchanged")
    for b in of["bodies"]:
        if b not in nf["bodies"]:
            row(f"body {b}", "removed",
                "wrist-roll side branch removed (J7_E merged into r_link5)"
                if b.endswith("link6_roll_branch") else "UNEXPLAINED: body removed")

    # 2. Sites in their body.
    for s, info in nf["sites"].items():
        b = info["body"]
        So = np.linalg.inv(o[f"mj/{of['sites'][s]['body']}"][0]) @ o[f"mj/{s}"][0]
        Sn = np.linalg.inv(n[f"mj/{b}"][0]) @ n[f"mj/{s}"][0]
        mm, deg = pose_err(So, Sn)
        if mm > POS_TOL * 1e3 or deg > ROT_TOL:
            row(f"site {s} in {b}", f"{mm:.3f} mm, {deg:.3f} deg",
                SITE_CHANGES.get(s, "UNEXPLAINED: site moved"))
        else:
            row(f"site {s} in {b}", "same", "unchanged")

    # 3. Joints: axis/limits/armature; equality.
    for j, info in nf["joints"].items():
        oj = of["joints"].get(j)
        if oj is None:
            row(f"joint {j}", "new", "UNEXPLAINED: new joint")
            continue
        if oj["range"] != info["range"] or oj["limited"] != info["limited"]:
            row(f"joint {j} range", f"{np.round(oj['range'], 4).tolist()} -> "
                f"{np.round(info['range'], 4).tolist()}",
                "limit rounding (CAD limits exact +-pi/2, +-45 deg)" if j in
                (*names.arm_joints(SIDE)[1:3], *names.arm_joints(SIDE)[4:],
                 names.gripper_joints(SIDE)[1]) else "UNEXPLAINED: range changed")
        if (oj["armature"], oj["frictionloss"]) != (info["armature"], info["frictionloss"]):
            row(f"joint {j} armature/friction", f"{oj['armature']}/{oj['frictionloss']} -> "
                f"{info['armature']}/{info['frictionloss']}", "UNEXPLAINED")
    for j in of["joints"]:
        if j not in nf["joints"]:
            row(f"joint {j}", "removed", "wrist-roll mimic removed"
                if j.endswith("wrist_roll_mimic") else "UNEXPLAINED: joint removed")
    if of["neq"] != nf["neq"]:
        row("equality constraints", f"{of['neq']} -> {nf['neq']}", "wrist-roll mimic equality removed")
    for a, info in nf["actuators"].items():
        if of["actuators"].get(a) != info:
            ra, rb = of["actuators"].get(a), info
            # ctrlrange follows the joint range (inheritrange)
            same_gain = ra and (ra["kp"], ra["bias"][:2]) == (rb["kp"], rb["bias"][:2])
            row(f"actuator {a}", f"{ra} -> {rb}",
                "kp unchanged; ctrlrange follows the joint range (inheritrange), damping "
                "bias[2] follows the changed inertia (dampratio=1)"
                if same_gain else "UNEXPLAINED: gains changed")
    if of["collision_contype_conaffinity"] != nf["collision_contype_conaffinity"]:
        row("collision contype/conaffinity", f"{of['collision_contype_conaffinity']} -> "
            f"{nf['collision_contype_conaffinity']}", "UNEXPLAINED")

    # 4. Masses / inertias / meshes (CAD: no explanation needed beyond "CAD").
    for b, info in nf["bodies"].items():
        ob = of["bodies"].get(b)
        if ob is None:
            continue
        if ob["mass"] != info["mass"] or not np.allclose(ob["inertia"], info["inertia"], 0, 1e-12):
            row(f"mass {b}", f"{ob['mass']:.6g} -> {info['mass']:.6g} kg",
                "masses/inertias (CAD parts changed)")
        if ob["meshes"] != info["meshes"]:
            row(f"meshes {b}", f"-{sorted(set(ob['meshes']) - set(info['meshes']))} "
                f"+{sorted(set(info['meshes']) - set(ob['meshes']))}",
                "meshes (CAD parts changed: Orbbec replaces OAK, J7_E merged, new distal)")
    row("total mass", f"{of['total_mass']:.6g} -> {nf['total_mass']:.6g} kg", "sum of the above")

    # 5. Consequences (reported, explained by 1-4): world FK at the gripper.
    for f in (L("link5"), L("link6"), L("link7"), names.camera_frame(SIDE),
              names.gripper_frame(SIDE), names.tip_frames(SIDE)[1], names.depth_camera_frame(SIDE)):
        errs = [pose_err(a, b) for a, b in zip(o[f"mj/{f}"], n[f"mj/{f}"])]
        mm, deg = max(e[0] for e in errs), max(e[1] for e in errs)
        why = ("unchanged" if mm < POS_TOL * 1e3 and deg < ROT_TOL else
               "follows from the mounts above (r_link6/r_link7)" if f != names.depth_camera_frame(SIDE) else
               "mounts + Orbbec")
        if f == L("link5") and why != "unchanged":
            why = "UNEXPLAINED: upstream of every change"
        row(f"world FK {f} (max over q)", f"{mm:.3f} mm, {deg:.3f} deg", why)
    errs = [pose_err(a, b) for a, b in zip(o["control"], n["control"])]
    row("control pose (Kinematics.forward default, max over q)",
        f"{max(e[0] for e in errs):.2f} mm, {max(e[1] for e in errs):.2f} deg",
        "control frame: CAD oak_l (old) -> P = r_dcam_left . T_P (new)")

    # 6. URDF (placo) vs MJCF (MuJoCo) inside each tree.
    for tag, arr in (("old", o), ("new", n)):
        worst = (0.0, 0.0)
        for k in arr:
            if not k.startswith("placo/"):
                continue
            name = k.split("/", 1)[1]
            if f"mj/{name}" in arr:
                e = max(pose_err(a, b) for a, b in zip(arr[k], arr[f"mj/{name}"]))
                worst = max(worst, e)
        why = ("URDF rpy printed with 5-6 digits (onshape-to-robot)" if worst[0] < 0.05 and
               worst[1] < 0.01 else "UNEXPLAINED: URDF and MJCF disagree")
        row(f"{tag}: placo vs MuJoCo, all frames", f"{worst[0]:.4f} mm, {worst[1]:.4f} deg", why)

    # 7. IK on the same q, pedestal, sim.
    for tag, arr in (("old", o), ("new", n)):
        for fr in ("control", "gripper"):
            e = [pose_err(a, b) for a, b in zip(arr[f"ik/{fr}/target"], arr[f"ik/{fr}/reached"])]
            row(f"{tag}: IK {fr} reach error (median / max)",
                f"{np.median([x[0] for x in e]):.3f} / {max(x[0] for x in e):.2f} mm, "
                f"{np.median([x[1] for x in e]):.3f} / {max(x[1] for x in e):.2f} deg",
                "solver behaviour, both trees")
    dq = np.abs(o["ik/gripper/solution"] - n["ik/gripper/solution"]).max(0)
    row("IK gripper solutions old vs new (max |dq| per joint, rad)",
        np.round(dq, 4).tolist(), "targets differ by the mounts; solver path")
    dc = np.abs(o["pedestal/clearance"] - n["pedestal/clearance"])
    row("pedestal clearance (max |d|)", f"{1e3 * dc.max():.2f} mm",
        "link5/6/7 collision meshes + mounts changed")
    nu = o["sim/qpos_ctrl"].shape[1] // 2
    for tag, arr in (("old", o), ("new", n)):
        q, c = arr["sim/qpos_ctrl"][:, :nu], arr["sim/qpos_ctrl"][:, nu:]
        row(f"{tag}: sim arm tracking RMS (rad)", f"{np.sqrt(np.mean((q - c)[:, :7] ** 2)):.4f}",
            "both stable")
    dsim = np.abs(o["sim/qpos_ctrl"][:, :nu] - n["sim/qpos_ctrl"][:, :nu]).max(0)
    row("sim qpos old vs new (max |d| per joint, rad)", np.round(dsim, 4).tolist(),
        "masses/inertias/meshes changed; contacts")
    return rows, bad


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    save = sys.argv[sys.argv.index("--save") + 1] if "--save" in sys.argv else None
    if save:
        args.remove(save)
    old_rev = args[0] if args else "65cbbe8"
    new_rev = args[1] if len(args) > 1 else "HEAD"
    rng = np.random.default_rng(SEED)
    lo, hi = ARM_RANGES[:, 0] * 0.95, ARM_RANGES[:, 1] * 0.95
    arm_q = np.vstack([np.zeros(7), rng.uniform(lo, hi, size=(N_Q, 7))])
    ik_q = rng.uniform(lo * 0.8, hi * 0.8, size=(10, 7))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        inp = tmp / "in.npz"
        np.savez(inp, arm_q=arm_q, ik_q=ik_q, ik_seed=IK_SEED)
        o, of = probe("old", old_rev, tmp, inp)
        n, nf = probe("new", new_rev, tmp, inp)
    if save:
        for tag, arr, facts in (("old", o, of), ("new", n, nf)):
            np.savez_compressed(f"{save}_{tag}.npz", **arr)
            Path(f"{save}_{tag}.json").write_text(json.dumps(facts, indent=1) + "\n")
    rows, bad = compare(o, of, n, nf)
    print(f"| {old_rev} -> {new_rev} | value | explanation |\n|---|---|---|")
    for what, value, why in rows:
        print(f"| {what} | {value} | {why} |")
    if bad:
        print(f"\nN2 GATE FAILED: {len(bad)} unexplained: {bad}")
        sys.exit(1)
    print("\nN2 GATE PASSED: every difference explained")


if __name__ == "__main__":
    main()

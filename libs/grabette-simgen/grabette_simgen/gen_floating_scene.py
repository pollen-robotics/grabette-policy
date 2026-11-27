"""Generate simgen's floating-Gripette scene rooted at a rig's SLAM pose frame.

Adapted from openarm_gripette_simu/scenes/gen_grabette_grasp.py (which roots the
gripper at the old OAK `oak_l` site). Structure:

  grabette_root            frame == the pose frame (site ROOT_SITE of the model),
  │                        freejoint, welded to the mocap (identity relpose)
  └─ grip_r                fixed (body/thumb side, carries the camera + grip_soft_tip_r)
     ├─ gripette_cam        the model's `camera` site, turned 180 deg about x
     │                      (MuJoCo cameras look along -z)
     └─ proximal_bend_r     proximal hinge  [-pi/2, 0]   (see SIM CONVENTION)
        └─ distal_r         distal hinge    [0, pi/2]    (carries distal_soft_tip)

Every geom / inertial is copied verbatim (each stays in its own body frame); only
the body -> body transforms come from MuJoCo FK at q = 0. Collision is enabled
ONLY on the two soft tips. Table, cube, lights, mocap, defaults, actuators and
weld are spliced from the template scene (the old grabette_grasp.xml), so the
physics tuning is the one every simgen task was built on.

SIM CONVENTION. The new model (grabette aruco-cube-frame URDF, commit 14d0296)
closes its `proximal` joint toward POSITIVE (range [0, pi/2], = the real data
convention); the old model closed it toward NEGATIVE. simgen's sim convention
(writer.sim_grip_to_real, the frames / localize helpers, the floating
embodiment's limits) is the old one, so the generator flips the proximal hinge
(axis and range negated): same geometry, sim proximal = -URDF proximal =
-real proximal. tests/test_rig.py pins this against the URDF.

Input: an export of the grabette `grabette_right` model (robot.xml + assets/
with the LFS meshes resolved), e.g. of grabette commit 14d0296:
    git -C grabette worktree add /tmp/gr 14d0296 && git -C /tmp/gr lfs pull
    MODEL_DIR=/tmp/gr/packages/grabette/urdf/grabette_right
Usage:
    python -m grabette_simgen.gen_floating_scene MODEL_DIR [--root-site dcam_left]
writes assets/grabette_right_<root site>/{grabette_grasp.xml, meshes/, grabette_right.urdf,
provenance.json}.
"""
import argparse
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import openarm_gripette_simu

HERE = Path(__file__).resolve().parent
TEMPLATE = (Path(openarm_gripette_simu.__file__).resolve().parent.parent
            / "scenes" / "grabette_grasp.xml")
SOFT = {"grip_soft_tip_r", "distal_soft_tip"}          # the only colliding meshes
GRIPPER_BODIES = ("grip_r", "proximal_bend_r", "distal_r")
# MuJoCo cameras view along -z; the model's camera site has +z as optical axis.
CAM_CORRECTION = np.array([0.0, 1.0, 0.0, 0.0])        # 180 deg about x (w, x, y, z)
CAM_FOVY = 130                                         # = gripette_sim.camera.PINHOLE_FOVY


def _q_of(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).reshape(9))
    return q


def _inv(p, q):
    qi, pi = np.zeros(4), np.zeros(3)
    mujoco.mju_negQuat(qi, q)
    mujoco.mju_rotVecQuat(pi, -p, qi)
    return pi, qi


def _mul(pa, qa, pb, qb):
    pr, qr = np.zeros(3), np.zeros(4)
    mujoco.mju_rotVecQuat(pr, pb, qa)
    mujoco.mju_mulQuat(qr, qa, qb)
    return pr + pa, qr


def _rel(a, b):
    """Pose a expressed in b's frame."""
    return _mul(*_inv(*b), *a)


def _fmt(v) -> str:
    return " ".join(f"{x:.7g}" for x in v)


def generate(model_dir: Path, root_site: str, out_dir: Path, urdf: Path | None = None) -> Path:
    """Write the scene (+ meshes, provenance) to out_dir; returns the scene path."""
    model_dir, out_dir = Path(model_dir), Path(out_dir)
    m = mujoco.MjModel.from_xml_path(str(model_dir / "robot.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    def bpose(n):
        i = m.body(n).id
        return d.xpos[i].copy(), _q_of(d.xmat[i])

    def spose(n):
        i = m.site(n).id
        return d.site_xpos[i].copy(), _q_of(d.site_xmat[i])

    grip_in_root = _rel(bpose("grip_r"), spose(root_site))
    cam_in_grip = _rel(spose("camera"), bpose("grip_r"))
    camq = np.zeros(4)
    mujoco.mju_mulQuat(camq, cam_in_grip[1], CAM_CORRECTION)
    prox_in_grip = _rel(bpose("proximal_bend_r"), bpose("grip_r"))
    dist_in_prox = _rel(bpose("distal_r"), bpose("proximal_bend_r"))

    src = ET.parse(model_dir / "robot.xml").getroot()

    def find_body(name):
        return next(b for b in src.iter("body") if b.get("name") == name)

    def inertial_xml(name):
        return ET.tostring(find_body(name).find("inertial"), encoding="unicode").strip()

    def geoms_xml(name, indent):
        out = []
        for g in find_body(name).findall("geom"):
            if g.get("class") != "visual":
                continue
            mesh, mat = g.get("mesh"), g.get("material")
            pos, quat = g.get("pos", "0 0 0"), g.get("quat", "1 0 0 0")
            out.append(f'<geom type="mesh" class="visual" pos="{pos}" quat="{quat}" '
                       f'mesh="{mesh}" material="{mat}"/>')
            if mesh in SOFT:
                out.append(f'<geom type="mesh" class="collision" pos="{pos}" quat="{quat}" '
                           f'mesh="{mesh}" material="{mat}"/>')
        return ("\n" + indent).join(out)

    def joint_xml(body_name, joint_name, flip):
        j = find_body(body_name).find("joint")            # the model's actual axis + range
        axis = np.array([float(v) for v in j.get("axis").split()])
        lo, hi = (float(v) for v in j.get("range").split())
        if flip:                                          # same motion, opposite sign
            axis, (lo, hi) = -axis, (0.0 - hi, 0.0 - lo)        # 0.0 - x: no "-0.0"
        return (f'<joint name="{joint_name}" type="hinge" axis="{_fmt(axis + 0.0)}" '
                f'range="{lo!r} {hi!r}"/>')

    def site_xml(site_name):
        # group 4: a reference frame only, kept out of the rendered images
        s = next(el for el in src.iter("site") if el.get("name") == site_name)
        return (f'<site name="{site_name}" pos="{s.get("pos", "0 0 0")}" '
                f'quat="{s.get("quat", "1 0 0 0")}" group="4"/>')

    gripper = f'''<body name="grabette_root" pos="0.44 -0.142 0.7" quat="0 1 0 0" childclass="grabette">
      <freejoint name="grabette_freejoint"/>
      <inertial pos="0 0 0" mass="1e-09" fullinertia="1e-09 1e-09 1e-09 0 0 0"/>
      <body name="grip_r" pos="{_fmt(grip_in_root[0])}" quat="{_fmt(grip_in_root[1])}">
        {inertial_xml("grip_r")}
        {geoms_xml("grip_r", "        ")}
        {site_xml("thumb_tip")}
        {site_xml("gripper_center")}
        <camera name="gripette_cam" pos="{_fmt(cam_in_grip[0])}" quat="{_fmt(camq)}" fovy="{CAM_FOVY}"/>
        <body name="proximal_bend_r" pos="{_fmt(prox_in_grip[0])}" quat="{_fmt(prox_in_grip[1])}">
          {joint_xml("proximal_bend_r", "proximal", flip=True)}
          {inertial_xml("proximal_bend_r")}
          {geoms_xml("proximal_bend_r", "          ")}
          <body name="distal_r" pos="{_fmt(dist_in_prox[0])}" quat="{_fmt(dist_in_prox[1])}">
            {joint_xml("distal_r", "distal", flip=False)}
            {inertial_xml("distal_r")}
            {geoms_xml("distal_r", "            ")}
            {site_xml("finger_tip")}
          </body>
        </body>
      </body>
    </body>'''

    # --- splice into a copy of the template (table / cube / lights / mocap / defaults) ---
    tree = ET.parse(TEMPLATE)
    root = tree.getroot()
    root.set("model", f"grabette_grasp_{root_site}")
    root.find("compiler").set("meshdir", "meshes")
    old_asset, src_asset = root.find("asset"), src.find("asset")
    keep = [el for el in old_asset if el.tag == "texture"
            or (el.tag == "material" and not el.get("name", "").endswith("_material"))]
    used = {g.get("mesh") for nm in GRIPPER_BODIES for g in find_body(nm).findall("geom")
            if g.get("class") == "visual"}
    meshes = [el for el in src_asset if el.tag == "mesh" and Path(el.get("file")).stem in used]
    mats = [el for el in src_asset if el.tag == "material"
            and el.get("name", "").rsplit("_material", 1)[0] in used]
    for el in list(old_asset):
        old_asset.remove(el)
    for el in keep + meshes + mats:
        old_asset.append(el)
    wb = root.find("worldbody")
    for i, b in enumerate(list(wb)):
        if b.tag == "body" and b.get("name") == "grabette_root":
            wb.remove(b)
            wb.insert(i, ET.fromstring(gripper))
            break
    else:
        raise ValueError(f"{TEMPLATE}: no grabette_root body")
    ET.indent(tree, space="  ")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "meshes").mkdir(parents=True)
    for el in meshes:
        shutil.copy2(model_dir / "assets" / el.get("file"), out_dir / "meshes" / el.get("file"))
    scene = out_dir / "grabette_grasp.xml"
    header = (f"<!-- GENERATED by grabette_simgen/gen_floating_scene.py (root site '{root_site}'); "
              f"do not edit. See provenance.json. -->\n")
    scene.write_text(header + ET.tostring(root, encoding="unicode") + "\n")
    prov = {
        "generator": "grabette_simgen/gen_floating_scene.py",
        "root_site": root_site,
        "model_robot_xml_sha256": hashlib.sha256((model_dir / "robot.xml").read_bytes()).hexdigest(),
        "template": "openarm_gripette_simu/scenes/grabette_grasp.xml",
        "proximal": "hinge flipped: sim proximal = -model proximal (sim closes toward negative)",
        "meshes": sorted(el.get("file") for el in meshes),
    }
    if urdf is not None:
        shutil.copy2(urdf, out_dir / "grabette_right.urdf")
        prov["urdf"] = {"file": "grabette_right.urdf", "source": str(urdf),
                        "sha256": hashlib.sha256(Path(urdf).read_bytes()).hexdigest()}
    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
    return scene


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model_dir", type=Path, help="grabette_right export (robot.xml + assets/)")
    ap.add_argument("--root-site", default="dcam_left")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="[default: grabette_simgen/assets/grabette_right_<root site>]")
    ap.add_argument("--urdf", type=Path, default=None, help="URDF of the same model, vendored for tests")
    ap.add_argument("--source", default="", help="provenance note (repo, commit) stored in provenance.json")
    a = ap.parse_args()
    out = a.out_dir or HERE / "assets" / f"grabette_right_{a.root_site}"
    scene = generate(a.model_dir, a.root_site, out, a.urdf)
    if a.source:
        p = out / "provenance.json"
        d = json.loads(p.read_text())
        d["model_source"] = a.source
        p.write_text(json.dumps(d, indent=1) + "\n")
    print("wrote", scene)


if __name__ == "__main__":
    main()

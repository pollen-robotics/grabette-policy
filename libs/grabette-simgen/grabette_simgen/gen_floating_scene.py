"""Generate simgen's floating-Gripette scene rooted at a rig's SLAM pose frame.

Adapted from openarm_gripette_simu/scenes/gen_grabette_grasp.py (which roots the
gripper at the old OAK `oak_l` site). Structure (names: grabette_simgen.names, #42 S1; the
model's and the scene's are the same registry names, r_ = the right hand):

  grabette_root            frame == the rig's scene root (names.SCENE_ROOT_IN_GRIP: the pre-D1 r_dcam_right
  │                        eye for the rig id "dcam_left", = the pre-#42 URDF's dcam_left label),
  │                        freejoint, welded to the mocap
  └─ r_grip                fixed (body/thumb side, carries the camera + grip_soft_tip_r pad, and
     │                      the reference sites r_dcam_left / r_dcam_right)
     ├─ r_gripette_cam      the model's `r_camera` site, turned 180 deg about x
     │                      (MuJoCo cameras look along -z)
     └─ r_proximal_bend     joint r_proximal [-pi/2, 0]   (see SIM CONVENTION)
        └─ r_distal         joint r_distal   [0, pi/2]    (carries the distal_soft_tip pad)

Every geom / inertial is copied verbatim (each stays in its own body frame); only
the body -> body transforms come from MuJoCo FK at q = 0. Collision: the two soft
tips and the finger links vs the world, and the distal link vs the housing / fixed finger,
through CoACD convex hulls (see PAD_HULLS / LINK_HULLS / SELF_HULLS). Table, cube, lights, mocap, defaults, actuators and
weld are spliced from the template scene (the old grabette_grasp.xml), so the
physics tuning is the one every simgen task was built on.

SIM CONVENTION. The model (r_grabette export 2026-12-03, as the aruco-cube-frame URDF
before it) closes its proximal joint toward POSITIVE (range [0, pi/2], = the real data
convention, = the device); the OAK-era model closed it toward NEGATIVE. simgen's sim convention
(writer.sim_grip_to_real, the frames / localize helpers, the floating
embodiment's limits) is the old one, so the generator flips the proximal hinge
(axis and range negated): same geometry, sim proximal = -URDF proximal =
-real proximal. tests/test_rig.py pins this against the URDF. Kept as is by #42 S1 (N2's
ruling for openarm_gripette_simu's Grabette scene, the same "sim proximal = -model proximal");
recorded data is unchanged. One convention for every model is an open user decision.

Input: the r_grabette export (robot.xml + assets/; the frozen copy
onshape_exports/2026-12-07-dcam-depth/r_grabette/mjcf (the 2026-12-03 export, dcam eyes at the
measured depth, #42 D1), = the grabette repo's packages/grabette/urdf/
grabette_right on branch refactor/grabette-side-names).
Usage:
    python -m grabette_simgen.gen_floating_scene MODEL_DIR [--rig dcam_left] [--urdf URDF] [--decompose]
writes assets/grabette_right_<rig id>/{grabette_grasp.xml, meshes/, grabette_right.urdf,
provenance.json}.

LEFT HAND (bottle M1). `--side l` (generate(..., side="l")) builds the same scene from the
l_grabette export (onshape_exports/2026-12-07-dcam-depth/l_grabette/mjcf) with the l_ names
(names.for_side("l"): l_grip, l_proximal, l_gripper_center, ...; the scene's own grabette_root_l /
grabette_mocap_l / grabette_freejoint_l), rooted at the left SCENE_ROOT_IN_GRIP, the hulls the
right ones mirrored (mirror_hulls; `--mirror-hulls R_MODEL_DIR` rebuilds them), into
assets/grabette_left_<rig id>/. The right scene (default side) is unchanged, byte for byte.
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

from . import names

HERE = Path(__file__).resolve().parent
TEMPLATE = (Path(openarm_gripette_simu.__file__).resolve().parent.parent
            / "scenes" / "grabette_grasp.xml")
# Finger collision (Tasks 18, 22). MuJoCo collides a mesh as its convex hull, and the pads,
# finger links and housing are concave (a single hull fills the finger opening / overfills a
# pad by up to ~4 mm at the cube contact: the "glued cube" of Task 18), so they collide through
# a CoACD convex decomposition: HULLS_DIR/<mesh>_hull<k>.obj in the mesh's own (STL) frame,
# placed with the visual geom's pos/quat; provenance in HULLS_DIR/hulls.json (`--decompose`
# rebuilds them). Roles:
# * PAD_HULLS (Task 22; class "collision", geoms <mesh>_hull<k>, the floating embodiment's
#   finger tips): the two soft pads vs the world (cube, tray, table, distractors), finer
#   (COACD_THRESHOLD_MESH) so the collision volume stays within ~0.5 mm of the true pad.
#   Their friction is the class default (as the single-hull pad geoms had), their solref is
#   PAD_SOLREF (the single hulls had the default 0.02): with the soft default the cube, squeezed
#   2-4 mm into the union of hulls, stays wedged in the thumb pad's concave corner after the
#   fingers open (friction 2 on three cube faces) and is carried off by the retreat; this
#   dropped 6 styles from the pool (Task 22 report). PAD_SOLREF = the free objects' own solref
#   (shapes._FREE_CONTACT), so a pad-cube contact is as stiff as a cube-table one.
# * LINK_HULLS (class "collision"): the moving finger links vs the world. pivot_bot_r (Task 22
#   round 2, user ruling): the pivot cap under the proximal link (a Grabette-only part, not on
#   the Gripette), visual-only before; it dipped 1.0-1.4 mm into the table in styles 22 / 26.
#   No self pairs: on the true meshes the proximal link's parts meet grip_r only past 104 deg.
# * SELF_HULLS (class "self_collision", contype = conaffinity = 0): surfaces that only take
#   part in the explicit <pair>s of finger self-collision.
# Pairs: every hull of the distal link (distal_r + its pad) vs every hull of the fixed side
# (grip_r housing + fixed pad) that can come within PAIR_PRUNE_M of it over the joint range,
# EXCEPT pad vs pad (Task 22): the real pads are soft and are squeezed into each other (up to
# ~3 mm in the real demos, Task 18), so the fingers closing on nothing stop at the proximal
# joint limit (90 deg; real data max 89.4 deg) with the pads overlapping, not short of it.
# Measured on the true meshes (Task 18 report), the other combinations cannot touch inside the
# joint ranges: the proximal link meets grip_r only past proximal 104 deg, the distal meets the
# proximal link only past distal 90.5 deg (both limits are 90 deg).
HULLS_DIR = HERE / "assets" / "collision_hulls"
PAD_HULLS = ("grip_soft_tip_r", "distal_soft_tip")
LINK_HULLS = ("proximal_bend_r", "proximal_shell_r", "distal_r", "pivot_bot_r")
SELF_HULLS = ("grip_r",)
SELF_PAIR_SIDES = (("distal_r", "distal_soft_tip"), ("grip_r", "grip_soft_tip_r"))
PAD_SOLREF = "0.005 1"
HULL_MESHES = LINK_HULLS + SELF_HULLS + PAD_HULLS   # (the asset order of Task 18)
# The LEFT hand (bottle M1, side="l"; the l_grabette export) uses the same roles on its own
# meshes: `<mesh>_r` -> `<mesh>_l` (side_mesh; distal_soft_tip is the same STL on both sides,
# placed mirrored). Its hull sets are keyed `<mesh base>_l` (hull_key: grip_soft_tip_l,
# distal_soft_tip_l, ...; geoms and meshes `<key>_hull<k>`). They are NOT a new CoACD run: they are
# the right ones mirrored into the left meshes' STL frames (mirror_hulls, `--mirror-hulls`), so both
# hands collide with the same (mirrored) volumes and close alike (distal_soft_tip too: its own
# CoACD hulls, unmirrored, stopped a no-object full close 2.3 deg short of the right hand's, its
# pad-vs-housing contact being that sensitive). The l_ model is the r_ model mirrored across
# the grip's x = 0 plane at q = 0; measured surface distance of each l_ mesh to its mirrored r_
# mesh (max, trimesh, 2026-12-08): pads 0.17 / 0.19 mm, finger links <= 0.41 mm; the grip_l
# housing differs by up to 5.3 mm, but only on its top face behind the finger slot (grip frame
# z in [-3, 4] mm, y < 0), >= 0.5 mm from every grip hull that takes part in a self-collision
# pair (and grip hulls collide only through those pairs).
PAIR_PRUNE_M = 0.004           # hull gap (mj_geomDistance) kept as a candidate pair; a 1 deg
                               # sweep step moves a point < 3 mm
PAIR_REACH_PEN_M = 0.003       # sweep poses where two hulls overlap deeper than this are skipped:
                               # with the pairs on, the fingers stop before (soft-contact depth
                               # at the 1.6 N.m cap is ~1 mm), so pairs only near there are moot
PAIR_FRICTION = "2 2 0.005 0.001 0.001"    # = the scene's default geom friction (MuJoCo mixes by max)
COACD_THRESHOLD = 0.05         # CoACD concavity threshold (its default)
# per-mesh thresholds (Task 22): about the largest (fewest hulls) with the pad's overfill vs
# its true mesh <= 0.5 mm (CoACD 1.0.14 sweep, grip / distal pad: 0.05 -> 1.8 / 1.1 mm,
# 0.02 -> 0.75 / 0.53 mm; grip pad 0.0125 -> 0.64 mm, 0.012 -> 0.46 mm in 156 hulls; distal
# pad 0.015 -> 0.43 mm in 156 hulls; not monotonic, re-measure after a change)
COACD_THRESHOLD_MESH = {"grip_soft_tip_r": 0.012, "distal_soft_tip": 0.015}
COACD_SEED = 0
# MuJoCo cameras view along -z; the model's camera site has +z as optical axis.
CAM_CORRECTION = np.array([0.0, 1.0, 0.0, 0.0])        # 180 deg about x (w, x, y, z)
CAM_FOVY = 130                                         # = gripette_sim.camera.PINHOLE_FOVY


def side_mesh(mesh: str, side: str) -> str:
    """The `side` hand's name of the right hand's mesh `mesh` (`<x>_r` -> `<x>_l`)."""
    return mesh[:-2] + "_l" if side == "l" and mesh.endswith("_r") else mesh


def hull_key(mesh: str, side: str) -> str:
    """The `side` hand's hull-set key (hulls.json, `<key>_hull<k>` geoms / meshes / files) of the
    right hand's mesh `mesh`: `mesh` itself on the right, `<mesh base>_l` on the left."""
    return mesh if side == "r" else (mesh[:-2] if mesh.endswith("_r") else mesh) + f"_{side}"


def hull_meshes(side: str = "r") -> tuple[str, ...]:
    """The hull-set keys of the `side` hand (HULL_MESHES order; = HULL_MESHES on the right)."""
    return tuple(hull_key(m, side) for m in HULL_MESHES)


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


def generate(model_dir: Path, rig_id: str, out_dir: Path, urdf: Path | None = None,
             side: str = "r") -> Path:
    """Write the scene (+ meshes, provenance) to out_dir, rooted at the rig id's scene root
    (names.SCENE_ROOT_IN_GRIP: a fixed pose in the grip link, NOT a model frame, so moving the
    model's eyes (#42 D1) cannot move it); returns the scene path. `side` "l": model_dir is the
    l_grabette export, every name is names.for_side("l")'s (the scene-own ones "_l"-suffixed)
    and the hulls are the mirrored left ones; "r" (default) is the right scene, unchanged."""
    sn = names.for_side(side)
    root_pos, root_quat = (np.array(v, float) for v in sn.scene_root_in_grip[rig_id])
    root_quat = root_quat / np.linalg.norm(root_quat)       # as MuJoCo normalises a site quat
    root_site = sn.scene_root_doc[rig_id]
    model_dir, out_dir = Path(model_dir), Path(out_dir)
    hulls = load_hulls(model_dir, side)
    pad_hulls, self_hulls = (tuple(hull_key(m, side) for m in ms) for ms in (PAD_HULLS, SELF_HULLS))
    side_hull_meshes = hull_meshes(side)
    key_of = {side_mesh(m, side): hull_key(m, side) for m in HULL_MESHES}   # visual mesh -> hull key
    m = mujoco.MjModel.from_xml_path(str(model_dir / "robot.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    def bpose(n):
        i = m.body(n).id
        return d.xpos[i].copy(), _q_of(d.xmat[i])

    def spose(n):
        i = m.site(n).id
        return d.site_xpos[i].copy(), _q_of(d.site_xmat[i])

    grip_in_root = _rel(bpose(sn.grip), _mul(*bpose(sn.grip), root_pos, root_quat))
    cam_in_grip = _rel(spose(sn.camera_site), bpose(sn.grip))
    camq = np.zeros(4)
    mujoco.mju_mulQuat(camq, cam_in_grip[1], CAM_CORRECTION)
    prox_in_grip = _rel(bpose(sn.proximal_bend), bpose(sn.grip))
    dist_in_prox = _rel(bpose(sn.distal_link), bpose(sn.proximal_bend))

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
            if mesh in key_of:
                key = key_of[mesh]
                cls = "self_collision" if key in self_hulls else "collision"
                extra = f' solref="{PAD_SOLREF}"' if key in pad_hulls else ""
                for k in range(hulls[key]["hulls"]):
                    out.append(f'<geom name="{key}_hull{k}" type="mesh" class="{cls}" pos="{pos}" '
                               f'quat="{quat}" mesh="{key}_hull{k}"{extra}/>')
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

    gripper = f'''<body name="{sn.root_body}" pos="0.44 -0.142 0.7" quat="0 1 0 0" childclass="grabette">
      <freejoint name="{sn.freejoint}"/>
      <inertial pos="0 0 0" mass="1e-09" fullinertia="1e-09 1e-09 1e-09 0 0 0"/>
      <body name="{sn.grip}" pos="{_fmt(grip_in_root[0])}" quat="{_fmt(grip_in_root[1])}">
        {inertial_xml(sn.grip)}
        {geoms_xml(sn.grip, "        ")}
        {site_xml(sn.thumb_tip)}
        {site_xml(sn.gripper_center)}
        {site_xml(sn.dcam_left)}
        {site_xml(sn.dcam_right)}
        <camera name="{sn.wrist_camera}" pos="{_fmt(cam_in_grip[0])}" quat="{_fmt(camq)}" fovy="{CAM_FOVY}"/>
        <body name="{sn.proximal_bend}" pos="{_fmt(prox_in_grip[0])}" quat="{_fmt(prox_in_grip[1])}">
          {joint_xml(sn.proximal_bend, sn.proximal, flip=True)}
          {inertial_xml(sn.proximal_bend)}
          {geoms_xml(sn.proximal_bend, "          ")}
          <body name="{sn.distal_link}" pos="{_fmt(dist_in_prox[0])}" quat="{_fmt(dist_in_prox[1])}">
            {joint_xml(sn.distal_link, sn.distal, flip=False)}
            {inertial_xml(sn.distal_link)}
            {geoms_xml(sn.distal_link, "            ")}
            {site_xml(sn.finger_tip)}
          </body>
        </body>
      </body>
    </body>'''

    # --- splice into a copy of the template (table / cube / lights / mocap / defaults) ---
    tree = ET.parse(TEMPLATE)
    root = tree.getroot()
    root.set("model", f"grabette_grasp_{rig_id}" + ("" if side == "r" else f"_{side}"))
    root.find("compiler").set("meshdir", "meshes")
    old_asset, src_asset = root.find("asset"), src.find("asset")
    keep = [el for el in old_asset if el.tag == "texture"
            or (el.tag == "material" and not el.get("name", "").endswith("_material"))]
    used = {g.get("mesh") for nm in sn.grabette_links for g in find_body(nm).findall("geom")
            if g.get("class") == "visual"}
    meshes = [el for el in src_asset if el.tag == "mesh" and Path(el.get("file")).stem in used]
    mats = [el for el in src_asset if el.tag == "material"
            and el.get("name", "").rsplit("_material", 1)[0] in used]
    for el in list(old_asset):
        old_asset.remove(el)
    for el in keep + meshes + mats:
        old_asset.append(el)
    hull_files = [f"{mesh}_hull{k}.obj" for mesh in side_hull_meshes for k in range(hulls[mesh]["hulls"])]
    for f in hull_files:
        old_asset.append(ET.Element("mesh", {"name": Path(f).stem, "file": f}))
    # self_collision class: like "collision" (group 3, hidden) but in no automatic contact
    cls = next(c for c in root.iter("default") if c.get("class") == "grabette")
    sc = ET.SubElement(cls, "default", {"class": "self_collision"})
    ET.SubElement(sc, "geom", {"group": "3", "contype": "0", "conaffinity": "0"})
    wb = root.find("worldbody")
    for i, b in enumerate(list(wb)):
        if b.tag == "body" and b.get("name") == "grabette_root":
            wb.remove(b)
            wb.insert(i, ET.fromstring(gripper))
            break
    else:
        raise ValueError(f"{TEMPLATE}: no grabette_root body")
    # the template's mocap body and the weld that drags the root after it: the side's names
    # (unchanged on the right)
    next(b for b in wb if b.tag == "body" and b.get("name") == "grabette_mocap").set("name", sn.mocap_body)
    weld = root.find("equality").find("weld")
    weld.set("body1", sn.mocap_body)
    weld.set("body2", sn.root_body)
    # the template's finger actuators drive the template's own (unprefixed) joints: renamed to
    # the registry's (Simulation's actuator names = the gripper joint names)
    template_joint = {"proximal": sn.proximal, "distal": sn.distal}
    for act in root.find("actuator"):
        if act.get("joint") in template_joint:
            new = template_joint[act.get("joint")]
            act.set("joint", new)
            act.set("name", new)
    ET.indent(tree, space="  ")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "meshes").mkdir(parents=True)
    for el in meshes:
        shutil.copy2(model_dir / "assets" / el.get("file"), out_dir / "meshes" / el.get("file"))
    for f in hull_files:
        shutil.copy2(HULLS_DIR / f, out_dir / "meshes" / f)
    scene = out_dir / "grabette_grasp.xml"
    header = (f"<!-- GENERATED by grabette_simgen/gen_floating_scene.py (rig '{rig_id}', root {root_site}); "
              f"do not edit. See provenance.json. -->\n")
    scene.write_text(header + ET.tostring(root, encoding="unicode") + "\n")
    # finger self-collision pairs, pruned on the compiled scene, then the final write
    pairs = self_collision_pairs(mujoco.MjModel.from_xml_path(str(scene)), hulls, side=side)
    contact = ET.SubElement(root, "contact")
    for a, b in pairs:
        ET.SubElement(contact, "pair", {"geom1": a, "geom2": b, "condim": "3", "friction": PAIR_FRICTION})
    ET.indent(tree, space="  ")
    scene.write_text(header + ET.tostring(root, encoding="unicode") + "\n")
    prov = {
        "generator": "grabette_simgen/gen_floating_scene.py",
        "rig": rig_id,
        "root_frame": root_site,
        "model_robot_xml_sha256": hashlib.sha256((model_dir / "robot.xml").read_bytes()).hexdigest(),
        "template": "openarm_gripette_simu/scenes/grabette_grasp.xml",
        "proximal": "hinge flipped: sim proximal = -model proximal (sim closes toward negative)",
        "meshes": sorted(el.get("file") for el in meshes),
        "collision_hulls": {"source": "grabette_simgen/assets/collision_hulls/hulls.json",
                            "pad_hulls_vs_world": list(pad_hulls),
                            "link_hulls_vs_world": [hull_key(m, side) for m in LINK_HULLS],
                            "self_hulls": list(self_hulls), "pad_pad_pairs": False, "pad_solref": PAD_SOLREF,
                            "hulls": {m: hulls[m]["hulls"] for m in side_hull_meshes},
                            "self_collision_pairs": len(pairs), "pair_prune_m": PAIR_PRUNE_M},
    }
    if side != "r":                     # (not on the right: its provenance stays as committed)
        prov["side"] = side
    urdf_name = f"grabette_{'right' if side == 'r' else 'left'}.urdf"
    if urdf is not None:
        shutil.copy2(urdf, out_dir / urdf_name)
        prov["urdf"] = {"file": urdf_name, "source": str(urdf),
                        "sha256": hashlib.sha256(Path(urdf).read_bytes()).hexdigest()}
    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
    return scene


def load_hulls(model_dir: Path, side: str = "r") -> dict:
    """hulls.json's per-mesh entries; an error if a hull set of the `side` hand (hull_meshes) is
    missing or was decomposed (mirrored, left) from a mesh file other than model_dir's (stale
    hulls: rerun with --decompose / --mirror-hulls). A mesh file listed in the entry's
    `equivalent_sources` (sha256 -> measured distance to the decomposed source, the same surface
    re-tessellated by a later export; #42 S1 ruling 2) is accepted too."""
    meta = json.loads((HULLS_DIR / "hulls.json").read_text())["meshes"]
    for mr in HULL_MESHES:
        mesh = side_mesh(mr, side)
        sha = hashlib.sha256((Path(model_dir) / "assets" / f"{mesh}.stl").read_bytes()).hexdigest()
        e = meta.get(hull_key(mr, side))
        if e is None or (e["source_sha256"] != sha and sha not in e.get("equivalent_sources", {})):
            raise ValueError(f"{HULLS_DIR}: no hulls for {mesh}.stl as in {model_dir} (rerun --decompose)")
    return meta


def self_collision_pairs(m: mujoco.MjModel, hulls: dict, step_deg: float = 1.0,
                         side: str = "r") -> list[tuple[str, str]]:
    """Hull pairs (distal side x fixed side, SELF_PAIR_SIDES, of the `side` hand) whose hulls come within
    PAIR_PRUNE_M of each other anywhere in the finger joint ranges (+ 3 deg past each limit),
    on a step_deg grid (bounding-sphere pre-cull, then mj_geomDistance). No pair that can touch is lost
    (a step moves a point by < 3 mm < PAIR_PRUNE_M). Pad vs pad is never a pair (module doc)."""
    sn = names.for_side(side)
    pad_hulls = {hull_key(me, side) for me in PAD_HULLS}

    def ids(meshes):
        return [m.geom(f"{key}_hull{k}").id for key in (hull_key(x, side) for x in meshes)
                for k in range(hulls[key]["hulls"])]
    A, B = ids(SELF_PAIR_SIDES[0]), ids(SELF_PAIR_SIDES[1])
    is_pad = [np.array([m.geom(g).name.rsplit("_hull", 1)[0] in pad_hulls for g in ab]) for ab in (A, B)]
    pad_pad = is_pad[0][:, None] & is_pad[1][None]
    d = mujoco.MjData(m)
    jp, jd = m.joint(sn.proximal), m.joint(sn.distal)
    pad = np.radians(3.0)
    keep = np.zeros((len(A), len(B)), bool)
    for qp in np.arange(jp.range[0] - pad, jp.range[1] + pad + 1e-9, np.radians(step_deg)):
        for qd in np.arange(jd.range[0] - pad, jd.range[1] + pad + 1e-9, np.radians(step_deg)):
            d.qpos[jp.qposadr[0]], d.qpos[jd.qposadr[0]] = qp, qd
            mujoco.mj_kinematics(m, d)
            gap = (np.linalg.norm(d.geom_xpos[A][:, None] - d.geom_xpos[B][None], axis=2)
                   - m.geom_rbound[A][:, None] - m.geom_rbound[B][None])
            near = [(i, j, mujoco.mj_geomDistance(m, d, A[i], B[j], PAIR_PRUNE_M, None))
                    for i, j in zip(*np.nonzero((gap < PAIR_PRUNE_M) & ~pad_pad))]  # exact hull distance
            if min((s for _, _, s in near), default=0.0) < -PAIR_REACH_PEN_M:
                continue          # a pose the colliding fingers cannot reach (hulls overlap)
            for i, j, s in near:
                keep[i, j] |= s < PAIR_PRUNE_M
    return [(m.geom(A[i]).name, m.geom(B[j]).name) for i, j in zip(*np.nonzero(keep))]


def decompose(model_dir: Path, threshold: float = COACD_THRESHOLD) -> None:
    """CoACD convex decomposition of the HULL_MESHES of model_dir into HULLS_DIR (one .obj
    per hull, mesh frame) + hulls.json (provenance), at `threshold` or the mesh's
    COACD_THRESHOLD_MESH. Needs `coacd` (not a simgen dependency: `uv run --with coacd ...`)."""
    import coacd
    from importlib.metadata import version
    HULLS_DIR.mkdir(parents=True, exist_ok=True)
    for f in HULLS_DIR.glob("*.obj"):
        f.unlink()
    meta = {}
    coacd.set_log_level("error")
    for mesh in HULL_MESHES:
        src = Path(model_dir) / "assets" / f"{mesh}.stl"
        V, F = _read_stl(src)              # the raw STL (MuJoCo recentres compiled meshes)
        thr = COACD_THRESHOLD_MESH.get(mesh, threshold)
        parts = coacd.run_coacd(coacd.Mesh(V, F), threshold=thr, seed=COACD_SEED)
        for k, (v, f) in enumerate(parts):
            lines = [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in v]
            lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in f]
            (HULLS_DIR / f"{mesh}_hull{k}.obj").write_text("\n".join(lines) + "\n")
        meta[mesh] = {"source": src.name, "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
                      "hulls": len(parts), "threshold": thr}
    (HULLS_DIR / "hulls.json").write_text(json.dumps({
        "generator": "grabette_simgen/gen_floating_scene.py --decompose",
        "method": "CoACD (Wei et al. 2022) convex decomposition, run_coacd defaults except threshold/seed",
        "coacd_version": version("coacd"), "threshold": threshold,
        "threshold_note": "default; a mesh's own threshold (COACD_THRESHOLD_MESH) is in its entry",
        "seed": COACD_SEED,
        "frame": "each hull is in its source mesh's STL frame (placed with that mesh's geom pos/quat)",
        "meshes": meta}, indent=1) + "\n")


def _meshes_in_grip(model_dir: Path, side: str) -> dict:
    """mesh -> (4,4) pose of its STL frame in the `side` grip link at q = 0 (MuJoCo FK of the
    bodies, the visual geoms' XML pos/quat: the STL frame, before MuJoCo's mesh recentring)."""
    sn = names.for_side(side)
    m = mujoco.MjModel.from_xml_path(str(Path(model_dir) / "robot.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    grip = m.body(sn.grip).id
    out = {}
    for b in ET.parse(Path(model_dir) / "robot.xml").getroot().iter("body"):
        i = m.body(b.get("name")).id
        p, q = _rel((d.xpos[i].copy(), _q_of(d.xmat[i])), (d.xpos[grip].copy(), _q_of(d.xmat[grip])))
        for g in b.findall("geom"):
            if g.get("class") == "visual":
                gp, gq = _mul(p, q, np.array(g.get("pos", "0 0 0").split(), float),
                              np.array(g.get("quat", "1 0 0 0").split(), float))
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, gq / np.linalg.norm(gq))
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = R.reshape(3, 3), gp
                out[g.get("mesh")] = T
    return out


def mirror_hulls(r_model_dir: Path, l_model_dir: Path) -> None:
    """The LEFT hand's hulls (module doc, bottle M1): each right hull of a HULL_MESHES mesh,
    mirrored across the grip's x = 0 plane at q = 0 into the l_ mesh's STL frame
    (T = P_l^-1 . diag(-1, 1, 1) . P_r, P = the mesh's STL frame in its grip, _meshes_in_grip),
    written to HULLS_DIR/<hull_key>_hull<k>.obj (face winding reversed: the map is a reflection) and
    recorded in hulls.json under the left hull key (source = the l_ STL, mirrored_from, the map).
    The right hulls must be r_model_dir's (load_hulls); rerun after --decompose (which rewrites
    hulls.json and every hull file)."""
    load_hulls(r_model_dir, "r")
    Pr, Pl = _meshes_in_grip(r_model_dir, "r"), _meshes_in_grip(l_model_dir, "l")
    path = HULLS_DIR / "hulls.json"
    doc = json.loads(path.read_text())
    meta = doc["meshes"]
    for mr in HULL_MESHES:
        ml, key = side_mesh(mr, "l"), hull_key(mr, "l")
        T = np.linalg.inv(Pl[ml]) @ np.diag([-1.0, 1.0, 1.0, 1.0]) @ Pr[mr]
        for f in HULLS_DIR.glob(f"{key}_hull*.obj"):
            f.unlink()
        for k in range(meta[mr]["hulls"]):
            lines = []
            for line in (HULLS_DIR / f"{mr}_hull{k}.obj").read_text().splitlines():
                tag, *v = line.split()
                if tag == "v":
                    x, y, z = T[:3, :3] @ np.array(v, float) + T[:3, 3]
                    lines.append(f"v {x:.9g} {y:.9g} {z:.9g}")
                elif tag == "f":
                    lines.append(f"f {v[0]} {v[2]} {v[1]}")
            (HULLS_DIR / f"{key}_hull{k}.obj").write_text("\n".join(lines) + "\n")
        src = Path(l_model_dir) / "assets" / f"{ml}.stl"
        meta[key] = {"source": src.name, "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
                     "hulls": meta[mr]["hulls"], "mirrored_from": mr,
                     "mirror_map": [[float(f"{x:.9g}") + 0.0 for x in row] for row in T]}
    doc["mirror_note"] = ("bottle M1: the *_l entries (left hand, hull_key) are the right hulls mirrored into "
                          "the l_ meshes' STL frames (gen_floating_scene.mirror_hulls, --mirror-hulls), "
                          "not a CoACD run")
    path.write_text(json.dumps(doc, indent=1) + "\n")


def _read_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Binary STL -> (unique vertices, faces)."""
    raw = Path(path).read_bytes()
    n = int(np.frombuffer(raw, np.uint32, 1, 80)[0])
    rec = np.frombuffer(raw, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), n, 84)
    tri = rec["v"].reshape(-1, 3).astype(float)
    V, inv = np.unique(tri, axis=0, return_inverse=True)
    return V, inv.reshape(-1, 3).astype(np.int64)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model_dir", type=Path, help="grabette_right (grabette_left with --side l) export "
                                                  "(robot.xml + assets/)")
    ap.add_argument("--side", default="r", choices=names.SIDES, help="the hand of model_dir [r]")
    ap.add_argument("--rig", default="dcam_left", choices=sorted(names.RIG_MODEL_FRAME),
                    help="rig id; the scene is rooted at its scene root (names.SCENE_ROOT_IN_GRIP)")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="[default: grabette_simgen/assets/grabette_<right|left>_<rig id>]")
    ap.add_argument("--urdf", type=Path, default=None, help="URDF of the same model, vendored for tests")
    ap.add_argument("--source", default="", help="provenance note (repo, commit) stored in provenance.json")
    ap.add_argument("--decompose", action="store_true",
                    help="first rebuild the CoACD collision hulls (assets/collision_hulls; needs coacd)")
    ap.add_argument("--mirror-hulls", type=Path, default=None, metavar="R_MODEL_DIR",
                    help="(--side l) first rebuild the left hulls: the right ones (of the grabette_right "
                         "export R_MODEL_DIR) mirrored into model_dir's meshes (mirror_hulls)")
    a = ap.parse_args()
    if a.decompose:
        if a.side != "r":
            ap.error("--decompose decomposes the right meshes (--side r); the left hulls are --mirror-hulls")
        decompose(a.model_dir)
    if a.mirror_hulls is not None:
        if a.side != "l":
            ap.error("--mirror-hulls needs --side l")
        mirror_hulls(a.mirror_hulls, a.model_dir)
    out = a.out_dir or HERE / "assets" / f"grabette_{'right' if a.side == 'r' else 'left'}_{a.rig}"
    scene = generate(a.model_dir, a.rig, out, a.urdf, side=a.side)
    if a.source:
        p = out / "provenance.json"
        d = json.loads(p.read_text())
        d["model_source"] = a.source
        p.write_text(json.dumps(d, indent=1) + "\n")
    print("wrote", scene)


if __name__ == "__main__":
    main()

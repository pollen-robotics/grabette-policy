"""Regenerate grabette_grasp.xml's free-floating gripper from the r_grabette model.

Source: the 2026-12-03 Onshape export of the right Grabette with the dcam eyes at the
measured depth (onshape_exports/2026-12-07-dcam-depth, dcam_depth.py; r_grabette/mjcf,
side-prefixed names, Orbbec Gemini). Structure, re-rooted at the control pose
P = r_dcam_left . T_dcamleft_P (the SAME offset the arm's kinematics applies,
openarm_gripette_model.control_frame), so the mocap pose the data-generation
script records IS the pose the arm servers command; the weld stays identity:

  grabette_root            frame == P, freejoint, welded to mocap (identity relpose)
  └─ grip_r                fixed (body/thumb side, carries the RGB camera + grip_soft_tip_r)
     ├─ gripette_cam        the reoriented RGB camera (verbatim from the model)
     └─ proximal_bend_r     proximal hinge  [-pi/2, 0]  (SIGN: see below)
        └─ distal_r         distal hinge    [0, pi/2]   (carries distal_soft_tip)

The scene keeps its OWN unprefixed names (grabette_root, grip_r,
proximal_bend_r, distal_r, joints/actuators proximal/distal, sites thumb_tip /
gripper_center / finger_tip, camera gripette_cam): the data-generation and
replay scripts, start_collision and the recorded dataset features use them,
and the scene is not an OpenArm model (issue #42 / task N2 ruling).

PROXIMAL SIGN: the model's r_proximal closes with POSITIVE angles [0, pi/2]
(like the OpenArm Gripette). The scene keeps the historical Grabette-scene
convention, closed = NEGATIVE, [-pi/2, 0] (grabette_trajectory PROXIMAL_CLOSED
= -0.448, collect_grasp_dataset, replay_grabette_on_arm's sign flip, and every
sim dataset recorded so far): the hinge axis is negated, -z instead of +z,
with the range negated, which is the same motion with the opposite angle sign
(scene q = -model q). Same convention as simgen's floating scene ("sim
proximal = -model proximal"). Pinned by tests/test_grabette_scene.py. The
distal joint is copied as is (same sign in both).

Every geom/inertial is copied verbatim (each stays in its own body frame); only the
body->body transforms come from MuJoCo FK at q=0. Collision is enabled ONLY on the
two soft tips. Writes grabette_grasp_v2.xml next to grabette_grasp.xml (comments
of the old scene kept); compare, then move it over grabette_grasp.xml.

The model dir defaults to onshape_exports/2026-12-07-dcam-depth/r_grabette/mjcf, found
in the first parent directory that has it (main checkout or worktree); point
GRABETTE_RIGHT_DIR at it otherwise. GRABETTE_SCENE_OUT overrides the output. The scene loads its meshes
from scenes/assets/grabette_right/, a copy of that model's assets/*.stl: after a
model re-export, copy the new STLs there too.
"""
import os
import sys
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from pathlib import Path

from openarm_gripette_model import control_frame, names

HERE = Path(__file__).resolve().parent
EXPORT_REL = "onshape_exports/2026-12-07-dcam-depth/r_grabette/mjcf"


def default_model_dir() -> Path:
    """The frozen export next to the repo, found by walking up from here, so
    it resolves from the main checkout AND from a git worktree nested in it
    (.claude/worktrees/<name>/...)."""
    for p in HERE.parents:
        if (p / EXPORT_REL / "robot.xml").exists():
            return p / EXPORT_REL
    raise FileNotFoundError(f"no {EXPORT_REL}/robot.xml above {HERE}; set GRABETTE_RIGHT_DIR")


OLD = HERE / "grabette_grasp.xml"
# Output path (default next to the scene, to compare before moving it over).
OUT = Path(os.environ.get("GRABETTE_SCENE_OUT", HERE / "grabette_grasp_v2.xml"))
SIDE = "r"
# The model's names (shared spelling with the OpenArm Gripette frames)...
PROX_J, DIST_J = names.gripper_joints(SIDE)
FINGER_TIP, THUMB_TIP = names.tip_frames(SIDE)
# ... and the scene's own output names (unchanged, see the docstring).
SCENE_SITES = {THUMB_TIP: "thumb_tip", names.gripper_frame(SIDE): "gripper_center",
               FINGER_TIP: "finger_tip"}

GR = Path(os.environ["GRABETTE_RIGHT_DIR"]) if "GRABETTE_RIGHT_DIR" in os.environ else default_model_dir()
m = mujoco.MjModel.from_xml_path(str(GR / "robot.xml"))
d = mujoco.MjData(m); mujoco.mj_forward(m, d)
def q_of(R): q=np.zeros(4); mujoco.mju_mat2Quat(q,R.reshape(9)); return q
def bpose(n): i=m.body(n).id; return d.xpos[i].copy(), q_of(d.xmat[i])
def spose(n): i=m.site(n).id; return d.site_xpos[i].copy(), q_of(d.site_xmat[i])
def inv(p,q): qi=np.zeros(4); mujoco.mju_negQuat(qi,q); pi=np.zeros(3); mujoco.mju_rotVecQuat(pi,-p,qi); return pi,qi
def mul(pa,qa,pb,qb):
    pr=np.zeros(3); mujoco.mju_rotVecQuat(pr,pb,qa); pr+=pa
    qr=np.zeros(4); mujoco.mju_mulQuat(qr,qa,qb); return pr,qr
def rel(a,b): pbi,qbi=inv(*b); return mul(pbi,qbi,*a)   # pose of a in b's frame
def fmt(v): return " ".join(f"{x:.7g}" for x in v)

# Bodies found by structure, not by name: the root, and the bodies the two
# finger joints move.
GRIP = m.body(1).name
PROX = m.body(m.joint(PROX_J).bodyid[0]).name
DIST = m.body(m.joint(DIST_J).bodyid[0]).name

# The root: P = dcam_left . T_dcamleft_P (control_frame.offset_matrix: the default
# hand-eye calibration file). Regenerating from 2026-12-07-dcam-depth gives the
# same file byte for byte: the eye moved -13.240 mm along z, the file lost that z.
T_off = np.array(control_frame.offset_matrix(SIDE))
off = (T_off[:3, 3], q_of(T_off[:3, :3]))
ROOT_to_P = mul(*spose(names.depth_camera_frame(SIDE)), *off)
grip_in_root = rel(bpose(GRIP), ROOT_to_P)
cam_in_grip = rel(spose(names.camera_frame(SIDE)), bpose(GRIP))
# MuJoCo cameras view along -z; the model's camera site has +z as optical axis.
# Apply a 180-deg-about-x correction so the rendered view faces the opening.
_corr = np.array([0.0, 1.0, 0.0, 0.0])
camq = np.zeros(4); mujoco.mju_mulQuat(camq, cam_in_grip[1], _corr)
# Camera origin is taken verbatim from the model.
cam_pos = cam_in_grip[0]
prox_in_grip = rel(bpose(PROX), bpose(GRIP))
dist_in_prox = rel(bpose(DIST), bpose(PROX))

grt = ET.parse(GR / "robot.xml").getroot()
def find_body(name):
    return next(b for b in grt.iter("body") if b.get("name") == name)
def inertial_xml(name):
    return ET.tostring(find_body(name).find("inertial"), encoding="unicode").strip()
SOFT = {"grip_soft_tip_r", "distal_soft_tip"}   # Grabette MESH names (soft tips)
def geoms_xml(name, indent):
    out = []
    for g in find_body(name).findall("geom"):
        if g.get("class") != "visual":
            continue
        mesh, mat = g.get("mesh"), g.get("material")
        pos, quat = g.get("pos", "0 0 0"), g.get("quat", "1 0 0 0")
        out.append(f'<geom type="mesh" class="visual" pos="{pos}" quat="{quat}" mesh="{mesh}" material="{mat}"/>')
        if mesh in SOFT:
            out.append(f'<geom type="mesh" class="collision" pos="{pos}" quat="{quat}" mesh="{mesh}" material="{mat}"/>')
    return ("\n" + indent).join(out)

def joint_xml(body_name, joint_name, negate=False):
    """The model's ACTUAL axis + range; `negate` flips both (scene q = -model q)."""
    j = find_body(body_name).find("joint")
    axis, rng = [float(v) for v in j.get("axis").split()], [float(v) for v in j.get("range").split()]
    if negate:
        axis, rng = [-a + 0.0 for a in axis], [-rng[1] + 0.0, -rng[0] + 0.0]
    return (f'<joint name="{joint_name}" type="hinge" axis="{fmt(axis)}" '
            f'range="{rng[0]!r} {rng[1]!r}"/>')

def site_xml(model_site):
    # Copy a named frame (thumb_tip / finger_tip / gripper_center) verbatim from
    # the model, keeping its local pose in its parent body, under the scene's
    # own name. group="4" keeps the marker OUT of the rendered camera images
    # (it is a reference frame only, used for measuring tip clearance / grasp
    # geometry, not part of the obs).
    s = next(el for el in grt.iter("site") if el.get("name") == model_site)
    return (f'<site name="{SCENE_SITES[model_site]}" pos="{s.get("pos","0 0 0")}" '
            f'quat="{s.get("quat","1 0 0 0")}" group="4"/>')

gripper = f'''<body name="grabette_root" pos="0.44 -0.142 0.7" quat="0 1 0 0" childclass="grabette">
      <freejoint name="grabette_freejoint"/>
      <inertial pos="0 0 0" mass="1e-09" fullinertia="1e-09 1e-09 1e-09 0 0 0"/>
      <body name="grip_r" pos="{fmt(grip_in_root[0])}" quat="{fmt(grip_in_root[1])}">
        {inertial_xml(GRIP)}
        {geoms_xml(GRIP,"        ")}
        {site_xml(THUMB_TIP)}
        {site_xml(names.gripper_frame(SIDE))}
        <camera name="gripette_cam" pos="{fmt(cam_pos)}" quat="{fmt(camq)}" fovy="130"/>
        <body name="proximal_bend_r" pos="{fmt(prox_in_grip[0])}" quat="{fmt(prox_in_grip[1])}">
          {joint_xml(PROX,"proximal", negate=True)}
          {inertial_xml(PROX)}
          {geoms_xml(PROX,"          ")}
          <body name="distal_r" pos="{fmt(dist_in_prox[0])}" quat="{fmt(dist_in_prox[1])}">
            {joint_xml(DIST,"distal")}
            {inertial_xml(DIST)}
            {geoms_xml(DIST,"            ")}
            {site_xml(FINGER_TIP)}
          </body>
        </body>
      </body>
    </body>'''

# --- splice into a copy of the old scene (keep table/cube/lights/mocap/defaults
# and their comments) ---
tree = ET.parse(OLD, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
root = tree.getroot()
root.find("compiler").set("meshdir", "assets/grabette_right")
# rebuild <asset>: keep the wood texture + wood/red_cube materials, swap in the model's meshes+mats
old_asset = root.find("asset"); src_asset = grt.find("asset")
keep = [el for el in old_asset if (el.tag == "texture") or (el.tag == "material" and not el.get("name", "").endswith("_material"))]
used = {g.get("mesh") for nm in (GRIP, PROX, DIST) for g in find_body(nm).findall("geom") if g.get("class")=="visual"}
meshes = [el for el in src_asset if el.tag == "mesh" and Path(el.get("file")).stem in used]
mats = [el for el in src_asset if el.tag == "material" and el.get("name","").rsplit("_material",1)[0] in used]
for el in list(old_asset): old_asset.remove(el)
for el in keep + meshes + mats: old_asset.append(el)
# swap the gripper body in worldbody
wb = root.find("worldbody")
# point the mocap (and thus the welded gripper) down by default, so the scene
# opens grasp-ready instead of staring at the sky
for b in wb.iter("body"):
    if b.get("name") == "grabette_mocap":
        b.set("quat", "0 1 0 0")
        g = b.find("geom")
        if g is not None:          # make the marker bigger + opaque so it's visible
            g.set("size", "0.015"); g.set("rgba", "1 0.25 0 1")
for i, b in enumerate(list(wb)):
    if b.tag == "body" and b.get("name") == "grabette_root":
        wb.remove(b); wb.insert(i, ET.fromstring(gripper)); break
ET.indent(tree, space="  ")
tree.write(OUT, encoding="unicode", xml_declaration=False)
print("wrote", OUT, file=sys.stderr)
print("grip_r in P      :", fmt(grip_in_root[0]), "|", fmt(grip_in_root[1]))
print("cam in grip_r    :", fmt(cam_in_grip[0]), "|", fmt(cam_in_grip[1]))
print("meshes:", len(meshes), "mats:", len(mats), "kept:", [e.get('name') for e in keep])

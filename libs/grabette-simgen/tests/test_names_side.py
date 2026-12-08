"""Bottle M1 Task 1: side-generic names and floating scene.

* names.for_side("r") is the module constants (no right-hand caller changes); for_side("l") is the
  l_ Gripette / Grabette names, and the floating scene's own names gain a "_l" suffix;
* the right floating scene regenerates byte-identical to the committed asset;
* the committed left scene (gen_floating_scene side="l", from the l_grabette export) compiles with
  l_ names, is the generator's output, and is the right one mirrored (grip-frame x = 0 plane) to
  well under 1 mm; its root is derived from the l_ model as the right one is from the r_ model.
"""
import dataclasses
import filecmp
import hashlib
import json
import os
from pathlib import Path

import mujoco
import numpy as np
import pytest
from openarm_gripette_model import names as _arm

from grabette_simgen import gen_floating_scene as gfs
from grabette_simgen import names
from grabette_simgen import rig as rigmod

# The frozen Onshape exports (local data, not in git), found as tests/test_model_update.py does.
EXPORTS = (Path(os.environ["GRABETTE_ONSHAPE_EXPORTS"]) if os.environ.get("GRABETTE_ONSHAPE_EXPORTS")
           else next((p / "onshape_exports" for p in Path(__file__).resolve().parents
                      if (p / "onshape_exports").is_dir()), Path("onshape_exports_absent")))
R_EXPORT = EXPORTS / "2026-12-07-dcam-depth" / "r_grabette" / "mjcf"
L_EXPORT = EXPORTS / "2026-12-07-dcam-depth" / "l_grabette" / "mjcf"
needs_r = pytest.mark.skipif(not (R_EXPORT / "robot.xml").exists(), reason="r_grabette export absent")
needs_l = pytest.mark.skipif(not (L_EXPORT / "robot.xml").exists(), reason="l_grabette export absent")
DEPTH = 0.013240          # #42 D1: the model's dcam eyes moved this far back along their own z
LEFT = rigmod.SIDE_SCENES["l"]["dcam_left"]
RIGHT = rigmod.SIDE_SCENES["r"]["dcam_left"]
MX = np.diag([-1.0, 1.0, 1.0])          # the mirror across the grip frame's x = 0 plane


def _T(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.asarray(R).reshape(3, 3), p
    return T


def _site_in_root(scene, sn, site, q=(0.0, 0.0)):
    """(4,4) pose of `site` in the scene's root body, finger joints at sim q (proximal, distal)."""
    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)
    d.qpos[m.joint(sn.proximal).qposadr[0]], d.qpos[m.joint(sn.distal).qposadr[0]] = q
    mujoco.mj_kinematics(m, d)
    r, s = m.body(sn.root_body).id, m.site(site).id
    return np.linalg.inv(_T(d.xmat[r], d.xpos[r])) @ _T(d.site_xmat[s], d.site_xpos[s])


# --- names -----------------------------------------------------------------------------------

def test_right_is_the_module_constants():
    r = names.for_side("r")
    for f in dataclasses.fields(r):
        assert getattr(r, f.name) == getattr(names, f.name.upper()), f.name


def test_left_names():
    """The l_ registry names (asked from openarm_gripette_model.names: no OpenArm name literal
    outside the registry, test_openarm_names guard); the Grabette links l_-prefixed."""
    left = names.for_side("l")
    assert left.side == "l"
    assert (left.proximal, left.distal) == left.gripper_joints == _arm.gripper_joints("l")
    assert left.gripper_center == _arm.gripper_frame("l") and left.camera_site == _arm.camera_frame("l")
    assert left.wrist_camera == _arm.gripette_camera("l")
    assert (left.finger_tip, left.thumb_tip) == _arm.tip_frames("l")
    assert left.dcam_left == _arm.depth_camera_frame("l") and left.dcam_right.startswith("l_")
    assert left.grabette_links == ("l_grip", "l_proximal_bend", left.distal)
    assert all(n.startswith("l_") for f in dataclasses.fields(left) for n in [getattr(left, f.name)]
               if isinstance(n, str) and f.name not in ("side", "root_body", "mocap_body", "freejoint"))
    assert (left.root_body, left.mocap_body, left.freejoint) == \
        ("grabette_root_l", "grabette_mocap_l", "grabette_freejoint_l")
    assert left.rig_model_frame == {"dcam_left": left.dcam_left}
    with pytest.raises(ValueError):
        names.for_side("x")


# --- right scene unchanged -------------------------------------------------------------------

@needs_r
def test_right_scene_unchanged(tmp_path):
    """The right scene, regenerated with the default side, is the committed asset byte for byte."""
    scene = gfs.generate(R_EXPORT, "dcam_left", tmp_path / "r")
    assert scene.read_bytes() == RIGHT.read_bytes()
    c = filecmp.dircmp(tmp_path / "r" / "meshes", RIGHT.parent / "meshes")
    assert not (c.left_only or c.right_only or c.diff_files)


# --- left scene ------------------------------------------------------------------------------

def test_left_scene_builds():
    """The committed left scene compiles; its finger joints (+ actuators), gripper_center, camera
    and links are the l_ registry names, its own names the "_l" ones, and no r_ name is left."""
    left = names.for_side("l")
    m = mujoco.MjModel.from_xml_path(str(LEFT))
    bodies = {m.body(i).name for i in range(m.nbody)}
    assert bodies >= {left.root_body, left.mocap_body, *left.grabette_links}
    assert m.joint(left.freejoint).type == mujoco.mjtJoint.mjJNT_FREE
    assert {m.joint(i).name for i in range(m.njnt)} >= set(left.gripper_joints)
    assert {m.actuator(i).name for i in range(m.nu)} == set(left.gripper_joints)
    assert {m.site(i).name for i in range(m.nsite)} == {left.thumb_tip, left.gripper_center, left.finger_tip,
                                                       left.dcam_left, left.dcam_right}
    assert [m.camera(i).name for i in range(m.ncam)] == [left.wrist_camera]
    every = [getattr(m, kind)(i).name for kind, n in (("body", m.nbody), ("joint", m.njnt), ("site", m.nsite),
                                                       ("camera", m.ncam), ("actuator", m.nu)) for i in range(n)]
    assert not [n for n in every if n.startswith("r_") or n in ("grabette_root", "grabette_mocap")]
    # the weld drives the left root from the left mocap
    assert m.neq == 1 and m.body(m.eq_obj1id[0]).name == left.mocap_body \
        and m.body(m.eq_obj2id[0]).name == left.root_body
    # SIM CONVENTION as on the right: sim proximal = -model proximal
    np.testing.assert_allclose(m.jnt_range[m.joint(left.proximal).id], [-np.pi / 2, 0.0])
    np.testing.assert_allclose(m.jnt_range[m.joint(left.distal).id], [0.0, np.pi / 2])
    assert m.npair > 0
    prov = json.loads((LEFT.parent / "provenance.json").read_text())
    assert prov["side"] == "l" and prov["root_frame"] == left.scene_root_doc["dcam_left"]


@pytest.mark.parametrize("q", [(0.0, 0.0), (-0.6, 0.4), (-1.2, 1.0)])
def test_left_is_mirror(q):
    """The left gripper_center / finger and thumb tips relative to the root are the right ones
    mirrored across the root's x = 0 plane (= the grip's: the root rotates about x), within
    1 mm at the same sim finger angles. Measured: 0.026 mm (the two Orbbec eyes' CAD height
    difference, G1, sits in the root)."""
    r, left = names.for_side("r"), names.for_side("l")
    for fr, fl in ((r.gripper_center, left.gripper_center), (r.finger_tip, left.finger_tip),
                   (r.thumb_tip, left.thumb_tip)):
        pr = _site_in_root(RIGHT, r, fr, q)[:3, 3]
        pl = _site_in_root(LEFT, left, fl, q)[:3, 3]
        assert np.linalg.norm(pl - MX @ pr) < 1e-3, (fr, pl, pr)
        assert np.linalg.norm(pl - MX @ pr) < 5e-5            # tighter: what it actually is


def test_left_closes_like_the_right():
    """Physics mirrored too: a full close on nothing (fingers driven to their limits) stops at the
    same finger angles on both hands (the pad meets the housing; mirrored hulls), and a close with
    the distal straight reaches the proximal limit on both. Measured (proximal, distal) deg: right
    (-81.85, 83.84), left (-81.96, 83.25) (the links' CAD inertias differ slightly); with the
    distal_soft_tip hulls not mirrored the left stopped at (-79.5, 81.75)."""
    got = {}
    for side, scene in (("r", RIGHT), ("l", LEFT)):
        sn = names.for_side(side)
        m = mujoco.MjModel.from_xml_path(str(scene))
        d = mujoco.MjData(m)
        for target in ((-np.pi / 2, np.pi / 2), (-np.pi / 2, 0.0)):
            mujoco.mj_resetData(m, d)
            d.ctrl[m.actuator(sn.proximal).id], d.ctrl[m.actuator(sn.distal).id] = target
            for _ in range(3000):
                mujoco.mj_step(m, d)
            got[side, target[1]] = np.degrees([d.qpos[m.joint(j).qposadr[0]] for j in sn.gripper_joints])
    for t in (np.pi / 2, 0.0):
        np.testing.assert_allclose(got["l", t], got["r", t], atol=1.0)
    assert got["l", 0.0][0] < -89.0


def test_left_root_is_the_mirrored_right_root():
    """SCENE_ROOT_IN_GRIP, left vs right: the position mirrored across the grip's x = 0 plane up
    to the eyes' 0.026 mm CAD height difference, the same orientation (both models give the
    Orbbec eyes the same orientation)."""
    (pr, qr), = names.for_side("r").scene_root_in_grip.values()
    (pl, ql), = names.for_side("l").scene_root_in_grip.values()
    assert np.linalg.norm(np.array(pl) - MX @ pr) < 3e-5
    np.testing.assert_allclose(ql, qr, atol=0)


@needs_l
def test_left_root_and_fk_from_the_l_model():
    """The left root is derived from the l_ model as the right one is from the r_ model:
    l_dcam_right . Trans(0, 0, +13.240 mm) in l_grip; and the left scene's gripper_center in the
    root is the l_ model's own FK (gripper_center in l_grip) re-expressed in that root."""
    left = names.for_side("l")
    e = mujoco.MjModel.from_xml_path(str(L_EXPORT / "robot.xml"))
    d = mujoco.MjData(e)
    mujoco.mj_kinematics(e, d)
    g = e.body(left.grip).id
    grip = _T(d.xmat[g], d.xpos[g])
    site = lambda n: np.linalg.inv(grip) @ _T(d.site_xmat[e.site(n).id], d.site_xpos[e.site(n).id])  # noqa: E731
    root = site(left.dcam_right) @ _T(np.eye(3), [0.0, 0.0, DEPTH])
    (p, q), = left.scene_root_in_grip.values()
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.array(q) / np.linalg.norm(q))
    np.testing.assert_allclose(_T(R, p), root, atol=1e-6)
    np.testing.assert_allclose(_site_in_root(LEFT, left, left.gripper_center),
                               np.linalg.inv(root) @ site(left.gripper_center), atol=1e-6)


@needs_l
def test_left_scene_is_the_generator_output(tmp_path):
    """The committed left scene is gen_floating_scene's output on the l_grabette export."""
    scene = gfs.generate(L_EXPORT, "dcam_left", tmp_path / "l", side="l")
    assert scene.read_bytes() == LEFT.read_bytes()
    c = filecmp.dircmp(tmp_path / "l" / "meshes", LEFT.parent / "meshes")
    assert not (c.left_only or c.right_only or c.diff_files)


@needs_l
def test_left_hulls_are_the_mirrored_right_ones():
    """The left hulls (assets/collision_hulls, keyed `<base>_l`) are the right ones mirrored into
    the l_ meshes' STL frames (distal_soft_tip too: the same STL, placed mirrored), recorded for
    the l_grabette export's meshes (load_hulls accepts that export)."""
    meta = gfs.load_hulls(L_EXPORT, side="l")
    assert gfs.hull_meshes("r") == gfs.HULL_MESHES
    for mr, key in zip(gfs.HULL_MESHES, gfs.hull_meshes("l")):
        assert key != mr and key.endswith("_l")
        assert meta[key]["hulls"] == meta[mr]["hulls"] and meta[key]["mirrored_from"] == mr
        stl = L_EXPORT / "assets" / f"{gfs.side_mesh(mr, 'l')}.stl"
        assert meta[key]["source"] == stl.name
        assert meta[key]["source_sha256"] == hashlib.sha256(stl.read_bytes()).hexdigest()
        # each left hull vertex is the right one through the (reflection) mirror map
        for k in (0, meta[mr]["hulls"] - 1):
            vr, vl = (np.array([ln.split()[1:] for ln in (gfs.HULLS_DIR / f"{n}_hull{k}.obj").read_text().splitlines()
                                if ln.startswith("v ")], float) for n in (mr, key))
            T = np.array(meta[key]["mirror_map"])
            np.testing.assert_allclose(vl, vr @ T[:3, :3].T + T[:3, 3], atol=1e-8)
            assert np.linalg.det(T[:3, :3]) == pytest.approx(-1.0)

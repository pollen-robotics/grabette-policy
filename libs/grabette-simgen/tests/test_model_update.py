"""#42 S1: simgen on the 2026-12-03 Grabette / OpenArm models.

* the floating scene is the r_grabette export with the registry names; its root (the welded
  body, mocap drive point and planning pivot) stays the pre-#42 point: the r_dcam_right eye
  (names.SCENE_ROOT_FRAME), so stored task files, the rig correction and every dataset are valid
  as is, and generation / replay are bit-identical (test_action_frame / test_simeval);
* the rig correction re-expressed in r_dcam_left is the plan's P to 0.03 mm (documented);
* simgen's P is the arm's P; datasets are tagged "P";
* the oak_l rig's vendored OAK-era scene is the original up to names.
"""
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import grabette_simgen
from grabette_simgen import names
from grabette_simgen import rig as rigmod
from grabette_simgen.frames import _T_pose_root
from grabette_simgen.grounding import load_grounding
from grabette_simgen.spec import load_task

PKG = Path(grabette_simgen.__file__).parent
TASK = PKG / "tasks" / "red_cube_green_tray"
SCRIPTS = PKG.parent / "scripts" / "model_update"
EXPORT = Path("/home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/onshape_exports/2026-12-03/r_grabette")
# The pre-#42 scene's root -> grip_r (the r_grip body; ON PURPOSE unchanged): verbatim from the
# committed scene before S1 (032dd50) and the regenerated one
GRIP_IN_ROOT_PRE_S1 = ((0.0678486, 0.0322771, 0.0238721), (0.7071068, 0.7071068, 0.0, 0.0))


def _T(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.asarray(R).reshape(3, 3), p
    return T


def _model(scene=None):
    m = mujoco.MjModel.from_xml_path(str(scene or rigmod.SCENES["dcam_left"]))
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    return m, d


def _in_root(m, d, T_w):
    r = m.body(names.ROOT_BODY).id
    return np.linalg.inv(_T(d.xmat[r], d.xpos[r])) @ T_w


def test_scene_root_is_the_pre_s1_point_r_dcam_right():
    """The root is where it was (the grip body's pose in it is the pre-S1 scene's, verbatim) and
    is the model's r_dcam_right eye; r_dcam_left sits 18.000 mm along the root's x (G1)."""
    m, d = _model()
    g = m.body(names.GRIP).id
    np.testing.assert_allclose(m.body_pos[g], GRIP_IN_ROOT_PRE_S1[0], atol=0)
    np.testing.assert_allclose(m.body_quat[g], GRIP_IN_ROOT_PRE_S1[1], atol=0)
    site = lambda n: _in_root(m, d, _T(d.site_xmat[m.site(n).id], d.site_xpos[m.site(n).id]))  # noqa: E731
    np.testing.assert_allclose(site(names.SCENE_ROOT_FRAME["dcam_left"]), np.eye(4), atol=1e-6)
    np.testing.assert_allclose(site(names.DCAM_LEFT)[:3, 3] * 1e3, [18.0, 0.0257, 0.0], atol=1e-3)
    np.testing.assert_allclose(site(names.DCAM_LEFT)[:3, :3], np.eye(3), atol=1e-6)


def test_scene_names_are_the_registry():
    m, _ = _model()
    assert {m.body(i).name for i in range(m.nbody)} >= {names.ROOT_BODY, names.MOCAP_BODY, *names.GRABETTE_LINKS}
    assert {m.joint(i).name for i in range(m.njnt)} >= set(names.GRIPPER_JOINTS)
    assert {m.actuator(i).name for i in range(m.nu)} == set(names.GRIPPER_JOINTS)
    assert {m.site(i).name for i in range(m.nsite)} == {names.THUMB_TIP, names.GRIPPER_CENTER, names.FINGER_TIP,
                                                       names.DCAM_LEFT, names.DCAM_RIGHT}
    assert [m.camera(i).name for i in range(m.ncam)] == [names.WRIST_CAMERA]
    prov = json.loads((rigmod.SCENES["dcam_left"].parent / "provenance.json").read_text())
    assert prov["rig"] == "dcam_left" and prov["root_frame"] == names.DCAM_RIGHT
    urdf = rigmod.SCENES["dcam_left"].parent / "grabette_right.urdf"
    assert prov["urdf"]["sha256"] == hashlib.sha256(urdf.read_bytes()).hexdigest() == \
        "7cc08b5e38a7bd2e3c140f295826ad7ee5661505fcf0d030b1ae53b970289ef9"


def test_proximal_sign_kept():
    """SIM CONVENTION kept (N2 ruling): the scene's proximal is the model's negated."""
    m, _ = _model()
    np.testing.assert_allclose(m.jnt_range[m.joint(names.PROXIMAL).id], [-np.pi / 2, 0.0])
    np.testing.assert_allclose(m.jnt_range[m.joint(names.DISTAL).id], [0.0, np.pi / 2])


def test_rig_correction_in_r_dcam_left():
    """rig_corrections["dcam_left"] is numerically unchanged (relative to the unchanged root);
    re-expressed in r_dcam_left (documented in its _provenance_r_dcam_left) it is x 18.362 ->
    0.365 mm (the eye baseline was in it), and P in r_dcam_left matches the plan's /
    control_frame.py value to 0.03 mm (the 0.026 mm CAD eye-height difference) and 0.001 deg."""
    import sys
    sys.path.insert(0, str(SCRIPTS))
    from reexpress_rig import delta, reexpress
    from openarm_gripette_model.control_frame import offset_mm_deg
    raw = json.loads(rigmod.RIG_CORRECTIONS.read_text())["dcam_left"]
    assert raw["pose_origin_offset_m"] == [0.018362000547227588, -0.0029731692653171478, -0.013497008166842097]
    t2, rv2, T_P = reexpress(raw, delta(rigmod.SCENES["dcam_left"]))
    np.testing.assert_allclose(t2 * 1e3, [0.3654, -3.2745, -13.3140], atol=1e-4)
    np.testing.assert_allclose(rv2, raw["pose_origin_rotvec_deg"], atol=1e-9)
    t_mm, rv_deg = offset_mm_deg("r")
    assert np.linalg.norm(T_P[:3, 3] * 1e3 - t_mm) < 0.03
    dR = Rotation.from_matrix(T_P[:3, :3]).inv() * Rotation.from_rotvec(np.radians(rv_deg))
    assert np.degrees(dR.magnitude()) < 0.001
    # and it is the same P as the root-relative correction
    m, d = _model()
    s = m.site(names.DCAM_LEFT).id
    T_root_P = np.linalg.inv(_T_pose_root(raw["pose_origin_offset_m"], raw["pose_origin_rotvec_deg"]))
    np.testing.assert_allclose(_in_root(m, d, _T(d.site_xmat[s], d.site_xpos[s])) @ T_P, T_root_P, atol=1e-9)


@pytest.mark.skipif(not (EXPORT / "mjcf" / "robot.xml").exists(), reason="r_grabette export absent")
def test_simgen_P_is_the_arm_P():
    """Requirement 5: simgen's P (scene root . the task rig's correction) is N2's P (r_dcam_left .
    control_frame.py offset) on the same Grabette, to 0.03 mm / 0.001 deg: simgen datasets were
    always in P (tag "P"; the 0.028 mm is the CAD eye-height difference)."""
    from openarm_gripette_model.control_frame import offset_matrix
    g = load_grounding(TASK, load_task(TASK), pool=False)
    m, d = _model()
    gb = m.body(names.GRIP).id
    P_sim = np.linalg.inv(_in_root(m, d, _T(d.xmat[gb], d.xpos[gb]))) @ np.linalg.inv(
        _T_pose_root(*g.rig.pose_correction))
    e = mujoco.MjModel.from_xml_path(str(EXPORT / "mjcf" / "robot.xml"))
    ed = mujoco.MjData(e)
    mujoco.mj_kinematics(e, ed)
    grip = _T(ed.xmat[e.body(names.GRIP).id], ed.xpos[e.body(names.GRIP).id])
    s = e.site(names.DCAM_LEFT).id
    P_arm = np.linalg.inv(grip) @ _T(ed.site_xmat[s], ed.site_xpos[s]) @ np.array(offset_matrix("r"))
    assert np.linalg.norm(P_sim[:3, 3] - P_arm[:3, 3]) < 3e-5
    assert np.degrees(Rotation.from_matrix(P_sim[:3, :3].T @ P_arm[:3, :3]).magnitude()) < 0.001


def test_hulls_accept_the_new_export():
    """Ruling 2: the CoACD hulls are kept; the new export's re-tessellated source meshes are listed
    as equivalent sources (measured <= 0.12 mm from the decomposed ones), load_hulls accepts them."""
    from grabette_simgen.gen_floating_scene import HULLS_DIR, load_hulls
    meta = json.loads((HULLS_DIR / "hulls.json").read_text())["meshes"]
    eq = [e for m in meta.values() for e in m.get("equivalent_sources", {}).values()]
    assert len(eq) == 5 and max(e["max_vertex_distance_mm"] for e in eq) < 0.13
    if (EXPORT / "mjcf").exists():
        load_hulls(EXPORT / "mjcf")


def test_vendored_oak_scene_is_the_original_up_to_names():
    """The oak_l rig's scene: the OAK-era openarm_gripette_simu scene (8dc1b4f), names renamed;
    FK of its sites in the root pinned from the original at two finger poses."""
    m = mujoco.MjModel.from_xml_path(str(rigmod.SCENES["oak_l"]))
    d = mujoco.MjData(m)
    want = [[-0.0537506, 0.0530246, 0.0808284], [1e-07, 0.0530246, 0.0592543], [0.0938261, 0.0530246, 0.1204904],
            [-0.0537506, 0.0530246, 0.0808284], [1e-07, 0.0530246, 0.0592543],
            [0.007836322, 0.0530246, 0.126444948]]
    got = []
    for q in ((0.0, 0.0), (-0.6, 0.4)):
        d.qpos[:] = m.qpos0
        d.qpos[m.joint(names.PROXIMAL).qposadr[0]], d.qpos[m.joint(names.DISTAL).qposadr[0]] = q
        mujoco.mj_kinematics(m, d)
        r = m.body(names.ROOT_BODY).id
        R, p = d.xmat[r].reshape(3, 3), d.xpos[r]
        got += [R.T @ (d.site(s).xpos - p) for s in (names.THUMB_TIP, names.GRIPPER_CENTER, names.FINGER_TIP)]
    np.testing.assert_allclose(got, want, atol=1e-9)
    assert (m.nmesh, m.ngeom) == (37, 84) and m.body_mass.sum() == pytest.approx(24.413313601)

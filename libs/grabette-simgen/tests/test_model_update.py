"""#42 S1: simgen on the 2026-12-03 Grabette / OpenArm models (D1: dcam eyes at the measured depth).

* the floating scene is the r_grabette export with the registry names; its root (the welded
  body, mocap drive point and planning pivot) stays the pre-#42 point: the 2026-12-03 r_dcam_right
  eye, a fixed pose in r_grip since D1 (names.SCENE_ROOT_IN_GRIP), so stored task files, the rig correction and every dataset are valid
  as is, and generation / replay are bit-identical (test_action_frame / test_simeval);
* the rig correction re-expressed in r_dcam_left is the plan's P to 0.03 mm (documented);
* simgen's P is the arm's P; datasets are tagged "P";
* the oak_l rig's vendored OAK-era scene is the original up to names.
"""
import hashlib
import json
import os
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
# The frozen Onshape exports (local data, not in git): $GRABETTE_ONSHAPE_EXPORTS, else an
# onshape_exports/ dir next to the repo (in a parent of this file); the tests that need them skip
# or are skipped in part when absent.
EXPORTS = (Path(os.environ["GRABETTE_ONSHAPE_EXPORTS"]) if os.environ.get("GRABETTE_ONSHAPE_EXPORTS")
           else next((p / "onshape_exports" for p in Path(__file__).resolve().parents
                      if (p / "onshape_exports").is_dir()), Path("onshape_exports_absent")))
EXPORT = EXPORTS / "2026-12-07-dcam-depth" / "r_grabette"
EXPORT_PRE_D1 = EXPORTS / "2026-12-03" / "r_grabette"
DEPTH = 0.013240          # D1: the eyes moved this far back along their own z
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
    is the pre-D1 r_dcam_right eye: the scene's (depth-corrected) r_dcam_right site sits 13.240 mm
    behind it along its z, r_dcam_left 18.000 mm along x and as far back (G1, D1)."""
    m, d = _model()
    g = m.body(names.GRIP).id
    np.testing.assert_allclose(m.body_pos[g], GRIP_IN_ROOT_PRE_S1[0], atol=0)
    np.testing.assert_allclose(m.body_quat[g], GRIP_IN_ROOT_PRE_S1[1], atol=0)
    site = lambda n: _in_root(m, d, _T(d.site_xmat[m.site(n).id], d.site_xpos[m.site(n).id]))  # noqa: E731
    np.testing.assert_allclose(site(names.DCAM_RIGHT)[:3, 3] * 1e3, [0.0, 0.0, -13.240], atol=1e-6)
    np.testing.assert_allclose(site(names.DCAM_RIGHT)[:3, :3], np.eye(3), atol=1e-6)
    np.testing.assert_allclose(site(names.DCAM_LEFT)[:3, 3] * 1e3, [18.0, 0.0257, -13.240], atol=1e-3)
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
    assert prov["rig"] == "dcam_left" and prov["root_frame"] == names.SCENE_ROOT_DOC["dcam_left"]
    urdf = rigmod.SCENES["dcam_left"].parent / "grabette_right.urdf"
    assert prov["urdf"]["sha256"] == hashlib.sha256(urdf.read_bytes()).hexdigest() == \
        "e5d943de9ea53c4a986ab2162c1c98bf00b02819ea7870e3588e064f7c280403"


def test_proximal_sign_kept():
    """SIM CONVENTION kept (N2 ruling): the scene's proximal is the model's negated."""
    m, _ = _model()
    np.testing.assert_allclose(m.jnt_range[m.joint(names.PROXIMAL).id], [-np.pi / 2, 0.0])
    np.testing.assert_allclose(m.jnt_range[m.joint(names.DISTAL).id], [0.0, np.pi / 2])


def test_rig_correction_in_r_dcam_left():
    """rig_corrections["dcam_left"] is numerically unchanged (relative to the unchanged root);
    re-expressed in the depth-corrected r_dcam_left (documented in its _provenance_r_dcam_left) it
    is t_off (0.5045, -3.5425, -0.0775) mm: x 18.362 -> 0.50 mm (the eye baseline was in it), z
    -13.497 -> -0.078 mm (the 13.240 mm depth is now in the model; before D1: (0.3654, -3.2745,
    -13.3140) mm), and P in r_dcam_left matches the hand-eye calibration file control_frame.py
    reads to 0.03 mm (the 0.026 mm CAD eye-height difference) and 0.001 deg."""
    import sys
    sys.path.insert(0, str(SCRIPTS))
    from reexpress_rig import delta, reexpress
    from openarm_gripette_model.control_frame import offset_mm_deg
    raw = json.loads(rigmod.RIG_CORRECTIONS.read_text())["dcam_left"]
    assert raw["pose_origin_offset_m"] == [0.018362000547227588, -0.0029731692653171478, -0.013497008166842097]
    t2, rv2, T_P = reexpress(raw, delta(rigmod.SCENES["dcam_left"]))
    np.testing.assert_allclose(t2 * 1e3, [0.5045, -3.5425, -0.0775], atol=1e-4)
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


def test_oak_l_rig_frame_is_cad_oak_l():
    """Fix 1 (I1): the oak_l rig's pose frame (its vendored scene's root, no correction) is N2's
    "cad_oak_l": the grip body's pose in that root is verbatim openarm_gripette_simu.pose_frames'."""
    from openarm_gripette_simu.pose_frames import GRIP_IN_ROOT
    m = mujoco.MjModel.from_xml_path(str(rigmod.SCENES["oak_l"]))
    g = m.body(names.GRIP).id
    np.testing.assert_allclose(m.body_pos[g], GRIP_IN_ROOT["cad_oak_l"][0], atol=1e-12)
    np.testing.assert_allclose(m.body_quat[g], GRIP_IN_ROOT["cad_oak_l"][1], atol=1e-7)
    assert rigmod.POSE_FRAME_TAG == {"dcam_left": "P", "oak_l": "cad_oak_l"}
    assert rigmod.pose_frame_tag(rigmod.make_rig("oak_l")) == "cad_oak_l"
    np.testing.assert_array_equal(rigmod.P_in_pose_frame(rigmod.make_rig("dcam_left")), np.eye(4))


def test_unknown_or_assumed_rig_refused():
    """Fix 1 (I1): a rig id without a known pose frame, or a grounding without meta.rig (only
    ASSUMED oak_l), is refused by the per-rig constant and by the OpenArm embodiment; the writer
    leaves such datasets untagged."""
    import dataclasses

    from grabette_simgen.embodiments.floating import _pose_frame_tag_or_none
    from grabette_simgen.embodiments.openarm import OpenArmEmbodiment
    assumed = rigmod.rig_from_meta(None)
    assert assumed.pose_frame == "oak_l" and assumed.pose_frame_assumed
    unknown = dataclasses.replace(rigmod.make_rig("oak_l"), pose_frame="zed_left")
    for rig, msg in ((assumed, "no rig"), (unknown, "no known pose frame")):
        with pytest.raises(ValueError, match=msg):
            rigmod.P_in_pose_frame(rig)
        with pytest.raises(ValueError, match=msg):
            OpenArmEmbodiment(rig=rig, placement="t23")
        assert _pose_frame_tag_or_none(rig) is None
    assert _pose_frame_tag_or_none(rigmod.make_rig("oak_l")) == "cad_oak_l"
    # m4 (F1): the refusal says plainly that there is no conversion, only a regeneration.
    with pytest.raises(ValueError, match="no conversion.*REGENERATE.*simgen ground"):
        rigmod.P_in_pose_frame(assumed)


def test_oak_l_rig_lands_where_it_did():
    """Fix 1 (I1): a pose of the oak_l rig puts the arm's gripper where it did before S1 (then:
    X = control_from_pose_frame(oak_l rig), camera-matched to the OAK-era Grabette scene, whose
    gripper the Gripette's equals): the arm's camera / gripper_center / thumb_tip seen from the oak_l
    pose frame (control_in_world . P_in_pose_frame^-1) = the vendored OAK-era scene's, in its root,
    to 0.05 mm / 0.01 deg."""
    from grabette_simgen.embodiments.openarm import _arm_tools, control_in_world
    _, m, _ = _arm_tools()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    T_w_rig = control_in_world(m, d) @ np.linalg.inv(rigmod.P_in_pose_frame(rigmod.make_rig("oak_l")))
    o = mujoco.MjModel.from_xml_path(str(rigmod.SCENES["oak_l"]))
    od = mujoco.MjData(o)
    mujoco.mj_forward(o, od)
    for s in (names.GRIPPER_CENTER, names.THUMB_TIP):
        A = np.linalg.inv(T_w_rig) @ _T(d.site_xmat[m.site(s).id], d.site_xpos[m.site(s).id])
        B = _in_root(o, od, _T(od.site_xmat[o.site(s).id], od.site_xpos[o.site(s).id]))
        assert np.linalg.norm(A[:3, 3] - B[:3, 3]) < 5e-5, s
        assert np.degrees(Rotation.from_matrix(A[:3, :3].T @ B[:3, :3]).magnitude()) < 0.01, s
    c = o.camera(names.WRIST_CAMERA).id
    A = np.linalg.inv(T_w_rig) @ _T(d.site_xmat[m.site(names.CAMERA_SITE).id], d.site_xpos[m.site(names.CAMERA_SITE).id])
    B = _in_root(o, od, _T(od.cam_xmat[c].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0]), od.cam_xpos[c]))
    assert np.linalg.norm(A[:3, 3] - B[:3, 3]) < 5e-5


def test_placement_anchor_is_the_pre_s1_one():
    """Fix 1 (I2, no behaviour change): placements anchor on the pre-#42 control frame (CAD oak_l):
    openarm_placements.anchor_in_control = the old kinematics' control frame in P from the S1
    before-snapshot (before/geom.npz arm/kin_control_in_P: t (12.0764, 5.9297, 11.4422) mm, rotvec
    (1.1642, 0.5926, 0.8719) deg) to 0.03 mm (the CAD eye-height difference) / 0.001 deg."""
    from grabette_simgen.embodiments.openarm_placements import anchor_in_control
    before = _T(Rotation.from_rotvec(np.radians([1.1642, 0.5926, 0.8719])).as_matrix(),
                np.array([12.0764, 5.9297, 11.4422]) * 1e-3)
    D = np.linalg.inv(before) @ anchor_in_control()
    assert np.linalg.norm(D[:3, 3]) < 3e-5 and np.degrees(Rotation.from_matrix(D[:3, :3]).magnitude()) < 0.001


def test_rig_model_frame_is_the_streams_eye():
    """M7: RIG_MODEL_FRAME (rig id -> the model frame of its stream's eye) is r_dcam_left, the eye
    18.000 mm from the scene root along x (and, since D1, 13.240 mm behind it along z)."""
    assert names.RIG_MODEL_FRAME == {"dcam_left": names.DCAM_LEFT}
    m, d = _model()
    s = m.site(names.RIG_MODEL_FRAME["dcam_left"]).id
    np.testing.assert_allclose(_in_root(m, d, _T(d.site_xmat[s], d.site_xpos[s]))[:3, 3] * 1e3,
                               [18.0, 0.0257, -13.240], atol=1e-3)


def _site_in_grip(xml, site):
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    g, s = m.body(names.GRIP).id, m.site(site).id
    return np.linalg.inv(_T(d.xmat[g], d.xpos[g])) @ _T(d.site_xmat[s], d.site_xpos[s])


def test_scene_root_is_a_fixed_pose_not_the_moved_eye():
    """D1 equality test: the scene root (names.SCENE_ROOT_IN_GRIP, a fixed pose in r_grip) is the
    2026-12-03 export's r_dcam_right site exactly, and the depth-corrected r_dcam_right . Trans(0,
    0, +13.240 mm) (both exports, MuJoCo FK, 1e-12); and the committed scene's root is at it."""
    pos, quat = names.SCENE_ROOT_IN_GRIP["dcam_left"]
    q = np.array(quat) / np.linalg.norm(quat)
    T_fixed = _T(Rotation.from_quat([*q[1:], q[0]]).as_matrix(), pos)
    lift = np.eye(4)
    lift[2, 3] = DEPTH
    if (EXPORT_PRE_D1 / "mjcf" / "robot.xml").exists():
        np.testing.assert_allclose(_site_in_grip(EXPORT_PRE_D1 / "mjcf" / "robot.xml", names.DCAM_RIGHT),
                                   T_fixed, atol=1e-12)
    if (EXPORT / "mjcf" / "robot.xml").exists():
        np.testing.assert_allclose(_site_in_grip(EXPORT / "mjcf" / "robot.xml", names.DCAM_RIGHT) @ lift,
                                   T_fixed, atol=1e-12)
    m, d = _model()
    g = m.body(names.GRIP).id
    np.testing.assert_allclose(np.linalg.inv(_in_root(m, d, _T(d.xmat[g], d.xpos[g]))), T_fixed, atol=2e-7)

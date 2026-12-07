"""dcam_depth.py (#42 D1): the Orbbec eyes move back along their own optical
axis, once, and nothing else in the model changes.
    uv run pytest robots/openarm/openarm_gripette_model/tests/test_dcam_depth.py
"""
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
import dcam_depth as dd  # noqa: E402
from openarm_gripette_model import names  # noqa: E402

D = dd.DEPTH_M
R_LEFT, R_RIGHT = dd.eye_frames("r")
CAM = names.camera_frame("r")

URDF = f"""<robot name="x">
  <link name="r_grip"/>
  <link name="{CAM}"/>
  <link name="{R_LEFT}"/>
  <link name="{R_RIGHT}"/>
  <joint name="{CAM}_frame" type="fixed">
    <origin xyz="0.1 0.2 0.3" rpy="0 0 0"/>
    <parent link="r_grip"/>
    <child link="{CAM}"/>
  </joint>
  <joint name="{R_LEFT}_frame" type="fixed">
    <origin xyz="0.01 0.02 0.03" rpy="-1.5708 0 0"/>
    <parent link="r_grip"/>
    <child link="{R_LEFT}"/>
  </joint>
  <joint name="{R_RIGHT}_frame" type="fixed">
    <origin xyz="0.04 0.05 0.06" rpy="0.3 -0.2 1.1"/>
    <parent link="r_grip"/>
    <child link="{R_RIGHT}"/>
  </joint>
</robot>
"""
MJCF = f"""<mujoco><worldbody><body name="r_grip">
  <site name="{CAM}" pos="0.1 0.2 0.3"/>
  <site name="{R_LEFT}" pos="0.01 0.02 0.03" quat="0.707107 -0.707107 0 0"/>
  <site name="{R_RIGHT}" pos="0.04 0.05 0.06" quat="0.5 0.5 -0.5 0.5"/>
</body></worldbody></mujoco>
"""


def _rpy(r, p, y):
    cr, sr, cp, sp = math.cos(r), math.sin(r), math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _quat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _urdf_frames(text):
    out = {}
    for j in ET.fromstring(text).iter("joint"):
        o = j.find("origin")
        T = np.eye(4)
        T[:3, :3] = _rpy(*map(float, o.get("rpy").split()))
        T[:3, 3] = list(map(float, o.get("xyz").split()))
        out[j.find("child").get("link")] = T
    return out


def _mjcf_sites(text):
    out = {}
    for s in ET.fromstring(text).iter("site"):
        T = np.eye(4)
        T[:3, :3] = _quat(list(map(float, s.get("quat", "1 0 0 0").split())))
        T[:3, 3] = list(map(float, s.get("pos", "0 0 0").split()))
        out[s.get("name")] = T
    return out


def _back(T):
    Z = np.eye(4)
    Z[2, 3] = -D
    return T @ Z


def test_urdf_eyes_move_along_their_own_z_only():
    new = dd.apply_urdf(URDF)
    a, b = _urdf_frames(URDF), _urdf_frames(new)
    np.testing.assert_array_equal(b[CAM], a[CAM])
    for f in (R_LEFT, R_RIGHT):
        np.testing.assert_allclose(b[f], _back(a[f]), atol=1e-12)
    assert new.count(dd.MARKER) == 2 and 'was "0.01 0.02 0.03"' in new


def test_mjcf_eyes_move_along_their_own_z_only():
    new = dd.apply_mjcf(MJCF)
    a, b = _mjcf_sites(MJCF), _mjcf_sites(new)
    np.testing.assert_array_equal(b[CAM], a[CAM])
    for f in (R_LEFT, R_RIGHT):
        np.testing.assert_allclose(b[f], _back(a[f]), atol=1e-12)
    # an axis-aligned eye keeps the untouched components' text
    assert f'name="{R_LEFT}" pos="0.01 0.00676 0.03"' in new


@pytest.mark.parametrize("fn,text", [(dd.apply_urdf, URDF), (dd.apply_mjcf, MJCF)])
def test_cannot_be_applied_twice(fn, text):
    with pytest.raises(ValueError, match="already applied"):
        fn(fn(text))


@pytest.mark.parametrize("fn,text,eye", [(dd.apply_urdf, URDF, f'<link name="{R_RIGHT}"/>'),
                                         (dd.apply_mjcf, MJCF, f'name="{R_RIGHT}"')])
def test_refuses_a_missing_eye_or_no_side(fn, text, eye):
    with pytest.raises(ValueError, match="expected one"):
        fn(text.replace(f'"{R_RIGHT}"', '"something_else"'))
    with pytest.raises(ValueError, match="no side"):
        fn(text.replace(f'"{CAM}"', '"other"'))
    assert eye in text


def test_export_folder_is_all_or_nothing(tmp_path):
    (tmp_path / "a" / "urdf").mkdir(parents=True)
    (tmp_path / "b" / "mjcf").mkdir(parents=True)
    (tmp_path / "a" / "urdf" / "robot.urdf").write_text(URDF)
    (tmp_path / "b" / "mjcf" / "robot.xml").write_text(dd.apply_mjcf(MJCF))   # already done
    with pytest.raises(ValueError, match="already applied"):
        dd.apply(tmp_path)
    assert (tmp_path / "a" / "urdf" / "robot.urdf").read_text() == URDF      # untouched


@pytest.mark.parametrize("model", ["openarm_right", "openarm_left", "openarm_bimanual"])
def test_committed_openarm_models_carry_the_depth_once(model):
    """Every side's two eyes are moved (one marker each, URDF and MJCF), so the
    script refuses the committed models: the depth cannot be applied twice."""
    d = PKG / "openarm_gripette_model" / model
    n_sides = 2 if model == "openarm_bimanual" else 1
    for f, fn in ((d / "robot.urdf", dd.apply_urdf), (d / "robot.xml", dd.apply_mjcf)):
        assert f.read_text().count(dd.MARKER) == 2 * n_sides, f
        with pytest.raises(ValueError, match="already applied"):
            fn(f.read_text())


def _exports():
    for p in Path(__file__).resolve().parents:
        if (p / "onshape_exports" / "2026-12-03").is_dir():
            return p / "onshape_exports"
    return None


EXPORTS = _exports()


@pytest.mark.skipif(EXPORTS is None or not (EXPORTS / "2026-12-07-dcam-depth").is_dir(),
                    reason="frozen onshape exports not on this machine")
@pytest.mark.parametrize("model", ["r_openarm", "l_openarm", "bimanual_openarm",
                                   "r_grabette", "l_grabette"])
def test_2026_12_07_export_is_the_script_on_2026_12_03(model):
    """The new export folder is exactly the script applied to the frozen
    2026-12-03 one, and in it only the dcam eyes moved, by -depth along their
    own z (all other XML identical, attribute for attribute)."""
    for sub, fn in (("urdf/robot.urdf", dd.apply_urdf), ("mjcf/robot.xml", dd.apply_mjcf)):
        old = (EXPORTS / "2026-12-03" / model / sub).read_text()
        new = (EXPORTS / "2026-12-07-dcam-depth" / model / sub).read_text()
        assert fn(old) == new
        eyes = {f for s in names.SIDES for f in dd.eye_frames(s)}
        ea, eb = list(ET.fromstring(old).iter()), list(ET.fromstring(new).iter())
        assert [e.tag for e in ea] == [e.tag for e in eb]
        moved = 0
        for x, y in zip(ea, eb):
            if x.attrib == y.attrib:
                continue
            moved += 1
            if sub.endswith("urdf"):          # the <origin> of an eye's fixed joint
                assert x.tag == "origin" and set(x.attrib) == {"xyz", "rpy"}
                assert x.get("rpy") == y.get("rpy")
                Ta, Tb = _urdf_frames(f'<r><joint><origin xyz="{x.get("xyz")}" rpy="{x.get("rpy")}"/>'
                                      f'<child link="e"/></joint></r>')["e"], \
                    _urdf_frames(f'<r><joint><origin xyz="{y.get("xyz")}" rpy="{y.get("rpy")}"/>'
                                 f'<child link="e"/></joint></r>')["e"]
            else:
                assert x.tag == "site" and x.get("name") in eyes
                assert {k: v for k, v in x.attrib.items() if k != "pos"} == \
                    {k: v for k, v in y.attrib.items() if k != "pos"}
                Ta, Tb = _mjcf_sites(f"<m>{ET.tostring(x).decode()}</m>")[x.get("name")], \
                    _mjcf_sites(f"<m>{ET.tostring(y).decode()}</m>")[y.get("name")]
            np.testing.assert_allclose(Tb, _back(Ta), atol=1e-12)
        n_sides = 2 if model.startswith("bimanual") else 1
        assert moved == 2 * n_sides

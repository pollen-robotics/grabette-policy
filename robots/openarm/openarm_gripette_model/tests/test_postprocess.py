"""postprocess_mujoco.py: idempotent on the committed models, and strips the
stray free bodies onshape-to-robot makes from empty mate groups.
    uv run pytest robots/openarm/openarm_gripette_model/tests/test_postprocess.py
"""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
import postprocess_mujoco as pp  # noqa: E402

# A raw export in miniature: root with its own freejoint (kept: it is the
# model root), a normal child with a hinge, and a stray free body (with a
# nested child) that must go, with its `<!-- Link -->` comment.
RAW = """<mujoco model="x">
  <default>
    <default class="x">
      <joint frictionloss="0.1" armature="0.005"/>
      <position kp="50" dampratio="1"/>
      <default class="collision">
        <geom group="3"/>
      </default>
    </default>
  </default>
  <worldbody>
    <!-- Link root -->
    <body name="root" pos="0 0 0" quat="1 0 0 0" childclass="x">
      <freejoint name="root"/>
      <geom type="box" size="0.1 0.1 0.1"/>
      <!-- Link arm -->
      <body name="arm" pos="0 0 0.1">
        <joint name="hinge" type="hinge" axis="0 0 1"/>
        <geom type="box" size="0.1 0.1 0.1"/>
      </body>
      <!-- Link camera_flex_l -->
      <body name="camera_flex_l" pos="0 0 0.2">
        <joint name="camera_flex_l_free" type="free"/>
        <geom type="box" size="0.01 0.01 0.01"/>
        <body name="nested" pos="0 0 0.1">
          <geom type="box" size="0.01 0.01 0.01"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def test_stray_free_body_is_removed_root_kept():
    out = pp.remove_free_bodies(RAW)
    assert 'name="camera_flex_l"' not in out and 'name="nested"' not in out
    assert "Link camera_flex_l" not in out
    assert 'name="root"' in out and 'name="arm"' in out and '<freejoint name="root"/>' in out
    # Nothing else touched: the result is RAW minus exactly those lines.
    import difflib
    diff = [d for d in difflib.ndiff(RAW.splitlines(), out.splitlines()) if d[:1] in "+-"]
    assert all(d.startswith("- ") for d in diff), diff          # only deletions
    assert len(diff) == 8 and diff[0][2:].strip() == "<!-- Link camera_flex_l -->"
    import mujoco
    m = mujoco.MjModel.from_xml_string(out)
    assert m.nbody == 3 and m.njnt == 2     # world, root, arm / root free + hinge


def test_root_is_found_by_structure_not_file_order():
    """A stray free group emitted BEFORE the real root (top-level sibling) is
    removed; the root is the body that carries the robot, not the first one."""
    stray = ('    <!-- Link flex -->\n    <body name="flex" pos="0 0 0">\n'
             '      <freejoint name="flex_free"/>\n      <geom type="box" size="0.01 0.01 0.01"/>\n'
             '    </body>\n')
    text = RAW.replace("    <!-- Link root -->\n", stray + "    <!-- Link root -->\n")
    out = pp.remove_free_bodies(text)
    assert 'name="flex"' not in out and "Link flex" not in out
    assert 'name="root"' in out and '<freejoint name="root"/>' in out
    assert 'name="camera_flex_l"' not in out


def test_two_model_roots_raise():
    """Two top-level bodies that both carry a robot: no guessing."""
    second = ('    <body name="other">\n      <joint name="h2" type="hinge"/>\n'
              '      <geom type="box" size="0.01 0.01 0.01"/>\n    </body>\n')
    text = RAW.replace("  </worldbody>", second + "  </worldbody>")
    with pytest.raises(ValueError, match="exactly one model root"):
        pp.remove_free_bodies(text)


def test_compact_layout_raises_instead_of_eating_a_parent_tag():
    """Several closing tags on one line: the line-level edit would drop the
    parent's </body>; the re-parse check refuses it."""
    text = RAW.replace("        </body>\n      </body>\n    </body>",
                       "        </body>\n      </body></body>")
    assert text != RAW
    with pytest.raises((ValueError, ET.ParseError)):
        pp.remove_free_bodies(text)


def _l_grabette_export():
    """The frozen export, found next to the repo (an `onshape_exports/` dir in a
    parent of this file, as test_dcam_depth), or None on other machines."""
    for p in Path(__file__).resolve().parents:
        if (p / "onshape_exports" / "2026-12-03").is_dir():
            return p / "onshape_exports" / "2026-12-03" / "l_grabette" / "mjcf"
    return None


L_GRABETTE = _l_grabette_export()


@pytest.mark.skipif(L_GRABETTE is None or not (L_GRABETTE / "export (82).zip").exists(),
                    reason="frozen onshape export not on this machine")
def test_real_l_grabette_raw_export_matches_the_hand_fix():
    """The real failing export (empty free body camera_flex_l nested in the
    root l_grip): stripping it gives the user's hand-edited robot.xml."""
    import zipfile
    raw = zipfile.ZipFile(L_GRABETTE / "export (82).zip").read("robot.xml").decode()
    assert 'name="camera_flex_l"' in raw
    assert pp.remove_free_bodies(raw) == (L_GRABETTE / "robot.xml").read_text()


def test_no_free_body_is_a_no_op():
    text = RAW.replace('<joint name="camera_flex_l_free" type="free"/>',
                       '<joint name="flex" type="hinge"/>')
    assert pp.remove_free_bodies(text) == text


def test_raw_export_gains_and_collision_classes():
    out = pp.patch_robot_xml(RAW)
    assert 'armature="0.1"' in out and '<position kp="500" ' in out
    assert '<geom group="3" contype="2" conaffinity="1"/>' in out


@pytest.mark.parametrize("model", pp.MODELS)
def test_committed_models_are_postprocessed(model):
    """Running the script again changes nothing: the committed robot.xml /
    scene.xml are exactly the post-processed export."""
    d = pp.PKG_DIR / model
    xml, scene = (d / "robot.xml").read_text(), (d / "scene.xml").read_text()
    assert pp.patch_robot_xml(xml) == xml
    assert pp.patch_scene_xml(scene) == scene
    assert 'offwidth="1296" offheight="972"' in scene
    # Finger gains present on every side of the model.
    assert xml.count(f'kp="{pp.FINGER_KP}"') == 2 * xml.count("_gripette_cam")

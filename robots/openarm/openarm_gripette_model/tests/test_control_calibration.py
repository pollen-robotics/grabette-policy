"""control_frame.py reads the per-device hand-eye calibration FILE (#42 D1).
    uv run pytest robots/openarm/openarm_gripette_model/tests/test_control_calibration.py
"""
import json
import logging

import pytest
from openarm_gripette_model import control_frame as cf
from openarm_gripette_model import names

# The constant control_frame.py held before D1 (2026-12-03 models, P in the
# then r_dcam_left). D1 moved the eyes -13.240 mm along their own z, so the
# same physical P is that constant minus the depth along z.
PRE_D1 = ((0.451, -3.579, -13.240), (-1.164, -0.593, -0.872))
DEPTH_MM = 13.240


def test_default_right_file_is_the_pre_d1_constant_minus_the_depth():
    t, rv = cf.offset_mm_deg("r")
    assert rv == PRE_D1[1]
    assert t[:2] == PRE_D1[0][:2]
    assert t[2] == 0.0 and PRE_D1[0][2] + DEPTH_MM == pytest.approx(0.0, abs=1e-12)
    cal = cf.load_calibration(cf.DEFAULT_FILES["r"])
    assert (cal["device"], cal["date"], cal["side"]) == ("grabette-6867809a", "2026-11-28", "r")
    assert cal["parent_frame"] == names.depth_camera_frame("r")


def test_left_has_no_file_identity_and_says_so(caplog):
    assert cf.DEFAULT_FILES["l"] is None and cf.CALIBRATED == {"r": True, "l": False}
    with caplog.at_level(logging.WARNING):
        assert cf.offset_mm_deg("l") == ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert f"no hand-eye calibration for l: using {names.depth_camera_frame('l')}" in caplog.text
    assert cf.offset_matrix("l") == [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]]


def test_explicit_none_is_identity(caplog):
    with caplog.at_level(logging.WARNING):
        assert cf.offset_matrix("r", "none") == cf.offset_matrix("l")
    assert "no hand-eye calibration for r" in caplog.text


def test_absent_default_file_is_identity_with_a_warning(tmp_path, monkeypatch, caplog):
    """The file is optional: an install without the default file runs on the
    bare depth-corrected eye (no exception), and says so."""
    monkeypatch.setitem(cf.DEFAULT_FILES, "r", tmp_path / "not_shipped.json")
    with caplog.at_level(logging.WARNING):
        assert cf.offset_mm_deg("r") == ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert "no hand-eye calibration for r" in caplog.text


def _write(tmp_path, **change):
    cal = json.loads(cf.DEFAULT_FILES["r"].read_text())
    cal.update(change)
    for k, v in change.items():
        if v is None:
            del cal[k]
    p = tmp_path / "cal.json"
    p.write_text(json.dumps(cal))
    return p


def test_model_frames_are_checked(tmp_path):
    """The shipped file declares the depth-corrected frames (first word of model);
    a file that names them is accepted whatever its free-text tail."""
    assert cf.load_calibration(cf.DEFAULT_FILES["r"])["model"].split()[0] == cf.MODEL_FRAMES
    assert cf.offset_mm_deg("r", _write(tmp_path, model=cf.MODEL_FRAMES)) == cf.offset_mm_deg("r")


def test_conversion_advice_only_for_a_2026_12_03_file(tmp_path):
    """F1 fix 1 (m-4): the z += 13.240 advice is specific to 2026-12-03 files."""
    with pytest.raises(ValueError, match=r"t_mm z \+= 13\.240"):
        cf.offset_matrix("r", _write(tmp_path, model="2026-12-03 export"))
    for other in ("2027-01-01-next", "typo"):
        with pytest.raises(ValueError, match="re-measure") as e:
            cf.offset_matrix("r", _write(tmp_path, model=other))
        assert "13.240" not in str(e.value)


def test_override_path_is_used(tmp_path):
    p = _write(tmp_path, t_mm=[1.0, 2.0, 3.0], rotvec_deg=[0.0, 0.0, 90.0])
    M = cf.offset_matrix("r", p)
    assert [M[i][3] for i in range(3)] == [0.001, 0.002, 0.003]
    assert M[0][1] == pytest.approx(-1.0) and M[1][0] == pytest.approx(1.0)


@pytest.mark.parametrize("change,msg", [
    ({"t_mm": None}, "missing"),
    ({"t_mm": [1.0, 2.0]}, "3 finite"),
    ({"rotvec_deg": [0.0, "x", 0.0]}, "3 finite"),
    ({"format": 2}, "format"),
    ({"parent_frame": names.camera_frame("r")}, "parent_frame"),
    ({"side": "l"}, "parent_frame"),
    ({"model": None}, "missing"),
    ({"model": ""}, "model"),
    ({"model": 7}, "model"),
    # D1 review I1: a file measured in the pre-D1 frames would count the depth twice.
    ({"model": "2026-12-03", "t_mm": list(PRE_D1[0])}, r"t_mm z \+= 13\.240"),
    ({"model": "2026-12-07-dcam-depth-v2"}, "model"),
])
def test_invalid_file_fails_loudly(tmp_path, change, msg):
    with pytest.raises(ValueError, match=msg):
        cf.offset_matrix("r", _write(tmp_path, **change))


def test_missing_or_garbled_file_or_wrong_side_fails(tmp_path):
    with pytest.raises(ValueError, match="cannot read"):
        cf.offset_matrix("r", tmp_path / "nope.json")
    (tmp_path / "bad.json").write_text("{")
    with pytest.raises(ValueError, match="cannot read"):
        cf.offset_matrix("r", tmp_path / "bad.json")
    with pytest.raises(ValueError, match="not 'l'"):
        cf.offset_matrix("l", cf.DEFAULT_FILES["r"])

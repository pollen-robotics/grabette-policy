import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner
from scipy.spatial.transform import Rotation

import grabette_simgen
from grabette_simgen.cli import main
from grabette_simgen.grounding import STYLE_POOL, Grounding, file_sha256, load_grounding
from grabette_simgen.skills import REACH_KNOTS
from grabette_simgen.spec import load_task
from grabette_simgen.style_pool import motion_onset, progress_profiles, reach_end, reach_window

RED_CUBE = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"


def _copy_task(dst: Path) -> Path:
    for f in ("task.yaml", "grounding.json", STYLE_POOL):
        shutil.copy(RED_CUBE / f, dst / f)
    return dst


def test_committed_pool_matches_grounding():
    prov = json.loads((RED_CUBE / STYLE_POOL).read_text())["provenance"]
    assert prov["grounding_sha256"] == file_sha256(RED_CUBE / "grounding.json")
    assert prov["spec_hash"] == load_task(RED_CUBE).spec_hash()


def test_tampered_grounding_raises(tmp_path):
    task = _copy_task(tmp_path)
    g = task / "grounding.json"
    g.write_text(g.read_text() + "\n")             # any change -> another sha256
    with pytest.raises(ValueError, match="sha256"):
        load_grounding(task, load_task(task))
    assert load_grounding(task, load_task(task), pool=False).style_pool is None


def test_spec_change_warns(tmp_path):
    task = _copy_task(tmp_path)
    y = task / "task.yaml"
    y.write_text(y.read_text().replace("Pick the red cube", "Pick the red block"))
    with pytest.warns(UserWarning, match="spec hash"):
        load_grounding(task, load_task(task))


def _reach(rot_of_tau, x_of_tau, n=121):
    """(n,4,4) poses: rotation angle rot_of_tau(tau) (rad) about a fixed axis, position
    x_of_tau(tau) (3,), tau = linspace(0, 1, n)."""
    axis = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    T = np.tile(np.eye(4), (n, 1, 1))
    for i, tau in enumerate(np.linspace(0.0, 1.0, n)):
        T[i, :3, :3] = Rotation.from_rotvec(axis * rot_of_tau(tau)).as_matrix()
        T[i, :3, 3] = x_of_tau(tau)
    return T


def test_profiles_reproduce_early_rotation():
    """A reach that turns in its first 30% and translates late: profiles within 0.05."""
    d = np.array([0.15, -0.1, -0.12])
    T = _reach(lambda t: math.radians(60) * min(1.0, t / 0.3), lambda t: t ** 2 * d)
    rot, trans = progress_profiles(T)
    knots = np.linspace(0.0, 1.0, REACH_KNOTS)
    assert len(rot) == len(trans) == REACH_KNOTS
    np.testing.assert_allclose(rot, np.minimum(1.0, knots / 0.3), atol=0.05)
    np.testing.assert_allclose(trans, knots ** 2, atol=0.05)
    assert rot[7] > 0.9 and trans[7] < 0.3                     # turned before translating


def test_profiles_clipped_and_monotone():
    """Overshoot, backtracking and a start backward: clipped to [0, 1], non-decreasing."""
    d = np.array([0.2, 0.0, 0.0])
    # rotation overshoots to ~1.12 and comes back; translation starts backward (-0.05 at
    # tau 0.25), overshoots (1.05 at 0.75) and comes back
    T = _reach(lambda t: math.radians(40) * (t + 0.6 * math.sin(math.pi * t)),
               lambda t: (t - 0.3 * math.sin(2 * math.pi * t)) * d)
    for prof in progress_profiles(T):
        assert prof[0] == 0.0 and prof[-1] == 1.0
        assert np.all((prof >= 0.0) & (prof <= 1.0)) and np.all(np.diff(prof) >= 0.0)


def test_profiles_linear_fallback():
    """Total rotation < 5 deg / translation < 2 cm: that profile is linear."""
    knots = np.linspace(0.0, 1.0, REACH_KNOTS)
    small = _reach(lambda t: math.radians(4) * min(1.0, t / 0.3), lambda t: t ** 2 * np.array([0.015, 0, 0]))
    rot, trans = progress_profiles(small)
    np.testing.assert_allclose(rot, knots)
    np.testing.assert_allclose(trans, knots)
    big = _reach(lambda t: math.radians(6) * min(1.0, t / 0.3), lambda t: t ** 2 * np.array([0.025, 0, 0]))
    rot, trans = progress_profiles(big)
    assert rot[5] > 0.95 and trans[5] < 0.15                     # not linear (tau 1/3)
    np.testing.assert_allclose(progress_profiles(big[:1])[0], knots)   # a single frame


def test_motion_onset():
    """Onset: first frame > ONSET_DIST moved OR > ONSET_ANGLE_DEG turned from frame 0."""
    still = lambda t: 0.0                                      # noqa: E731
    T = _reach(still, lambda t: max(0.0, t - 0.4) * np.array([0.1, 0, 0]), n=101)
    assert motion_onset(T) == 51                              # 0.1 * (0.51 - 0.4) = 1.1 cm
    T = _reach(lambda t: math.radians(10) * max(0.0, t - 0.2), lambda t: np.zeros(3), n=101)
    assert motion_onset(T) == 51                              # 10 deg * 0.31 = 3.1 deg
    assert motion_onset(_reach(still, lambda t: np.zeros(3), n=11)) == 10   # none: last frame


def test_reach_window():
    """(motion onset, demo pre-grasp frame) of an episode, and the no-motion fallback."""
    x_of = lambda t: np.array([0.3 * max(0.0, t - 0.2), 0.0, 0.0])   # noqa: E731
    T = _reach(lambda t: 0.0, x_of, n=101)                    # still until tau 0.2, then +x
    e = {"grip_contact_frame": 100, "pregrasp_dist": 0.059}
    k0, k1 = reach_window(T, e)
    assert k0 == 24                                            # 0.3 * 0.04 = 1.2 cm > 1 cm
    assert k1 == 80                                            # 0.3 * 0.2 = 6 cm >= 5.9 cm from contact
    # the hand never leaves its frame-0 pose before the pre-grasp: onset = pre-grasp frame
    T2 = _reach(lambda t: 0.0, lambda t: np.array([0.05 * (t >= 0.5), 0.0, 0.0]), n=101)
    assert reach_window(T2, {"grip_contact_frame": 100, "pregrasp_dist": 0.04}) == (49, 49)


def test_reach_end():
    """Demo pre-grasp frame: the last frame before contact still >= pregrasp_dist away."""
    x = np.zeros((10, 3))
    x[:, 0] = [0.5, 0.4, 0.3, 0.2, 0.1, 0.12, 0.05, 0.02, 0.01, 0.0]
    assert reach_end(x, 9, 0.1) == 5                           # 0.12 m, after a closer frame
    assert reach_end(x, 9, 0.9) == 9                           # none: the contact frame


def test_style_pool_cli(tmp_path):
    """`simgen style-pool` on a 3-episode grounding, 1 seed: writes a pool the loader accepts,
    with the kept styles' reach profiles."""
    if not Path(json.loads((RED_CUBE / "grounding.json").read_text())["meta"]["clean_root"]).is_dir():
        pytest.skip("red-cube clean data absent (reach profiles)")
    task = _copy_task(tmp_path)
    (task / STYLE_POOL).unlink()
    g = Grounding.from_json(task / "grounding.json")
    Grounding(episodes=g.episodes[:3], excluded=[], meta=g.meta).to_json(task / "grounding.json")
    res = CliRunner().invoke(main, ["style-pool", str(task), "--seeds", "1"])
    assert res.exit_code == 0, res.output
    assert "kept" in res.output
    d = json.loads((task / STYLE_POOL).read_text())
    assert d["provenance"]["total"] == 3 and len(d["provenance"]["per_style_ok"]) == 3
    assert d["provenance"]["grounding_sha256"] == file_sha256(task / "grounding.json")
    loaded = load_grounding(task, load_task(task))
    assert [loaded.episodes[i]["episode"] for i in loaded.style_pool] == d["episodes"]
    assert sorted(loaded.reach_profiles) == sorted(d["episodes"])
    for p in loaded.reach_profiles.values():
        assert len(p["reach_rot"]) == len(p["reach_trans"]) == REACH_KNOTS


def test_committed_pool_has_reach_profiles():
    """Every committed pool style has its demo reach profiles (monotone, 0 -> 1)."""
    d = json.loads((RED_CUBE / STYLE_POOL).read_text())
    assert sorted(map(int, d["reach_profiles"])) == sorted(d["episodes"])
    for p in d["reach_profiles"].values():
        assert p["reach_idle_s"] >= 0.0 and p["reach_motion_s"] > 0.0 and p["push_s"] >= 0.0
        for v in (np.asarray(p["reach_rot"]), np.asarray(p["reach_trans"])):
            assert len(v) == REACH_KNOTS and v[0] == 0.0 and v[-1] == 1.0 and np.all(np.diff(v) >= 0)

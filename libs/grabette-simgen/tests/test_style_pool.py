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
from grabette_simgen.spec import load_task
from grabette_simgen.style_pool import PATH_HZ, motion_onset, reach_end, reach_window

RED_CUBE = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"


def _copy_task(dst: Path) -> Path:
    for f in ("task.yaml", "grounding.json", STYLE_POOL):
        shutil.copy(RED_CUBE / f, dst / f)
    shutil.copytree(RED_CUBE / "realism", dst / "realism")     # the task's from_demos look (Task 11a)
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
    y.write_text(y.read_text().replace("put the red cube", "put the red block"))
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


def test_carry_start():
    """Demo lift-off: the first frame after contact more than LIFTOFF_DIST (3 mm) /
    LIFTOFF_ANGLE_DEG (1 deg) from the contact pose; the contact frame if the hand never
    leaves it before release."""
    from grabette_simgen.style_pool import carry_start
    # still until tau 0.3 (contact at frame 10), then up along z
    T = _reach(lambda t: 0.0, lambda t: np.array([0.0, 0.0, 0.4 * max(0.0, t - 0.3)]), n=101)
    assert carry_start(T, 10, 90) == 31                       # 0.4 * 0.01 = 4 mm > 3 mm
    T = _reach(lambda t: math.radians(30) * max(0.0, t - 0.5), lambda t: np.zeros(3), n=101)
    assert carry_start(T, 20, 90) == 54                       # 30 deg * 0.04 = 1.2 deg > 1 deg
    still = _reach(lambda t: 0.0, lambda t: np.zeros(3), n=101)
    assert carry_start(still, 10, 90) == 10                   # never leaves: the contact


def test_reach_end():
    """Demo pre-grasp frame: the last frame before contact still >= pregrasp_dist away."""
    x = np.zeros((10, 3))
    x[:, 0] = [0.5, 0.4, 0.3, 0.2, 0.1, 0.12, 0.05, 0.02, 0.01, 0.0]
    assert reach_end(x, 9, 0.1) == 5                           # 0.12 m, after a closer frame
    assert reach_end(x, 9, 0.9) == 9                           # none: the contact frame


def test_style_pool_cli(tmp_path):
    """`simgen style-pool` on a 3-episode grounding, 1 seed: writes a pool the loader accepts,
    with the kept styles' demo paths."""
    if not Path(json.loads((RED_CUBE / "grounding.json").read_text())["meta"]["clean_root"]).is_dir():
        pytest.skip("red-cube clean data absent (demo paths)")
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
    assert sorted(loaded.demo_paths) == sorted(d["episodes"])


def test_sweep_uses_nearest_scenes(monkeypatch):
    """Each style is swept on the scenes nearest its demo (where nearest_styles pairs it),
    with the next nearest as spares, not on the same seeds 0..n-1 for every style."""
    import grabette_simgen.style_pool as sp
    from grabette_simgen.sampling import nearest_scenes, sample_scene
    jobs = []
    monkeypatch.setattr(sp, "demo_paths", lambda g: {e["episode"]: None for e in g.episodes})
    monkeypatch.setattr(sp, "_sweep_one", lambda job: jobs.append(job) or {})
    import grabette_simgen.pool as pool
    monkeypatch.setattr(pool, "limit_process", lambda n: None)
    sp.sweep(RED_CUBE, 2, candidates=12)
    spec = load_task(RED_CUBE)
    g = load_grounding(RED_CUBE, spec, pool=False)
    scenes = {s: sample_scene(spec, g, np.random.default_rng(s)) for s in range(12)}
    assert len(jobs) == len(g.episodes)
    for (_, _, i, seeds, _, spares) in jobs[:10]:
        near = nearest_scenes(g.episodes[i], scenes, spec)
        assert seeds == near[:2] and spares == near[2:6]
    assert len({tuple(j[3]) for j in jobs}) > 1                 # not the same seeds for all


def test_committed_pool_has_demo_paths():
    """Every committed pool style has its demo hand path: increasing times from frame 0 at
    ~PATH_HZ, the ordered key frame times among them, one pose row per time; the file stays
    under 5 MB."""
    f = RED_CUBE / STYLE_POOL
    assert f.stat().st_size < 5e6
    d = json.loads(f.read_text())
    assert sorted(map(int, d["demo_paths"])) == sorted(d["episodes"])
    for p in d["demo_paths"].values():
        t = np.asarray(p["t"])
        assert t[0] == 0.0 and np.all(np.diff(t) > 0) and np.diff(t).max() <= 1.0 / PATH_HZ + 1e-9
        assert np.asarray(p["pose"]).shape == (len(t), 6)
        keys = [p[k] for k in ("t_onset", "t_pregrasp", "t_contact", "t_liftoff", "t_release")]
        assert keys == sorted(keys) and all(np.isclose(t, k).any() for k in keys)
        assert p["t_liftoff"] < p["t_release"]       # the carry has a moving part


def test_pool_without_demo_paths_warns(tmp_path):
    """A pool file without demo paths (pre-Task 10f) loads, with a warning that every style
    falls back to the minimum-jerk motion."""
    task = _copy_task(tmp_path)
    f = task / STYLE_POOL
    d = json.loads(f.read_text())
    del d["demo_paths"]
    f.write_text(json.dumps(d))
    with pytest.warns(UserWarning, match="no demo paths"):
        g = load_grounding(task, load_task(task))
    assert g.style_pool and not g.demo_paths


def test_demo_path_roundtrip():
    """sampling.demo_path rebuilds the poses (rotvec -> matrix) and takes the tray pose only
    from a vision-localized tray."""
    from grabette_simgen.sampling import demo_path
    R = Rotation.from_euler("xyz", [10, -20, 30], degrees=True)
    p = {"t": [0.0, 0.1], "pose": [[0.1, 0.2, 0.3, *R.as_rotvec()], [0.0, 0.0, 0.1, *R.as_rotvec()]],
         "t_onset": 0.0, "t_pregrasp": 0.0, "t_contact": 0.1, "t_liftoff": 0.1, "t_release": 0.1}
    e = {"target_pose_L": [0.3, 0.1, 0.2], "target_pose_source": "vision"}
    D = demo_path(p, e)
    np.testing.assert_allclose(D.T[0][:3, :3], R.as_matrix(), atol=1e-12)
    np.testing.assert_allclose(D.T[0][:3, 3], [0.1, 0.2, 0.3])
    assert D.tray_pose == (0.3, 0.1, 0.2) and D.index(0.1) == 1
    e["target_pose_source"] = "release_point"
    assert demo_path(p, e).tray_pose is None


def test_demo_path_cuts_tracking_glitch():
    """Task 14b regression: a demo path whose real recording jumps (pool episode 76: 116 deg
    in one 15 Hz sample, in its retreat) is cut just before the jump when it comes after the
    release onset, and dropped (None: fallback motion) when it comes earlier."""
    from grabette_simgen.sampling import DEMO_MAX_STEP_DEG, demo_path
    ang = [0.0, 5.0, 10.0, 15.0, 131.0, 133.0]              # deg about z; jump 15 -> 131
    pose = [[0.01 * i, 0.0, 0.1, 0.0, 0.0, np.radians(a)] for i, a in enumerate(ang)]
    t = [i / 15 for i in range(len(ang))]
    e = {"target_pose_L": [0.3, 0.1, 0.2], "target_pose_source": "vision"}
    p = {"t": t, "pose": pose, "t_onset": t[0], "t_pregrasp": t[1], "t_contact": t[1],
         "t_liftoff": t[1], "t_release": t[2]}
    D = demo_path(p, e)
    assert len(D.t) == 4 and D.t[-1] == t[3]                # cut before the jump
    step = np.degrees((Rotation.from_matrix(D.T[:-1, :3, :3]).inv()
                       * Rotation.from_matrix(D.T[1:, :3, :3])).magnitude())
    assert step.max() < DEMO_MAX_STEP_DEG
    p["t_release"] = t[4]                                   # jump before the release onset
    assert demo_path(p, e) is None

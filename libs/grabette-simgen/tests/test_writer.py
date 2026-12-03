import json
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

import grabette_simgen
from grabette_simgen.cli import main
from grabette_simgen.embodiments import get_embodiment
from grabette_simgen.grounding import load_grounding
from grabette_simgen.runner import run_episode
from grabette_simgen.spec import load_task
from grabette_simgen.writer import clean_features, sim_grip_to_real

RED_CUBE = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"
REAL_INFO = Path("/home/steve/grabette-work/put_red_cube_green_box/pipeline/clean/meta/info.json")
REPO = "local/simgen_test"


def _spec():
    return load_task(RED_CUBE)


def _grounding():
    return load_grounding(RED_CUBE, _spec())


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    """`simgen generate -n 1` on the floating embodiment (rendered): output dir."""
    out = tmp_path_factory.mktemp("gen") / "ds"
    res = CliRunner().invoke(main, ["generate", str(RED_CUBE), "-n", "1", "--embodiment",
                                    "floating", "--out", str(out), "--repo-id", REPO])
    assert res.exit_code == 0, res.output
    return out


def _data(out: Path):
    import pyarrow.parquet as pq
    files = sorted((out / "data").rglob("*.parquet"))
    return pq.read_table(files[0]).to_pandas()


def test_sim_grip_to_real_sign():
    # closed sim pose = [-pi/2, +pi/2] -> real positive, both closing
    np.testing.assert_allclose(sim_grip_to_real(np.array([[-1.5, 1.2], [0.0, 0.0]])),
                               [[1.5, 1.2], [0.0, 0.0]])


def test_real_grip_to_sim_inverts_sim_grip_to_real():
    from grabette_simgen.writer import real_grip_to_sim
    q = np.array([[-1.5, 1.2], [0.0, 0.0], [-0.3, 0.7]])
    np.testing.assert_allclose(real_grip_to_sim(sim_grip_to_real(q)), q)
    np.testing.assert_allclose(real_grip_to_sim(np.array([[0.93, 0.73]])), [[-0.93, 0.73]])


@pytest.mark.skipif(not REAL_INFO.exists(), reason="real clean dataset absent")
def test_features_match_clean():
    real = json.loads(REAL_INFO.read_text())["features"]
    ours = clean_features(with_arm=False)
    for key, feat in real.items():
        if key == "observation.images.cam0":
            assert tuple(ours[key]["shape"]) == (3, 720, 960)
            assert ours[key]["dtype"] == "video"
            assert ours[key]["names"] == feat["names"]
            continue
        assert key in ours or key in {"timestamp", "frame_index", "episode_index", "index",
                                      "task_index"}, key
        if key in ours:
            assert ours[key]["dtype"] == feat["dtype"], key
            assert tuple(ours[key]["shape"]) == tuple(feat["shape"]), key
            assert ours[key]["names"] == feat["names"], key
    assert "observation.arm_joints" not in ours
    arm = clean_features(with_arm=True)["observation.arm_joints"]
    assert arm["dtype"] == "float32" and tuple(arm["shape"]) == (7,)


@pytest.mark.skipif(not REAL_INFO.exists(), reason="real clean dataset absent")
def test_written_info_matches_clean(generated):
    real = json.loads(REAL_INFO.read_text())
    got = json.loads((generated / "meta" / "info.json").read_text())
    assert got["codebase_version"] == real["codebase_version"] and got["fps"] == 30
    for key, feat in real["features"].items():
        assert got["features"][key]["dtype"] == feat["dtype"], key
        assert got["features"][key]["shape"] == feat["shape"], key
        assert got["features"][key]["names"] == feat["names"], key
    vi, ri = got["features"]["observation.images.cam0"]["info"], \
        real["features"]["observation.images.cam0"]["info"]
    for k in ("video.codec", "video.pix_fmt", "video.fps", "video.height", "video.width"):
        assert vi[k] == ri[k], k


@pytest.mark.needs_library
def test_frame0_action_matches_real(generated):
    df = _data(generated)
    a = np.stack(df["action"].to_numpy())
    assert a.shape[1] == 8
    # clean stage: action[0] is exactly the anchor pose at frame 0
    np.testing.assert_allclose(a[0, :6], [0, 0, 0, -1.209, 1.209, -1.209], atol=1e-6)
    # action[t] is the pose AT t (no shift) of the same deterministic seed-0 episode, in
    # the dataset pose frame (root corrected by the grounding rig's pose-origin correction)
    from grabette_simgen.writer import dataset_poses
    g = _grounding()
    rec, ok, _ = run_episode(_spec(), get_embodiment("floating", rig=g.rig), 0, grounding=g, render=False)
    assert ok
    poses = dataset_poses(rec.T_world_root, rec.meta["pose_origin_offset_m"], rec.meta["pose_origin_rotvec_deg"])
    np.testing.assert_allclose(a[:, :6], poses, atol=1e-5)
    sj = json.loads((generated / "meta" / "simgen.json").read_text())
    assert sj["pose_origin_offset_m"] == list(g.rig.pose_origin_offset_m)
    assert sj["pose_origin_rotvec_deg"] == list(g.rig.pose_origin_rotvec_deg)


def test_dataset_poses_roundtrip():
    """simgen root poses -> dataset actions (writer) -> root poses (grounding.root_poses_L)
    round-trips within 1e-9 with a pose-origin correction (t_off, dR), and the
    correction does change the written poses (they stay in the dataset's own pose
    frame, not the sim root's)."""
    from grabette_simgen.frames import pose_to_T
    from grabette_simgen.grounding import root_poses_L
    from grabette_simgen.writer import dataset_poses
    rng = np.random.default_rng(5)
    T = np.stack([pose_to_T(rng.normal(size=3) * 0.2, rng.normal(size=3) * 0.7) for _ in range(30)])
    t_off, dr = (0.0184, -0.0030, -0.0135), (1.16, 0.59, 0.87)
    a = np.zeros((len(T), 8))
    a[:, :6] = dataset_poses(T, t_off, dr)
    np.testing.assert_allclose(a[0, :6], [0, 0, 0, -1.209, 1.209, -1.209], atol=1e-9)
    np.testing.assert_allclose(root_poses_L(a, T[0], t_off, dr), T, atol=1e-9)
    assert np.abs(dataset_poses(T, (0, 0, 0), (0, 0, 0))[:, :3] - a[:, :3]).max() > 1e-3
    assert np.abs(dataset_poses(T, t_off, (0, 0, 0))[:, 3:] - a[:, 3:6]).max() > 1e-3    # dR matters


@pytest.mark.skipif(not REAL_INFO.exists(), reason="real clean dataset absent")
def test_real_clean_action_is_pose_at_t():
    """Pins the convention to real data: action[0] = anchor, action grip == observation.state."""
    import pandas as pd
    root = REAL_INFO.parent.parent
    df = pd.concat(pd.read_parquet(f, columns=["episode_index", "action", "observation.state"])
                   for f in sorted((root / "data").rglob("*.parquet")))
    ep = df[df["episode_index"] == 0]
    a, s = np.stack(ep["action"].to_numpy()), np.stack(ep["observation.state"].to_numpy())
    np.testing.assert_allclose(a[0, :6], [0, 0, 0, -1.209, 1.209, -1.209], atol=1e-3)
    np.testing.assert_array_equal(a[:, 6:], s)


@pytest.mark.needs_library
def test_pose_zero_at_frame0():
    from grabette_simgen.frames import R_ANCHOR, T_to_pose, reanchor
    rec, _, _ = run_episode(_spec(), get_embodiment("floating"), 0, grounding=_grounding(), render=False)
    pos, rv = T_to_pose(reanchor(rec.T_world_root)[0])
    np.testing.assert_allclose(np.r_[pos, rv], [0, 0, 0, -1.209, 1.209, -1.209], atol=1e-3)
    assert R_ANCHOR.shape == (3, 3)


@pytest.mark.needs_library
def test_grip_sign_matches_real(generated):
    df = _data(generated)
    s = np.stack(df["observation.state"].to_numpy())
    assert s[:, 0].max() > 0.3
    assert s[:, 0].min() >= -0.01
    # action's gripper equals the state at the same t (clean stage, no shift)
    a = np.stack(df["action"].to_numpy())
    np.testing.assert_array_equal(a[:, 6:], s)
    assert (np.stack(df["is_lost"].to_numpy()) == 0).all()


@pytest.mark.needs_library
def test_loads_with_lerobot(generated):
    from lerobot.datasets import LeRobotDataset
    ds = LeRobotDataset(REPO, root=generated)
    assert ds.num_episodes == 1
    assert len(ds) == len(_data(generated))
    sim = json.loads((generated / "meta" / "simgen.json").read_text())
    assert sim["embodiment"] == "floating" and sim["seeds"] == [0]
    assert sim["spec_hash"] == load_task(RED_CUBE).spec_hash()
    assert "failures" in sim and len(sim["randomization"]) == 1


@pytest.mark.needs_library
def test_task_string_is_the_real_one(generated):
    """Task 14b: sim episodes carry exactly the real dataset's task string
    (SteveNguyen/put_red_cube_green_box_merged_*, meta/tasks.parquet)."""
    import pandas as pd
    real = "put the red cube in the green box"
    assert _spec().language == real
    assert pd.read_parquet(generated / "meta" / "tasks.parquet").index.tolist() == [real]
    assert json.loads((generated / "meta" / "simgen.json").read_text())["language"] == real


@pytest.mark.needs_library
def test_grasp_projection_runs(generated, tmp_path):
    from grabette_dataset_tools.grasp_projection_convert import main as convert
    res = CliRunner().invoke(convert, ["--src_root", str(generated), "--dst_root",
                                       str(tmp_path / "proj"), "--repo_id", REPO])
    assert res.exit_code == 0, res.output + repr(res.exception)


def test_generate_rejects_workers_out_of_range(tmp_path):
    from grabette_simgen.pool import WORKERS_DEFAULT
    for w in (0, WORKERS_DEFAULT + 1):
        res = CliRunner().invoke(main, ["generate", str(RED_CUBE), "-n", "1", "--workers", str(w),
                                        "--out", str(tmp_path / "x")])
        assert res.exit_code != 0
        assert "workers" in res.output
        assert not (tmp_path / "x").exists()


@pytest.mark.needs_library
def test_generate_zero_successes_exits_cleanly(tmp_path, monkeypatch):
    import grabette_simgen.runner as runner
    monkeypatch.setattr(runner, "run_episode",
                        lambda *a, **k: (None, False, {"reason": "failed:inside"}))
    res = CliRunner().invoke(main, ["generate", str(RED_CUBE), "-n", "2",
                                    "--out", str(tmp_path / "none")])
    assert res.exit_code == 1
    assert "6 attempts" in res.output and "failed:inside: 6" in res.output
    assert isinstance(res.exception, SystemExit)        # click error, not a traceback
    assert not (tmp_path / "none").exists()


@pytest.mark.needs_library
def test_simgen_json_randomization_from_run_episode(generated):
    sim = json.loads((generated / "meta" / "simgen.json").read_text())
    _, _, info = run_episode(_spec(), get_embodiment("floating"), 0, grounding=_grounding(), render=False)
    assert sim["randomization"] == [info["randomization"]]


@pytest.mark.needs_library
def test_simgen_json_arm_placement(generated, tmp_path):
    """Task 24: with the task's arm_reachable filter, meta/simgen.json "arm_placement" holds each
    episode's placement search (aligned with "seeds", as run_episode's), and the grasp-projection
    conversion carries it."""
    from grabette_dataset_tools.grasp_projection_convert import main as convert
    sim = json.loads((generated / "meta" / "simgen.json").read_text())
    assert len(sim["arm_placement"]) == len(sim["seeds"]) == 1
    _, _, info = run_episode(_spec(), get_embodiment("floating", rig=_grounding().rig), sim["seeds"][0],
                             grounding=_grounding(), render=False)
    assert sim["arm_placement"] == [info["arm_reach"]] and info["arm_reach"]["feasible"]
    out = tmp_path / "gp"
    r = CliRunner().invoke(convert, ["--src_root", str(generated), "--dst_root", str(out),
                                     "--repo_id", "local/simgen_test_gp"])
    assert r.exit_code == 0, r.output
    assert json.loads((out / "meta" / "simgen.json").read_text())["arm_placement"] == sim["arm_placement"]

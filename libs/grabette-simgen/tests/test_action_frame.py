"""Action frame of the pose channels (Task 28): P (default) vs the wrist camera."""
import dataclasses
import functools
import json
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner
from scipy.spatial.transform import Rotation

import grabette_simgen
from grabette_simgen import simeval
from grabette_simgen.cli import main
from grabette_simgen.embodiments import get_embodiment
from grabette_simgen.frames import (T_to_pose, camera_in_pose_frame, camera_rows_from_pose_rows, pose_from_root,
                                   pose_rows_from_camera_rows, pose_to_T, reanchor)
from grabette_simgen.grounding import load_grounding
from grabette_simgen.runner import run_episode
from grabette_simgen.spec import load_task
from grabette_simgen.writer import dataset_poses, sim_grip_to_real

RED_CUBE = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"
SIM_DATA = Path("/home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/sim_data")
V16_RAW = SIM_DATA / "pilot_v16_500_raw"                    # Task 26: the v16 ACT dataset's source
PILOT_GP = SIM_DATA / "pilot_v12_500_graspproj_chunkrel"
OFF, RV = (0.0184, -0.0030, -0.0135), (1.16, 0.59, 0.87)


@functools.lru_cache(maxsize=1)
def _ctx():
    spec = load_task(RED_CUBE)
    g = load_grounding(RED_CUBE, spec)
    return spec, g, get_embodiment("floating", rig=g.rig)


def _Y():
    rig = _ctx()[1].rig
    return camera_in_pose_frame(rig.scene_xml, *rig.pose_correction)


def _random_root_path(rng, n=40):
    return np.stack([pose_to_T(rng.normal(size=3) * 0.2, rng.normal(size=3) * 0.7) for _ in range(n)])


def _rows(Ts):
    return np.stack([np.concatenate(T_to_pose(T)) for T in Ts])


def _same_poses(a, b, atol):
    np.testing.assert_allclose(a[:, :3], b[:, :3], atol=atol)
    np.testing.assert_allclose(Rotation.from_rotvec(a[:, 3:6]).as_matrix(),
                               Rotation.from_rotvec(b[:, 3:6]).as_matrix(), atol=atol)


def test_camera_in_pose_frame_is_the_arm_camera():
    """Y = T_P_cam of the sim: the floating scene's camera in P = the arm's camera site in the
    arm's control frame (P since #42: the kinematics' offset on r_dcam_left) to 0.05 mm /
    0.01 deg (Grabette vs Gripette CAD: the two Orbbec eye heights differ by 0.026 mm), and = the
    ChArUco hand-eye value the rig correction was fitted from (rotvec [-18.83, 0.43, 0.97] deg,
    t [9.2, -34.5, 10.8] mm): the model update moved neither."""
    import mujoco
    from grabette_simgen import names
    from grabette_simgen.embodiments.openarm import _arm_tools, control_in_world
    m = _arm_tools()[1]
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    s = m.site(names.CAMERA_SITE).id
    T_wcam = np.eye(4)
    T_wcam[:3, :3], T_wcam[:3, 3] = d.site_xmat[s].reshape(3, 3), d.site_xpos[s]
    Y = _Y()
    arm = np.linalg.inv(control_in_world(m, d)) @ T_wcam
    np.testing.assert_allclose(arm[:3, 3], Y[:3, 3], atol=5e-5)
    assert np.degrees(Rotation.from_matrix(arm[:3, :3].T @ Y[:3, :3]).magnitude()) < 0.01
    np.testing.assert_allclose(np.degrees(Rotation.from_matrix(Y[:3, :3]).as_rotvec()), [-18.83, 0.43, 0.97],
                               atol=0.01)
    np.testing.assert_allclose(Y[:3, 3] * 1e3, [9.2, -34.5, 10.8], atol=0.05)


def test_round_trip_and_definition():
    """P rows -> camera rows -> P rows at 1e-9; camera rows = the re-anchored poses of the camera
    (T_w_P . Y) computed directly, and the writer's camera rows are those."""
    rng = np.random.default_rng(28)
    Y = _Y()
    T_root = _random_root_path(rng)
    p_rows = dataset_poses(T_root, OFF, RV)
    c_rows = camera_rows_from_pose_rows(p_rows, Y)
    _same_poses(pose_rows_from_camera_rows(c_rows, Y), p_rows, 1e-9)
    direct = _rows(reanchor(pose_from_root(T_root, OFF, RV) @ Y))
    _same_poses(c_rows, direct, 1e-9)
    _same_poses(dataset_poses(T_root, OFF, RV, Y), direct, 1e-9)
    np.testing.assert_allclose(c_rows[0], simeval.ANCHOR_POSE, atol=1e-9)   # frame 0: the anchor
    assert np.abs(c_rows[:, :3] - p_rows[:, :3]).max() > 1e-2                # the frames do differ


def test_pure_rotation_about_the_camera_origin():
    """The camera turning about its own optical centre: zero translation in the camera-frame
    actions (absolute re-anchored and chunk-relative), not in P's (lever arm of ~37 mm)."""
    from grabette_chunkrel.chunk_relative import to_chunk_relative
    rng = np.random.default_rng(3)
    Y = _Y()
    T_wc0 = pose_to_T(rng.normal(size=3), rng.normal(size=3))
    rots = Rotation.from_rotvec(np.linspace(0, 1, 30)[:, None] * np.radians([25.0, -40.0, 15.0]))
    T_wc = np.tile(T_wc0, (30, 1, 1))
    T_wc[:, :3, :3] = T_wc0[:3, :3] @ rots.as_matrix()                        # same origin
    p_rows = _rows(reanchor(T_wc @ np.linalg.inv(Y)))                          # the dataset's P rows
    c_rows = camera_rows_from_pose_rows(p_rows, Y)
    assert np.abs(c_rows[:, :3]).max() < 1e-12
    grip = np.zeros((30, 2))
    rel_c, _ = to_chunk_relative(np.concatenate([c_rows, grip], 1).astype(np.float64))
    rel_p, _ = to_chunk_relative(np.concatenate([p_rows, grip], 1).astype(np.float64))
    assert np.abs(rel_c[:, :3]).max() < 1e-6                                 # float32 output
    assert np.abs(rel_p[:, :3]).max() > 1e-2
    np.testing.assert_allclose(rel_c[:, 3:6], rel_p[:, 3:6] @ Y[:3, :3], atol=1e-6)   # R^T r: same angle


def test_default_is_unchanged():
    """P (default): the writer's rows are bit-identical to the pre-Task-28 formula, and the eval
    maps nothing (pose_action returns its input)."""
    rng = np.random.default_rng(1)
    T_root = _random_root_path(rng)
    old = np.stack([np.concatenate(T_to_pose(T)) for T in reanchor(pose_from_root(T_root, OFF, RV))])
    assert np.array_equal(dataset_poses(T_root, OFF, RV), old)
    spec, g, emb = _ctx()
    env = simeval.SimEvalEnv(spec, emb, g, simeval.Contract(None, None), render=False)
    a = rng.normal(size=6)
    assert env.pose_action(a) is a


@pytest.mark.skipif(not V16_RAW.is_dir(), reason="pilot_v16_500_raw absent")
def test_default_bit_identical_to_v16():
    """Default generation code path: seed -> exactly the stored rows of the v16 dataset the
    Task 26 ACT dataset was converted from (float32)."""
    spec, g, emb = _ctx()
    seeds, acts = simeval.dataset_episodes(V16_RAW)
    rec, ok, _ = run_episode(spec, emb, seeds[0], grounding=g, render=False)
    rows = np.concatenate([dataset_poses(rec.T_world_root, *emb.rig.pose_correction),
                           sim_grip_to_real(rec.grip_q)], axis=1).astype(np.float32)
    assert ok
    np.testing.assert_array_equal(rows, acts[0].astype(np.float32))


def test_eval_refuses_a_mismatch(tmp_path):
    """--action-frame against the training / replayed data's frame: a mismatch is refused,
    agreement or an explicit value over an unreadable frame resolves, nothing known is refused
    (fail closed, Task 28 review)."""
    r = simeval.resolve_action_frame
    with pytest.raises(ValueError, match="mismatch"):
        r("camera", "P", "x")
    with pytest.raises(ValueError, match="mismatch"):
        r("P", "camera", "x")
    assert r("camera", None, "x") == "camera" and r(None, "camera", "x") == "camera"
    assert r("P", "P", "x") == "P"
    with pytest.raises(ValueError, match="unknown"):
        r(None, None, "x")
    # a checkpoint whose train_config points at a local camera-frame dataset
    ds = tmp_path / "ds"
    (ds / "meta").mkdir(parents=True)
    (ds / "meta" / "simgen.json").write_text(json.dumps({"action_frame": "camera"}))
    ck = tmp_path / "ck"
    ck.mkdir()
    (ck / "train_config.json").write_text(json.dumps({"dataset": {"repo_id": "local/x", "root": str(ds)}}))
    assert simeval.checkpoint_action_frame(ck) == "camera"
    (ds / "meta" / "simgen.json").write_text(json.dumps({"seeds": []}))      # pre-Task-28 dataset
    assert simeval.checkpoint_action_frame(ck) == "P"
    assert simeval.checkpoint_action_frame(tmp_path) is None                # no train_config
    # a replayed dataset
    (ds / "meta" / "simgen.json").write_text(json.dumps({"action_frame": "camera"}))
    (ds / "meta" / "info.json").write_text(json.dumps(
        {"features": {"observation.images.cam0": {"shape": [3, 36, 48]}}}))
    assert simeval.dataset_contract(ds).action_frame == "camera"
    with pytest.raises(ValueError, match="mismatch"):
        simeval.dataset_contract(ds, "P")
    res = CliRunner().invoke(main, ["eval", str(RED_CUBE), "--replay", str(ds), "--action-frame", "P",
                                    "--out", str(tmp_path / "out")])
    assert res.exit_code != 0 and "mismatch" in str(res.exception)


def test_eval_fails_closed_when_the_frame_is_unreadable(tmp_path, monkeypatch):
    """A checkpoint whose training data's meta cannot be read (offline Hub, no simgen.json):
    load_policy refuses without --action-frame and runs with an explicit one; a replayed dataset
    without meta/simgen.json likewise."""
    import huggingface_hub
    from test_simeval import _tiny_act_checkpoint

    def offline(*a, **k):
        raise OSError("offline (test)")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", offline)
    _tiny_act_checkpoint(tmp_path)
    (tmp_path / "train_config.json").write_text(json.dumps({"dataset": {"repo_id": "SteveNguyen/x", "root": None}}))
    assert simeval.checkpoint_action_frame(tmp_path) is None
    with pytest.raises(ValueError, match="unknown"):
        simeval.load_policy(str(tmp_path), "cpu")
    for f in ("P", "camera"):                                                  # explicit override
        assert simeval.load_policy(str(tmp_path), "cpu", f)[3].action_frame == f
    ds = tmp_path / "ds"
    (ds / "meta").mkdir(parents=True)
    (ds / "meta" / "info.json").write_text(json.dumps(
        {"features": {"observation.images.cam0": {"shape": [3, 36, 48]}}}))
    with pytest.raises(ValueError, match="unknown"):
        simeval.dataset_contract(ds)
    assert simeval.dataset_contract(ds, "camera").action_frame == "camera"


@pytest.fixture(scope="module")
def generated_pair(tmp_path_factory):
    """The same seed generated with --action-frame P and camera (rendered, -n 1)."""
    out = {}
    root = tmp_path_factory.mktemp("af")
    for f in ("P", "camera"):
        res = CliRunner().invoke(main, ["generate", str(RED_CUBE), "-n", "1", "--out", str(root / f),
                                        "--repo-id", f"local/af_{f}", "--action-frame", f])
        assert res.exit_code == 0, res.output
        out[f] = root / f
    return out


def test_pose_frame_tags(generated_pair, tmp_path):
    """#42 S1: a P dataset carries N2's meta/pose_frame.json "P" (openarm replay reads it); a
    camera-frame one (generated or reframed) has none (its pose channels are the camera's)."""
    from openarm_gripette_simu.pose_frames import POSE_FRAME_FILE, dataset_pose_frame
    assert dataset_pose_frame(generated_pair["P"]) == "P"
    assert not (generated_pair["camera"] / POSE_FRAME_FILE).exists()
    dst = tmp_path / "re"
    res = CliRunner().invoke(main, ["reframe", str(generated_pair["P"]), str(dst), "--action-frame", "camera",
                                    "--repo-id", "local/af_tag"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    assert not (dst / POSE_FRAME_FILE).exists()


def test_eval_summary_stamps_the_frame(generated_pair, tmp_path):
    """The eval summary records the frame used and whether it was requested explicitly."""
    out = tmp_path / "ev"
    res = CliRunner().invoke(main, ["eval", str(RED_CUBE), "--replay", str(generated_pair["camera"]),
                                    "--episodes", "1", "--out", str(out)])
    assert res.exit_code == 0, res.output + repr(res.exception)
    s = json.loads((out / "summary.json").read_text())
    assert s["action_frame"] == "camera" and s["action_frame_requested"] is None
    assert s["successes"] == 1                 # the camera-frame record replays (inverse applied once)


def _actions(root):
    return simeval.dataset_episodes(root)[1][0]


def test_reframe_equals_generating_in_camera_frame(generated_pair, tmp_path):
    """`simgen reframe` of the P dataset = generating with --action-frame camera (up to the
    float32 rounding of the stored P rows); gripper channels, state, videos and the other meta
    unchanged; the frame and Y recorded; the reframed dataset's stats are its own."""
    import pandas as pd
    p, cam = generated_pair["P"], generated_pair["camera"]
    dst = tmp_path / "re"
    res = CliRunner().invoke(main, ["reframe", str(p), str(dst), "--action-frame", "camera",
                                    "--repo-id", "local/af_re"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    a_p, a_c, a_r = _actions(p), _actions(cam), _actions(dst)
    assert np.array_equal(a_r[:, 6:], a_p[:, 6:]) and np.array_equal(a_c[:, 6:], a_p[:, 6:])
    _same_poses(a_r, a_c, 1e-5)
    _same_poses(a_r, camera_rows_from_pose_rows(a_p[:, :6].astype(np.float64), _Y()), 1e-6)
    sp, sr = (json.loads((r / "meta" / "simgen.json").read_text()) for r in (p, dst))
    sc = json.loads((cam / "meta" / "simgen.json").read_text())
    assert sp["action_frame"] == "P" and sr["action_frame"] == sc["action_frame"] == "camera"
    np.testing.assert_allclose(sr["camera_in_pose_frame"], _Y(), atol=1e-12)
    assert {k: v for k, v in sr.items() if k not in ("action_frame", "camera_in_pose_frame")} == \
        {k: v for k, v in sp.items() if k != "action_frame"}
    for f in sorted((p / "videos").rglob("*.mp4")):
        assert f.read_bytes() == (dst / f.relative_to(p)).read_bytes()
    st = lambda r: pd.concat([pd.read_parquet(f) for f in sorted((r / "data").rglob("*.parquet"))])  # noqa: E731
    np.testing.assert_array_equal(np.stack(st(p)["observation.state"]), np.stack(st(dst)["observation.state"]))
    stats = json.loads((dst / "meta" / "stats.json").read_text())["action"]
    np.testing.assert_allclose(stats["min"], a_r.min(0), atol=1e-6)
    np.testing.assert_allclose(stats["max"], a_r.max(0), atol=1e-6)
    with pytest.raises(ValueError, match="expected 'P'"):                     # camera -> camera refused
        from grabette_simgen.writer import reframe_dataset
        reframe_dataset(dst, tmp_path / "again", "camera", "local/again")


@pytest.mark.skipif(not PILOT_GP.is_dir(), reason="pilot conversion absent")
@pytest.mark.parametrize("embodiment", ["floating", "openarm"])
def test_eval_camera_actions_drive_the_same_motion(embodiment):
    """The eval's inverse: a recorded episode's actions replayed in P, and the same actions moved
    to the camera frame replayed with a camera contract, give the same motion (floating mocap /
    the arm through the real control path, oak_l)."""
    from grabette_simgen.simeval_openarm import OpenArmEvalEnv
    spec, g, flt = _ctx()
    seeds, acts = simeval.dataset_episodes(PILOT_GP)
    A = acts[0][:90]
    C = A.copy()
    C[:, :6] = camera_rows_from_pose_rows(A[:, :6], _Y())
    cP = simeval.dataset_contract(PILOT_GP)
    cC = dataclasses.replace(cP, action_frame="camera")
    if embodiment == "floating":
        make = lambda c: simeval.SimEvalEnv(spec, flt, g, c, render=False, start="record")   # noqa: E731
    else:
        arm = get_embodiment("openarm", rig=g.rig, placement="t23")
        make = lambda c: OpenArmEvalEnv(spec, arm, g, c, render=False)                       # noqa: E731
    runs = []
    for c, acts_ in ((cP, A), (cC, C)):
        env = make(c)
        env.reset(seeds[0])
        T0i = np.linalg.inv(getattr(env, "T_ideal", np.eye(4)))
        ideal, q = [], []
        for k in range(1, len(acts_)):
            env.step(acts_[k])
            ideal.append(T0i @ getattr(env, "T_ideal", np.eye(4)))
            q.append(env.sim.data.qpos.copy())
        runs.append((np.array(q), np.array(env.pos_err), np.array(ideal)))
        np.testing.assert_allclose(env.cmd_pose, acts_[-1, :6], atol=1e-12)   # in the agent's frame
        env.close()
    (qp, ep, ip), (qc, ec, ic) = runs
    # the commands sent are the same up to the round trip's ~1e-15 (openarm: the integrated
    # control-frame deltas sent to the server, relative to the start)
    np.testing.assert_allclose(ic, ip, atol=1e-9)
    if embodiment == "floating":
        # the stiff weld / contacts grow ~1e-15 to ~1e-6 over 3 s (measured)
        np.testing.assert_allclose(qc, qp, atol=1e-5)
        np.testing.assert_allclose(ec, ep, atol=1e-6)
    else:
        # placo's IK is not reproducible to the last bit across calls (the nominal placement's
        # start IK of the 2nd env, then the server's IK seeded from the last command): the arm
        # ends in another null-space posture (measured: joints up to 0.08 rad apart after 3 s)
        # with the same gripper pose, within 1 mm
        assert np.abs(ec - ep).max() < 1e-3

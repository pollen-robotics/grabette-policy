"""Closed-loop eval env (Task 16, simeval.py): frames, gripper mapping, seeds, replay."""
import functools
from collections import deque
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import grabette_simgen
from grabette_simgen import simeval
from grabette_simgen.embodiments import get_embodiment
from grabette_simgen.frames import pose_from_root
from grabette_simgen.grounding import load_grounding
from grabette_simgen.runner import GRIP_NOISE_STREAM, _jsonable, run_episode, sample_episode
from grabette_simgen.spec import load_task
from grabette_simgen.writer import dataset_poses, real_grip_to_sim, sim_grip_to_real

RED_CUBE = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"
# Task 15 pilot (500 generated episodes, seeds 0..516) and its conversion; outside the repo.
SIM_DATA = Path("/home/steve/Project/Repo/GRABETTE/GRABETTE_RELEASE/sim_data")
PILOT_RAW = SIM_DATA / "pilot_v12_500_raw"
PILOT_GP = SIM_DATA / "pilot_v12_500_graspproj_chunkrel"


@functools.lru_cache(maxsize=1)
def _ctx():
    spec = load_task(RED_CUBE)
    g = load_grounding(RED_CUBE, spec)
    return spec, g, get_embodiment("floating", rig=g.rig)


def _random_T(rng, scale=0.3):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(rng.normal(size=3)).as_matrix()
    T[:3, 3] = rng.normal(scale=scale, size=3)
    return T


def test_action_world_round_trip():
    """re-anchored pose -> world -> re-anchored; frame 0 (the anchor pose) maps onto T0, and
    the writer's re-anchoring of a root path is inverted by world_from_action."""
    rng = np.random.default_rng(0)
    T_wP0 = _random_T(rng)
    np.testing.assert_allclose(simeval.world_from_action(T_wP0, simeval.ANCHOR_POSE), T_wP0, atol=1e-12)
    for _ in range(20):
        pose = np.concatenate([rng.normal(scale=0.2, size=3), Rotation.random(random_state=rng).as_rotvec()])
        back = simeval.action_from_world(T_wP0, simeval.world_from_action(T_wP0, pose))
        np.testing.assert_allclose(Rotation.from_rotvec(back[3:]).as_matrix(),
                                   Rotation.from_rotvec(pose[3:]).as_matrix(), atol=1e-9)
        np.testing.assert_allclose(back[:3], pose[:3], atol=1e-12)
    # writer: root path -> dataset rows; eval: rows -> world poses of the dataset frame
    off, rv = (0.018, -0.003, -0.0135), (1.16, 0.59, 0.87)
    T_root = np.stack([_random_T(rng) for _ in range(5)])
    rows = dataset_poses(T_root, off, rv)
    np.testing.assert_allclose(rows[0], simeval.ANCHOR_POSE, atol=1e-9)
    T_wP0 = pose_from_root(T_root[0], off, rv)
    for k in range(5):
        np.testing.assert_allclose(simeval.world_from_action(T_wP0, rows[k]),
                                   pose_from_root(T_root[k], off, rv), atol=1e-9)


def test_gripper_round_trip():
    """Raw: real -> sim -> real is the identity (writer.sim_grip_to_real inverted). Projected:
    the decoded command re-encodes to (strategy, closure) inside the joint limits, the state
    is encoded like grasp_projection_convert (negatives clamped)."""
    from grabette_dataset_tools.grasp_projection import GraspProjection
    q = np.array([[0.3, 0.1], [1.2, 0.6], [0.0, 0.0]])
    np.testing.assert_allclose(sim_grip_to_real(real_grip_to_sim(q)), q)
    assert real_grip_to_sim(q)[1, 0] < 0 < real_grip_to_sim(q)[1, 1]     # sim proximal closes negative
    np.testing.assert_allclose(simeval.grip_command_real([0.3, 0.1], None), [0.3, 0.1])
    gp = GraspProjection()
    for s, c in [(0.2, 0.5), (0.0, 0.0), (0.7, 0.95), (0.4, 1.0)]:
        cmd = simeval.grip_command_real([s, c], gp)                   # (proximal, distal) rad
        np.testing.assert_allclose(simeval.grip_state(cmd, gp), [s, c], atol=1e-6)
    np.testing.assert_allclose(simeval.grip_state([-0.01, -0.02], gp), [0.0, 0.0])
    np.testing.assert_allclose(simeval.grip_command_real([0.5, 1.04], gp), gp.decode(0.5, 1.0))


def test_eval_seeds_held_out():
    """Default eval seeds start far above every generation / training seed."""
    assert simeval.EVAL_SEED0 >= 100_000
    if (PILOT_RAW / "meta" / "simgen.json").exists():
        import json
        seeds = json.loads((PILOT_RAW / "meta" / "simgen.json").read_text())["seeds"]
        assert max(seeds) < simeval.EVAL_SEED0


def test_seed_is_the_generate_scene():
    """A seed samples the same scene, randomization (look, light rig, distractors, camera
    mount) as generate, and the eval env builds that scene."""
    spec, g, emb = _ctx()
    for seed in (3, simeval.EVAL_SEED0):
        _, _, info = run_episode(spec, emb, seed, grounding=g, render=False)
        scene, rand, _ = sample_episode(spec, g, seed, emb.rig)
        assert _jsonable(scene) == info["scene"] and _jsonable(rand) == info["randomization"]
    env = simeval.SimEvalEnv(spec, emb, g, simeval.Contract(None, None), render=False)
    env.reset(3)
    scene, _, _ = sample_episode(spec, g, 3, emb.rig)
    x, y, _yaw = scene.poses["cube"]                     # in L; L is the world shifted in z
    np.testing.assert_allclose(env.sim.model.body("cube").pos[:2],
                               (emb.T_world_L(scene) @ [x, y, 0.0, 1.0])[:2], atol=1e-9)
    env.close()


@pytest.mark.skipif(not PILOT_RAW.is_dir(), reason="pilot dataset absent")
def test_generation_unchanged_vs_pilot():
    """The generation code path is unchanged: seed -> the same recorded rows as the Task 15
    pilot (actions incl. finger noise, float32)."""
    spec, g, emb = _ctx()
    seeds, acts = simeval.dataset_episodes(PILOT_RAW)
    for i in (0, 250):
        rec, ok, _ = run_episode(spec, emb, seeds[i], grounding=g, render=False)
        rows = np.concatenate([dataset_poses(rec.T_world_root, emb.rig.pose_origin_offset_m,
                                             emb.rig.pose_origin_rotvec_deg),
                               sim_grip_to_real(rec.grip_q)], axis=1).astype(np.float32)
        assert ok
        np.testing.assert_array_equal(rows, acts[i].astype(np.float32))
    assert GRIP_NOISE_STREAM != simeval.OBS_NOISE_STREAM


@pytest.mark.skipif(not PILOT_RAW.is_dir(), reason="pilot dataset absent")
def test_record_start_is_the_record_frame0():
    """start="record": the eval env's frame 0 is exactly the generated record's frame 0."""
    spec, g, emb = _ctx()
    seeds, _ = simeval.dataset_episodes(PILOT_RAW)
    rec, _, _ = run_episode(spec, emb, seeds[0], grounding=g, render=False)
    env = simeval.SimEvalEnv(spec, emb, g, simeval.dataset_contract(PILOT_RAW), render=False,
                             start="record")
    env.reset(seeds[0])
    off, rv = emb.rig.pose_origin_offset_m, emb.rig.pose_origin_rotvec_deg
    np.testing.assert_allclose(env.T_wP0, pose_from_root(rec.T_world_root[0], off, rv), atol=1e-9)
    env.close()


@pytest.mark.skipif(not PILOT_RAW.is_dir(), reason="pilot dataset absent")
def test_replay_pilot_episodes(tmp_path):
    """Recorded actions of pilot episodes, replayed open loop through the eval env from their
    seeds, succeed (500-episode run: see the task-16 report)."""
    spec, g, emb = _ctx()
    seeds, acts = simeval.dataset_episodes(PILOT_RAW)
    sel = [0, 100, 200, 300, 400]
    agent = simeval.ReplayAgent({seeds[i]: acts[i] for i in sel})
    env = simeval.SimEvalEnv(spec, emb, g, simeval.dataset_contract(PILOT_RAW), render=False,
                             start="record")
    lens = {seeds[i]: len(acts[i]) for i in sel}
    s = simeval.evaluate(env, agent, [seeds[i] for i in sel], tmp_path,
                         timeout_s=lambda sd: (lens[sd] - 1) / simeval.FPS + simeval.REPLAY_HOLD_S,
                         log=lambda m: None, extra={"replay_dataset": str(PILOT_RAW)})
    assert s["successes"] >= 4, s
    assert s["track_pos_mm_median_of_p50"] < 2.0, s
    assert len(list((tmp_path / "episodes").glob("*.json"))) == 5
    import json
    assert json.loads((tmp_path / "summary.json").read_text())["replay_dataset"] == str(PILOT_RAW)


def test_eval_servo_model_is_eval_only():
    """The provisional servo model (finger cap, command speed) applies to the eval env's
    model only: a scene built for generation keeps GRIP_TORQUE_CAP and its ramps."""
    from grabette_simgen.embodiments.floating import CLOSE_RAMP_S, GRIP_TORQUE_CAP
    from grabette_simgen.scene import build_scene
    from grabette_dataset_tools.grasp_projection import GraspProjection
    spec, g, emb = _ctx()
    env = simeval.SimEvalEnv(spec, emb, g, simeval.Contract(None, GraspProjection()), render=False)
    env.reset(3)
    m = env.sim.model
    for a in ("proximal", "distal"):
        np.testing.assert_allclose(m.actuator_forcerange[m.actuator(a).id],
                                   [-simeval.EVAL_GRIP_CAP_NM, simeval.EVAL_GRIP_CAP_NM])
    env.step(np.concatenate([env.cmd_pose, [0.5, 1.0]]))            # full close commanded
    np.testing.assert_allclose(np.abs(env.grip_cmd), simeval.EVAL_FINGER_SPEED_RAD_S / simeval.FPS)
    env.close()
    scene, rand, _ = sample_episode(spec, g, 3, emb.rig)
    gm, _ = build_scene(spec, emb, scene, rand)
    for a in ("proximal", "distal"):
        np.testing.assert_allclose(gm.actuator_forcerange[gm.actuator(a).id],
                                   [-GRIP_TORQUE_CAP[a], GRIP_TORQUE_CAP[a]])
    assert (GRIP_TORQUE_CAP["proximal"], CLOSE_RAMP_S) == (1.6, 0.4)


@pytest.mark.skipif(not PILOT_GP.is_dir(), reason="pilot conversion absent")
def test_replay_projected_pilot_episodes(tmp_path):
    """The grasp-projected training actions (full close c = 1), replayed through the eval's
    servo model, grasp and place (500-episode run: see the task-16 report)."""
    spec, g, emb = _ctx()
    seeds, acts = simeval.dataset_episodes(PILOT_GP)
    sel = [0, 100, 200, 300, 400]
    env = simeval.SimEvalEnv(spec, emb, g, simeval.dataset_contract(PILOT_GP), render=False,
                             start="record")
    assert env.contract.projection is not None
    lens = {seeds[i]: len(acts[i]) for i in sel}
    s = simeval.evaluate(env, simeval.ReplayAgent({seeds[i]: acts[i] for i in sel}),
                         [seeds[i] for i in sel], tmp_path,
                         timeout_s=lambda sd: (lens[sd] - 1) / simeval.FPS + simeval.REPLAY_HOLD_S,
                         log=lambda m: None)
    assert s["successes"] >= 4, s


class _ChunkPolicy:
    """A stand-in LeRobot policy: chunks of a recorded absolute action stream, made
    chunk-relative as the training processor does (offsets from the chunk's first row),
    served through an action queue like ACT's. Like a trained policy (action[t] = the pose
    at the observation), a chunk starts at the current pose: the last row served."""

    def __init__(self, actions, n):
        from grabette_chunkrel.chunk_relative import to_chunk_relative
        self.actions, self.n, self.rel = actions, n, to_chunk_relative
        self._queues = {"action": deque()}
        self.last = 0

    def reset(self):
        self._queues["action"].clear()
        self.last = 0

    def select_action(self, batch):
        import torch
        q = self._queues["action"]
        if not q:
            rows = range(self.last, min(self.last + self.n, len(self.actions)))
            rel = self.rel(self.actions[rows.start:rows.stop])[0]
            q.extend((j, torch.from_numpy(r)[None]) for j, r in zip(rows, rel))
        self.last, a = q.popleft()
        return a


def test_policy_agent_chunk_relative_decoding():
    """Chunk-relative offsets are composed onto the COMMANDED pose at the chunk start; a new
    chunk starts when the queue is empty. Sync execution as evaluate.py: each chunk's first
    action re-commands the current pose (rows 3 and 6 twice for chunks of 4)."""
    rng = np.random.default_rng(1)
    pos = np.cumsum(rng.normal(scale=0.01, size=(12, 3)), axis=0)
    rot = np.cumsum(rng.normal(scale=0.05, size=(12, 3)), axis=0)
    acts = np.concatenate([pos, rot, rng.random((12, 2))], axis=1)
    ident = lambda x: x                                                          # noqa: E731
    agent = simeval.PolicyAgent(_ChunkPolicy(acts, 4), ident, ident,
                                simeval.Contract((8, 8), None, True), "cpu", "task")
    obs = {"observation.images.cam0": np.zeros((8, 8, 3), np.uint8),
           "observation.state": np.zeros(2, np.float32)}
    agent.reset()
    cmd = acts[0, :6] + 0.05          # any commanded start: offsets are re-based on it
    T0 = simeval.world_from_action(np.eye(4), cmd) @ np.linalg.inv(simeval.world_from_action(np.eye(4), acts[0, :6]))
    for j in [0, 1, 2, 3, 3, 4, 5, 6, 6, 7, 8, 9]:
        a = agent.act(obs, cmd)
        want = T0 @ simeval.world_from_action(np.eye(4), acts[j, :6])           # row j, re-based
        np.testing.assert_allclose(simeval.world_from_action(np.eye(4), a[:6]), want, atol=1e-5)
        np.testing.assert_allclose(a[6:], acts[j, 6:], atol=1e-6)
        cmd = a[:6]
    assert agent.n_inferences == 3


def _tiny_act_checkpoint(path):
    """A random-weight chunk-relative ACT checkpoint saved like ACT/train.py (48x64 images,
    projected gripper stats)."""
    import torch
    from grabette_chunkrel.chunk_relative_processor import insert_chunk_relative
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.act.processor_act import make_act_pre_post_processors

    img = "observation.images.cam0"
    cfg = ACTConfig(device="cpu", chunk_size=5, n_action_steps=5, dim_model=32, n_heads=2,
                    dim_feedforward=64, n_encoder_layers=1, n_decoder_layers=1, use_vae=False,
                    pretrained_backbone_weights=None,
                    input_features={"observation.state": PolicyFeature(FeatureType.STATE, (2,)),
                                    img: PolicyFeature(FeatureType.VISUAL, (3, 48, 64))},
                    output_features={"action": PolicyFeature(FeatureType.ACTION, (8,))})

    def st(lo, hi):
        lo, hi = torch.tensor(lo, dtype=torch.float32), torch.tensor(hi, dtype=torch.float32)
        return {"min": lo, "max": hi, "mean": (lo + hi) / 2, "std": (hi - lo) / 4}
    stats = {"action": st([-0.1] * 6 + [0, 0], [0.1] * 6 + [1, 1]),       # projected gripper
             "observation.state": st([0, 0], [1, 1]),
             img: {"mean": torch.full((3, 1, 1), 0.5), "std": torch.full((3, 1, 1), 0.25)}}
    pre, post = insert_chunk_relative(*make_act_pre_post_processors(cfg, stats))
    ACTPolicy(cfg).save_pretrained(path)
    pre.save_pretrained(path)
    post.save_pretrained(path)


def test_tiny_act_checkpoint_loads(tmp_path):
    """The checkpoint loads through load_policy: contract from the checkpoint, inverse step
    removed, one action decoded."""
    img = "observation.images.cam0"
    _tiny_act_checkpoint(tmp_path)
    agent = simeval.PolicyAgent.from_checkpoint(str(tmp_path), "cpu", "task")
    c = agent.contract
    assert c.image_hw == (48, 64) and c.chunk_relative and c.projection is not None
    assert not any("AbsoluteFromChunkRelative" in type(s).__name__ for s in agent.post.steps)
    obs = {img: np.zeros((48, 64, 3), np.uint8), "observation.state": np.zeros(2, np.float32)}
    agent.reset()
    a = agent.act(obs, simeval.ANCHOR_POSE)
    assert a.shape == (8,) and np.isfinite(a).all() and agent.n_inferences == 1


def test_checkpoint_trained_on_cuda_loads_on_the_requested_device(tmp_path):
    """A checkpoint whose saved config says device "cuda" (HF Jobs) is loaded on the device
    asked for: lerobot loads the weights on config.device, so it must be set first."""
    import json
    _tiny_act_checkpoint(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())
    cfg["device"] = "cuda"
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    policy, _pre, _post, _c = simeval.load_policy(str(tmp_path), "cpu")
    assert policy.config.device == "cpu"
    assert {p.device.type for p in policy.parameters()} == {"cpu"}


def test_wilson():
    lo, hi = simeval.wilson(45, 50)
    assert lo < 0.9 < hi and 0.78 < lo < 0.79
    assert simeval.wilson(0, 0) == (0.0, 1.0)


def test_resize_like_dataset():
    img = (np.arange(720 * 960 * 3) % 251).astype(np.uint8).reshape(720, 960, 3)
    out = simeval.resize_like_dataset(img, (360, 480))
    assert out.shape == (360, 480, 3) and out.dtype == np.uint8
    assert simeval.resize_like_dataset(img, None) is img


def test_table_contact_recorded_not_terminating(monkeypatch):
    """A table penetration > 1 mm during a policy episode is recorded (frames, depth, first
    time) and does not end the episode (generation's 1 mm gate is a data-quality gate)."""
    spec, g, emb = _ctx()
    env = simeval.SimEvalEnv(spec, emb, g, simeval.Contract(None, None), render=False)
    env.reset(3)
    monkeypatch.setattr(env, "_penetration", lambda: 0.0015 if 2 <= env.k <= 4 else 0.0)
    a = np.concatenate([env.cmd_pose, [0.0, 0.0]])
    for _ in range(6):
        _, done, info = env.step(a)
        assert not done and info["reason"] is None
    tc = env.stats()["table_contact"]
    assert tc["frames"] == 3 and tc["max_depth_mm"] == pytest.approx(1.5) and tc["first_s"] == pytest.approx(2 / 30)
    env.close()


def test_summarize_scores():
    """Task success, task success with no table contact, contact stats; start-penetration
    episodes listed and excluded."""
    def r(seed, ok, frames, depth=0.0, reason=None):
        return {"seed": seed, "success": ok, "reason": reason, "time_s": 5.0, "wall_s": 1.0,
                "table_contact": {"frames": frames, "max_depth_mm": depth, "first_s": 1.0 if frames else None},
                "track_pos_mm": {"p50": 1, "p95": 2, "max": 3}, "track_rot_deg": {"p50": 1, "p95": 2, "max": 3}}
    s = simeval.summarize([r(1, True, 0), r(2, True, 4, 1.2), r(3, False, 2, 1.8, "timeout:not_lifted:cube"),
                           r(4, False, 0, 0.0, "gripper_blocked"), r(5, False, 0, 0.0, "start_penetration")])
    assert (s["episodes"], s["successes"], s["clean_successes"]) == (4, 2, 1)
    assert s["clean_ci95"] == simeval.wilson(1, 4)
    assert (s["table_contact_episodes"], s["table_contact_successes"]) == (2, 1)
    assert s["table_contact_share"] == 0.5
    assert s["table_contact_depth_mm_p50"] == pytest.approx(1.5) and s["table_contact_depth_mm_max"] == 1.8
    assert s["invalid_start_seeds"] == [5]
    assert s["failure_reasons"] == {"timeout:not_lifted:cube": 1, "gripper_blocked": 1}

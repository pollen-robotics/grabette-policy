"""Tests for evaluate.py's multi-arm (bimanual) path.

The end-to-end one drives the REAL run_episode() loop (arms=...) against fake
gRPC stubs: what must never break is which half of the action reaches which
arm, and that the observation is assembled in the same arm order.

Needs the `eval` extra (evaluate.py imports lerobot/torch).
"""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_EVALUATE = Path(__file__).resolve().parents[1] / "examples" / "evaluate.py"

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def ev():
    spec = importlib.util.spec_from_file_location("_evaluate", _EVALUATE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cfg(cams, action_names=None):
    return SimpleNamespace(input_features={f"observation.images.{c}": None for c in cams}
                           | {"observation.state": None},
                           action_feature_names=action_names)


def test_arms_and_addresses(ev):
    assert ev.checkpoint_arms(cfg(["cam0"])) is None
    assert ev.checkpoint_arms(cfg(["left_cam0", "right_cam0"])) == ["left", "right"]
    # the ACTION order splits the action, whatever order the cameras come in
    assert ev.checkpoint_arms(cfg(["left_cam0", "right_cam0"],
                                  ["right_dx", "right_closure", "left_dx"])) == ["right", "left"]
    assert ev.checkpoint_arms(cfg(["left_cam0", "right_cam0"],
                                  ["right_x", "right_ax", "left_x"])) == ["right", "left"]
    with pytest.raises(SystemExit):
        ev.checkpoint_arms(cfg(["left_cam0", "right_cam0"], ["a_dx", "b_dx"]))

    assert ev.per_arm_addrs(["h:1"], None, "--arm_addr") == ["h:1"]
    assert ev.per_arm_addrs(["right=h:2", "left=h:1"], ["left", "right"], "--arm_addr") == ["h:1", "h:2"]
    for bad in (["h:1", "h:2"], ["left=h:1"], ["left=h:1", "up=h:2"]):
        with pytest.raises(SystemExit):
            ev.per_arm_addrs(bad, ["left", "right"], "--arm_addr")
    with pytest.raises(SystemExit):
        ev.per_arm_addrs(["h:1", "h:2"], None, "--arm_addr")


class FakePolicy:
    def __init__(self, action):
        self.action = torch.as_tensor(action, dtype=torch.float32)
        self.batches = []
        self.config = SimpleNamespace(type="pi05")

    def select_action(self, batch):
        self.batches.append(batch)
        return self.action.unsqueeze(0)


class FakeClient:
    def __init__(self, action):
        self.action = np.asarray(action, np.float32)
        self.obs = []

    def infer(self, obs):
        self.obs.append(obs)
        return {"actions": np.tile(self.action, (4, 1))}


class FakeArm:
    def __init__(self, x=0.0):
        self.deltas, self.resets, self.joint_cmds, self.x = [], [], [], x
        self.joints = [0.0, 0.0, 0.0, 1.57, 0.0, 0.0, 0.0]

    def SendCartesianDelta(self, msg):
        self.deltas.append((np.array([msg.dx, msg.dy, msg.dz]), np.array(msg.dr6d)))
        return SimpleNamespace(success=True)

    def SendJointCommand(self, msg):
        self.joint_cmds.append(list(msg.joint_positions))
        return SimpleNamespace(success=True)

    def Reset(self, req):
        self.resets.append(list(req.joint_positions))
        return SimpleNamespace(success=True, error="")

    def GetSuccessStatus(self, _req):
        return SimpleNamespace(goal_reached=False, cube_displacement=0.0)

    def GetArmState(self, _req):
        return SimpleNamespace(x=self.x, y=0.0, z=0.0, r6d=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                               joint_positions=list(self.joints))


_ARM_PB2 = SimpleNamespace(
    GetArmStateRequest=lambda: None,
    ResetRequest=lambda joint_positions=(): SimpleNamespace(joint_positions=list(joint_positions)),
    CartesianDelta=lambda dx, dy, dz, dr6d: SimpleNamespace(dx=dx, dy=dy, dz=dz, dr6d=dr6d))


@pytest.mark.parametrize("arms", [None, ["left", "right"]])
def test_lift_check_on_the_urdf(ev, arms):
    stubs = [FakeArm() for _ in arms or [None]]
    check = ev.LiftCollisionCheck.for_arms(stubs, _ARM_PB2, arms, 0.03)
    assert [check(i) for i in range(len(stubs))] == [None] * len(stubs)

    contacts = check._contacts
    calls = []

    def lifted_into_contact():
        calls.append(None)
        return contacts() | ({("link_a", "link_b")} if len(calls) > 1 else set())

    check._contacts = lifted_into_contact
    assert check(0) == "link_a / link_b in contact at +10 mm"

    stubs[0].joints = stubs[0].joints[:6]
    assert ev.LiftCollisionCheck.for_arms(stubs, _ARM_PB2, arms, 0.03) is None
    assert ev.LiftCollisionCheck.for_arms(stubs, _ARM_PB2, arms, 0.0) is None


@pytest.mark.parametrize("reason", [None, "link_a / link_b in contact at +10 mm"])
def test_lift_only_when_the_check_clears_it(ev, reason, monkeypatch):
    monkeypatch.setattr(ev.time, "sleep", lambda _s: None)
    arm = FakeArm()
    ev.lift_then_reset(arm, _ARM_PB2, [0.1] * 7, 0.02, 1000.0, lambda: reason)
    assert len(arm.deltas) == (0 if reason else 4)
    # re-sync to the measured joints before a lift, then the Reset home
    assert arm.resets == ([[0.1] * 7] if reason else [arm.joints, [0.1] * 7])


class _GripFuture:
    def add_done_callback(self, cb):
        cb(self)

    def exception(self):
        return None

    def result(self):
        return SimpleNamespace(success=True, error="")


class FakeGripper:
    def __init__(self):
        self.goals = []

        def future(msg):
            self.goals.append((msg.motor1_goal, msg.motor2_goal))
            return _GripFuture()

        self.SendMotorCommand = SimpleNamespace(future=future)


class FakeCamera:
    def __init__(self, value, grip):
        self.img, self.grip = np.full((6, 8, 3), value, np.uint8), np.asarray(grip, np.float32)

    def get(self):
        return self.img, self.grip, 0.0

    def get_load(self):
        return 0.0, 0.0


@pytest.mark.parametrize("remote", [False, True])
def test_each_arm_gets_its_own_half(ev, remote, tmp_path):
    from grabette_dataset_tools.grasp_projection import GraspProjection, clamp_to_command_limits

    eye6 = [1.0, 0, 0, 0, 1.0, 0]
    left = np.array([0.001, 0.002, 0.003, *eye6, 0.2, 0.9])
    right = np.array([-0.004, 0.005, -0.006, *eye6, 0.7, 0.1])
    policy = FakePolicy(np.concatenate([left, right]))
    client = FakeClient(np.concatenate([left, right])) if remote else None
    proj = GraspProjection()
    arms = [{"name": n, "arm_stub": FakeArm(x), "gripper_stub": FakeGripper(),
             "stream": FakeCamera(v, g), "grip_ref": (0.0, 0.0), "grip_assist": None,
             "chunk_relative": None}
            for n, v, g, x in (("left", 10, (0.1, 0.2), 0.0), ("right", 200, (0.5, 0.6), 1.0))]
    pb2 = SimpleNamespace(
        CartesianDelta=lambda dx, dy, dz, dr6d: SimpleNamespace(dx=dx, dy=dy, dz=dz, dr6d=dr6d),
        SuccessStatusRequest=lambda: None, GetArmStateRequest=lambda: None)
    grip_pb2 = SimpleNamespace(MotorCommand=lambda motor1_goal, motor2_goal, **_: SimpleNamespace(
        motor1_goal=motor1_goal, motor2_goal=motor2_goal))

    result = ev.run_episode(
        policy=None if remote else policy, preprocessor=lambda b: b, postprocessor=lambda a: a,
        client=client, remote_k=2, remote_img_wh=(8, 6), remote_frames=1,
        arm_stub=None, gripper_stub=None, camera=None, arms=arms,
        arm_pb2=pb2, gripper_pb2=grip_pb2, device=torch.device("cpu"),
        max_steps=3, fps=500.0, success_check_freq=1000, debug=False,
        use_relative_proprio=False, start_pos=None, start_rot=None,
        task="open the grey bottle", grasp_projection=proj, translation_gain=0.5,
        latch_close=0.5, log_latency=True, log_deltas=True, log_gripper=True,
        dump_dir=tmp_path)

    assert result["steps"] == 3 and result["n_rejected"] == 0
    lines = [json.loads(line) for line in (tmp_path / "state.jsonl").read_text().splitlines()]
    assert [r["step"] for r in lines] == [0, 1, 2]
    traj = [a for r in lines for a in r["arms"]]
    for arm, a in zip(arms, (left, right)):
        assert len(arm["arm_stub"].deltas) == 3
        dp, dr6 = arm["arm_stub"].deltas[0]
        assert np.allclose(dp, 0.5 * a[:3]) and np.allclose(dr6, a[3:9])
        want = clamp_to_command_limits(*proj.decode(a[9], a[10]))[:2]
        assert np.allclose(arm["gripper_stub"].goals[0], want, atol=1e-6)
        # logged before each step's send: the arm's own start plus its accepted deltas
        cmds = [r["cmd"] for r in traj if r["arm"] == arm["name"]]
        start = [arm["arm_stub"].x, 0.0, 0.0]
        assert np.allclose(cmds, [start + s * 0.5 * a[:3] for s in range(3)])

    want_state = [*proj.encode(0.1, 0.2), *proj.encode(0.5, 0.6)]
    if remote:
        assert len(client.obs) == 2  # 3 steps, 2 actions kept per reply
        obs = client.obs[0]
        assert np.allclose(obs["observation.state"], want_state, atol=1e-6)
        assert (obs["observation.images.left_cam0"] == 10).all()
        assert (obs["observation.images.right_cam0"] == 200).all()
        assert obs["task"] == "open the grey bottle"
        return
    batch = policy.batches[0]
    assert np.allclose(batch["observation.state"][0].numpy(), want_state, atol=1e-6)
    assert torch.allclose(batch["observation.images.left_cam0"], torch.tensor(10 / 255))
    assert torch.allclose(batch["observation.images.right_cam0"], torch.tensor(200 / 255))
    assert batch["task"] == "open the grey bottle"


def test_relative_state_uses_each_arms_start(ev):
    """Relative proprio is 11D per arm, each against its own start pose.

    The shared start passed to run_episode is zeros. Using it for both arms
    would put the right arm (whose EE is at x=1.02, start at x=1) at 1.02
    instead of 0.02.
    """
    policy = FakePolicy(np.zeros(22))
    arms = [{"name": n, "arm_stub": FakeArm(x), "gripper_stub": FakeGripper(),
             "stream": FakeCamera(v, g), "grip_ref": (0.0, 0.0), "grip_assist": None,
             "chunk_relative": None,
             "start_pos": np.array(origin, np.float32), "start_rot": np.eye(3)}
            for n, v, g, x, origin in (
                ("left", 10, (0.1, 0.2), 0.01, (0.0, 0.0, 0.0)),
                ("right", 200, (0.5, 0.6), 1.02, (1.0, 0.0, 0.0)))]
    pb2 = SimpleNamespace(
        CartesianDelta=lambda dx, dy, dz, dr6d: SimpleNamespace(dx=dx, dy=dy, dz=dz, dr6d=dr6d),
        SuccessStatusRequest=lambda: None, GetArmStateRequest=lambda: None)
    grip_pb2 = SimpleNamespace(MotorCommand=lambda motor1_goal, motor2_goal, **_: SimpleNamespace(
        motor1_goal=motor1_goal, motor2_goal=motor2_goal))

    ev.run_episode(
        policy=policy, preprocessor=lambda b: b, postprocessor=lambda a: a,
        arm_stub=None, gripper_stub=None, camera=None, arms=arms,
        arm_pb2=pb2, gripper_pb2=grip_pb2, device=torch.device("cpu"),
        max_steps=1, fps=500.0, success_check_freq=1000, debug=False,
        use_relative_proprio=True, start_pos=np.zeros(3), start_rot=np.eye(3),
        task="pick", grasp_projection=None)

    state = policy.batches[0]["observation.state"][0].numpy()
    assert state.shape == (22,)
    assert state[0] == pytest.approx(0.01, abs=1e-5)
    assert state[11] == pytest.approx(0.02, abs=1e-5)


def test_joint_mode_drives_each_arm(ev):
    left, right = np.r_[np.full(7, 0.1), 0.2, 0.3], np.r_[np.full(7, -0.1), 0.4, 0.5]
    policy = FakePolicy(np.concatenate([left, right]))
    arms = [{"name": n, "arm_stub": FakeArm(), "gripper_stub": FakeGripper(),
             "stream": FakeCamera(v, g), "grip_ref": (0.0, 0.0), "grip_assist": None,
             "chunk_relative": None}
            for n, v, g in (("left", 10, (0.1, 0.2)), ("right", 200, (0.5, 0.6)))]
    pb2 = SimpleNamespace(JointCommand=lambda joint_positions: SimpleNamespace(joint_positions=joint_positions),
                          SuccessStatusRequest=lambda: None, GetArmStateRequest=lambda: None)
    grip_pb2 = SimpleNamespace(MotorCommand=lambda motor1_goal, motor2_goal, **_: SimpleNamespace(
        motor1_goal=motor1_goal, motor2_goal=motor2_goal))

    ev.run_episode(
        policy=policy, preprocessor=lambda b: b, postprocessor=lambda a: a,
        arm_stub=None, gripper_stub=None, camera=None, arms=arms,
        arm_pb2=pb2, gripper_pb2=grip_pb2, device=torch.device("cpu"),
        max_steps=1, fps=500.0, success_check_freq=1000, debug=False,
        use_relative_proprio=False, start_pos=None, start_rot=None,
        task="pick", grasp_projection=None, joint_mode=True)

    q = FakeArm().joints
    assert np.allclose(policy.batches[0]["observation.state"][0].numpy(), [*q, 0.1, 0.2, *q, 0.5, 0.6])
    for arm, a in zip(arms, (left, right)):
        assert np.allclose(arm["arm_stub"].joint_cmds, [a[:7]])
        assert np.allclose(arm["gripper_stub"].goals[0], a[7:], atol=1e-6)

"""Tests for evaluate.py's multi-arm (bimanual) path.

The end-to-end one drives the REAL run_episode() loop (arms=...) against fake
gRPC stubs: what must never break is which half of the action reaches which
arm, and that the observation is assembled in the same arm order.

Needs the `eval` extra (evaluate.py imports lerobot/torch).
"""

import importlib.util
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import cv2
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
    def __init__(self):
        self.deltas = []

    def SendCartesianDelta(self, msg):
        self.deltas.append((np.array([msg.dx, msg.dy, msg.dz]), np.array(msg.dr6d)))
        return SimpleNamespace(success=True)

    def GetSuccessStatus(self, _req):
        return SimpleNamespace(goal_reached=False, cube_displacement=0.0)


class FakeGripper:
    def __init__(self):
        self.goals = []
        self.SendMotorCommand = SimpleNamespace(future=self._future)

    def _future(self, msg):
        self.goals.append((msg.motor1_goal, msg.motor2_goal))
        return SimpleNamespace(add_done_callback=lambda _cb: None)


class FakeCamera:
    def __init__(self, value, grip):
        self.img, self.grip = np.full((6, 8, 3), value, np.uint8), np.asarray(grip, np.float32)

    def get(self):
        return self.img, self.grip, 0.0

    def get_load(self):
        return 0.0, 0.0


@pytest.mark.parametrize("remote", [False, True])
def test_each_arm_gets_its_own_half(ev, remote):
    from grabette_dataset_tools.grasp_projection import GraspProjection, clamp_to_command_limits

    eye6 = [1.0, 0, 0, 0, 1.0, 0]
    left = np.array([0.001, 0.002, 0.003, *eye6, 0.2, 0.9])
    right = np.array([-0.004, 0.005, -0.006, *eye6, 0.7, 0.1])
    policy = FakePolicy(np.concatenate([left, right]))
    client = FakeClient(np.concatenate([left, right])) if remote else None
    proj = GraspProjection()
    arms = [{"name": n, "arm_stub": FakeArm(), "gripper_stub": FakeGripper(),
             "camera": FakeCamera(v, g), "grip_ref": (0.0, 0.0), "grip_assist": None,
             "chunk_relative": None}
            for n, v, g in (("left", 10, (0.1, 0.2)), ("right", 200, (0.5, 0.6)))]
    pb2 = SimpleNamespace(
        CartesianDelta=lambda dx, dy, dz, dr6d: SimpleNamespace(dx=dx, dy=dy, dz=dz, dr6d=dr6d),
        SuccessStatusRequest=lambda: None)
    grip_pb2 = SimpleNamespace(MotorCommand=lambda motor1_goal, motor2_goal, **_: SimpleNamespace(
        motor1_goal=motor1_goal, motor2_goal=motor2_goal))
    head = SimpleNamespace(get=lambda: np.full((6, 8, 3), 77, np.uint8))

    result = ev.run_episode(
        policy=None if remote else policy, preprocessor=lambda b: b, postprocessor=lambda a: a,
        client=client, remote_k=2, remote_img_wh=(8, 6), remote_frames=1,
        arm_stub=None, gripper_stub=None, camera=None, arms=arms,
        extra_cameras=() if remote else [("observation.images.casquette", head, (3, 4))],
        arm_pb2=pb2, gripper_pb2=grip_pb2, device=torch.device("cpu"),
        max_steps=3, fps=500.0, success_check_freq=1000, debug=False,
        use_relative_proprio=False, start_pos=None, start_rot=None,
        task="open the grey bottle", grasp_projection=proj, translation_gain=0.5,
        latch_close=0.5, log_latency=True, log_deltas=True, log_gripper=True)

    assert result["steps"] == 3 and result["n_rejected"] == 0
    for arm, a in zip(arms, (left, right)):
        assert len(arm["arm_stub"].deltas) == 3
        dp, dr6 = arm["arm_stub"].deltas[0]
        assert np.allclose(dp, 0.5 * a[:3]) and np.allclose(dr6, a[3:9])
        want = clamp_to_command_limits(*proj.decode(a[9], a[10]))[:2]
        assert np.allclose(arm["gripper_stub"].goals[0], want, atol=1e-6)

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
    assert batch["observation.images.casquette"].shape == (1, 3, 3, 4)
    assert torch.allclose(batch["observation.images.casquette"], torch.tensor(77 / 255))
    assert batch["task"] == "open the grey bottle"


def test_mjpeg_camera_reads_latest_frame(ev):
    jpeg = cv2.imencode(".jpg", np.full((6, 8, 3), (0, 0, 255), np.uint8))[1].tobytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            for _ in range(50):
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                 + f"Content-Length: {len(jpeg)}\r\n\r\n".encode() + jpeg + b"\r\n")

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    cam = ev.MjpegCamera(f"http://127.0.0.1:{server.server_address[1]}/api/camera/stream")
    try:
        img = cam.get(timeout=5.0)
        assert img.shape == (6, 8, 3) and img[..., 0].mean() > 200  # BGR red -> RGB channel 0
    finally:
        cam.stop()
        server.shutdown()

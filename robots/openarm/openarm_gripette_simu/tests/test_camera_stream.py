"""evaluate.py's CameraStream against a fake gripette over real gRPC.

What must hold: it reads the newest frame with GetLatestFrame when the service
has it, falls back to StreamState when it does not (simulator, older
gripette), and refuses a frame that ARRIVES but is old (a backlog), which the
arrival-time freeze check alone cannot see.

The fake service is registered by method name, so it can offer GetLatestFrame
although this repo's gripper.proto (pinned to grabette) does not declare it.

Needs the `eval` extra (evaluate.py imports lerobot/torch).
"""

import importlib.util
import time
from concurrent import futures
from pathlib import Path

import cv2
import grpc
import numpy as np
import pytest

from gripette_core.proto import gripper_pb2, gripper_pb2_grpc

_EVALUATE = Path(__file__).resolve().parents[1] / "examples" / "evaluate.py"

torch = pytest.importorskip("torch")

_JPEG = cv2.imencode(".jpg", np.zeros((36, 48, 3), np.uint8))[1].tobytes()
CAMERA_HZ = 30.0


@pytest.fixture(scope="module")
def ev():
    spec = importlib.util.spec_from_file_location("_evaluate", _EVALUATE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeGripette:
    """A camera producing CAMERA_HZ frames, served like the gripette service.

    lag_s: how old each frame already is when produced (simulates a backlog).
    """

    def __init__(self, with_get_latest: bool, lag_s: float = 0.0):
        self.lag_s = lag_s
        self.calls = {"GetLatestFrame": 0, "StreamState": 0}
        self._start = time.monotonic()
        handlers = {
            "Ping": grpc.unary_unary_rpc_method_handler(
                self.ping,
                request_deserializer=gripper_pb2.PingRequest.FromString,
                response_serializer=gripper_pb2.PingResponse.SerializeToString),
            "StreamState": grpc.unary_stream_rpc_method_handler(
                self.stream_state,
                request_deserializer=gripper_pb2.StreamRequest.FromString,
                response_serializer=gripper_pb2.GripperFrame.SerializeToString),
        }
        if with_get_latest:
            handlers["GetLatestFrame"] = grpc.unary_unary_rpc_method_handler(
                self.get_latest_frame,
                request_deserializer=gripper_pb2.StreamRequest.FromString,
                response_serializer=gripper_pb2.GripperFrame.SerializeToString)
        self.server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
        self.server.add_generic_rpc_handlers(
            (grpc.method_handlers_generic_handler("gripette.GripperService", handlers),))
        self.port = self.server.add_insecure_port("127.0.0.1:0")
        self.server.start()

    def _clock_ms(self):
        return (time.monotonic() - self._start) * 1000.0

    def _frame(self):
        sequence = int(self._clock_ms() / 1000.0 * CAMERA_HZ)
        return gripper_pb2.GripperFrame(
            jpeg_data=_JPEG,
            motor_state=gripper_pb2.MotorState(motor1_position=0.1, motor2_position=0.2),
            timestamp_ms=self._clock_ms() - self.lag_s * 1000.0,
            sequence=sequence,
        )

    def ping(self, request, context):
        return gripper_pb2.PingResponse(status="ok", uptime_seconds=self._clock_ms() / 1000.0)

    def get_latest_frame(self, request, context):
        self.calls["GetLatestFrame"] += 1
        return self._frame()

    def stream_state(self, request, context):
        self.calls["StreamState"] += 1
        while context.is_active():
            yield self._frame()
            time.sleep(1.0 / CAMERA_HZ)


@pytest.fixture
def connect(ev):
    made = []

    def _connect(**fake_kwargs):
        fake = FakeGripette(**fake_kwargs)
        channel = grpc.insecure_channel(f"127.0.0.1:{fake.port}")
        stub = gripper_pb2_grpc.GripperServiceStub(channel)
        cam = ev.CameraStream(stub, gripper_pb2, channel=channel)
        made.append((cam, channel, fake))
        return cam, fake

    yield _connect
    for cam, channel, fake in made:
        cam.stop()
        channel.close()
        fake.server.stop(grace=None)


def test_reads_the_newest_frame_with_get_latest_frame(connect):
    cam, fake = connect(with_get_latest=True)
    img, gripper, ts = cam.get()
    assert img.shape == (36, 48, 3)
    assert gripper.tolist() == pytest.approx([0.1, 0.2])
    time.sleep(0.2)
    assert fake.calls["GetLatestFrame"] > 0
    assert fake.calls["StreamState"] == 0
    assert cam.frame_age_s() < 0.2
    # Successive frames are distinct (duplicates are skipped).
    prev, now = cam.get_pair()
    assert now[2] > prev[2]


def test_falls_back_to_stream_state_without_get_latest_frame(connect):
    cam, fake = connect(with_get_latest=False)
    cam.get()
    assert fake.calls["StreamState"] >= 1
    assert cam.frame_age_s() < 0.2


def test_old_frames_that_keep_arriving_are_refused(connect, ev):
    """The backlog case: frames arrive at full rate, each already 2 s old."""
    cam, _fake = connect(with_get_latest=True, lag_s=2.0)
    with pytest.raises(RuntimeError, match="old"):
        cam.get()
    assert cam.frame_age_s() > ev.CameraStream.MAX_FRAME_AGE_S

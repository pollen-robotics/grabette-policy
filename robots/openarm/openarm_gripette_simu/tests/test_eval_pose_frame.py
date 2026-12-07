"""evaluate.py --pose_frame: old (cad_oak_l) checkpoints keep a frame-correct path (I1, #42).

Since N2 the arm servers drive P. A pre-N2 checkpoint emits body-local deltas
of the CAD oak_l (cad_oak_l), 17.7 mm / 1.57 deg away. evaluate.py converts
them at the arm stub with pose_frames' constants (the same grip_r-through
pattern as the cad_oak_l replay, test_pose_frames), so the cad_oak_l point moves
as the pre-N2 evaluate moved it (the pre-N2 server applied the delta at cad
oak_l: X' = X . d), relative to the Grabette-scene cad_oak_l; the arm model
itself moved ~1 mm / 0.38 deg vs the pre-N2 model. A P policy gets the stub
itself.

Needs the `eval` extra (evaluate.py imports lerobot/torch).
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from openarm_gripette_simu import pose_frames as pf
from openarm_gripette_simu.proto import arm_pb2
from openarm_gripette_simu.rotation import rotation_6d_to_matrix, rotation_matrix_to_6d

_EVALUATE = Path(__file__).resolve().parents[1] / "examples" / "evaluate.py"


@pytest.fixture(scope="module")
def ev():
    spec = importlib.util.spec_from_file_location("_evaluate_pose_frame", _EVALUATE)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as e:                      # pragma: no cover
        pytest.skip(f"evaluate.py needs the eval extra ({e})")
    return mod


def _T(p, q):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = pf._rot(q), p
    return M


def _random_pose(rng, scale=1.0):
    q = rng.normal(size=4)
    return _T(rng.uniform(-scale, scale, 3), q / np.linalg.norm(q))


class FakeArm:
    """The server's integrator (gripette_core ArmServicer.SendCartesianDelta):
    body-local deltas composed onto the pose of the frame it drives (P)."""

    def __init__(self, T):
        self.T = T.copy()

    def SendCartesianDelta(self, req):  # noqa: N802
        d = np.eye(4)
        d[:3, :3] = rotation_6d_to_matrix(np.array(req.dr6d))
        d[:3, 3] = (req.dx, req.dy, req.dz)
        self.T = self.T @ d
        return arm_pb2.ArmCommandResponse(success=True)

    def GetArmState(self, req):  # noqa: N802
        return arm_pb2.ArmState(x=self.T[0, 3], y=self.T[1, 3], z=self.T[2, 3],
                                r6d=rotation_matrix_to_6d(self.T[:3, :3]).tolist(),
                                joint_positions=[0.1] * 7)

    def Ping(self, req):  # noqa: N802
        return "pong"


def _pose(state):
    T = np.eye(4)
    T[:3, :3] = rotation_6d_to_matrix(np.array(state.r6d))
    T[:3, 3] = (state.x, state.y, state.z)
    return T


def test_delta_conversion_moves_the_cad_oak_l_point_as_before():
    """Exact algebra (float64): P driven by the converted delta carries the
    cad_oak_l frame exactly where the pre-N2 server put it (X . d)."""
    rng = np.random.default_rng(0)
    T_wP = _random_pose(rng)
    d = _random_pose(rng, 0.02)
    T_wX = pf.from_current_frame(T_wP, "cad_oak_l")
    # The same physical gripper (grip_r) in both roots: N2's cad_oak_l replay pattern.
    np.testing.assert_allclose(T_wX @ _T(*pf.GRIP_IN_ROOT["cad_oak_l"]),
                               T_wP @ _T(*pf.GRIP_IN_ROOT["P"]), atol=1e-12)
    dC = pf.delta_to_current_frame(d, "cad_oak_l")
    np.testing.assert_allclose(pf.from_current_frame(T_wP @ dC, "cad_oak_l"), T_wX @ d, atol=1e-12)
    # Not a no-op: the frames are 17.7 mm apart, so a pure rotation about cad_oak_l
    # translates P.
    rot_only = d.copy()
    rot_only[:3, 3] = 0.0
    assert np.linalg.norm(pf.delta_to_current_frame(rot_only, "cad_oak_l")[:3, 3]) > 1e-4


def test_p_path_is_untouched(ev):
    d = _random_pose(np.random.default_rng(1), 0.02)
    assert pf.delta_to_current_frame(d, "P") is d
    assert pf.from_current_frame(d, "P") is d
    stub = FakeArm(np.eye(4))
    assert ev.wrap_pose_frame(stub, arm_pb2, "P") is stub


def test_cad_oak_l_stub_reproduces_the_pre_n2_arm(ev):
    """Through the wrapped stub, a cad_oak_l policy sees its own frame and its
    deltas move it body-locally, while the server only ever drives P."""
    rng = np.random.default_rng(2)
    arm = FakeArm(_random_pose(rng))
    stub = ev.wrap_pose_frame(arm, arm_pb2, "cad_oak_l")
    X = _pose(stub.GetArmState(arm_pb2.GetArmStateRequest()))
    np.testing.assert_allclose(X, pf.from_current_frame(arm.T, "cad_oak_l"), atol=1e-6)
    for _ in range(5):
        d = _random_pose(rng, 0.01)
        resp = stub.SendCartesianDelta(arm_pb2.CartesianDelta(
            dx=d[0, 3], dy=d[1, 3], dz=d[2, 3], dr6d=rotation_matrix_to_6d(d[:3, :3]).tolist()))
        assert resp.success
        X = X @ d
    np.testing.assert_allclose(_pose(stub.GetArmState(arm_pb2.GetArmStateRequest())), X, atol=2e-6)
    # Joints and the other RPCs pass through.
    assert list(stub.GetArmState(arm_pb2.GetArmStateRequest()).joint_positions) == pytest.approx([0.1] * 7)
    assert stub.Ping(None) == "pong"


def test_a_hold_delta_stays_a_hold(ev):
    """A degenerate dr6d is "hold" for the server; converted, it is still no rotation."""
    arm = FakeArm(np.eye(4))
    stub = ev.wrap_pose_frame(arm, arm_pb2, "cad_oak_l")
    stub.SendCartesianDelta(arm_pb2.CartesianDelta(dx=0.0, dy=0.0, dz=0.0, dr6d=[0.0] * 6))
    np.testing.assert_allclose(arm.T, np.eye(4), atol=1e-6)


def _checkpoint(tmp_path, frame):
    ds = tmp_path / "dataset"
    if frame is not None:
        pf.write_pose_frame(ds, frame)
    ck = tmp_path / "ckpt"
    ck.mkdir()
    (ck / "train_config.json").write_text(json.dumps({"dataset": {"repo_id": "x/y", "root": str(ds)}}))
    return str(ck)


def test_the_frame_is_never_guessed(ev, tmp_path):
    with pytest.raises(SystemExit, match="--pose_frame"):
        ev.resolve_pose_frame(None, None)                       # remote, no flag
    with pytest.raises(SystemExit, match="--pose_frame"):
        ev.resolve_pose_frame(None, _checkpoint(tmp_path, None))  # untagged dataset
    assert ev.resolve_pose_frame("cad_oak_l", None) == "cad_oak_l"
    assert ev.resolve_pose_frame("P", None) == "P"


def test_the_rebot_is_not_converted_and_needs_no_flag(ev, tmp_path):
    """F1 fix 1 (I-1): --pose_frame is OpenArm-only. A 6-joint arm (the reBot,
    whose server drives oak_l) runs with no flag and no conversion, even from
    an untagged or remote checkpoint; P is accepted as a no-op."""
    for ck in (None, _checkpoint(tmp_path, None)):
        assert ev.pose_frame_for_arm(None, ck, 6) is None
    assert ev.pose_frame_for_arm("P", None, 6) is None


def test_cad_oak_l_on_the_rebot_is_an_error(ev):
    with pytest.raises(SystemExit, match="OpenArm only"):
        ev.pose_frame_for_arm("cad_oak_l", None, 6)


def test_the_openarm_behaviour_is_unchanged(ev, tmp_path):
    """7 joints: exactly resolve_pose_frame (flag, else tag, else refuse)."""
    assert ev.OPENARM_DOF == 7
    with pytest.raises(SystemExit, match="--pose_frame"):
        ev.pose_frame_for_arm(None, None, 7)
    assert ev.pose_frame_for_arm("cad_oak_l", None, 7) == "cad_oak_l"
    assert ev.pose_frame_for_arm("P", None, 7) == "P"
    assert ev.pose_frame_for_arm(None, _checkpoint(tmp_path, "cad_oak_l"), 7) == "cad_oak_l"


def test_the_training_dataset_tag_is_the_default(ev, tmp_path):
    ck = _checkpoint(tmp_path, "cad_oak_l")
    assert ev.resolve_pose_frame(None, ck) == "cad_oak_l"
    assert ev.resolve_pose_frame("cad_oak_l", ck) == "cad_oak_l"
    with pytest.raises(SystemExit, match="contradicts"):
        ev.resolve_pose_frame("P", ck)

"""examples/mirror_arm.py: the parts that can be checked without an arm.

Its safety claim is that it never energizes the arm (motors off, moved by hand),
and its usefulness depends on mapping each motor to the right model joint.
"""
import math
import pathlib
import sys

import pytest

EXAMPLES = pathlib.Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))

mirror = __import__("mirror_arm")  # must not open a bus at import


def _code_only():
    src = (EXAMPLES / "mirror_arm.py").read_text()
    body = src.split('"""', 2)[-1]  # drop the module docstring
    return "\n".join(l for l in body.splitlines() if not l.lstrip().startswith("#"))


def test_the_mirror_cannot_energize_or_command_the_arm():
    body = _code_only()
    for forbidden in ("enable_torque(", "send_action(", "_mit_control", "set_zero_position(",
                      ".write(", "robot.connect(", "sync_write("):
        assert forbidden not in body, f"mirror_arm.py may not call {forbidden}"
    # The lerobot handshake sends ENABLE to every motor: it must be skipped.
    assert "bus.connect(handshake=False)" in body
    assert body.count("bus.connect(") == 1


@pytest.mark.parametrize("side", ["l", "r"])
def test_driver_joint_i_drives_model_arm_joint_i_minus_1(side):
    pytest.importorskip("lerobot")  # driver_to_model imports openarm_gripette (lerobot)
    from openarm_gripette_model import names

    pos = {f"joint_{i}": 10.0 * i for i in range(1, 8)}
    q = mirror.driver_to_model(pos, side, lambda m: 1.0)
    assert list(q) == list(names.arm_joints(side))
    for i, j in enumerate(names.arm_joints(side)):
        assert q[j] == pytest.approx(math.radians(10.0 * (i + 1)))


def test_driver_joint_signs_are_applied_like_the_follower():
    pytest.importorskip("lerobot")  # driver_to_model imports openarm_gripette (lerobot)
    signs = {"joint_3": -1.0, "joint_6": -1.0}
    pos = {f"joint_{i}": 20.0 for i in range(1, 8)}
    q = mirror.driver_to_model(pos, "l", lambda m: signs.get(m, 1.0))
    got = [math.degrees(v) for v in q.values()]
    assert got == pytest.approx([20, 20, -20, 20, 20, -20, 20])


@pytest.mark.parametrize("side", ["l", "r"])
def test_every_mapped_joint_exists_in_the_scene(side):
    pytest.importorskip("lerobot")  # driver_to_model imports openarm_gripette (lerobot)
    mujoco = pytest.importorskip("mujoco")
    import openarm_gripette_model as pkg

    scene = pkg.OPENARM_LEFT_SCENE if side == "l" else pkg.OPENARM_RIGHT_SCENE
    model = mujoco.MjModel.from_xml_path(str(scene))
    q = mirror.driver_to_model({f"joint_{i}": 0.0 for i in range(1, 8)}, side, lambda m: 1.0)
    for j in q:
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) >= 0, j


def test_the_follower_bus_has_exactly_joint_1_to_7():
    """driver_to_model indexes joint_1..joint_7; the follower must expose exactly those."""
    pytest.importorskip("lerobot")
    from openarm_gripette.config_openarm7_follower import OpenArm7FollowerConfig
    from openarm_gripette.openarm7_follower import OpenArm7Follower

    robot = OpenArm7Follower(OpenArm7FollowerConfig(port="can_test", side="left", cameras={}))
    assert sorted(robot.bus.motors) == [f"joint_{i}" for i in range(1, 8)]

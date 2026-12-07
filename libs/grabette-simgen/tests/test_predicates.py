from pathlib import Path

import mujoco
import numpy as np
import pytest

import grabette_simgen
from grabette_simgen.predicates import evaluate_success
from grabette_simgen.registry import PREDICATES, register_predicate
from grabette_simgen.sampling import SceneSample
from grabette_simgen.scene import build_scene
from grabette_simgen.spec import load_task

from test_scene import T_WORLD_L, DummyEmbodiment

RED_CUBE = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"
TRAY_XY = (0.2, 0.3)


@pytest.fixture
def world(tmp_path):
    spec = load_task(RED_CUBE)
    scene = SceneSample(poses={"cube": (0.2, 0.0, 0.0), "tray": (*TRAY_XY, 0.0)},
                        start_T_L=np.eye(4), table_h0=0.2)
    model, idx = build_scene(spec, DummyEmbodiment(tmp_path), scene, None)
    return spec, model, mujoco.MjData(model), idx


def put_cube(world, x, y, z):
    """Place the cube body origin at (x, y, z) in L; velocities zero."""
    _, model, data, idx = world
    p = (T_WORLD_L @ np.array([x, y, z, 1.0]))[:3]
    adr = model.jnt_qposadr[idx.joint["cube"]]
    data.qpos[adr:adr + 3] = p
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)


def call(world, name, **kw):
    _, model, data, idx = world
    return PREDICATES[name](model, data, idx, **kw)


def test_inside_centre_true(world):
    put_cube(world, *TRAY_XY, 0.002)
    assert call(world, "inside", object="cube", container="tray")


def test_inside_outside_wall_false(world):
    # 1 cm beyond the wall along the tray's x (half the top size)
    put_cube(world, TRAY_XY[0] + world[0].objects["tray"].top[0] / 2 + 0.01, TRAY_XY[1], 0.002)
    assert not call(world, "inside", object="cube", container="tray")


def test_inside_above_wall_false(world):
    put_cube(world, *TRAY_XY, 0.2)
    assert not call(world, "inside", object="cube", container="tray")


def test_lifted(world):
    put_cube(world, 0.2, 0.0, 0.0)
    assert not call(world, "lifted", object="cube")
    put_cube(world, 0.2, 0.0, 0.06)
    assert call(world, "lifted", object="cube")
    assert not call(world, "lifted", object="cube", height=0.1)


def test_settled(world):
    _, model, data, idx = world
    put_cube(world, 0.2, 0.0, 0.0)
    assert call(world, "settled", object="cube")
    data.qvel[model.jnt_dofadr[idx.joint["cube"]]] = 0.1
    mujoco.mj_forward(model, data)
    assert not call(world, "settled", object="cube")


def test_on_top(world):
    # cube resting on the tray floor-level support is not "on top" of the table-less
    # case; use the tray as support: cube above the tray base, in contact.
    put_cube(world, *TRAY_XY, 0.0)
    _, model, data, idx = world
    assert not call(world, "on_top", object="cube", support="tray")   # inside, below rim
    put_cube(world, TRAY_XY[0] + 0.5, 0.0, 0.0)
    assert not call(world, "on_top", object="cube", support="tray")


def test_no_gripper_degenerate(world):
    put_cube(world, 0.2, 0.0, 0.0)
    assert call(world, "released", object="cube")
    assert not call(world, "grasped", object="cube")


def test_evaluate_success_dispatch_and_bare_value(world):
    spec, model, data, idx = world
    put_cube(world, *TRAY_XY, 0.002)
    ok, detail = evaluate_success(spec, model, data, idx)
    assert set(detail) and ok == all(detail.values())
    assert detail["inside"] and detail["released"]


def test_evaluate_success_plugin(world):
    spec, model, data, idx = world
    seen = {}

    @register_predicate("always_plugin")
    def always(model, data, idx, flag=True):
        seen["flag"] = flag
        return flag
    try:
        spec2 = spec.model_copy(deep=True)
        spec2.success.all = [{"always_plugin": {"flag": False}}]
        ok, detail = evaluate_success(spec2, model, data, idx)
        assert not ok and detail == {"always_plugin": False} and seen["flag"] is False
    finally:
        PREDICATES.pop("always_plugin")


def test_scene_index_gripper_fields(tmp_path):
    spec = load_task(RED_CUBE)
    scene = SceneSample(poses={"cube": (0.2, 0, 0), "tray": (0.2, 0.3, 0)},
                        start_T_L=np.eye(4), table_h0=0.2)
    model, idx = build_scene(spec, DummyEmbodiment(tmp_path), scene, None)
    assert idx.gripper_bodies == [] and idx.finger_tip_geoms is None
    assert idx.spawn_z["cube"] == pytest.approx(T_WORLD_L[2, 3], abs=1e-6)

    class WithGripper(DummyEmbodiment):
        gripper_root_body = "arm"
        finger_tip_geoms = ("tip_a", "tip_b")

    world_xml = WithGripper(tmp_path)
    world_xml.base_scene.write_text(world_xml.base_scene.read_text().replace(
        "</worldbody>",
        '<body name="arm" pos="0 0 1"><geom type="sphere" size="0.01"/>'
        '<body name="finger" pos="0 0 0.1"><geom name="tip_a" type="sphere" size="0.01"/>'
        '<geom name="tip_b" type="sphere" size="0.01"/></body></body></worldbody>'))
    model, idx = build_scene(spec, world_xml, scene, None)
    assert idx.gripper_bodies == [model.body("arm").id, model.body("finger").id]
    assert idx.finger_tip_geoms == ([model.geom("tip_a").id], [model.geom("tip_b").id])
    # real contact: cube moved onto the finger tips -> grasped, not released
    data = mujoco.MjData(model)
    adr = model.jnt_qposadr[idx.joint["cube"]]
    data.qpos[adr:adr + 3] = [0, 0, 1.1]
    mujoco.mj_forward(model, data)
    assert PREDICATES["grasped"](model, data, idx, "cube")
    assert not PREDICATES["released"](model, data, idx, "cube")


def test_repeated_predicate_not_masked(world):
    spec, model, data, idx = world
    put_cube(world, *TRAY_XY, 0.002)
    spec2 = spec.model_copy(deep=True)
    # first call fails (cube at spawn height is not lifted), later calls pass
    spec2.success.all = [{"lifted": {"object": "cube"}},
                         {"inside": {"object": "cube", "container": "tray"}},
                         {"lifted": {"object": "cube", "height": -1.0}}]
    ok, detail = evaluate_success(spec2, model, data, idx)
    assert not ok
    assert detail == {"lifted": False, "inside": True, "lifted#2": True}


def test_unknown_predicate_error(world):
    spec, model, data, idx = world
    spec2 = spec.model_copy(deep=True)
    spec2.success.all = [{"nope": {}}]
    with pytest.raises(KeyError, match="registered"):
        evaluate_success(spec2, model, data, idx)


def test_inside_yawed_container(tmp_path):
    spec = load_task(RED_CUBE)
    # a rectangular tray (the task's is square, Task 10d), so the yaw matters
    spec.objects["tray"] = spec.objects["tray"].model_copy(
        update={"base": [0.165, 0.100], "top": [0.180, 0.120], "height": 0.030, "wall": 0.002})
    yaw = np.pi / 2          # tray rotated 90 deg: its x half-extent now lies along L y
    scene = SceneSample(poses={"cube": (0.2, 0.0, 0.0), "tray": (*TRAY_XY, yaw)},
                        start_T_L=np.eye(4), table_h0=0.2)
    model, idx = build_scene(spec, DummyEmbodiment(tmp_path), scene, None)
    w = (spec, model, mujoco.MjData(model), idx)
    hx, hy = (s / 2 for s in spec.objects["tray"].top)
    assert hx - hy > 0.004                                # a non-square tray
    d = (hx + hy) / 2                                     # between the two half-extents
    put_cube(w, TRAY_XY[0], TRAY_XY[1] + d, 0.002)        # inside only because of the yaw
    assert call(w, "inside", object="cube", container="tray")
    put_cube(w, TRAY_XY[0] + d, TRAY_XY[1], 0.002)        # outside (local y half is hy)
    assert not call(w, "inside", object="cube", container="tray")


def test_on_top_positive(tmp_path):
    from grabette_simgen.spec import BoxSpec
    spec = load_task(RED_CUBE).model_copy(deep=True)
    spec.objects["pedestal"] = BoxSpec(shape="box", size=[0.1, 0.1, 0.05], fixed=True)
    scene = SceneSample(poses={"cube": (0.2, 0.0, 0.0), "tray": (*TRAY_XY, 0.0),
                               "pedestal": (-0.2, 0.0, 0.0)},
                        start_T_L=np.eye(4), table_h0=0.2)
    model, idx = build_scene(spec, DummyEmbodiment(tmp_path), scene, None)
    w = (spec, model, mujoco.MjData(model), idx)
    put_cube(w, -0.2, 0.0, 0.05 - 0.001)        # cube base slightly penetrating the top face
    assert call(w, "on_top", object="cube", support="pedestal")
    put_cube(w, -0.2, 0.0, 0.2)                  # floating above: no contact
    assert not call(w, "on_top", object="cube", support="pedestal")

from pathlib import Path

import mujoco
import numpy as np
import pytest

import grabette_simgen
from grabette_simgen import names  # noqa: E402
from grabette_simgen.sampling import SceneSample
from grabette_simgen.scene import build_scene
from grabette_simgen.shapes import add_object
from grabette_simgen.spec import MeshSpec, load_task

RED_CUBE = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"

EMPTY_WORLD = """<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="2 2 0.05"/>
    <body name="task_junk" pos="5 5 5"><geom type="sphere" size="0.01"/></body>
  </worldbody>
</mujoco>"""

# L placed at a non-trivial pose in the world: yawed 30 deg and lifted to table height.
_YAW = np.deg2rad(30)
T_WORLD_L = np.array([[np.cos(_YAW), -np.sin(_YAW), 0, 0.1],
                      [np.sin(_YAW), np.cos(_YAW), 0, -0.2],
                      [0, 0, 1, 0.4],
                      [0, 0, 0, 1.0]])


class DummyEmbodiment:
    name = "dummy"
    strip_bodies = ("task_junk",)

    def __init__(self, tmp_path):
        self.base_scene = tmp_path / "empty_world.xml"
        self.base_scene.write_text(EMPTY_WORLD)

    def T_world_L(self, scene):
        return T_WORLD_L

    def start_T_world(self, scene):
        return T_WORLD_L @ scene.start_T_L


def _scene():
    return SceneSample(poses={"cube": (0.2, 0.0, 0.0), "tray": (0.2, 0.3, 0.4)},
                       start_T_L=np.eye(4), table_h0=0.2)


def test_tray_compiles_and_holds_cube(tmp_path):
    spec = load_task(RED_CUBE)
    model, idx = build_scene(spec, DummyEmbodiment(tmp_path), _scene(), None)
    assert "task_junk" not in [model.body(i).name for i in range(model.nbody)]
    data = mujoco.MjData(model)

    # drop the cube 5 cm above the tray centre (in L), then step 1 s
    tx, ty, tyaw = _scene().poses["tray"]
    p_world = T_WORLD_L @ np.array([tx, ty, 0.05 + 0.0125, 1.0])
    adr = model.jnt_qposadr[idx.joint["cube"]]
    data.qpos[adr:adr + 3] = p_world[:3]
    mujoco.mj_forward(model, data)
    for _ in range(int(1.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)

    p_L = np.linalg.inv(T_WORLD_L) @ np.append(data.qpos[adr:adr + 3], 1.0)
    # local tray frame (rotate out the tray yaw)
    c, s = np.cos(-tyaw), np.sin(-tyaw)
    dx, dy = p_L[0] - tx, p_L[1] - ty
    lx, ly = c * dx - s * dy, s * dx + c * dy
    tray = load_task(RED_CUBE).objects["tray"]
    assert 0.0 < p_L[2] < tray.height             # inside the wall height band
    assert abs(lx) < tray.top[0] / 2 and abs(ly) < tray.top[1] / 2   # inside the tray top rectangle


def test_build_deterministic(tmp_path):
    spec = load_task(RED_CUBE)
    emb = DummyEmbodiment(tmp_path)
    m1, _ = build_scene(spec, emb, _scene(), None)
    m2, _ = build_scene(spec, emb, _scene(), None)
    np.testing.assert_array_equal(m1.geom_pos, m2.geom_pos)
    np.testing.assert_array_equal(m1.geom_size, m2.geom_size)


def test_scene_index(tmp_path):
    spec = load_task(RED_CUBE)
    model, idx = build_scene(spec, DummyEmbodiment(tmp_path), _scene(), None)
    assert set(idx.body) == {"cube", "tray"}
    assert idx.joint["cube"] >= 0
    assert idx.joint["tray"] is None            # fixed
    assert len(idx.geoms["tray"]) == 5 and len(idx.geoms["cube"]) == 1


def test_generate_mesh_not_implemented():
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="m")
    with pytest.raises(NotImplementedError) as e:
        add_object(body, "m", MeshSpec(shape="mesh", source="generate", prompt="a mug"))
    assert str(e.value) == ("mesh generation backend not implemented (design §5.4); "
                            "use shape primitives or source: file")


def test_tray_matches_reference_xml(tmp_path):
    """Parametric tray with the reference XML's dims (the blue tray of another dataset:
    base 165x100, top 180x120, 30 mm, 2 mm walls; the green tray's are estimated, Task 10d)
    reproduces the hand-written XML."""
    ref_path = Path(__file__).parent / "data" / "table_cube_tray_reference.xml"
    ref_xml = ref_path.read_text().replace(
        '<include file="../../openarm_gripette_model/openarm_gripette_model/openarm_right/robot.xml" />',
        "")
    ref = mujoco.MjModel.from_xml_string(ref_xml)
    spec = load_task(RED_CUBE)
    spec.objects["tray"] = spec.objects["tray"].model_copy(
        update={"base": [0.165, 0.100], "top": [0.180, 0.120], "height": 0.030, "wall": 0.002})
    model, idx = build_scene(spec, DummyEmbodiment(tmp_path),
                             SceneSample(poses={"cube": (0, 0, 0), "tray": (0, 0, 0)}), None)
    # tray body at L origin: compare tray geoms in the tray body frame
    for suffix in ("base", "wall_py", "wall_ny", "wall_px", "wall_nx"):
        g, r = model.geom(f"tray_{suffix}"), ref.geom(f"tray_{suffix}")
        np.testing.assert_allclose(g.size, r.size, atol=2e-4)
        np.testing.assert_allclose(g.pos, r.pos, atol=2e-4)
        np.testing.assert_allclose(g.quat, r.quat, atol=2e-4)


def test_mesh_file_convex_hull(tmp_path):
    obj = tmp_path / "box.obj"
    verts = [(x, y, z) for x in (0, .1) for y in (0, .1) for z in (0, .05)]
    obj.write_text("".join(f"v {a} {b} {c}\n" for a, b, c in verts)
                   + "f 1 2 4 3\nf 5 6 8 7\nf 1 2 6 5\nf 3 4 8 7\nf 1 3 7 5\nf 2 4 8 6\n")
    ms = mujoco.MjSpec()
    body = ms.worldbody.add_body(name="m")
    add_object(body, "m", MeshSpec(shape="mesh", source="file", path=obj,
                                   scale={"height": 0.1}), ms)
    model = ms.compile()
    assert model.ngeom == 1
    # scaled to 0.1 m high, resting on z = 0
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)       # MuJoCo recentres meshes: go through the world frame
    v = data.geom_xpos[0] + model.mesh_vert @ data.geom_xmat[0].reshape(3, 3).T
    assert abs(np.ptp(v[:, 2]) - 0.1) < 1e-5 and abs(v[:, 2].min()) < 1e-5


def test_real_base_scene_inlines():
    from gripette_sim.simulation import inline_scene_xml
    scene = (Path(__file__).resolve().parents[3] / "robots" / "openarm"
             / "openarm_gripette_simu" / "scenes" / "table_grasp.xml")
    xml = inline_scene_xml(scene)
    assert "<include" not in xml and f'name="{names.WRIST_CAMERA}"' in xml
    ms = mujoco.MjSpec.from_string(xml)
    ms.modelfiledir = str(scene.parent)
    assert ms.compile().ngeom > 0


def test_mesh_file_asymmetric_extents(tmp_path):
    """Non-symmetric box: extents must keep the file's axes (0.3 x 0.1 x 0.05)."""
    obj = tmp_path / "box.obj"
    verts = [(x, y, z) for x in (0, .3) for y in (0, .1) for z in (0, .05)]
    obj.write_text("".join(f"v {a} {b} {c}\n" for a, b, c in verts)
                   + "f 1 2 4 3\nf 5 6 8 7\nf 1 2 6 5\nf 3 4 8 7\nf 1 3 7 5\nf 2 4 8 6\n")
    ms = mujoco.MjSpec()
    body = ms.worldbody.add_body(name="m")
    add_object(body, "m", MeshSpec(shape="mesh", source="file", path=obj, scale=2.0), ms)
    model = ms.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    v = data.geom_xpos[0] + model.mesh_vert @ data.geom_xmat[0].reshape(3, 3).T
    np.testing.assert_allclose(np.ptp(v, axis=0), [0.6, 0.2, 0.1], atol=1e-5)
    assert abs(v[:, 2].min()) < 1e-5

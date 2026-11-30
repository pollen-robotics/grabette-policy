"""Task 11e: the randomized light rig (randomize.sample_light_rig / _add_light_rig)."""
import dataclasses
import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

import grabette_simgen
from grabette_simgen.randomize import (
    LIGHT_PREFIX,
    MAX_SHADOW_LIGHTS,
    apply_to_model,
    sample_randomization,
)
from grabette_simgen.realism import LOOK_LIGHT
from grabette_simgen.sampling import SceneSample
from grabette_simgen.scene import build_scene
from grabette_simgen.spec import LightRigSpec, load_task

from test_scene import DummyEmbodiment  # noqa: F401 (pytest rootdir-relative import)

RED_CUBE = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"
LUMA = np.array([0.299, 0.587, 0.114])
SCENE = SceneSample(poses={"cube": (0.2, 0.0, 0.0), "tray": (0.2, 0.3, 0.4)}, start_T_L=np.eye(4), table_h0=0.2)
# a from_demos catalog without files (sampling only): one set
CATALOG = {"root": "x", "sets": [{"name": "s1", "table_rect": [-0.1, 0.6, -0.5, 0.5], "tone": [1.0, 1.0, 1.0],
                                  "object_rgba": {"cube": [0.8, 0.1, 0.1, 1.0], "tray": [0.1, 0.6, 0.2, 1.0]}}]}
MOUNTS = [np.array([1.0, 0.0, 0.0]), np.array([0.0, 2.0, 0.0])]


def _cfg(table="procedural", rig=True):
    """The red-cube randomization (its rig), procedural or from_demos (no look mix), rig on / off."""
    cfg = load_task(RED_CUBE).environment.randomize
    floor = "none" if table == "from_demos" else "procedural"
    cfg = cfg.model_copy(update={"look_mix": None,
                                 "textures": cfg.textures.model_copy(update={"table": table, "floor": floor})})
    if not rig:
        cfg = cfg.model_copy(update={"lighting": cfg.lighting.model_copy(update={"rig": None})})
    return cfg


def _sample(seed, cfg):
    spec = load_task(RED_CUBE)
    looks = CATALOG if cfg.textures.table == "from_demos" else None
    rng = np.random.default_rng(seed)
    rand = sample_randomization(cfg, SCENE, spec, rng, MOUNTS, looks)
    return rand, rng.random(4)              # + the parent stream's next draws (the runner's style)


def test_task_has_a_rig():
    assert isinstance(load_task(RED_CUBE).environment.randomize.lighting.rig, LightRigSpec)


def test_rig_deterministic():
    for table in ("procedural", "from_demos"):
        a, b = _sample(3, _cfg(table))[0], _sample(3, _cfg(table))[0]
        assert a.lights == b.lights and a.lights is not None
        assert _sample(4, _cfg(table))[0].lights != a.lights


@pytest.mark.parametrize("table", ["procedural", "from_demos"])
def test_rig_keeps_every_other_stream(table):
    """Scene / distractor / camera / look draws and the parent stream after the randomization
    (the style) are the same with and without the rig."""
    for seed in range(20):
        (a, na), (b, nb) = _sample(seed, _cfg(table)), _sample(seed, _cfg(table, rig=False))
        assert b.lights is None
        da, db = dataclasses.asdict(a), dataclasses.asdict(b)
        da.pop("lights"), db.pop("lights")
        assert repr(da) == repr(db)
        assert np.array_equal(na, nb)


def test_rig_ranges():
    cfg = _cfg()
    rig = cfg.lighting.rig
    e_nom = LOOK_LIGHT["head_ambient"] + LOOK_LIGHT["key_diffuse"] + LOOK_LIGHT["head_diffuse"] * 0.55
    n_on, n_shadow, kinds = [], [], set()
    for seed in range(300):
        rand = _sample(seed, cfg)[0]
        L = rand.lights
        assert L["exposure"] == rand.light_intensity
        assert L["table_light"] == pytest.approx(rig.table_light * rand.light_intensity * e_nom)
        share = L["ambient"] / L["table_light"]
        assert rig.ambient[0] <= share <= rig.ambient[1]
        lights = L["lights"]
        assert len(lights) == 1 + rig.side_lights
        assert lights[0]["on"] and lights[0]["castshadow"]                      # the key
        on = [x for x in lights if x["on"]]
        n_on.append(len(on))
        n_shadow.append(sum(x["castshadow"] for x in lights))
        assert 1 <= n_shadow[-1] <= MAX_SHADOW_LIGHTS
        assert all(x["on"] for x in lights if x["castshadow"])
        table = L["ambient"]                     # the table top's light: ambient + lights' sin(el)
        for i, x in enumerate(lights):
            lo, hi = rig.key_elevation_deg if i == 0 else rig.side_elevation_deg
            assert lo <= x["elevation_deg"] <= hi
            assert rig.color_temp_k[0] <= x["kelvin"] <= rig.color_temp_k[1]
            assert rig.specular[0] <= x["specular"] <= rig.specular[1]
            assert rig.spot_cutoff_deg[0] <= x["cutoff_deg"] <= rig.spot_cutoff_deg[1]
            u = -np.asarray(x["dir"])
            assert np.linalg.norm(u) == pytest.approx(1.0)
            assert math.degrees(math.asin(u[2])) == pytest.approx(x["elevation_deg"])
            dist = np.linalg.norm(np.subtract(x["pos"], L["target"]))
            if x["type"] == "spot":
                assert rig.spot_distance_m[0] - 1e-9 <= dist <= rig.spot_distance_m[1] + 1e-9
            np.testing.assert_allclose(np.subtract(x["pos"], L["target"]) / dist, u, atol=1e-9)  # aimed at it
            if x["on"]:
                assert min(x["diffuse"]) > 0
                table += float(np.dot(x["diffuse"], LUMA)) * u[2]
                kinds.add(x["type"])
            else:
                assert x["diffuse"] == [0.0, 0.0, 0.0]
        assert table == pytest.approx(L["table_light"])                          # normalized
        b = L["bounce"]
        assert rig.bounce[0] <= b["strength"] <= rig.bounce[1]
        assert math.degrees(math.acos(b["dir"][2])) <= rig.bounce_tilt_deg + 1e-9  # upwards
    assert set(n_on) == {1, 2, 3} and set(n_shadow) == {1, 2} and kinds == {"spot", "directional"}


def test_rig_in_the_model(tmp_path):
    """build_scene adds the rig's lights (the scene's own are switched off), the headlight
    ambient is the rig's, its diffuse off; the bounce is tinted by the table."""
    spec = load_task(RED_CUBE)
    emb = DummyEmbodiment(tmp_path)
    cfg = _cfg()
    for seed in range(10):
        rand = _sample(seed, cfg)[0]
        model, _ = build_scene(spec.model_copy(), emb, SCENE, rand)
        names = [model.light(i).name for i in range(model.nlight)]
        rig = [i for i, n in enumerate(names) if n.startswith(LIGHT_PREFIX)]
        assert len(rig) == 2 + cfg.lighting.rig.side_lights                   # key, sides, bounce
        assert not any(model.light_active[i] for i in range(model.nlight) if i not in rig)
        active = [i for i in range(model.nlight) if model.light_active[i]]
        assert sum(int(model.light_castshadow[i]) for i in active) <= MAX_SHADOW_LIGHTS
        for x in rand.lights["lights"]:
            i = model.light(x["name"]).id
            assert bool(model.light_active[i]) == x["on"]
            assert bool(model.light_castshadow[i]) == x["castshadow"]
            spot = model.light_type[i] == mujoco.mjtLightType.mjLIGHT_SPOT
            assert spot == (x["type"] == "spot")
            np.testing.assert_allclose(model.light_diffuse[i], x["diffuse"], atol=1e-6)
            if spot:   # inverse square, 1 at the workspace centre
                d = np.linalg.norm(np.subtract(x["pos"], rand.lights["target"]))
                assert model.light_attenuation[i][2] * d ** 2 == pytest.approx(1.0, rel=1e-5)
        b = model.light(LIGHT_PREFIX + "bounce").id
        assert not model.light_castshadow[b]
        tex = rand.table_texture
        tint = (np.asarray(tex["rgb1"]) + tex["rgb2"]) / 2
        np.testing.assert_allclose(model.light_diffuse[b],
                                   rand.lights["bounce"]["strength"] * rand.lights["table_light"] * tint, atol=1e-6)
        np.testing.assert_allclose(model.vis.headlight.ambient, rand.lights["ambient"], atol=1e-6)
        np.testing.assert_allclose(model.vis.headlight.diffuse, 0.0)


def test_apply_to_model_leaves_rig_lights():
    """apply_to_model (after compile) does not rescale the rig's lights."""
    xml = """<mujoco><worldbody><light name="simgen_light_key" directional="true" diffuse="0.4 0.4 0.4"/>
    </worldbody></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    rand = _sample(0, _cfg())[0]
    apply_to_model(model, rand)
    np.testing.assert_allclose(model.light_diffuse[0], 0.4)


def test_ambient_share_validated():
    with pytest.raises(ValueError):
        LightRigSpec(ambient=(0.5, 1.0))


def test_spec_hash_without_rig_unchanged():
    """The rig is omitted from the hash when unset: the task without it hashes as before Task
    11e (e54a1c21496e, the style pool's hash at 46ca2b6)."""
    spec = load_task(RED_CUBE)
    cfg = _cfg("from_demos", rig=False)
    r = spec.environment.randomize
    r = r.model_copy(update={"lighting": cfg.lighting})
    old = spec.model_copy(update={"environment": spec.environment.model_copy(update={"randomize": r})})
    assert old.spec_hash() == "e54a1c21496e"
    assert spec.spec_hash() != old.spec_hash()

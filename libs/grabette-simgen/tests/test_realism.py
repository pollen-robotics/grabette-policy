"""from_demos look (realism.py): a coded table texture and a coded panorama, rendered through
the floating wrist camera, land where the asset layout says; the per-episode draw."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import grabette_simgen
from grabette_simgen import names  # noqa: E402
from grabette_simgen import realism
from grabette_simgen.embodiments import get_embodiment
from grabette_simgen.embodiments.floating import IMG_SIZE
from grabette_simgen.randomize import RandomizationSample, sample_randomization
from grabette_simgen.sampling import SceneSample, default_start_T_L
from grabette_simgen.scene import build_scene
from grabette_simgen.spec import load_task

RED_CUBE = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"
RECT = [-0.15, 0.65, -0.30, 0.60]                  # a table extent, L metres
W_TEX, H_TEX = round((RECT[1] - RECT[0]) / realism.RES), round((RECT[3] - RECT[2]) / realism.RES)
RGBA = {"cube": [0.7, 0.1, 0.1, 1.0], "tray": [0.1, 0.5, 0.2, 1.0]}


def _write_set(root: Path) -> None:
    """One asset set: table texture R = column, G = row (coded), panorama R = azimuth,
    G = elevation (coded), flat vignette, unit tone."""
    d = root / "s1"
    d.mkdir(parents=True)
    u, v = np.meshgrid((np.arange(W_TEX) + 0.5) / W_TEX, (np.arange(H_TEX) + 0.5) / H_TEX)
    tab = np.stack([u * 255, v * 255, np.full_like(u, 128)], -1).round().astype(np.uint8)
    cv2.imwrite(str(d / "table.png"), cv2.cvtColor(tab, cv2.COLOR_RGB2BGR))
    pw, ph = 1024, 512
    a, e = np.meshgrid((np.arange(pw) + 0.5) / pw, (np.arange(ph) + 0.5) / ph)
    pano = np.stack([a * 255, e * 255, np.full_like(a, 60)], -1).round().astype(np.uint8)
    cv2.imwrite(str(d / "panorama.jpg"), cv2.cvtColor(pano, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 100])
    look = {"table_rect": RECT, "object_rgba": RGBA, "tone": [1.0, 1.0, 1.0],
            "vignette": {"theta_deg": [0.5, 95.5], "gain": [1.0, 1.0]}}
    (d / "look.json").write_text(json.dumps(look))
    (root / realism.INDEX).write_text(json.dumps({"version": realism.VERSION, "sets": ["s1"]}))


@pytest.fixture
def catalog(tmp_path):
    _write_set(tmp_path / "realism")
    for f in (realism.load_catalog, realism.set_images, realism.camera_gain, realism.real_ranges):
        f.cache_clear()
    return realism.load_catalog(str(tmp_path / "realism"))


def _look(catalog) -> dict:
    zero = dict.fromkeys(realism.JITTER, 0.0)
    return {"root": catalog["root"], "source": "real", "set": "s1", "library": None, "table_rect": RECT,
            "vignette_set": "s1", "tone": [1.0, 1.0, 1.0], "hide_floor": True,
            "object_rgba": RGBA, "table_jitter": zero, "sky_jitter": zero}


def test_textures_and_skybox_through_the_wrist_camera(catalog):
    spec = load_task(RED_CUBE)
    emb = get_embodiment("floating")
    # objects out of the way (far table corner), the camera 45 deg down at 0.2 m
    scene = SceneSample(poses={"cube": (0.6, 0.55, 0.0), "tray": (0.55, -0.25, 0.0)},
                        start_T_L=default_start_T_L(), table_h0=0.2)
    rand = RandomizationSample(light_intensity=1.0, light_dir=np.array([0.0, 0.0, -1.0]),
                               table_texture=None, floor_texture=None, look=_look(catalog))
    model, idx = build_scene(spec, emb, scene, rand)
    # the visual slab has the look's extent; the (invisible) colliding box keeps task.yaml's
    assert model.geom(realism.NAMES["slab"]).size[:2] == pytest.approx([0.4, 0.45])
    assert model.geom("simgen_tabletop").size[:2] == pytest.approx([0.4, 0.6])
    assert model.geom_rgba[model.geom("simgen_tabletop").id][3] == 0
    assert model.geom_rgba[model.geom("floor").id][3] == 0             # hidden floor
    g_cube = idx.geoms["cube"][0]
    assert model.geom_rgba[g_cube] == pytest.approx(RGBA["cube"])      # demo colour
    # unlit: rendered colour = texture colour
    model.vis.headlight.ambient[:] = 1.0
    model.vis.headlight.diffuse[:] = 0.0
    model.light_diffuse[:] = 0.0
    model.light_ambient[:] = 0.0
    sim = emb.make_sim(model, look=rand.look)
    emb.reset(sim, scene)
    img = sim.render_camera(out_size=IMG_SIZE).astype(float)
    # each pixel's ray (validated KB8 camera) in the world
    d = sim.data
    cid = model.camera(names.WRIST_CAMERA).id
    R = d.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])     # optical axes
    o = d.cam_xpos[cid]
    cam = emb.rig.camera(*IMG_SIZE)
    v, u = np.mgrid[0:IMG_SIZE[1]:4, 0:IMG_SIZE[0]:4]
    rays = cam.rays(np.c_[u.ravel(), v.ravel()]) @ R.T
    px = img[v.ravel(), u.ravel()]
    table = np.abs(px[:, 2] - 128) < 6                   # table pixels (B = 128; not the gripper)
    sky = np.abs(px[:, 2] - 60) < 8                      # sky pixels (B = 60)
    # table: hit point on the quad (z = table top) -> expected texture coordinates
    z_top = float(emb.T_world_L(scene)[2, 3])
    t = (z_top - o[2]) / rays[:, 2]
    hit = o[:2] + t[:, None] * rays[:, :2]
    on = table & (rays[:, 2] < -0.2)
    assert on.sum() > 2000
    eu = (hit[on, 0] - RECT[0]) / (RECT[1] - RECT[0])
    ev = (RECT[3] - hit[on, 1]) / (RECT[3] - RECT[2])
    err = np.abs(np.c_[px[on, 0] / 255 - eu, px[on, 1] / 255 - ev])
    assert np.median(err) < 0.004 and np.percentile(err, 95) < 0.015, np.percentile(err, [50, 95])
    # sky: ray direction -> expected panorama coordinates
    s = sky & (rays[:, 2] > 0.1)
    assert s.sum() > 500
    az = (np.arctan2(rays[s, 1], rays[s, 0]) + np.pi) / (2 * np.pi)
    el = (np.pi / 2 - np.arcsin(rays[s, 2])) / np.pi
    da = np.abs((px[s, 0] / 255 - az + 0.5) % 1.0 - 0.5)
    de = np.abs(px[s, 1] / 255 - el)
    assert np.median(da) < 0.01 and np.median(de) < 0.01, (np.median(da), np.median(de))


def test_sample_look_deterministic_and_bounds_distractors(catalog):
    spec = load_task(RED_CUBE)
    cfg = spec.environment.randomize.model_copy(update={"look_mix": None, "textures": spec.environment.randomize.textures.model_copy(
        update={"table": "from_demos", "floor": "from_demos"})})
    scene = SceneSample(poses={"cube": (0.2, 0.0, 0.0), "tray": (0.2, 0.3, 0.4)}, start_T_L=np.eye(4))
    a = sample_randomization(cfg, scene, spec, np.random.default_rng(5), [], catalog)
    b = sample_randomization(cfg, scene, spec, np.random.default_rng(5), [], catalog)
    assert repr(a) == repr(b)
    assert a.look["set"] == "s1" and a.look["hide_floor"] and a.table_texture is None
    for seed in range(40):
        r = sample_randomization(cfg, scene, spec, np.random.default_rng(seed), [], catalog)
        for dd in r.distractors:
            assert RECT[0] <= dd["x"] <= RECT[1] and RECT[2] <= dd["y"] <= RECT[3]
        for name, c in r.look["object_rgba"].items():                  # mild jitter only
            assert np.abs(np.asarray(c[:3]) - RGBA[name][:3]).max() < 0.1
    with pytest.raises(ValueError):
        sample_randomization(cfg, scene, spec, np.random.default_rng(5), [], None)


def test_look_keeps_camera_stream():
    """The look's child stream is the second spawn: the camera mount draw is the same as
    with procedural textures."""
    spec = load_task(RED_CUBE)
    cfg = spec.environment.randomize.model_copy(update={"look_mix": None})
    proc = cfg.model_copy(update={"textures": cfg.textures.model_copy(update={"table": "procedural"})})
    mounts = [np.array([1.0, 0.0, 0.0]), np.array([0.0, 2.0, 0.0])]
    scene = SceneSample(poses={"cube": (0.2, 0.0, 0.0), "tray": (0.2, 0.3, 0.4)}, start_T_L=np.eye(4))
    cat = {"root": "x", "sets": [{"name": "s1", "table_rect": RECT, "object_rgba": RGBA, "tone": [1.0, 1.0, 1.0]}]}
    demo = cfg.model_copy(update={"textures": cfg.textures.model_copy(update={"table": "from_demos", "floor": "none"})})
    for seed in range(5):
        a = sample_randomization(proc, scene, spec, np.random.default_rng(seed), mounts)
        b = sample_randomization(demo, scene, spec, np.random.default_rng(seed), mounts, cat)
        assert np.array_equal(a.camera_rot_deg, b.camera_rot_deg)

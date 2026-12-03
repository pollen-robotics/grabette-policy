"""CC0 texture library (texture_library.py) and the look mix (realism.sample_look, Task 11b):
manifest fetch (offline fixture), mix proportions / determinism, a library look rendered."""
import hashlib
import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

import grabette_simgen
from grabette_simgen import names  # noqa: E402
from grabette_simgen import realism
from grabette_simgen import texture_library as tl
from grabette_simgen.embodiments import get_embodiment
from grabette_simgen.embodiments.floating import IMG_SIZE
from grabette_simgen.randomize import RandomizationSample
from grabette_simgen.realism_build import COLOUR_RULES, colour_class, colour_mask
from grabette_simgen.sampling import SceneSample, default_start_T_L
from grabette_simgen.scene import build_scene
from grabette_simgen.spec import LookSourceSpec, load_task

RED_CUBE = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"
FALLBACK = [-0.15, 0.65, -0.6, 0.6]


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _jpg(rgb: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 100])[1].tobytes()


def _hdr(rgb: np.ndarray) -> bytes:
    return cv2.imencode(".hdr", cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2BGR))[1].tobytes()


# coded tile values CODE0 + u * CODE: mean grey inside texture_library.TABLE_LEVEL (exposure 1
# keeps them) and below KNEE (no roll-off)
CODE0, CODE = 40, 150


def _coded_tile(n=tl.TILE_PX) -> np.ndarray:
    """R = column, G = row (CODE0..CODE0 + CODE), B = 120."""
    u, v = np.meshgrid((np.arange(n) + 0.5) / n, (np.arange(n) + 0.5) / n)
    return np.stack([CODE0 + u * CODE, CODE0 + v * CODE, np.full_like(u, 120)], -1).round().astype(np.uint8)


def _png(rgb: np.ndarray) -> bytes:
    return cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1].tobytes()


def _sources():
    """{url: bytes} and a manifest: a jpg table, an ambientCG-style zip table, an hdr room."""
    tab = _jpg(_coded_tile(256))
    member = _jpg(np.full((128, 128, 3), 90, np.uint8))
    zb = io.BytesIO()
    with zipfile.ZipFile(zb, "w") as z:
        z.writestr("X_Color.jpg", member)
        z.writestr("X_Normal.jpg", member)
    room = _hdr(np.full((64, 128, 3), 0.5))
    files = {"u/t": tab, "u/z": zb.getvalue(), "u/r": room}
    man = {"version": 1, "items": [
        {"kind": "table", "id": "t", "url": "u/t", "sha256": _sha(tab), "size_m": [0.25, 0.25]},
        {"kind": "table", "id": "z", "url": "u/z", "sha256": _sha(zb.getvalue()), "member": "X_Color.jpg",
         "member_sha256": _sha(member), "size_m": [1.0, 1.0]},
        {"kind": "room", "id": "r", "url": "u/r", "sha256": _sha(room)}]}
    return files, man


def test_fetch_hash_checked_and_idempotent(tmp_path):
    files, man = _sources()
    calls = []

    def dl(url):
        calls.append(url)
        return files[url]

    n = tl.fetch(tmp_path, man, download=dl, log=lambda *_: None)
    assert n == {"present": 0, "fetched": 3, "rejected": 0}
    assert sorted(p.name for p in tmp_path.rglob("*") if p.is_file()) == ["r.hdr", "t.jpg", "z.jpg"]
    assert (tmp_path / "table" / "z.jpg").read_bytes() == zipfile.ZipFile(io.BytesIO(files["u/z"])).read("X_Color.jpg")
    calls.clear()
    assert tl.fetch(tmp_path, man, download=dl, log=lambda *_: None)["present"] == 3 and not calls
    # a damaged local file is downloaded again
    (tmp_path / "table" / "t.jpg").write_bytes(b"x")
    assert tl.fetch(tmp_path, man, download=dl, log=lambda *_: None)["fetched"] == 1
    assert _sha((tmp_path / "table" / "t.jpg").read_bytes()) == man["items"][0]["sha256"]


def test_fetch_rejects_bad_hash_and_non_images(tmp_path):
    files, man = _sources()
    bad = dict(files, **{"u/r": files["u/r"] + b"tampered"})
    with pytest.raises(ValueError, match="sha256"):
        tl.fetch(tmp_path, man, download=bad.__getitem__, log=lambda *_: None)
    assert not (tmp_path / "room" / "r.hdr").exists()            # nothing written for it
    assert (tmp_path / "table" / "t.jpg").exists()               # the good ones are
    junk = b"#!/bin/sh\necho no\n"
    man2 = {"version": 1, "items": [{"kind": "table", "id": "j", "url": "j", "sha256": _sha(junk), "size_m": [1, 1]}]}
    with pytest.raises(ValueError, match="not a decodable image"):
        tl.fetch(tmp_path, man2, download=lambda u: junk, log=lambda *_: None)
    assert not (tmp_path / "table" / "j.jpg").exists()


def test_in_git_manifest_is_cc0_and_complete():
    man = tl.load_manifest()
    kinds = [i["kind"] for i in man["items"]]
    assert 20 <= kinds.count("table") <= 30 and 15 <= kinds.count("room") <= 20
    for it in man["items"]:
        assert it["licence"] == "CC0" and len(it["sha256"]) == 64 and it["url"].startswith("https://")
        assert it["source"] in ("polyhaven", "ambientcg")
        if it["kind"] == "table":
            assert 0.2 <= min(it["size_m"]) and max(it["size_m"]) <= 2.0


# --- look mix ---------------------------------------------------------------------------------

def _write_set(root: Path, name: str, n: int, rgba: dict, table_grey: int, sky_grey: int) -> None:
    d = root / name
    d.mkdir(parents=True)
    tab = np.full((50, 60, 3), table_grey, np.uint8)
    tab[::2] += 20                                              # some contrast (std 10)
    cv2.imwrite(str(d / "table.png"), tab)
    cv2.imwrite(str(d / "panorama.jpg"), np.full((64, 128, 3), sky_grey, np.uint8))
    look = {"table_rect": [-0.05, 0.6, -0.2, 0.6], "object_rgba": rgba, "tone": [1.0, 1.0, 1.0],
            "real_episodes": n, "vignette": {"theta_deg": [0.5, 95.5], "gain": [1.0, 1.0]}}
    (d / "look.json").write_text(json.dumps(look))


@pytest.fixture
def mixed(tmp_path, monkeypatch):
    """Sets s1 (100 real episodes), s2 (50), s3 (80, no tray colour) and a 2-table / 2-room
    library."""
    root = tmp_path / "realism"
    g = {"cube": [0.7, 0.1, 0.1, 1.0], "tray": [0.1, 0.5, 0.2, 1.0]}
    _write_set(root, "s1", 100, g, 150, 100)
    _write_set(root, "s2", 50, g, 130, 80)
    _write_set(root, "s3", 80, {"cube": [0.8, 0.2, 0.2, 1.0]}, 170, 120)
    (root / realism.INDEX).write_text(json.dumps({"version": realism.VERSION, "sets": ["s1", "s2", "s3"]}))
    lib = tmp_path / "lib"
    (lib / "table").mkdir(parents=True)
    (lib / "room").mkdir()
    files = {"table/ta.jpg": _png(_coded_tile()),                     # light, coded (lossless)
             "table/tb.jpg": _jpg(np.full((256, 256, 3), (45, 28, 18), np.uint8)),   # dark wood
             "room/ra.hdr": _hdr(np.full((64, 128, 3), 0.3)), "room/rb.hdr": _hdr(np.full((64, 128, 3), 2.0))}
    for f, b in files.items():
        (lib / f).write_bytes(b)
    man = {"version": 1, "items": [
        {"kind": "table", "id": "ta", "size_m": [0.25, 0.25], "sha256": _sha(files["table/ta.jpg"])},
        {"kind": "table", "id": "tb", "size_m": [0.5, 0.5], "sha256": _sha(files["table/tb.jpg"])},
        {"kind": "room", "id": "ra", "sha256": _sha(files["room/ra.hdr"])},
        {"kind": "room", "id": "rb", "sha256": _sha(files["room/rb.hdr"])}]}
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(man))
    monkeypatch.setattr(tl, "MANIFEST", mpath)
    monkeypatch.setenv(tl.ENV, str(lib))
    for f in (realism.load_catalog, realism.set_images, realism.camera_gain, realism.real_ranges,
              realism._library_images, tl._tile_raw, tl._hdr, tl._exposure):
        f.cache_clear()
    yield realism.load_catalog(str(root))
    for f in (tl._tile_raw, tl._hdr, tl._exposure, realism._library_images, realism.real_ranges):
        f.cache_clear()


MIX = {"green_box": LookSourceSpec(weight=0.5, sets=["s1", "s2"]),
       "blue_box": LookSourceSpec(weight=0.2, sets=["s3"]),
       "library": LookSourceSpec(weight=0.3, library=True)}


def test_look_mix_proportions_and_determinism(mixed):
    looks = [realism.sample_look(mixed, np.random.default_rng(s), True, MIX, FALLBACK) for s in range(3000)]
    src = np.array([lk["source"] for lk in looks])
    for name, w in (("green_box", 0.5), ("blue_box", 0.2), ("library", 0.3)):
        assert abs(np.mean(src == name) - w) < 0.03, (name, np.mean(src == name))
    green = [lk["set"] for lk in looks if lk["source"] == "green_box"]
    assert abs(green.count("s1") / len(green) - 2 / 3) < 0.04          # by real episode count
    again = [realism.sample_look(mixed, np.random.default_rng(s), True, MIX, FALLBACK) for s in range(50)]
    assert json.dumps(again) == json.dumps(looks[:50])
    rr = realism.real_ranges(mixed["root"])
    for lk in looks:
        assert set(lk["object_rgba"]) == {"cube", "tray"}
        if lk["source"] == "blue_box":                                # s3's cube, a green set's tray
            assert lk["object_rgba"]["cube"][0] > 0.7 and lk["object_rgba"]["tray"][1] > 0.4
        if lk["source"] == "library":
            L = lk["library"]
            assert lk["set"] is None and lk["table_rect"] == FALLBACK and lk["tone"] == [1.0, 1.0, 1.0]
            assert lk["vignette_set"] == "s1"
            assert tl.TABLE_EXPOSURE[0] <= L["table_exposure"] <= tl.TABLE_EXPOSURE[1]
            assert rr["sky_level"][0] <= L["sky_level"] <= rr["sky_level"][1]
    lib = [lk["library"] for lk in looks if lk["source"] == "library"]
    pairs = {(L["table"], L["room"]) for L in lib}
    assert len(pairs) == 4                                            # table and room independent
    with pytest.raises(ValueError, match="no asset set"):
        realism.sample_look(mixed, np.random.default_rng(0), True,
                            {"x": LookSourceSpec(weight=1.0, sets=["s9"])}, FALLBACK)


def test_look_does_not_shift_the_parent_stream(mixed):
    """The look (and its table extent, which bounds the distractors' rejection sampling) is
    drawn from child streams: the episode's later draws (the runner's style) are the same
    whatever look is drawn."""
    from grabette_simgen.randomize import sample_randomization
    spec = load_task(RED_CUBE)
    scene = SceneSample(poses={"cube": (0.2, 0.0, 0.0), "tray": (0.2, 0.3, 0.4)}, start_T_L=np.eye(4))
    after = {}
    for name, mix in (("mix", MIX), ("s3", {"b": LookSourceSpec(weight=1, sets=["s3"])}),
                      ("lib", {"l": LookSourceSpec(weight=1, library=True)})):
        cfg = spec.environment.randomize.model_copy(update={"look_mix": mix})
        for seed in range(20):
            rng = np.random.default_rng(seed)
            r = sample_randomization(cfg, scene, spec, rng, [], mixed)
            after.setdefault(seed, []).append((rng.random(), r.light_intensity))
    assert all(len(set(v)) == 1 for v in after.values())


def test_library_room_brightness_matches_target(mixed):
    for rid in ("ra", "rb"):
        for level in (90.0, 110.0):
            ldr = tl.room_ldr(str(Path(tl.library_dir())), rid, level, 30.0).astype(np.float32)
            g = tl.grey(ldr.astype(np.uint8))
            assert abs(float((g * tl.band_weights(*g.shape)).sum()) - level) < 1.5


def test_library_look_on_table_and_sky(mixed):
    """A library look through the wrist camera: the coded tile repeats every size_m over the
    task.yaml table; the skybox data is the tone-mapped room."""
    spec = load_task(RED_CUBE)
    emb = get_embodiment("floating")
    zero = dict.fromkeys(realism.JITTER, 0.0)
    lib = str(tl.library_dir())
    # exposure 1: the coded tile (mean grey ~116, inside TABLE_LEVEL) keeps its values
    look = {"root": mixed["root"], "source": "library", "set": None, "table_rect": FALLBACK,
            "library": {"dir": lib, "table": "ta", "table_size_m": [0.25, 0.25], "table_exposure": 1.0,
                        "table_std_max": 1000.0, "room": "rb", "sky_level": 100.0, "sky_yaw_deg": 0.0},
            "vignette_set": "s1", "tone": [1.0, 1.0, 1.0], "hide_floor": True,
            "object_rgba": {}, "table_jitter": zero, "sky_jitter": zero}
    scene = SceneSample(poses={"cube": (0.6, 0.55, 0.0), "tray": (0.55, -0.45, 0.0)},
                        start_T_L=default_start_T_L(), table_h0=0.2)
    rand = RandomizationSample(light_intensity=1.0, light_dir=np.array([0.0, 0.0, -1.0]),
                               table_texture=None, floor_texture=None, look=look)
    model, _ = build_scene(spec, emb, scene, rand)
    sky = realism.sky_faces(tl.room_ldr(lib, "rb", 100.0, 0.0))
    i_sky = next(i for i in range(model.ntex) if model.tex_height[i] == 6 * realism.SKY_N)
    a = model.tex_adr[i_sky]
    assert np.array_equal(model.tex_data[a:a + sky.size], sky.reshape(-1))
    model.vis.headlight.ambient[:] = 1.0
    model.vis.headlight.diffuse[:] = 0.0
    model.light_diffuse[:] = 0.0
    model.light_ambient[:] = 0.0
    sim = emb.make_sim(model, look=look)
    emb.reset(sim, scene)
    img = sim.render_camera(out_size=IMG_SIZE).astype(float)
    cid = model.camera(names.WRIST_CAMERA).id
    R = sim.data.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    o = sim.data.cam_xpos[cid]
    v, u = np.mgrid[0:IMG_SIZE[1]:4, 0:IMG_SIZE[0]:4]
    rays = emb.rig.camera(*IMG_SIZE).rays(np.c_[u.ravel(), v.ravel()]) @ R.T
    px = img[v.ravel(), u.ravel()]
    on = (np.abs(px[:, 2] - 120) < 6) & (rays[:, 2] < -0.2)
    assert on.sum() > 2000
    t = (float(emb.T_world_L(scene)[2, 3]) - o[2]) / rays[on, 2]
    hit = o[:2] + t[:, None] * rays[on, :2]
    eu = ((hit[:, 0] - FALLBACK[0]) / 0.25) % 1.0
    ev = ((FALLBACK[3] - hit[:, 1]) / 0.25) % 1.0
    du = np.abs(((px[on, 0] - CODE0) / CODE - eu + 0.5) % 1.0 - 0.5)     # wrapped coordinates
    dv = np.abs(((px[on, 1] - CODE0) / CODE - ev + 0.5) % 1.0 - 0.5)
    assert np.median(du) < 0.01 and np.median(dv) < 0.01, (np.median(du), np.median(dv))


def test_library_refuses_partial_or_altered(mixed):
    """A missing or replaced library file stops before any draw, naming the fetch command."""
    lib = Path(tl.library_dir())
    assert len(tl.load_library(str(lib))["tables"]) == 2
    (lib / "room" / "ra.hdr").rename(lib / "room" / "ra.bak")
    with pytest.raises(ValueError, match="simgen library fetch"):
        tl.load_library(str(lib))
    (lib / "room" / "ra.bak").rename(lib / "room" / "ra.hdr")
    (lib / "table" / "tb.jpg").write_bytes(_jpg(np.full((256, 256, 3), 200, np.uint8)))
    with pytest.raises(ValueError, match="sha256 mismatch"):
        realism.sample_look(mixed, np.random.default_rng(0), True,
                            {"l": LookSourceSpec(weight=1, library=True)}, FALLBACK)


def test_dark_tables_stay_dark_without_clipping(mixed):
    """Table brightness (fix round 1): a dark wood stays darker than a light tile at the same
    exposure, its level is native x exposure inside TABLE_LEVEL, no channel clips, hue kept;
    a bright tile is rolled off below 255."""
    lib = str(tl.library_dir())
    for e in tl.TABLE_EXPOSURE:
        dark = tl.table_tile(lib, "tb", e, 1000.0, 0.5).astype(float)
        light = tl.table_tile(lib, "ta", e, 1000.0, 0.25).astype(float)
        native = float(tl.grey(tl._tile_raw(lib, "tb")).mean())
        assert tl.grey(dark.astype(np.uint8)).mean() == pytest.approx(tl.table_level(native, e), abs=1.5)
        assert tl.grey(dark.astype(np.uint8)).mean() < tl.grey(light.astype(np.uint8)).mean()
        assert dark.max() < 255 and light.max() < 255
        r = dark.reshape(-1, 3).mean(0)
        assert r[0] / r[1] == pytest.approx(45 / 28, rel=0.05)         # hue (channel ratio) kept
    bright = tl.shoulder(np.array([[[300.0, 150.0, 75.0]]]))
    assert bright.max() < 255 and bright[0, 0, 0] / bright[0, 0, 1] == pytest.approx(2.0)


def test_task_asset_sets_load():
    """The task's asset sets (in git): s1, s2 and the blue-box s3, every file as index.json
    says; s3 has the cube's colour but not its (blue) tray's; the task's look mix names them."""
    spec = load_task(RED_CUBE)
    root = RED_CUBE / realism.REALISM_DIR
    realism.load_catalog.cache_clear()
    cat = realism.load_catalog(str(root))
    sets = {s["name"]: s for s in cat["sets"]}
    assert sorted(sets) == ["s1", "s2", "s3"]
    idx = json.loads((root / realism.INDEX).read_text())
    for f, sha in idx["files"].items():
        assert _sha((root / f).read_bytes()) == sha, f
    assert set(sets["s3"]["object_rgba"]) == {"cube"}
    assert set(sets["s1"]["object_rgba"]) == set(sets["s2"]["object_rgba"]) == {"cube", "tray"}
    mix = spec.environment.randomize.look_mix
    assert {n for src in mix.values() for n in src.sets} == set(sets)
    for name in sets:
        tab, sky = realism.set_images(str(root), name)
        assert tab.ndim == 3 and sky.shape == (6 * realism.SKY_N, realism.SKY_N, 3)


def test_blue_tray_colour_class_and_mask():
    """A session whose tray is blue (s3): its colour class masks blue tray pixels out of the
    table mosaic; the Task 11a red / green rules are unchanged."""
    assert colour_class([0.05, 0.3, 0.8, 1]) == "blue"
    assert colour_class([0.1, 0.7, 0.2, 1]) == "green" and colour_class([0.85, 0.15, 0.1, 1]) == "red"
    img = np.full((60, 90, 3), 200, np.uint8)                         # pale table
    img[10:30, 10:30] = (20, 90, 220)                                  # blue tray
    img[40:50, 60:70] = (180, 20, 25)                                  # red cube
    default = colour_mask(img)
    blue = colour_mask(img, ("blue", "red"))
    assert not default[20, 20] and blue[20, 20] and default[45, 65] and blue[45, 65]
    assert not blue[55, 5]                                             # the table stays
    assert set(COLOUR_RULES) == {"red", "green", "blue"}
